"""Frozen two/four-token feedback probe with immutable one/eight-token controls."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import traceback

from ncm_lab.block8 import mechanism as shared
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.panel_statistics import holm, mcnemar, percentile
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = "block8_intermediate_commitment_plan_v1"
MODULE = "ncm_lab.block8.commitment_probe"
MODELS = ("original20k", "offline500")
WIDTHS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Policy:
    commit_examples: int = 64
    max_new_tokens: int = 256
    bootstrap_resamples: int = 10000
    seed: int = 20261203
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in asdict(self).values()):
            raise ValueError("positive finite probe allowances required")
        if (self.commit_examples > 64 or self.max_new_tokens > 256 or self.max_new_tokens % 8
                or self.bootstrap_resamples > 10000 or self.max_attempts > 2 or self.max_stall_seconds > 14400):
            raise ValueError("probe allowance exceeds reviewed limits")


def jobs():
    return (*(f"commit-{m}-{w}" for m in MODELS for w in (2, 4)), "compare")


def periodic_span(tokens):
    """Longest contiguous repeated token pattern, period1..8 and >=2 cycles."""
    longest = 0
    for period in range(1, 9):
        streak = 0
        for i in range(period, len(tokens)):
            streak = streak + 1 if tokens[i] == tokens[i - period] else 0
            if streak >= period:
                longest = max(longest, streak + period)
    return longest


def controls(parent, prior):
    output = {}
    ids = [c["case_id"] for c in shared.cohort(prior)]
    for model in MODELS:
        for width in (1, 8):
            name = f"commit-{model}-{width}"
            path = parent / f"results-{name}.json"
            saved = runtime.small_json(path)
            if saved["plan_identity"] != prior["identity"] or canonical_hash(saved["result"]) != saved["sha256"]:
                raise ValueError("immutable control result changed")
            value = saved["result"]
            if value["model"] != prior["models"][model] or value["commit_tokens"] != width:
                raise ValueError("control model/commitment differs")
            rows = [shared.saved_item(runtime.checked(ref), prior, name, Path(ref["manifest"]).stem) for ref in value["cases"]]
            if ([r["case_id"] for r in rows] != ids or any(r["cap"] != prior["policy"]["max_new_tokens"] for r in rows)):
                raise ValueError("control case roster or output horizon differs")
            output[name] = reference(path)
    return output


def make_plan(parent, output, policy=Policy(), quality=None):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    _, prior, _ = shared.load_plan(parent)
    settings = runtime.small_json(runtime.checked(prior["inputs"]["settings"]))
    if not settings["model"].get("fixture") and policy != Policy():
        raise ValueError("real probe policy is fixed")
    if (policy.commit_examples != prior["policy"]["commit_examples"]
            or policy.max_new_tokens != prior["policy"]["max_new_tokens"]):
        raise ValueError("paired control cohort and horizon must be unchanged")
    if not settings["model"].get("fixture") and quality is None:
        raise ValueError("freeze actual task checks before real execution")
    if not settings["model"].get("fixture"):
        validate_quality(quality, shared.cohort(prior))
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, old, _ = load_plan(output)
            if (old["inputs"]["parent"] != reference(parent / "plan.json") or old["policy"] != asdict(policy)
                    or (quality is not None and old["quality"] != quality)):
                raise ValueError("sealed probe inputs changed")
            return path
        control_refs = controls(parent, prior)
        cohort_path = output / "cohort.json"
        write_json(cohort_path, runtime.small_json(runtime.checked(prior["cohort"])), exclusive=True)
        core = dict(inputs=dict(parent=reference(parent / "plan.json"), settings=prior["inputs"]["settings"]),
            parent_identity=prior["identity"], models={m: prior["models"][m] for m in MODELS}, dataset=prior["dataset"],
            cohort=reference(cohort_path), controls=control_refs, quality=quality or dict(cases=[], sandbox={}),
            policy=asdict(policy), initial_executor=runtime.snapshot(output), asset_root=prior["asset_root"],
            origin=prior["origin"], jobs=list(jobs()), reserve_free_bytes=1 if settings["model"].get("fixture") else 50000000000,
            clock_policy="four-hour durable-progress inactivity; elapsed observations; no absolute-hour limit",
            hypotheses=dict(primary="run>=32 commit2/4-minus8 for two models; four Holm contrasts and98.75% intervals",
                secondary="period1..8 repeated token span>=32,EOS,cap,empty,length,reference agreement,syntax,gold final answers and narrow isolated cipher tests",
                controls="reuse exact immutable prior256token outputs; not new independent replication",
                quality="two independently derived math checks and one narrowly admitted cipher function; six old development prompt rubrics; no population accuracy claim"),
            limits=dict(per_attempt_calls=40000, per_model_calls=80000, aggregate_calls=120000,
                per_attempt_source_positions=40000000, per_model_source_positions=80000000, aggregate_source_positions=120000000,
                per_attempt_answer_canvas=300000, per_model_answer_canvas=600000, aggregate_answer_canvas=1000000,
                per_attempt_storage=512 * 1024**2, per_model_storage=1024**3, aggregate_storage=2 * 1024**3,
                per_attempt_writes=1024**3, per_model_writes=2 * 1024**3, aggregate_writes=4 * 1024**3,
                max_worker_log_bytes=8 * 1024**2))
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema=SCHEMA + "_resolved", **core), exclusive=True)
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        plan["identity"] = canonical_hash(plan)
        write_json(output / "plan.json", plan, exclusive=True)
        return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    content = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(content) != plan["identity"]:
        raise ValueError("sealed probe plan changed")
    core = {k: v for k, v in content.items() if k not in {"schema", "resolved_config"}}
    if runtime.small_json(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA + "_resolved", **core):
        raise ValueError("sealed probe resolved configuration changed")
    _, prior, _ = shared.load_plan(Path(runtime.checked(plan["inputs"]["parent"])).parent)
    if (prior["identity"] != plan["parent_identity"] or plan["models"] != {m: prior["models"][m] for m in MODELS}
            or plan["dataset"] != prior["dataset"] or plan["jobs"] != list(jobs())
            or plan["inputs"]["settings"] != prior["inputs"]["settings"]):
        raise ValueError("probe parent/model/data contract changed")
    runtime.checked(plan["initial_executor"])
    if runtime.small_json(runtime.checked(plan["cohort"])) != runtime.small_json(runtime.checked(prior["cohort"])):
        raise ValueError("paired probe cohort changed")
    if controls(Path(plan["inputs"]["parent"]["manifest"]).parent, prior) != plan["controls"]:
        raise ValueError("pinned controls changed")
    settings = runtime.small_json(runtime.checked(plan["inputs"]["settings"]))
    if not settings["model"].get("fixture"):
        if Policy(**plan["policy"]) != Policy():
            raise ValueError("real probe policy changed")
        validate_quality(plan["quality"], shared.cohort(plan))
    return path, plan, Policy(**plan["policy"])


def validate_quality(quality, cases):
    from ncm_lab.block8.probe_quality import sandbox_identity
    expected = {"parent-185255": ("pair", [7, 21]), "parent-210779": ("scalar", [6]), "parent-183367": ("cipher", None)}
    if {s["case_id"] for s in quality["cases"]} != set(expected) or len(quality["cases"]) != 3:
        raise ValueError("three declared task checks required")
    parents = {c["case_id"]: c for c in cases}
    for spec in quality["cases"]:
        kind, gold = expected[spec["case_id"]]
        if spec["kind"] != kind or (gold is not None and spec["expected"] != gold):
            raise ValueError("independently derived gold contract differs")
        if spec["prompt_ids_sha256"] != canonical_hash(parents[spec["case_id"]]["record"]["prompt_ids"]):
            raise ValueError("gold prompt identity differs")
    if quality["sandbox"] != sandbox_identity() or len(quality["rubrics"]) != 6:
        raise ValueError("frozen sandbox and six completion rubrics required")
    for rubric in quality["rubrics"]:
        if rubric["prompt_ids_sha256"] != canonical_hash(parents[rubric["case_id"]]["record"]["prompt_ids"]):
            raise ValueError("rubric prompt identity differs")
    if len({r["case_id"] for r in quality["rubrics"]}) != 6:
        raise ValueError("six distinct rubric prompts required")


def result(root, name, plan):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    value = runtime.small_json(path)
    if value["plan_identity"] != plan["identity"] or canonical_hash(value["result"]) != value["sha256"]:
        raise ValueError("probe result changed")
    saved = value["result"]
    for ref in saved.get("cases", []) if name != "compare" else []:
        shared.saved_item(runtime.checked(ref), plan, name, Path(ref["manifest"]).stem)
    for dependency, ref in saved.get("dependencies", {}).items():
        if dependency not in jobs() or dependency == "compare" or name != "compare":
            raise ValueError("invalid probe dependency")
        runtime.checked(ref)
        if not result(root, dependency, plan):
            raise ValueError("probe dependency incomplete")
    return saved


def compare(run, plan, policy):
    from ncm_lab.block8.pilot_eval import rollout_summary
    from ncm_lab.block8.probe_quality import check_answer
    cases = shared.cohort(plan)
    values, summaries, contrasts = {}, {}, {}
    for model in MODELS:
        values[model], summaries[model] = {}, {}
        for width in WIDTHS:
            name = f"commit-{model}-{width}"
            value = (runtime.small_json(runtime.checked(plan["controls"][name]))["result"] if width in (1, 8)
                     else result(run.root, name, plan))
            if not value:
                raise ValueError("all four new conditions required before analysis")
            rows = [read(runtime.checked(ref))["row"] for ref in value["cases"]]
            if [r["case_id"] for r in rows] != [c["case_id"] for c in cases]:
                raise ValueError("paired probe roster differs")
            values[model][width] = rows
            summaries[model][width] = dict(**rollout_summary(rows),
                periodic_token_span32=sum(periodic_span(r["token_ids"]) >= 32 for r in rows),
                generation_seconds=sum(r["generation_seconds"] for r in rows),
                model_cache_calls=sum(r["generation"]["backbone_calls"] for r in rows),
                native_proposals=sum(r["generation"]["blocks"] for r in rows),
                origin="frozen prior control" if width in (1, 8) else "new probe response")
        for width in (2, 4):
            differences = [int(a["longest_identical_run"] >= 32) - int(b["longest_identical_run"] >= 32)
                           for a, b in zip(values[model][width], values[model][8], strict=True)]
            contrasts[f"{model}-commit{width}-minus8"] = dict(differences=differences,
                difference=statistics.mean(differences), new_runs=differences.count(1), removed_runs=differences.count(-1),
                exact_mcnemar_p=mcnemar(differences.count(1), differences.count(-1)))
    strata = {band: [i for i, c in enumerate(cases) if c["length_band"] == band]
              for band in sorted({c["length_band"] for c in cases})}
    rng = random.Random(policy.seed)
    draws = {name: [] for name in contrasts}
    run.charge(steps=policy.bootstrap_resamples)
    for i in range(policy.bootstrap_resamples):
        draw = [rng.choice(indices) for indices in strata.values() for _ in indices]
        for name, value in contrasts.items():
            draws[name].append(statistics.mean(value["differences"][j] for j in draw))
        if (i + 1) % 100 == 0:
            run.event("paired_resamples", completed=i + 1, total=policy.bootstrap_resamples)
    adjusted = holm({k: v["exact_mcnemar_p"] for k, v in contrasts.items()})
    alpha = 0.05 / 4
    for name, value in contrasts.items():
        interval = [percentile(draws[name], alpha / 2), percentile(draws[name], 1 - alpha / 2)]
        if value["new_runs"] + value["removed_runs"] == 0:
            bound = sum(len(ids) / len(cases) * (1 - (alpha / len(strata)) ** (1 / len(ids))) for ids in strata.values())
            interval = [-bound, bound]
        value.update(interval=interval, interval_level=1 - alpha, holm_p_four_contrasts=adjusted[name])
        value.pop("differences")
    quality = []
    by_id = {c["case_id"]: c for c in cases}
    for spec in plan["quality"]["cases"]:
        if canonical_hash(by_id[spec["case_id"]]["record"]["prompt_ids"]) != spec["prompt_ids_sha256"]:
            raise ValueError("gold check prompt differs")
        for model in MODELS:
            for width in WIDTHS:
                row = next(r for r in values[model][width] if r["case_id"] == spec["case_id"])
                checked = check_answer(row["text"], spec, plan["quality"]["sandbox"], run.charge)
                if checked["status"] == "sandbox_failure":
                    raise ValueError("isolated evaluator unavailable; preserve results and inspect infrastructure")
                quality.append(dict(case_id=spec["case_id"], model=model, commit_tokens=width, kind=spec["kind"], result=checked))
    return dict(summaries=summaries, primary_contrasts=contrasts, cases=len(cases), bootstrap_resamples=policy.bootstrap_resamples,
        quality=quality, controls=plan["controls"], optimizer_updates=0, automatic_winner=None,
        dependencies={name: reference(run.root / f"results-{name}.json") for name in jobs() if name != "compare"},
        limitations=["Repeatedly inspected64conversation development cohort; one model per recipe.",
            "Controls reused from prior sealed execution; temporal compute observations are descriptive.",
            "Run32 andperiodic token runs are operational proxies,not semantic quality.",
            "Goldfinalanswerchecks cover only two prompts; isolated cipher tests cover one narrowly admitted lowercase function,not entire responses.",
            "All8slots/all32updates computed; different feedbackcadence/positions/outputlengths and compute; no architecture or AR speed claim."])


def execute_job(output, name):
    if name not in jobs():
        raise ValueError("unknown bounded probe job")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(plan["initial_executor"]))["sha256"]:
            raise ValueError("use sealed probe executor")
        if result(path.parent, name, plan):
            return 0
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite probe retry allowance exhausted")
        run = shared.Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            if name == "compare":
                value = compare(run, plan, policy)
            else:
                _, model, width = name.split("-")
                value = shared.commitment(run, plan, policy, model, int(width))
            run.save(path.parent / f"results-{name}.json", dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--fixture-policy", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=jobs(), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.parent:
            make_plan(args.parent, args.output, Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy(),
                      read(args.quality) if args.quality else None)
        else:
            load_plan(args.output)
        if not args.execute:
            print(json.dumps(dict(status="planned", model_work_started=False, plan=str(args.output / "plan.json"))))
            return 0
        state = runtime.supervise(args.output, loader=load_plan, jobs=jobs(), worker_module=MODULE)
        return 0 if state["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
