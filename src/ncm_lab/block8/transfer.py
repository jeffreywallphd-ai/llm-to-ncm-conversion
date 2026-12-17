"""Frozen-export transfer and correct-prefix diagnostic after curriculum training."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import traceback

from ncm_lab.block8 import curriculum as parent_study
from ncm_lab.block8 import mechanism as shared
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.probe_quality import sandbox_identity
from ncm_lab.block8.transfer_data import build_cohort, validate_cohort
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = "block8_complete_answer_transfer_v1"
MODULE = "ncm_lab.block8.transfer"
MODELS = ("original20k", "direct500", "curriculum500")
JOBS = (*MODELS, "teacher_ar", "compare")


@dataclass(frozen=True)
class Policy:
    short_per_family: int = 32
    long_per_family: int = 16
    generation_cap: int = 128
    bootstrap_resamples: int = 10000
    seed: int = 20261204
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in asdict(self).values())
                or self.short_per_family > 32 or self.long_per_family > 16 or self.generation_cap > 128
                or self.generation_cap % 8 or self.bootstrap_resamples > 10000
                or self.max_attempts > 2 or self.max_stall_seconds > 14400):
            raise ValueError("finite reviewed transfer policy required")


def parent_inputs(parent):
    _, prior, _ = parent_study.load_plan(parent)
    comparison = parent_study.result(parent, "compare", prior)
    if not comparison:
        raise ValueError("completed curriculum comparison required before follow-up")
    models = dict(original20k=prior["checkpoint"])
    evaluations = {}
    for arm, model in (("direct", "direct500"), ("curriculum", "curriculum500")):
        value = parent_study.result(parent, arm, prior)
        if not value or value["completed_steps"] != prior["policy"]["steps"]:
            raise ValueError("fixed completed parent endpoints required")
        models[model] = value["export"]
        evaluations[model] = value["evaluations"][-1]
    evaluations["original20k"] = parent_study.result(parent, "baseline", prior)["evaluation"]
    return prior, models, evaluations


def make_plan(parent, output, policy=Policy(), fixture_cohort=None):
    from ncm_lab.teacher.model import load_tokenizer
    parent, output = Path(parent).resolve(), Path(output).resolve()
    prior, models, evaluations = parent_inputs(parent)
    settings = read(runtime.checked(prior["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    if not fixture and (policy != Policy() or fixture_cohort):
        raise ValueError("real transfer design cannot be weakened")
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, old, _ = load_plan(output)
            if old["inputs"]["parent"] != reference(parent / "plan.json") or old["policy"] != asdict(policy):
                raise ValueError("sealed transfer inputs changed")
            return path
        previous = read(runtime.checked(prior["corpus"]))
        cohort = (read(fixture_cohort) if fixture_cohort else build_cohort(load_tokenizer(settings["model"]),
            prior["eos_ids"][0], previous, short_per_family=policy.short_per_family,
            long_per_family=policy.long_per_family, seed=policy.seed, fixture=fixture))
        validate_cohort(cohort, previous, fixture=fixture)
        cohort_path = output / "cohort.json"
        write_json(cohort_path, cohort, exclusive=True)
        core = dict(inputs=dict(parent=reference(parent / "plan.json"), comparison=reference(parent / "results-compare.json"),
                settings=prior["inputs"]["settings"]), models=models, parent_evaluations=evaluations,
            expected_fingerprints={m:read(runtime.checked(r))["weights_sha256"] for m,r in evaluations.items()},
            dataset=prior["original_dataset"], previous_corpus=prior["corpus"], codec=prior["codec"],
            cohort=reference(cohort_path), policy=asdict(policy), initial_executor=runtime.snapshot(output),
            asset_root=prior["asset_root"], eos_ids=prior["eos_ids"], sandbox=sandbox_identity(), jobs=list(JOBS),
            origin="software_fixture" if fixture else "algorithmic_frozen_export_diagnostic",
            reserve_free_bytes=1 if fixture else 50000000000,
            design=dict(native_widths=dict(original20k=[8], direct500=[8,1], curriculum500=[8,1]),
                oracle="All genuine reference blocks; causal cache advances only with earlier reference tokens; full8slots/all32updates physical",
                generated_prefix="Read-only lm_head observer of actual cached eight-token rollout; labels only score returned logits and never affect tokens or stopping",
                ar_control="Original pinned Qwen in BF16, frozen, greedy non-thinking, same prompts/EOS/suppression/horizon; capability control, no correction of native output",
                primary="New512 instances: curriculum8-minus-direct8, direct8-minus1, curriculum8-minus1; paired family-stratified98.333%intervals/exactMcNemar/Holm3",
                secondary="Long128 transfer, teacherAR, per-family and gold-prefix slot accuracy/NLL, matched actual generated-prefix NLL; no automatic winner",
                caveats="Synthetic families; one trained seed per recipe; larger cohort does not measure seed variance; reference NLL is not semantic correctness for alternative valid code",
                immutable_endpoints=True, optimizer_updates=0, online_teacher_or_codec_in_native_forward=False),
            clock_policy="Four-hour durable-progress inactivity, elapsed observations, no absolute-hour cutoff",
            limits=dict(per_attempt_calls=250000, per_model_calls=500000, aggregate_calls=1200000,
                per_attempt_source_positions=120000000, per_model_source_positions=240000000, aggregate_source_positions=650000000,
                per_attempt_answer_canvas=1500000, per_model_answer_canvas=3000000, aggregate_answer_canvas=8000000,
                per_attempt_storage=2*1024**3, per_model_storage=4*1024**3, aggregate_storage=8*1024**3,
                per_attempt_writes=4*1024**3, per_model_writes=8*1024**3, aggregate_writes=16*1024**3,
                max_live_parameter_bytes=20000000000, max_cuda_allocated_bytes=32000000000,
                max_worker_log_bytes=16*1024**2))
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema=SCHEMA + "_resolved", **core), exclusive=True)
        value = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        value["identity"] = canonical_hash(value)
        write_json(output / "plan.json", value, exclusive=True)
        return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    raw = {k:v for k,v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed transfer plan changed")
    core = {k:v for k,v in raw.items() if k not in {"schema", "resolved_config"}}
    if read(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA + "_resolved", **core):
        raise ValueError("sealed transfer resolved settings changed")
    prior, models, evaluations = parent_inputs(Path(runtime.checked(plan["inputs"]["parent"])).parent)
    if (models != plan["models"] or evaluations != plan["parent_evaluations"] or plan["jobs"] != list(JOBS)
            or prior["original_dataset"] != plan["dataset"] or prior["corpus"] != plan["previous_corpus"]
            or prior["inputs"]["settings"] != plan["inputs"]["settings"] or prior["eos_ids"] != plan["eos_ids"]
            or prior["codec"] != plan["codec"] or prior["asset_root"] != plan["asset_root"]):
        raise ValueError("transfer parent/model/data identity changed")
    for ref in [*plan["inputs"].values(),plan["initial_executor"],*models.values()]:
        runtime.checked(ref)
    if plan["expected_fingerprints"] != {m:read(runtime.checked(r))["weights_sha256"] for m,r in evaluations.items()}:
        raise ValueError("expected parent parameter fingerprints changed")
    policy = Policy(**plan["policy"])
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    value = read(runtime.checked(plan["cohort"]))
    validate_cohort(value, read(runtime.checked(plan["previous_corpus"])), fixture=fixture)
    if (value["template_sha256"] != read(runtime.checked(plan["dataset"]))["template_sha256"]
            or value["counts"] != dict(new_instances=16*policy.short_per_family, long_composition=8*policy.long_per_family)
            or (not fixture and policy != Policy()) or (plan["origin"] == "software_fixture") != bool(fixture)):
        raise ValueError("transfer template/roster/fixture scope changed")
    return path, plan, policy


def result(root, name, plan):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    saved = runtime.small_json(path)
    if saved["plan_identity"] != plan["identity"] or canonical_hash(saved["result"]) != saved["sha256"]:
        raise ValueError("transfer result changed")
    for ref in saved["result"].get("artifacts", []):
        runtime.checked(ref)
    return saved["result"]


def execute_job(output, name):
    from ncm_lab.block8.transfer_evaluation import compare, native_job, teacher_job
    if name not in JOBS:
        raise ValueError("known transfer job required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(plan["initial_executor"]))["sha256"]:
            raise ValueError("use sealed transfer executor")
        if result(path.parent, name, plan):
            return 0
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite transfer attempts exhausted")
        run = shared.Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            value = (compare(run, plan, policy) if name == "compare" else teacher_job(run, plan, policy)
                     if name == "teacher_ar" else native_job(run, plan, policy, name))
            run.save(path.parent / f"results-{name}.json",dict(plan_identity=plan["identity"],result=value,sha256=canonical_hash(value)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc,BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status,value,path)
        return 0 if status == "completed" else 2


def monitor(output, max_polls=21600, interval=5):
    root, previous, read_bytes = Path(output), None, 0
    for _ in range(max_polls):
        state = runtime.small_json(root / "status.json") if (root / "status.json").exists() else dict(status="not_started")
        progress = root / f"progress-{state.get('stage')}.json"
        value = runtime.small_json(progress) if progress.exists() else {}
        read_bytes += len(json.dumps([state,value]).encode())
        if read_bytes > 1024**3:
            raise BudgetStop("finite transfer monitor read allowance exhausted")
        signature = (state["status"],state.get("stage"),value.get("completed",0)//50)
        if signature != previous:
            previous = signature
            print(json.dumps(dict(status=state["status"],stage=state.get("stage"),event=value.get("event"),
                completed=value.get("completed"),total=value.get("total"))),flush=True)
        if state["status"] in {"completed","failed","budget_stopped"}:
            return state
        time.sleep(interval)
    raise BudgetStop("finite transfer monitor poll allowance exhausted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--monitor",action="store_true")
    parser.add_argument("--worker",choices=JOBS,help=argparse.SUPPRESS)
    parser.add_argument("--fixture-policy",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--fixture-cohort",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.monitor:
            return 0 if monitor(args.output)["status"] == "completed" else 2
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output,args.worker)
        if args.parent:
            make_plan(args.parent,args.output,Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy(),args.fixture_cohort)
        else:
            load_plan(args.output)
        if not args.execute:
            print(json.dumps(dict(status="planned",model_work_started=False)))
            return 0
        state = runtime.supervise(args.output,loader=load_plan,jobs=JOBS,worker_module=MODULE)
        return 0 if state["status"] == "completed" else 2
    except (ValueError,OSError,BudgetStop,KeyError,TypeError) as exc:
        print(json.dumps(dict(status="blocked",error=f"{type(exc).__name__}: {exc}")),flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
