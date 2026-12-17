"""Controlled full8 parameter coverage with shared short-task rehearsal."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import traceback

from ncm_lab.block8 import long8, curriculum
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.config import Training
from ncm_lab.block8.coverage_data import prepare_corpus, validate_corpus, paired_draws, audit_draws
from ncm_lab.block8.probe_quality import sandbox_identity, isolated_function_check
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = "block8_parameter_coverage_study_v1"
MODULE = "ncm_lab.block8.coverage_study"
JOBS = ("qa", "targets", "prior", "initial", "replay", "expanded", "confirm_replay", "confirm_expanded", "teacher_ar", "compare")
ARMS = ("replay", "expanded")


@dataclass(frozen=True)
class Policy:
    steps: int = 1000
    train_per_family: int = 16
    dev_per_family: int = 32
    confirm_per_family: int = 32
    evaluation_interval: int = 250
    checkpoint_interval: int = 100
    generation_cap: int = 128
    bootstrap_resamples: int = 5000
    seed: int = 20261206
    shard_bytes: int = 67108864
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError("finite integer coverage policy required")
        if (self.steps > 1000 or self.train_per_family > 16 or self.dev_per_family > 32
                or self.confirm_per_family > 32 or self.generation_cap > 128 or self.generation_cap % 8
                or self.bootstrap_resamples > 5000 or self.max_attempts > 2 or self.max_stall_seconds > 14400
                or not 1024 <= self.shard_bytes <= 67108864):
            raise ValueError("coverage policy exceeds reviewed bounds")

    def optimization(self):
        return Training(steps=self.steps, accumulation=8, learning_rate=2e-6, new_learning_rate=2e-5,
            warmup_steps=min(20, self.steps-1), checkpoint_interval=self.checkpoint_interval,
            validation_interval=self.evaluation_interval, shard_bytes=self.shard_bytes)


def parent_inputs(parent):
    path, prior, _ = long8.load_plan(parent)
    status = read(Path(parent)/"status.json") if (Path(parent)/"status.json").exists() else {}
    gate = long8.result(parent, "gate", prior)
    report = long8.result(parent, "report", prior)
    if status.get("status") != "completed" or not gate or not report or not gate["gate_passed"] or not report["advance_to_broader_training"]:
        raise ValueError("completed successful full8 long-answer gate required")
    export = runtime.checked(gate["export"])
    meta = read(export)
    if meta["metadata"]["long8_plan"] != reference(path) or meta["metadata"]["selected_step"] != gate["completed_steps"]:
        raise ValueError("parent parameter-export lineage changed")
    final = read(runtime.checked(gate["evaluations"][-1]))
    short = read(runtime.checked(prior["previous_corpora"][0]))["records"]
    old_gate = read(runtime.checked(prior["corpus"]))["records"]
    previous = [r for ref in prior["previous_corpora"] for r in read(runtime.checked(ref))["records"]] + old_gate
    return path, prior, gate, final, short, old_gate, previous


def limits():
    return dict(per_attempt_calls=200000, per_model_calls=400000, aggregate_calls=1000000,
        per_attempt_source_positions=80000000, per_model_source_positions=160000000, aggregate_source_positions=400000000,
        per_attempt_answer_canvas=1000000, per_model_answer_canvas=2000000, aggregate_answer_canvas=6000000,
        per_attempt_storage=200000000000, per_model_storage=280000000000, aggregate_storage=280000000000,
        per_attempt_writes=1200000000000, per_model_writes=2400000000000, aggregate_writes=2500000000000,
        max_worker_log_bytes=16*1024**2)


def retention_contract():
    return dict(latest_full_recoveries_per_active_stage=1, retire_optimizer_after_successful_export=True,
        preserve_failed_attempts=True, scope="New experiment only; never earlier runs.")


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("immutable coverage preparation artifact changed")
    else:
        write_json(path, value, exclusive=True)


def make_plan(parent, output, policy=Policy(), fixture_corpus=None):
    from ncm_lab.teacher.model import load_tokenizer
    parent, output = Path(parent).resolve(), Path(output).resolve()
    parent_path, prior, gate, final, short, old_gate, previous = parent_inputs(parent)
    settings = read(runtime.checked(prior["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    if not fixture and (policy != Policy() or fixture_corpus):
        raise ValueError("real coverage policy cannot be weakened")
    with runtime.kernel_lock(output/"writer.lock"):
        if (output/"plan.json").exists():
            path, saved, _ = load_plan(output)
            if saved["inputs"]["parent"] != reference(parent_path) or saved["policy"] != asdict(policy):
                raise ValueError("existing coverage inputs or policy changed")
            return path

        def emit(phase, **fields):
            atomic_json(output/"preparation.json", dict(status="preparing", phase=phase,
                finite_limits=dict(candidate_attempts=80000, metadata_bytes=128*1024**2, output_bytes=16*1024**2), **fields))
            print(json.dumps(dict(stage="coverage_preparation", phase=phase)), flush=True)

        value = read(fixture_corpus) if fixture_corpus else prepare_corpus(
            load_tokenizer(settings["model"]), prior["eos_ids"][0], short, old_gate, previous, policy, fixture, emit)
        validate_corpus(value, short, old_gate, previous, policy, fixture)
        emit("compiling_paired_block_schedule")
        draws = paired_draws(value, policy)
        audit = audit_draws(value, draws, policy)
        seal(output/"corpus.json", value)
        core = dict(inputs=dict(parent=reference(parent_path), completion=reference(parent/"results-report.json"),
                settings=prior["inputs"]["settings"]),
            checkpoint=gate["export"], expected_initial_fingerprint=final["weights_sha256"],
            prior_checkpoint=prior["checkpoint"], prior_fingerprint=prior["expected_initial_fingerprint"],
            original_dataset=prior["original_dataset"], teacher=prior["teacher"], codec=prior["codec"],
            previous_corpora=[*prior["previous_corpora"], prior["corpus"]], corpus=reference(output/"corpus.json"),
            eos_ids=prior["eos_ids"], asset_root=prior["asset_root"], initial_executor=runtime.snapshot(output),
            policy=asdict(policy), jobs=list(JOBS), draws=draws, draw_audit=audit, sandbox=sandbox_identity(),
            origin="software_fixture" if fixture else "controlled_long_parameter_coverage",
            reserve_free_bytes=1 if fixture else 50000000000, limits=limits(),
            retention=retention_contract(),
            clock_policy="Four-hour durable-progress inactivity; elapsed observations; no absolute-hour cutoff",
            design=dict(initialization="Same gate parameters, fresh optimizer in both arms",
                contrast="128 new long parameters versus16 replay, common512 short training rehearsal",
                geometry="8 physical/committed slots;32 hierarchy updates;16 cumulative losses",
                selection="Fixed completed1000 endpoint in both arms; dev never selects",
                primary="Expanded minus replay complete correct on untouched confirmation, full8",
                practical_margin=0.05, retention_margin=0.05,
                uncertainty="One trained seed/arm; case resampling is not seed variance"))
        seal(output/"resolved_config.json", dict(schema=SCHEMA+"_resolved", **core))
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(output/"resolved_config.json"))
        plan["identity"] = canonical_hash(plan)
        seal(output/"plan.json", plan)
        emit("ready_for_reference_QA", counts=value["counts"])
        return output/"plan.json"


def load_plan(output):
    path = Path(output).resolve()/"plan.json"
    plan = runtime.small_json(path)
    raw = {k:v for k,v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed coverage plan changed")
    core = {k:v for k,v in raw.items() if k not in ("schema", "resolved_config")}
    if read(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA+"_resolved", **core):
        raise ValueError("coverage resolved settings changed")
    _, prior, gate, final, short, old_gate, previous = parent_inputs(Path(runtime.checked(plan["inputs"]["parent"])).parent)
    expected = dict(checkpoint=gate["export"], expected_initial_fingerprint=final["weights_sha256"],
        prior_checkpoint=prior["checkpoint"], prior_fingerprint=prior["expected_initial_fingerprint"],
        original_dataset=prior["original_dataset"], teacher=prior["teacher"], codec=prior["codec"],
        previous_corpora=[*prior["previous_corpora"], prior["corpus"]], eos_ids=prior["eos_ids"],
        asset_root=prior["asset_root"], jobs=list(JOBS), limits=limits())
    if any(plan[k] != v for k,v in expected.items()) or plan["inputs"]["settings"] != prior["inputs"]["settings"]:
        raise ValueError("coverage parent/model/teacher/codec/budget identity changed")
    for ref in [*plan["inputs"].values(), plan["initial_executor"], plan["checkpoint"], plan["prior_checkpoint"]]:
        runtime.checked(ref)
    policy = Policy(**plan["policy"])
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    if (not fixture and policy != Policy()) or (plan["origin"] == "software_fixture") != bool(fixture):
        raise ValueError("real coverage contract cannot be weakened")
    if (plan["reserve_free_bytes"] != (1 if fixture else 50000000000)
            or plan["retention"] != retention_contract()
            or plan["design"]["practical_margin"] != .05 or plan["design"]["retention_margin"] != .05
            or plan["inputs"]["completion"] != reference(Path(plan["inputs"]["parent"]["manifest"]).parent/"results-report.json")):
        raise ValueError("coverage reserve/retention/decision/completion contract changed")
    value = read(runtime.checked(plan["corpus"]))
    validate_corpus(value, short, old_gate, previous, policy, fixture)
    if value["template_sha256"] != read(runtime.checked(plan["original_dataset"]))["template_sha256"]:
        raise ValueError("original tokenizer template required")
    if plan["draws"] != paired_draws(value, policy) or plan["draw_audit"] != audit_draws(value, plan["draws"], policy):
        raise ValueError("paired coverage schedule changed")
    return path, plan, policy


def result(root, name, plan):
    return long8.result(root, name, plan)


def prerequisites(root, name, plan):
    if name not in JOBS:
        raise ValueError("known coverage job required")
    if any(not result(root, earlier, plan) for earlier in JOBS[:JOBS.index(name)]):
        raise ValueError("prior sealed coverage jobs must finish first; confirmation cannot run early")


def qa(run, plan):
    from ncm_lab.data.tokenization import prompt_tokens
    from ncm_lab.teacher.model import load_tokenizer
    rows = read(runtime.checked(plan["corpus"]))["records"]
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    tokenizer = load_tokenizer(settings["model"])
    fixture = settings["model"].get("fixture", False)
    outcomes = []
    run.event("preparation_stage", summary="Checking authored complete-answer references in isolated namespace")
    for row in rows:
        if not fixture and (row["prompt_ids"] != prompt_tokens(tokenizer, row["prompt"])
                or row["answer_ids"] != tokenizer.encode(row["answer"], add_special_tokens=False)+[plan["eos_ids"][0]]):
            raise ValueError("authored reference token alignment changed: "+row["id"])
        run.charge(source=len(row["prompt_ids"]), answer=len(row["answer_ids"]), steps=1)
        if row["domain"] == "code":
            value = isolated_function_check(row["answer"], plan["sandbox"], "solve", row["tests"], run.charge)
            if not value.get("passed") or value["tests"] != 8:
                raise ValueError("authored reference failed isolated functional QA: "+row["id"])
            outcomes.append(dict(id=row["id"], group_id=row["group_id"], **value))
        else:
            run.charge(steps=1)
    path = run.path/"reference-qa.json"
    run.save(path, dict(answers=len(rows), functions=outcomes, tests=8*len(outcomes),
        scope="Authored-data validation, not model-quality evidence"))
    return dict(answers=len(rows), functions=len(outcomes), tests=8*len(outcomes), artifacts=[reference(path)])


def execute_job(output, name, *, loader=None):
    from ncm_lab.block8.curriculum_training import targets
    from ncm_lab.block8.coverage_training import train
    from ncm_lab.block8.coverage_evaluation import baseline, confirmation, teacher_control, compare
    if name not in JOBS:
        raise ValueError("known coverage job required")
    with runtime.kernel_lock(Path(output)/"worker.lock"):
        path, plan, policy = (loader or load_plan)(output)
        if implementation_hash() != read(runtime.checked(plan["initial_executor"]))["sha256"]:
            raise ValueError("use the sealed coverage executor")
        if result(path.parent, name, plan):
            return 0
        prerequisites(path.parent, name, plan)
        if len(list((path.parent/"attempts"/name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite coverage retry allowance exhausted")
        run = curriculum.Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            if name == "qa":
                value = qa(run, plan)
            elif name == "targets":
                run.event("preparation_stage", summary="Caching frozen original teacher/codec targets")
                value = targets(run, plan)
            elif name in ("prior", "initial"):
                value = baseline(run, plan, policy, name)
            elif name in ARMS:
                value = train(run, plan, policy, name)
            elif name.startswith("confirm_"):
                value = confirmation(run, plan, policy, name.removeprefix("confirm_"))
            elif name == "teacher_ar":
                value = teacher_control(run, plan, policy)
            else:
                value = compare(run, plan, policy)
            run.save(path.parent/f"results-{name}.json", dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def monitor(output, max_polls=100000):
    root, marker, reads = Path(output), None, 0
    for _ in range(max_polls):
        if (root/"status.json").exists():
            return curriculum.monitor(root, max_polls=max_polls)
        path = root/"preparation.json"
        value = runtime.small_json(path) if path.exists() else dict(status="not_started")
        reads += path.stat().st_size if path.exists() else 0
        if reads > 1024**3:
            raise BudgetStop("finite preparation-monitor read allowance exhausted")
        if canonical_hash(value) != marker:
            marker = canonical_hash(value)
            print(json.dumps(value), flush=True)
        if value["status"] in ("failed", "budget_stopped"):
            return value
        time.sleep(5)
    raise BudgetStop("finite preparation-monitor polls exhausted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-policy", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-corpus", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.monitor:
            state = monitor(args.output)
            print(json.dumps(state), flush=True)
            return 0 if state["status"] == "completed" else 2
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.parent:
            make_plan(args.parent, args.output, Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy(), args.fixture_corpus)
        else:
            load_plan(args.output)
        if not args.execute:
            print(json.dumps(dict(status="planned", model_work_started=False)))
            return 0
        state = runtime.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE)
        return 0 if state["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        if not (args.output/"plan.json").exists():
            args.output.mkdir(parents=True, exist_ok=True)
            atomic_json(args.output/"preparation.json", dict(status="failed", phase="preparation", error=f"{type(exc).__name__}: {exc}"))
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
