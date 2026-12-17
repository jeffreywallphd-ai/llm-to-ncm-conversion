"""Matched native8 slot supervision with mandatory structured follow-up.

The core study has its own immutable schema. Completed training publications
precede the separate structured phase, avoiding circular endpoint readiness.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import traceback
import time
import uuid

from ncm_lab.block8 import latent_weight_study as shared
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_study import Run
from ncm_lab.block8.coverage_scaling_study import metadata_admission
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.objective_diagnostic import small_ref
from ncm_lab.block8.position_objective import PositionTraining, position_example_loss
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference
from ncm_lab.monitoring.step_progress import format_step

SCHEMA = "block8_position_weight_study_v1"
MODULE = "ncm_lab.block8.position_weight_study"
Policy = shared.Policy
ARMS = shared.ARMS
JOBS = tuple(n for n in shared.JOBS if n not in ("recovery_save", "recovery_restore", "recovery_retire"))
SUITES = {"sudoku", "graph", "maze", "conceptarc"}
result = shared.result
evaluation_rows = shared.evaluation_rows


def real_policy():
    return Policy(seed=20261213)


@dataclass(frozen=True)
class ArmPolicy:
    base: Policy
    eos_ids: tuple
    mode: str

    def __getattr__(self, name):
        return getattr(self.base, name)

    def optimization(self):
        return PositionTraining(**asdict(self.base.optimization()), eos_ids=self.eos_ids,
                                slot_weighting=self.mode)


def basis(parent):
    parent = Path(parent).resolve()
    if parent.is_file():
        # The shared loader permits only explicit actual-tensor fixture exports.
        return dict(shared.basis(parent), position_predecessor=None)
    path = parent / "plan.json"
    previous = runtime.small_json(path)
    if (previous.get("schema") != shared.SCHEMA
            or read(parent / "status.json").get("status") != "completed"):
        raise ValueError("closed latent-weight predecessor required")
    comparison = shared.result(parent, "compare", previous)
    if not comparison or comparison["promising_for_seed_replication"]:
        raise ValueError("completed negative latent-weight comparison required for this successor")
    closure_ref = reference(parent / "validation/final-report-20261211/attempt-02.json")
    closure = small_ref(closure_ref)
    recovery_ref = reference(parent / "validation/recovery-audit/completed-audit.json")
    recovery = small_ref(recovery_ref)
    oracle_ref = reference(parent / "validation/oracle-analysis/completed-analysis.json")
    oracle = small_ref(oracle_ref)
    if (closure["status"] != "completed" or closure["plan"] != reference(path)
            or set(closure["completed_jobs"]) != set(shared.JOBS)
            or recovery["status"] != "completed" or recovery["fixture"] is not False
            or not recovery["exact_resident_hash_equality"]
            or recovery["parameters"] != 8250600480
            or recovery["fp32_moment_elements"] != 16501200960
            or not recovery["successful_transient_retirement"]
            or oracle["status"] != "completed" or oracle["plan"] != reference(path)
            or any(m["same_prefix_prediction_mismatches"] for m in oracle["models"].values())):
        raise ValueError("predecessor oracle/ownership/full-state recovery evidence differs")
    original = previous["inputs"]["basis"]
    inputs = shared.basis(Path(original["parent"]["manifest"]).parent)
    if inputs != original:
        raise ValueError("predecessor diagnostic lineage changed")
    inventories = {r["manifest"]: r for r in inputs["previous_corpora"]}
    for ref in (previous["corpus"], previous["confirmation"]):
        inventories[ref["manifest"]] = ref
    return dict(inputs, parent=reference(path), diagnostic_parent=inputs["parent"],
                previous_corpora=[inventories[k] for k in sorted(inventories)],
                parent_draws=previous["draws"]["replay"],
                position_predecessor=dict(comparison=reference(parent / "results-compare.json"),
                                          closure=closure_ref, recovery=recovery_ref, oracle=oracle_ref))


def validate_workflow(meta, inputs, policy):
    if (meta["basis"] != inputs or meta["policy"] != asdict(policy)
            or meta["source"] != implementation_hash() or policy.latent_weight != .1):
        raise ValueError("position workflow initialization/policy/source changed")
    if inputs["fixture"]:
        if meta["structured"] is not None or meta["acceptance"] is not None:
            raise ValueError("software fixtures cannot claim real structured adoption")
        return
    if policy != real_policy() or not meta["structured"] or not meta["acceptance"]:
        raise ValueError("fixed real policy and required four-suite adoption inputs required")
    from ncm_lab.block8.structured_eval.acceptance import validate
    from ncm_lab.block8.structured_eval.runtime import source_identity

    validate(small_ref(meta["acceptance"]), source_identity())
    structured = meta["structured"]
    standard = small_ref(structured["standard"])
    if (set(standard["required_structured_suites"]) != SUITES
            or standard["prepared_data"] != structured["dataset"]):
        raise ValueError("all four standing evaluation suites and exact prepared data required")
    config = small_ref(structured["config"])
    prepared = small_ref(structured["dataset"])
    if config["settings"] != inputs["settings"] or prepared.get("fixture", False):
        raise ValueError("structured reference backbone/data scope differs")
    # Resolve the prepared owner/data and config schema without loading a tokenizer/model.
    from ncm_lab.block8.structured_eval.data import validate_dataset
    from ncm_lab.block8.structured_eval.preparation import validate_config

    validate_config(config)
    owner = small_ref(prepared["owner"])
    if owner["status"] != "completed" or owner["result"] != prepared["dataset"]:
        raise ValueError("closed real structured preparation required")
    validate_dataset(small_ref(prepared["dataset"]), allow_fixture=False)


def workflow_inputs(output, inputs, policy, structured, acceptance):
    value = dict(schema=SCHEMA + "_workflow_inputs", basis=inputs, policy=asdict(policy),
                 source=implementation_hash(), structured=structured, acceptance=acceptance)
    validate_workflow(value, inputs, policy)
    path = output / "workflow-inputs.json"
    shared.coverage.seal(path, value)
    return reference(path)


def core(output, spec, prepared, policy, executor):
    value = shared.core(output, spec, prepared, policy, executor)
    meta_ref = reference(output / "workflow-inputs.json")
    validate_workflow(small_ref(meta_ref), spec["basis"], policy)
    value.update(workflow_inputs=meta_ref, jobs=list(JOBS),
                 origin="software_fixture" if spec["basis"]["fixture"] else "matched_native_slot_weight_quality_pilot")
    value["design"].update(
        arm_labels=dict(replay="uniform_content_ce", expanded="normalized_later_slot_ce"),
        progress_names=dict(replay="block8_uniform", expanded="block8_later_slot"),
        latent_weights=dict(replay=.1, expanded=.1),
        native_slot_modes=dict(replay="uniform", expanded="linear_late"),
        primary="Later-slot minus uniform on new strict complete native8 confirmation",
        primary_result_key="primary_weighted_minus_uniform",
        report_title="Full-hierarchy native slot-weight pilot",
        native_loss="r_j=1+(j-1)/7; normalize positive content weights to n_content; EOS=1; padding=0; divide by n_valid",
        optimization_observation="text_ce is the arm objective; native_uniform_ce is comparable across arms",
        transient_gate_retirement="No repeated feasibility gate; closed predecessor restore/continuation evidence is reused",
        structured_followup="Original Qwen AR, common-initial native/causal, both fixed candidates native/causal; all four suites",
    )
    return value


def make_plan(parent, output, policy=None, *, execute_preparation=False, structured=None, acceptance=None):
    policy = policy or real_policy()
    output = Path(output).resolve()
    metadata_admission(output)
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, plan, loaded = load_plan(output)
            if loaded != policy or basis(parent) != plan["inputs"]["basis"]:
                raise ValueError("cannot retarget sealed position study")
            meta = small_ref(plan["workflow_inputs"])
            if ((structured is not None and structured != meta["structured"])
                    or (acceptance is not None and acceptance != meta["acceptance"])):
                raise ValueError("cannot retarget sealed structured inputs or validation")
            return path
        inputs = basis(parent)
        workflow_inputs(output, inputs, policy, structured, acceptance)
        spec, prepared = shared.prepare_inputs(
            parent, output, policy, execute_preparation, basis_fn=basis,
            real_policy=real_policy(), preparation_schema=SCHEMA + "_preparation"
        )
        if not prepared:
            return None
        ledger = output / "planning-attempts.json"
        attempts = read(ledger) if ledger.exists() else []
        if len(attempts) >= 2:
            raise BudgetStop("finite position planning retries exhausted")
        owner = "planning-" + uuid.uuid4().hex
        for writer in runtime.writers(output, "planning", dict(limits=shared.limits()), owner):
            runtime.logical_write(writer, 32*1024**2)
        attempts.append(dict(attempt=owner, source=implementation_hash()))
        atomic_json(ledger, attempts)
        value = core(output, spec, prepared, policy, runtime.snapshot(output))
        shared.coverage.seal(output / "resolved_config.json", dict(schema=SCHEMA + "_resolved", **value))
        plan = dict(schema=SCHEMA, **value, resolved_config=reference(output / "resolved_config.json"))
        plan["identity"] = canonical_hash(plan)
        shared.seal_plan(output / "plan.json", plan)
        return output / "plan.json"


def load_plan(output):
    output = Path(output).resolve()
    metadata_admission(output)
    path = output / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed position plan changed")
    spec = small_ref(plan["inputs"]["preparation"])
    if (spec["schema"] != SCHEMA + "_preparation"
            or canonical_hash({k: v for k, v in spec.items() if k != "identity"}) != spec["identity"]):
        raise ValueError("sealed position authoring contract changed")
    policy = Policy(**spec["policy"])
    previous = spec["basis"]
    parent = Path(previous["fixture_basis_path"]) if previous["fixture"] else Path(previous["parent"]["manifest"]).parent
    if (basis(parent) != previous or (not previous["fixture"] and policy != real_policy())
            or spec["source"] != small_ref(plan["initial_executor"])["sha256"]
            or spec.get("prior_preparation") is not None):
        raise ValueError("position lineage/source/fixed policy changed")
    prepared = shared.prepared(output / "preparation", spec)
    if not prepared:
        raise ValueError("closed owned position reference preparation required")
    expected = core(output, spec, prepared, policy, plan["initial_executor"])
    if (raw != dict(schema=SCHEMA, **expected, resolved_config=plan["resolved_config"])
            or small_ref(plan["resolved_config"]) != dict(schema=SCHEMA + "_resolved", **expected)):
        raise ValueError("position scientific configuration/exposure/budgets changed")
    verified_executor(output, plan["initial_executor"])
    return path, plan, policy


def execute_job(output, name):
    if name not in JOBS:
        raise ValueError("registered position study stage required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != small_ref(plan["initial_executor"])["sha256"]:
            raise ValueError("use the sealed position executor")
        if result(path.parent, name, plan):
            return 0
        if any(not result(path.parent, n, plan) for n in JOBS[:JOBS.index(name)]):
            raise ValueError("earlier owned position stages required")
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite position worker retries exhausted")
        run = Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            run.reserve("asset_read_bytes", 2*1024**4 if name in ARMS else 128*1024**3)
            if name == "qa":
                prep = small_ref(plan["inputs"]["prepared_result"])["result"]
                qa = small_ref(prep["qa"])
                value = dict(reference_qa=prep["qa"], conversations=qa["conversations"],
                             functional_tests=qa["functional_tests"], artifacts=[prep["qa"]], model_calls=0,
                             prior_recovery_feasibility=plan["inputs"]["basis"]["position_predecessor"])
            elif name == "targets":
                value = shared.reuse_targets(run, plan)
            elif name == "initial":
                from ncm_lab.block8.coverage_evaluation import baseline
                value = baseline(run, plan, policy, "initial")
            elif name in ARMS:
                from ncm_lab.block8.coverage_training import train
                from ncm_lab.block8.coverage_scaling_admission import training_admission
                arm = ArmPolicy(policy, tuple(plan["eos_ids"]), plan["design"]["native_slot_modes"][name])
                value = train(run, plan, arm, name, admission_fn=training_admission,
                              loss_fn=position_example_loss)
            else:
                from ncm_lab.block8.latent_weight_evaluation import execute
                value = execute(run, plan, policy, name)
            value = dict(value, attempt=run.id)
            publication = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path / "publication.json", publication)
            target = path.parent / f"results-{name}.json"
            run.save(target, publication, replace=target.exists())
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
            print(json.dumps(dict(stage=name, status=status, **value)), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def structured_followup(output, plan):
    from ncm_lab.block8.structured_eval import execution, planning
    from ncm_lab.block8.structured_eval.runtime import write

    meta = small_ref(plan["workflow_inputs"])
    if plan["inputs"]["basis"]["fixture"]:
        return dict(status="completed", fixture=True, scope="Core software tensors; no structured quality claim")
    if read(output / "status.json")["status"] != "completed" or not result(output, "compare", plan):
        raise ValueError("closed fixed training/core comparison must precede structured profiles")
    config = small_ref(meta["structured"]["config"])
    config["models"] = [p for p in config["models"] if p["name"] in ("original", "common_initial")]
    if {p["name"] for p in config["models"]} != {"original", "common_initial"}:
        raise ValueError("original Qwen and common-initial controls cannot be omitted")
    for arm in ARMS:
        config["models"].append(dict(name=plan["design"]["arm_labels"][arm], kind="adapted", role="reference",
                                     root=str(output), job=arm, required_step=plan["policy"]["steps"],
                                     modes=["native", "causal"]))
    config["scope"] = ("Native8 position-loss comparison; original/common-initial controls, both fixed endpoints. "
                       "All four structured suites; candidates not project-task-adapted. Assess low scores at8 before16.")
    folder = output / "structured"
    config_path = folder / "config.json"
    write(config_path, config)
    plan_ref = planning.plan(config_path, meta["structured"]["dataset"], folder / "planning", execute=True)
    state = execution.execute(plan_ref, folder / "evaluation", validation_ref=meta["acceptance"])
    return dict(status=state["status"], structured_plan=plan_ref, structured_result=state)


def monitor(output, max_polls=100000):
    """Print only logical changes; core completion does not hide the structured phase."""
    root, previous, consumed, emitted = Path(output), None, 0, 0

    def bounded(path):
        nonlocal consumed
        if not path.exists():
            return {}
        size = path.stat().st_size
        if size > 4*1024**2:
            raise BudgetStop("bounded monitor metadata exceeded")
        consumed += size
        if consumed > 1024**3:
            raise BudgetStop("finite position monitor read allowance exhausted")
        return runtime.small_json(path)

    for _ in range(max_polls):
        overall = bounded(root / "workflow-status.json") or dict(status="not_started")
        core_status = bounded(root / "status.json")
        stage = core_status.get("stage", "author")
        progress = bounded(root / f"progress-{stage}.json")
        if not core_status:
            progress = bounded(root / "preparation/progress-author.json")
        structured = bounded(root / "structured/evaluation/status.json")
        signature = canonical_hash([overall, core_status, progress, structured])
        if signature != previous:
            previous = signature
            text = json.dumps(dict(status=overall["status"], stage=overall.get("stage", stage),
                                   core_status=core_status.get("status"), structured_status=structured.get("status"),
                                   structured_profile=structured.get("profile"),
                                   completed=structured.get("completed"), total=structured.get("total"),
                                   event=progress.get("event")))
            if overall.get("stage") == "core" and progress.get("event") == "optimizer_step":
                path = root / "attempts" / stage / progress["attempt"] / "metrics.jsonl"
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size-65536))
                    raw = stream.read(65536)
                consumed += len(raw)
                lines = raw.splitlines()
                if not raw.endswith(b"\n"):
                    lines = lines[:-1]
                rows = []
                for line in reversed(lines):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get("step") == progress["step"]:
                        rows.append(row)
                        break
                if rows:
                    metric = rows[0]
                    display = {"replay": "block8_uniform", "expanded": "block8_later_slot"}.get(stage, "block8_"+stage)
                    text = format_step(display, metric, progress["target"], attempt=progress["attempt"])
                    if "native_uniform_ce" in metric["losses"]:
                        text += f" native_uniform_ce={metric['losses']['native_uniform_ce']:.6g}"
            emitted += len(text.encode())
            if consumed > 1024**3 or emitted > 16*1024**2:
                raise BudgetStop("finite position monitor read/output allowance exhausted")
            print(text, flush=True)
        if overall["status"] in ("completed", "failed", "budget_stopped"):
            return overall
        time.sleep(5)
    raise BudgetStop("finite position monitor poll allowance exhausted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--structured-config", type=Path)
    parser.add_argument("--structured-dataset", type=Path)
    parser.add_argument("--evaluation-standard", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.monitor:
            state = monitor(args.output)
            return 0 if state["status"] == "completed" else 2
        structured = None
        supplied = (args.structured_config, args.structured_dataset, args.evaluation_standard)
        if not args.parent and (any(p is not None for p in supplied) or args.validation is not None):
            raise ValueError("resume uses sealed workflow inputs; new inputs require --parent")
        if any(p is not None for p in supplied):
            if not all(p is not None for p in supplied):
                raise ValueError("config/dataset/standing-standard inputs must be supplied together")
            structured = dict(config=reference(args.structured_config), dataset=reference(args.structured_dataset),
                              standard=reference(args.evaluation_standard))
        path = (make_plan(args.parent, args.output, execute_preparation=args.execute, structured=structured,
                          acceptance=reference(args.validation) if args.validation else None)
                if args.parent else load_plan(args.output)[0])
        if not args.execute:
            print(json.dumps(dict(status="planned" if path else "preparation_planned", model_work_started=False)))
            return 0
        path, plan, _ = load_plan(args.output)
        atomic_json(path.parent / "workflow-status.json", dict(status="running", stage="core", plan=reference(path)))
        state = runtime.supervise(path.parent, loader=load_plan, jobs=JOBS, worker_module=MODULE)
        if state["status"] == "completed":
            atomic_json(path.parent / "workflow-status.json", dict(status="running", stage="structured", plan=reference(path)))
            state = structured_followup(path.parent, plan)
        atomic_json(path.parent / "workflow-status.json", state)
        print(json.dumps(state), flush=True)
        return 0 if state["status"] == "completed" else 2
    except (Exception, KeyboardInterrupt) as exc:
        state = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        own = args.output / "workflow-inputs.json"
        if (args.execute and not args.worker and own.exists()
                and read(own).get("schema") == SCHEMA + "_workflow_inputs"):
            atomic_json(args.output / "workflow-status.json", state)
        print(json.dumps(state), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
