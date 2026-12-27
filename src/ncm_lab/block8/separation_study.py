"""Owned, resumable, resource-guarded earlier-answer-separation experiment."""

import argparse
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import traceback

from . import panel_evaluation as panels
from .commitment_study import Run
from .coverage_scaling_study import metadata_admission
from .coverage_seed_study import verified_executor
from .interface_plan import fitting_numerics
from .interface_study import RESOURCE_SCHEMA, configure_fitting, ordinary_retirement, trusted_code_probe
from .prefix_study import PrefixRun, publication
from .separation_plan import ARMS, INTAKE, JOBS, PASS_COUNTS, PER_MODEL, SCHEMA, SCOPES, WRITES, limits, prepare
from .separation_storage import admission as disk_admission
from .spatial_input_plan import bounded_input
from .structured_eval.acceptance import validate
from .structured_eval.runtime import checked, raw, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.separation_study"
MODEL_LOADS = ("evaluation_model_loads", "diagnostic_model_loads", "fitting_model_loads", "calibration_model_loads")


class Intake:
    def __init__(self):
        self.bytes, self.files = 0, 0

    def charge(self, *, read_bytes, files):
        self.bytes += read_bytes
        self.files += files
        if self.bytes > INTAKE["per_invocation"] or self.files > 8192:
            raise BudgetStop("finite separation-study metadata intake exhausted")


class SeparationRun(PrefixRun):
    def __init__(self, root, name, plan):
        Run.__init__(self, root, name, plan)
        self.budget_scope = SCOPES[name]

    def reserve(self, key, count):
        if key in MODEL_LOADS:
            Run.reserve(self, "total_model_loads", count)
        if key == "fitting_model_loads":
            self.reserve(("fit" if self.name.startswith("train_") else "gate") + "_model_loads", count)
        if key in PER_MODEL.get(self.budget_scope, {}):
            Run.reserve(self, self.budget_scope + "_" + key, count)
        Run.reserve(self, key, count)

    def charge(self, **work):
        self.reserve("charged_steps", work.get("steps", 0))
        self.reserve("charged_source", work.get("source", 0))
        self.reserve("charged_answer_canvas", work.get("answer", 0) + work.get("canvas", 0))
        if self.name in PASS_COUNTS:
            self.reserve("evaluation_calls", work.get("steps", 0))
            self.reserve("evaluation_source_positions", work.get("source", 0))
        if self.name.startswith("diagnostics_"):
            for field, source in (("source", "source"), ("answer", "answer"), ("canvas", "canvas")):
                self.reserve("diagnostic_" + field + "_positions", work.get(source, 0))
        if self.name == "calibrate":
            self.reserve("calibration_source_positions", work.get("source", 0))
        if self.name.startswith(("train_", "gate_", "restore_")):
            category = "fit" if self.name.startswith("train_") else "gate"
            self.reserve(category + "_source_positions", work.get("source", 0))
            if work.get("canvas"):
                self.reserve(category + "_native_calls", work.get("steps", 0))
                if category == "fit":
                    self.reserve("fit_canvas_positions", work["canvas"])
            elif work.get("source"):
                self.reserve(category + "_anchor_calls", work.get("steps", 0))
            elif work.get("steps"):
                self.reserve(category + "_backward_calls", work["steps"])
        panels.PanelRun.charge(self, **work)

    def storage(self, additional):
        for meter in self.meters:
            meter.check()
        disk_admission(self.root, self.plan, additional + 65536)
        own = panels.tree_bytes(self.path)
        scope = sum(panels.tree_bytes(self.root / "attempts" / job) for job in JOBS if SCOPES[job] == self.budget_scope)
        scope += sum(panels.tree_bytes(self.root / "evaluations" / job) for job in PASS_COUNTS
                     if SCOPES[job] == self.budget_scope)
        if self.budget_scope in ARMS:
            scope += panels.tree_bytes(self.root / "diagnostics" / self.budget_scope)
        if (own + additional + 65536 > self.plan["limits"]["per_attempt_storage"]
                or scope + additional + 65536 > self.plan["limits"]["per_model_storage"]):
            raise BudgetStop("finite separation-study attempt or scope storage allowance exhausted")


def load_plan(output):
    root = Path(output).resolve()
    ledger = root / "metadata-read-reservations.json"
    prior = json.loads(raw(ledger)) if ledger.exists() else dict(attempts={})
    if len(prior["attempts"]) >= 72:
        recovery = checked(reference(root / "recovery-intake.json"))
        if recovery["plan"] != reference(root / "plan.json") or recovery["normal_invocation_cap"] != 72:
            raise ValueError("the final eight metadata intakes require an owned diagnosed recovery")
    metadata_admission(root, caps=INTAKE)
    budget = Intake()
    path = root / "plan.json"
    plan = json.loads(raw(path, budget=budget))
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["optimization"]["steps"] != 768 or plan["optimization"]["checkpoint_interval"] != 192
            or plan["fitting_numerics"] != fitting_numerics() or plan["selected_recovery_bytes"] != 8_148_398_400
            or len(plan["inventory"]["joint_names"]) != 251 or plan["inventory"]["joint_parameters"] != 814_839_840
            or plan["write_scopes"] != SCOPES or plan["scope_write_limits"] != WRITES
            or plan["metadata_admission"] != INTAKE or plan["remaining_worker_attempts"] != 3
            or any(key in plan for key in ("prefix_scan", "learned_relations", "recovery_proof", "carried_target_cache"))):
        raise ValueError("the complete immutable zero-parameter matched experiment contract is required")
    verified_executor(root, plan["initial_executor"])
    for key in ("corpus", "draws", "checkpoint", "baseline", "baseline_plan"):
        bounded_input(plan[key], budget)
    spec = plan["early_separation"]
    for key in ("parent", "parent_audit", "parent_targets"):
        bounded_input(spec[key], budget)
    for ref in spec["rosters"].values():
        bounded_input(ref, budget)
    for key in ("decision", "proposal"):
        if reference(plan[key]["manifest"], budget) != plan[key]:
            raise ValueError("the accepted scientific registration changed")
    return path, plan, SimpleNamespace(max_stall_seconds=14400, intake=budget)


def remaining_jobs(root, plan, budget):
    complete = [publication(root, job, plan, budget) is not None for job in JOBS]
    first = next((index for index, done in enumerate(complete) if not done), len(JOBS))
    if any(complete[first:]):
        raise ValueError("out-of-order publications cannot authorize resumed dispatch")
    return JOBS[first:]


def work(run, plan, job):
    if job == "targets":
        from .separation_training import targets

        run.reserve("trusted_fixture_calls", 1)
        trusted_code_probe(run, plan)
        return targets(run, plan)
    if job == "calibrate":
        from .separation_calibration import execute

        return execute(run, plan, publication(run.root, "targets", plan))
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if job == "share_tied":
        from .separation_storage import share_tied

        return share_tied(run, plan, publication(run.root, "train_tied", plan),
                          publication(run.root, "retire_train_tied", plan))
    if job in PASS_COUNTS:
        from .separation_evaluation import evaluate

        if job.endswith("legacy"):
            run.reserve("trusted_fixture_calls", 1)
            trusted_code_probe(run, plan)
        return evaluate(run, plan, job)
    if job.startswith("diagnostics_"):
        from .separation_diagnostics import execute

        arm = job.removeprefix("diagnostics_")
        return execute(run, plan, arm, publication(run.root, "train_" + arm, plan))
    if job == "compare":
        from .separation_comparison import compare

        return compare(run, plan)
    from .interface_training import fit, ordinary_recovery_gate, setup

    action, arm = job.split("_", 1)
    if arm not in ARMS or action not in ("gate", "restore", "train"):
        raise ValueError("a separately owned fixed fitting route is required")
    labels = publication(run.root, "targets", plan)
    if (labels["fresh_targets"], labels["reused_targets"], len(labels["targets"])) != (0, 2199, 2199):
        raise ValueError("both fits require the same complete frozen target mapping")
    staging = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root / ("recovery-" + arm + ".json")).exists():
        staging = 1
    run.reserve("fitting_model_loads", 1)
    context = setup(run, plan, arm, staging_copies=staging)
    draws = bounded_input(plan["draws"])
    target_ref = reference(run.root / "results-targets.json")
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    predecessor = publication(run.root, "gate_" + arm, plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, predecessor)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if job not in JOBS or implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("the worker must run its registered job and frozen source")
        validate(checked(reference(os.environ["NCM_COPY_ACCEPTANCE"])), source_identity())
        if publication(path.parent, job, plan, policy.intake):
            return 0
        if any(publication(path.parent, name, plan, policy.intake) is None for name in JOBS[:JOBS.index(job)]):
            raise ValueError("every preceding owned stage must complete first")
        if len(list((path.parent / "attempts" / job).glob("*"))) >= 2:
            raise BudgetStop("the single diagnosed stage retry is exhausted")
        run, status, value = SeparationRun(path.parent, job, plan), "failed", None
        try:
            run.start()
            if job.startswith(("gate_", "restore_", "train_")) or job == "calibrate":
                configure_fitting(plan)
            resources = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
            run.save(run.path / "resource-policy.json", resources)
            if job != "compare":
                validate_resource_policy(resources, run.plan_ref, schema=RESOURCE_SCHEMA)
            value = dict(work(run, plan, job), attempt=run.id)
            wrapper = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path / "publication.json", wrapper)
            result_path = run.root / ("results-" + job + ".json")
            run.save(result_path, wrapper, replace=result_path.exists())
            status = "completed"
        except BaseException as error:
            status = "budget_stopped" if isinstance(error, BudgetStop) else "failed"
            value = dict(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()[-16000:])
            print(json.dumps(value), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status="planned", study=SCHEMA, model_work=False, downloads=False)))
        return 0
    if args.worker:
        return worker(args.output, args.worker)
    if args.prepare_from:
        print(json.dumps(prepare(reference(args.prepare_from), args.output)))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires same-source validation and the independent guardian")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, plan, policy = load_plan(args.output)
    if not (args.output / "storage-baseline.json").exists() or shutil.disk_usage(args.output).free < 30_000_000_000:
        raise BudgetStop("the sealed physical storage admission and free reserve are required")
    pending = remaining_jobs(args.output, plan, policy.intake)
    if not pending:
        print(json.dumps(dict(status="completed", plan=reference(args.output / "plan.json"), completed=list(JOBS))))
        return 0
    result = panels.supervise(args.output, loader=load_plan, jobs=pending,
                              worker_module=MODULE, storage_check=disk_admission)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
