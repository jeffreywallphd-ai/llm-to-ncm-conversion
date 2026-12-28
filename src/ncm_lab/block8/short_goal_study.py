"""Owned, guarded three-arm Block8 distant versus nearer-goal practice."""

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
from .short_goal_io import read_index
from .short_goal_plan import ARMS, INTAKE, JOBS, PASS_COUNTS, PER_MODEL, SCHEMA, SCOPES, WRITES, limits, prepare
from .short_goal_storage import admission as disk_admission, share
from .spatial_input_plan import bounded_input
from .structured_eval.acceptance import validate
from .structured_eval.runtime import checked, raw, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.short_goal_study"
MODEL_LOADS = ("evaluation_model_loads", "fitting_model_loads", "calibration_model_loads",
               "target_model_loads", "export_model_loads")


class Intake:
    def __init__(self):
        self.bytes, self.files = 8 * 1024**2, 512

    def charge(self, *, read_bytes, files):
        self.bytes += read_bytes
        self.files += files
        if self.bytes > INTAKE["per_invocation"] or self.files > 8192:
            raise BudgetStop("finite three-arm metadata intake exhausted")


class ShortGoalRun(PrefixRun):
    def __init__(self, root, name, plan):
        Run.__init__(self, root, name, plan)
        self.budget_scope = SCOPES[name]

    def reserve(self, key, count):
        if key not in self.plan["limits"]["extra"]:
            raise ValueError("an explicitly registered three-arm counter is required")
        if type(count) is int and count == 0:
            self.meter.check()
            return
        if key in MODEL_LOADS:
            Run.reserve(self, "total_model_loads", count)
        if key == "fitting_model_loads":
            self.reserve(("fit" if self.name.startswith("train_") else "gate") + "_model_loads", count)
        if key == "diagnostic_head_applications" and self.name == "calibrate":
            Run.reserve(self, "calibration_head_applications", count)
        if key in PER_MODEL.get(self.budget_scope, {}):
            Run.reserve(self, self.budget_scope + "_" + key, count)
        Run.reserve(self, key, count)

    def charge(self, **work):
        steps, source = work.get("steps", 0), work.get("source", 0)
        answer_canvas = work.get("answer", 0) + work.get("canvas", 0)
        self.reserve("charged_steps", steps)
        self.reserve("charged_source", source)
        self.reserve("charged_answer_canvas", answer_canvas)
        if self.name in PASS_COUNTS:
            self.reserve("evaluation_calls", steps)
            self.reserve("evaluation_source_positions", source)
            self.reserve("evaluation_answer_canvas", answer_canvas)
            self.reserve("evaluation_native_leases", work.get("canvas", 0) // 8)
        if self.name.startswith("targets_"):
            self.reserve("teacher_source_positions", source)
        if self.name == "calibrate":
            self.reserve("calibration_source_positions", source)
            self.reserve("calibration_answer_canvas", answer_canvas)
        if self.name.startswith(("train_", "gate_", "restore_")):
            category = "fit" if self.name.startswith("train_") else "gate"
            self.reserve(category + "_source_positions", source)
            if category == "gate":
                self.reserve("gate_answer_canvas", answer_canvas)
            if work.get("canvas"):
                if self.budget_scope == "causal":
                    raise ValueError("independent causal practice cannot invoke native training")
                self.reserve(category + "_native_calls", steps)
                if category == "fit":
                    self.reserve("fit_canvas_positions", work["canvas"])
            elif source:
                self.reserve(category + "_anchor_calls", steps)
            elif steps:
                self.reserve(category + "_backward_calls", steps)
        panels.PanelRun.charge(self, **work)

    def storage(self, additional):
        for meter in self.meters:
            meter.check()
        disk_admission(self.root, self.plan, additional + 65536)
        own = panels.tree_bytes(self.path)
        scope = sum(panels.tree_bytes(self.root / "attempts" / job) for job in JOBS if SCOPES[job] == self.budget_scope)
        scope += sum(panels.tree_bytes(self.root / "evaluations" / job) for job in PASS_COUNTS
                     if SCOPES[job] == self.budget_scope)
        if self.budget_scope == "shared":
            scope += panels.tree_bytes(self.root / "targets")
        if (own + additional + 65536 > self.plan["limits"]["per_attempt_storage"]
                or scope + additional + 65536 > self.plan["limits"]["per_model_storage"]
                or panels.tree_bytes(self.root) + additional + 65536 > self.plan["limits"]["aggregate_storage"]):
            raise BudgetStop("finite three-arm attempt, scope or logical storage allowance exhausted")


def load_plan(output):
    root = Path(output).resolve()
    ledger = root / "metadata-read-reservations.json"
    prior = json.loads(raw(ledger)) if ledger.exists() else dict(attempts={})
    if len(prior["attempts"]) >= 84:
        recovery = checked(reference(root / "recovery-intake.json"))
        if recovery["plan"] != reference(root / "plan.json") or recovery["normal_invocation_cap"] != 84:
            raise ValueError("the twelve reserved intakes require a diagnosed recovery record")
    metadata_admission(root, caps=INTAKE)
    budget = Intake()
    path = root / "plan.json"
    plan = json.loads(raw(path, budget=budget))
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["optimization"]["steps"] != 1280 or plan["optimization"]["checkpoint_interval"] != 256
            or plan["fitting_numerics"] != fitting_numerics() or plan["selected_recovery_bytes"] != 8148398400
            or plan["selected_recovery_bytes_by_arm"] != dict(direct=8148398400, short_goal=8148398400, causal=7549747200)
            or len(plan["inventory"]["joint_names"]) != 251 or len(plan["inventory"]["causal_names"]) != 72
            or plan["inventory"]["joint_parameters"] != 814839840
            or plan["inventory"]["causal_parameters"] != 754974720
            or plan["write_scopes"] != SCOPES or plan["scope_write_limits"] != WRITES
            or plan["metadata_admission"] != INTAKE or plan["remaining_worker_attempts"] != 2
            or any(key in plan for key in ("prefix_scan", "learned_relations", "early_separation",
                                           "recovery_proof", "carried_target_cache"))):
        raise ValueError("the complete immutable original-geometry three-arm contract is required")
    verified_executor(root, plan["initial_executor"])
    rows = read_index(plan["corpus"], budget=budget)["records"]
    if len(rows) != 4759:
        raise ValueError("the complete joined contextual training corpus is required")
    spec = plan["short_goal"]
    if (spec["fixed_roles"] != dict(direct="F", short_goal="H", causal="A")
            or spec["original_qwen_reused"] != 1194 or spec["original_qwen_fresh"] != 448
            or spec["reservations"]["passes"] != 16570 or spec["reservations"]["calls"] != 535536):
        raise ValueError("the fixed fitted and original-Qwen role matrix changed")
    for ref in [plan["checkpoint"], plan["baseline"], plan["baseline_plan"],
                spec["predecessor"], spec["predecessor_audit"], *spec["rosters"].values(),
                *spec["draws"].values()]:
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
    if job.startswith("targets_"):
        from .short_goal_targets import fresh

        if job == "targets_9":
            run.reserve("trusted_fixture_calls", 1)
            trusted_code_probe(run, plan)
        return fresh(run, plan, job.removeprefix("targets_"))
    if job == "targets":
        from .short_goal_targets import merge

        return merge(run, plan)
    if job == "calibrate":
        from .short_goal_calibration import execute

        return execute(run, plan, publication(run.root, "targets", plan))
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if job.startswith("share_"):
        arm = job.removeprefix("share_")
        return share(run, plan, publication(run.root, "train_" + arm, plan),
                     publication(run.root, "retire_train_" + arm, plan))
    if job in PASS_COUNTS:
        from .short_goal_evaluation import evaluate

        if job.endswith("legacy"):
            run.reserve("trusted_fixture_calls", 1)
            trusted_code_probe(run, plan)
        return evaluate(run, plan, job)
    if job == "compare":
        from .short_goal_comparison import compare

        return compare(run, plan)
    from .interface_training import fit, ordinary_recovery_gate, setup

    action, arm = job.split("_", 1)
    if action not in ("gate", "restore", "train") or arm not in ARMS:
        raise ValueError("a separately owned fixed fitting role is required")
    labels = publication(run.root, "targets", plan)
    if (labels["fresh_targets"], labels["reused_targets"], len(labels["targets"])) != (2560, 2199, 4759):
        raise ValueError("all roles require the complete shared frozen target ownership")
    staging = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root / ("recovery-" + arm + ".json")).exists():
        staging = 1
    run.reserve("fitting_model_loads", 1)
    context = setup(run, plan, arm, staging_copies=staging)
    draws = bounded_input(plan["short_goal"]["draws"][arm])
    target_ref = reference(run.root / "results-targets.json")
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    previous = publication(run.root, "gate_" + arm, plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, previous)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if job not in JOBS or implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("the worker must use its registered job and frozen source")
        validate(checked(reference(os.environ["NCM_COPY_ACCEPTANCE"])), source_identity())
        if publication(path.parent, job, plan, policy.intake):
            return 0
        if any(publication(path.parent, name, plan, policy.intake) is None for name in JOBS[:JOBS.index(job)]):
            raise ValueError("every preceding owned stage must complete first")
        attempts = list((path.parent / "attempts" / job).glob("*"))
        if len(attempts) >= 2 or sum(len(list((path.parent / "attempts" / name).glob("*"))) for name in JOBS) >= 80:
            raise BudgetStop("the finite worker or diagnosed stage retry allowance is exhausted")
        run, status, value = ShortGoalRun(path.parent, job, plan), "failed", None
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
    if not (args.output / "storage-baseline.json").exists() or shutil.disk_usage(args.output).free < 30000000000:
        raise BudgetStop("the sealed physical storage admission and reserve are required")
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
