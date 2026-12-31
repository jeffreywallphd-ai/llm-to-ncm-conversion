"""Guarded fixed-dose early-versus-late eight-slot hierarchical continuation."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

from . import panel_evaluation as panels
from .coverage_scaling_study import metadata_admission
from .coverage_seed_study import verified_executor
from .interface_plan import fitting_numerics
from .interface_study import RESOURCE_SCHEMA, configure_fitting, ordinary_retirement, trusted_code_probe
from .prefix_study import publication
from .short_goal_io import read_index
from .slot_query_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, INTAKE, JOBS, SCHEMA, SCOPES, WRITES, inventory, limits, scope_caps, selected_inventory
from .spatial_input_plan import bounded_input
from .spatial_state_storage import admission
from .spatial_state_study import Intake, SpatialStateRun
from .structured_eval.acceptance import validate
from .structured_eval.runtime import BudgetStop as PhaseBudgetStop, checked, raw, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.slot_query_study"


class SlotQueryRun(SpatialStateRun):
    arms = ARMS
    scopes = SCOPES
    per_model = scope_caps()
    jobs = JOBS
    evaluations = EVALUATIONS
    diagnostics = {**DIAGNOSTICS, **CHILDREN}


def load_plan(output):
    root = Path(output).resolve()
    with panels.kernel_lock(root/"metadata-intake.lock"):
        metadata_admission(root, caps=INTAKE)
    budget, path = Intake(), root/"plan.json"
    plan = json.loads(raw(path, budget=budget))
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["optimization"]["steps"] != 1280 or plan["optimization"]["checkpoint_interval"] != 256
            or plan["seed"] != 20261220 or plan["selected_recovery_bytes_by_arm"] != selected_inventory()
            or plan["fitting_numerics"] != fitting_numerics() or plan["write_scopes"] != SCOPES
            or plan["scope_write_limits"] != WRITES or plan["metadata_admission"] != INTAKE
            or plan["remaining_worker_attempts"] != 2 or plan["slot_queries"]["parent_arm"] != "spatial"
            or any(key in plan for key in ("prefix_scan", "learned_relations", "early_separation", "carried_target_cache"))):
        raise ValueError("the complete immutable early-versus-late eight-slot contract is required")
    verified_executor(root, plan["initial_executor"])
    spec = plan["spatial_state"]
    previous = bounded_input(spec["predecessor"], budget)
    audit = bounded_input(spec["predecessor_audit"], budget)
    exposure = bounded_input(plan["slot_queries"]["preparation"], budget)
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or plan["checkpoint"] != audit["exports"]["spatial"]["export"]
            or plan["expected_initial_fingerprint"] != audit["exports"]["spatial"]["fingerprint"]
            or plan["inventory"] != inventory(previous["inventory"])
            or plan["corpus"] != previous["corpus"] or spec["rosters"] != previous["spatial_state"]["rosters"]
            or any(value != previous["spatial_state"]["models"]["spatial"] for value in spec["models"].values())
            or spec["original_qwen_reused"] != 1642 or spec["original_qwen_fresh"] != 0
            or len(read_index(plan["corpus"], budget=budget)["records"]) != 4759
            or exposure["source"] != source_identity() or exposure["draws"] != plan["draws"]
            or exposure["model_calls"] != 0 or exposure["census"]["nlabels"] != 63224):
        raise ValueError("the audited G start, certified exposure, complete suites and exact Qwen reuse are required")
    for key in ("decision", "proposal"):
        if reference(plan[key]["manifest"], budget) != plan[key]:
            raise ValueError("the accepted frozen scientific decision changed")
    return path, plan, SimpleNamespace(max_stall_seconds=14400, intake=budget)


def remaining_jobs(root, plan, budget):
    complete = [publication(root, job, plan, budget) is not None for job in JOBS]
    first = next((index for index, done in enumerate(complete) if not done), len(JOBS))
    if any(complete[first:]):
        raise ValueError("out-of-order stage publications cannot authorize resumed dispatch")
    return JOBS[first:]


def work(run, plan, job):
    if job == "calibrate":
        from .slot_query_calibration import execute

        return execute(run, plan)
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if job.startswith("reload_"):
        from .spatial_state_evaluation import reload_export

        return reload_export(run, plan, publication(run.root, "train_"+job.removeprefix("reload_"), plan))
    if job in EVALUATIONS:
        from .spatial_state_evaluation import evaluate

        if job.endswith("legacy"):
            run.reserve("trusted_fixture_calls", 1)
            trusted_code_probe(run, plan)
        return evaluate(run, plan, job)
    if job in DIAGNOSTICS:
        from .spatial_state_diagnostics import execute

        return execute(run, plan, job)
    if job in CHILDREN:
        from .slot_query_diagnostics import execute

        return execute(run, plan, job)
    if job == "compare":
        from .slot_query_comparison import compare

        return compare(run, plan)
    from .interface_training import fit, ordinary_recovery_gate, setup

    action, arm = job.split("_", 1)
    if action not in ("gate", "restore", "train") or arm not in ARMS:
        raise ValueError("a registered fixed fit or full-state continuation proof is required")
    target_ref = plan["spatial_state"]["targets"]
    labels = bounded_input(target_ref)
    if len(labels["targets"]) != 4759 or not labels["teacher_frozen"] or not labels["codec_frozen"]:
        raise ValueError("all certified frozen teacher and codec targets are required")
    staging = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root/("recovery-"+arm+".json")).exists():
        staging = 1
    run.reserve("fitting_model_loads", 1)
    context = setup(run, plan, arm, staging_copies=staging)
    draws = bounded_input(plan["draws"])
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    previous = publication(run.root, "gate_"+arm, plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, previous)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output)/"worker.lock"):
        path, plan, policy = load_plan(output)
        if job not in JOBS or implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("the worker requires its frozen scientific executor and registered stage")
        validate(checked(reference(os.environ["NCM_COPY_ACCEPTANCE"])), source_identity())
        if publication(path.parent, job, plan, policy.intake):
            return 0
        if any(publication(path.parent, name, plan, policy.intake) is None for name in JOBS[:JOBS.index(job)]):
            raise ValueError("every preceding owned stage must complete before dispatch")
        attempts = list((path.parent/"attempts"/job).glob("*"))
        total = sum(len(list((path.parent/"attempts"/name).glob("*"))) for name in JOBS)
        if len(attempts) >= 2 or total >= 96:
            raise BudgetStop("the finite worker or diagnosed retry allowance is exhausted")
        run, status, value = SlotQueryRun(path.parent, job, plan), "failed", None
        try:
            run.start()
            if job.startswith(("gate_", "restore_", "train_")) or job == "calibrate":
                configure_fitting(plan)
            resources = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
            run.save(run.path/"resource-policy.json", resources)
            if job != "compare":
                validate_resource_policy(resources, run.plan_ref, schema=RESOURCE_SCHEMA)
            value = dict(work(run, plan, job), attempt=run.id)
            wrapper = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path/"publication.json", wrapper)
            result_path = run.root/("results-"+job+".json")
            run.save(result_path, wrapper, replace=result_path.exists())
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, (BudgetStop, PhaseBudgetStop)) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-8192:])
            print(json.dumps(value), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status="planned", study=SCHEMA, model_work=False)))
        return 0
    if args.worker:
        return worker(args.output, args.worker)
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires same-source validation and the independent guardian")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, plan, policy = load_plan(args.output)
    admission(args.output, plan)
    pending = remaining_jobs(args.output, plan, policy.intake)
    if not pending:
        print(json.dumps(dict(status="completed", plan=reference(args.output/"plan.json"), completed=list(JOBS))))
        return 0
    result = panels.supervise(args.output, loader=load_plan, jobs=pending,
                              worker_module=MODULE, storage_check=admission)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
