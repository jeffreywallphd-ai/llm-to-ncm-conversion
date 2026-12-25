"""Single-fit reversible spatial-input study using the existing Block8 hierarchy."""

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
from .curriculum import MeterView
from .interface_plan import GIB, MIB, fitting_numerics
from .interface_study import (
    RESOURCE_SCHEMA, configure_fitting, ordinary_retirement, published, report_stage, trusted_code_probe,
)
from .spatial_input_plan import (
    INITIAL_FREE, JOBS, MODEL_SCOPES, PASS_COUNTS, PER_MODEL, SCHEMA, bounded_input, limits, prepare,
    rebind_prepared, verify_rebind,
)
from .structured_eval.acceptance import validate
from .structured_eval.runtime import checked, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.spatial_input_study"
INTAKE_CAPS = dict(per_invocation=128 * MIB, aggregate=4 * GIB, max_invocations=32, ledger_bytes=65536)


class Intake:
    def __init__(self):
        self.bytes, self.files = 16 * MIB, 1024  # Source inventory and plan reader reserve.

    def charge(self, *, read_bytes, files):
        self.bytes += read_bytes
        self.files += files
        if self.bytes > INTAKE_CAPS["per_invocation"] or self.files > 1536:
            raise BudgetStop("finite spatial-input pre-worker metadata admission exhausted")


class SpatialRun(Run):
    scopes, jobs, per_model = MODEL_SCOPES, JOBS, PER_MODEL

    def __init__(self, root, name, plan):
        super().__init__(root, name, plan)
        self.budget_scope = self.scopes[name]

    def start(self):
        panels.PanelRun.start(self)
        self.plan_ref = reference(self.root / "plan.json")
        self.meter = MeterView(self)

    def reserve(self, key, count):
        if key in self.per_model.get(self.budget_scope, {}):
            super().reserve(self.budget_scope + "_" + key, count)
        super().reserve(key, count)

    def charge(self, **work):
        if self.name in PASS_COUNTS:
            self.reserve("evaluation_calls", work.get("steps", 0))
            self.reserve("evaluation_source_positions", work.get("source", 0))
        if self.name == "targets":
            self.reserve("teacher_source_positions", work.get("source", 0))
        if self.name == "train_exposure":
            self.reserve("fit_source_positions", work.get("source", 0))
            if work.get("canvas"):
                self.reserve("fit_native_calls", work.get("steps", 0))
                self.reserve("fit_canvas_positions", work["canvas"])
            elif work.get("source"):
                self.reserve("fit_anchor_calls", work.get("steps", 0))
            elif work.get("steps"):
                self.reserve("fit_backward_calls", work["steps"])
        super().charge(**work)

    def storage(self, additional):
        if shutil.disk_usage(self.root).free < self.plan["reserve_free_bytes"] + additional:
            raise BudgetStop("spatial-input free-space reserve exhausted")
        stages = [job for job in self.jobs if self.scopes[job] == self.budget_scope]
        retained = sum(panels.tree_bytes(self.root / "attempts" / job) for job in stages)
        retained += sum(panels.tree_bytes(self.root / "evaluations" / job) for job in stages)
        if self.budget_scope == "candidate":
            retained += panels.tree_bytes(self.root / "targets")
        if retained + additional + 65536 > self.plan["limits"]["per_model_storage"]:
            raise BudgetStop("spatial-input per-model live storage exhausted")
        super().storage(additional)


def load_plan(output):
    root = Path(output).resolve()
    metadata_admission(root, caps=INTAKE_CAPS)
    intake = Intake()
    path = root / "plan.json"
    plan = panels.small_json(path)
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["fitting_numerics"] != fitting_numerics() or plan["optimization"]["steps"] != 1500
            or plan["selected_recovery_bytes"] != 10 * plan["inventory"]["joint_parameters"]
            or plan["goal_state"]["relation_coefficients"] != dict(exposure=0.0)
            or plan["write_scopes"] != MODEL_SCOPES
            or plan["scope_write_limits"] != dict(candidate=176 * GIB, exposure_control=16 * GIB,
                                                  original=16 * GIB, comparison=128 * MIB)
            or any(key in plan for key in ("recovery_proof", "carried_target_cache"))):
        raise ValueError("the immutable single-fit spatial-input policy is required")
    verified_executor(root, plan["initial_executor"])
    for key in ("corpus", "draws", "evaluation_roster", "checkpoint", "baseline"):
        bounded_input(plan[key], intake)
    # The decision is a bound Markdown artifact, while the sidecars are JSON.
    panels.checked(plan["decision"], maximum=64 * 1024)
    for key in ("overlay", "core", "added", "switches", "fit_pairs", "parent", "audit"):
        bounded_input(plan["spatial_input"][key], intake)
    for key in ("panel", "states", "selection", "probes"):
        bounded_input(plan["goal_state"][key], intake)
    if "source_only_preparation_rebind" in plan:
        verify_rebind(plan, intake)
    if (len(bounded_input(plan["corpus"], intake)["records"]), len(bounded_input(plan["draws"], intake)),
            plan["spatial_input"]["expected_new_passes"], plan["spatial_input"]["exact_core_reuses"]) != (1687, 1500, 4214, 1680):
        raise ValueError("the complete witnessed training and crossover rosters are required")
    return path, plan, SimpleNamespace(max_stall_seconds=14400)


def work(run, plan, job):
    if job == "targets":
        from .spatial_input_training import spatial_targets

        run.reserve("trusted_fixture_calls", 1)
        trusted_code_probe(run, plan)
        return spatial_targets(run, plan)
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if job in PASS_COUNTS:
        from .spatial_input_evaluation import evaluate

        fitted = published(run.root, "train_exposure", plan) if job.startswith("eval_candidate_") else None
        return evaluate(run, plan, job, fitted)
    if job == "compare":
        from .spatial_input_comparison import compare

        return report_stage(run, compare(run, plan, published(run.root, "train_exposure", plan),
                                        {name: published(run.root, name, plan) for name in PASS_COUNTS}))
    from .interface_training import fit, ordinary_recovery_gate, setup

    labels = published(run.root, "targets", plan)
    alignment = labels["independent_prefix_alignment"]
    if (len(alignment) != 8 or not labels["teacher_frozen"] or not labels["codec_frozen"]
            or set(alignment) != set(plan["spatial_input"]["alignment"])
            or any(value["policy"] != "same_geometry_causal_alignment_v1" or not value["cache_exact"]
                   for value in alignment.values())):
        raise ValueError("all eight actual changed-context frozen-target witnesses are required")
    action, arm = job.split("_", 1)
    if arm != "exposure":
        raise ValueError("only the separately owned zero-state candidate fit is registered")
    staging = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root / "recovery-exposure.json").exists():
        staging = 1
    context = setup(run, plan, arm, staging_copies=staging)
    draws = bounded_input(plan["draws"])
    target_ref = reference(run.root / "results-targets.json")
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    earlier = published(run.root, "gate_exposure", plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, earlier)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output) / "worker.lock"):
        path, plan, _ = load_plan(output)
        if job not in JOBS:
            raise ValueError("a registered spatial-input stage is required")
        if implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("the worker must execute its exact frozen source")
        acceptance = reference(os.environ["NCM_COPY_ACCEPTANCE"])
        validate(checked(acceptance), source_identity())
        if published(path.parent, job, plan):
            return 0
        if any(published(path.parent, earlier, plan) is None for earlier in JOBS[:JOBS.index(job)]):
            raise ValueError("all preceding owned stages must complete")
        if len(list((path.parent / "attempts" / job).glob("*"))) >= 2:
            raise BudgetStop("the diagnosed stage retry is exhausted")
        run = SpatialRun(path.parent, job, plan)
        status, value = "failed", None
        try:
            run.start()
            if job.startswith(("gate_", "restore_", "train_")):
                configure_fitting(plan)
            resources = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
            run.save(run.path / "resource-policy.json", resources)
            if job != "compare":
                validate_resource_policy(resources, run.plan_ref, schema=RESOURCE_SCHEMA)
            value = dict(work(run, plan, job), attempt=run.id)
            wrapper = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path / "publication.json", wrapper)
            result = run.root / f"results-{job}.json"
            run.save(result, wrapper, replace=result.exists())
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
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--prepare-from", type=Path)
    preparation.add_argument("--rebind-prepared", type=Path)
    parser.add_argument("--repair-evidence", type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--carry-preparation", type=Path, action="append", default=[])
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
    if args.rebind_prepared:
        if args.decision is None or args.repair_evidence is None or args.carry_preparation:
            parser.error("source rebind requires the owned accepted decision and prospective repair evidence")
        print(json.dumps(rebind_prepared(reference(args.rebind_prepared), reference(args.decision),
                                        reference(args.repair_evidence), args.output)))
        return 0
    if args.prepare_from:
        if args.decision is None:
            parser.error("preparation requires the owned accepted decision")
        ref = prepare(reference(args.prepare_from), reference(args.decision), args.output,
                      carry=[reference(path) for path in args.carry_preparation])
        print(json.dumps(ref))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires same-source validation and the bound guardian policy")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, plan, _ = load_plan(args.output)
    if not (args.output / "attempts" / "targets").exists() and shutil.disk_usage(args.output).free < INITIAL_FREE:
        raise BudgetStop("the complete prospective spatial-input storage envelope is required")
    result = panels.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
