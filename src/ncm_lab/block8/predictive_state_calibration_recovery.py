"""Qualified single-stage placement instrumentation for an immutable experiment."""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path

from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.structured_eval.acceptance import validate
from ncm_lab.block8.structured_eval.runtime import Phase, canonical, checked, reference
from ncm_lab.runtime.io import implementation_hash


SCHEMA = "block8_predictive_calibration_recovery_v1"
ADAPTER = "ncm_lab/block8/predictive_state_calibration_recovery.py"
DIAGNOSTIC = "ncm_lab/block8/slot_query_diagnostics.py"
ALLOWED_CHANGES = {ADAPTER, DIAGNOSTIC, "ncm_lab/block8/runtime.py"}
ERROR = "ValueError: an actual native layer exceeded its original physical geometry or work lease"
CAPS = dict(read_bytes=128*1024**2, write_bytes=8*1024**2,
            retained_bytes=8*1024**2, files=8192)
POLICY = dict(attempts=8, per_attempt=CAPS,
              aggregate={key: 8*value for key, value in CAPS.items()}, wall_seconds=300, stall_seconds=300)


def source_delta(base, successor):
    changed = {name for name in base["files"].keys() | successor["files"].keys()
               if base["files"].get(name) != successor["files"].get(name)}
    if changed != ALLOWED_CHANGES:
        raise ValueError("the recovery requires its exact qualified instrumentation-only source delta")
    return sorted(changed)


def recovery_binding(root, binding_ref, budget):
    root = Path(root).resolve()
    binding = checked(binding_ref, budget)
    if (binding["schema"] != SCHEMA or binding["status"] != "qualified_for_single_stage_retry"
            or binding["stage"] != "calibrate" or binding["run_root"] != str(root)
            or binding["plan"] != reference(root/"plan.json", budget)
            or binding["optimizer_updates_in_failed_attempt"] != 0):
        raise ValueError("the exact immutable single-stage calibration recovery must be registered")
    plan = checked(binding["plan"], budget)
    if (plan["schema"] != "block8_predictive_state_study_v1"
            or binding["base_executor"] != plan["initial_executor"]):
        raise ValueError("the original scientific plan and numerical executor are required")
    budget.charge(read_bytes=32*1024**2, files=4096)
    base = verified_executor(root, binding["base_executor"])
    successor = verified_executor(root, binding["instrumentation_executor"])
    source_delta(base, successor)
    if implementation_hash() != base["sha256"]:
        raise ValueError("the recovery must execute through the original sealed numerical package")
    for executor, acceptance in ((base, binding["base_software_acceptance"]),
                                 (successor, binding["instrumentation_software_acceptance"])):
        source = {name.removeprefix("ncm_lab/"): digest for name, digest in executor["files"].items()
                  if name.startswith("ncm_lab/") and name.endswith(".py")}
        validate(checked(acceptance, budget), source)
    for key, name in (("adapter_source", ADAPTER), ("diagnostic_source", DIAGNOSTIC)):
        expected = Path(successor["source_root"])/name
        if binding[key] != reference(expected, budget) or binding[key]["sha256"] != successor["files"][name]:
            raise ValueError("every additional executed helper requires its complete qualified source binding")
    if reference(Path(__file__), budget)["sha256"] != binding["adapter_source"]["sha256"]:
        raise ValueError("the executed recovery entry point differs from its qualified source")
    failed = checked(binding["failed_attempt"], budget)
    if (failed["status"] != "failed" or failed["name"] != "calibrate"
            or failed["plan"] != binding["plan"] or failed["result"]["error"] != ERROR
            or "placement_proof" not in failed["result"]["traceback"]):
        raise ValueError("the preserved placement instrumentation failure must authorize this retry")
    update_ledger = root/"ledgers/predictive_calibration_updates.json"
    if update_ledger.exists() and checked(reference(update_ledger, budget), budget)["attempts"].get(failed["attempt"], 0):
        raise ValueError("the failed calibration executed an optimizer update")
    for name, saved in binding["cached_prerequisites"].items():
        if name not in ("teacher_cache", "teacher_witness") or saved != reference(root/("results-"+name+".json"), budget):
            raise ValueError("the completed frozen teacher and cold witness must retain their original owners")
    if set(binding["cached_prerequisites"]) != {"teacher_cache", "teacher_witness"}:
        raise ValueError("both completed frozen-teacher prerequisites are required")
    return binding


@contextmanager
def placement_instrumentation(binding_ref, binding):
    """Bind the qualified forward-phase helper and stamp its actual worker owner."""
    from ncm_lab.block8 import predictive_state_calibration as calibration
    from ncm_lab.block8.predictive_state_study import PredictiveStateRun

    name = "ncm_lab.block8._qualified_placement_phase_recovery"
    spec = importlib.util.spec_from_file_location(name, binding["diagnostic_source"]["manifest"])
    corrected = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corrected)
    previous_placement, previous_start = calibration.placement_proof, PredictiveStateRun.start

    def start(run):
        if run.name != "calibrate":
            raise ValueError("the qualified instrumentation recovery is restricted to calibration")
        previous_start(run)
        run.save(run.path/"execution-adapter.json", binding_ref)

    calibration.placement_proof = corrected.placement_proof
    PredictiveStateRun.start = start
    try:
        yield
    finally:
        calibration.placement_proof = previous_placement
        PredictiveStateRun.start = previous_start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binding", type=Path,
                        default=os.environ.get("NCM_BLOCK8_CALIBRATION_RECOVERY"))
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=("calibrate",), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status="planned", stage="calibrate", model_work=False)))
        return 0
    if args.binding is None:
        parser.error("execution requires the qualified immutable recovery binding")
    binding_ref = reference(args.binding)
    with Phase(args.output, "calibration_recovery_intake", canonical(binding_ref), POLICY).open() as budget:
        binding = recovery_binding(args.output, binding_ref, budget)
        budget.record.update(binding=binding_ref, scientific_model_calls=0)
        budget.durable()
    from ncm_lab.block8 import panel_evaluation as panels, predictive_state_study as study
    from ncm_lab.block8.spatial_state_storage import admission

    os.environ["NCM_BLOCK8_CALIBRATION_RECOVERY"] = str(args.binding.resolve())
    if args.worker:
        resource_ref = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
        resource = checked(resource_ref)
        if resource.get("calibration_execution_adapter") != binding_ref:
            raise ValueError("the actual bound worker policy must declare its additional instrumentation source")
        with placement_instrumentation(binding_ref, binding):
            return study.worker(args.output, args.worker)
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires original software acceptance and the independent guardian")
    if reference(args.acceptance) != binding["base_software_acceptance"]:
        raise ValueError("the original numerical executor requires its actual complete software acceptance")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())

    def recovered(_root, _name, _plan):
        return dict(status="recovery_stage_completed", recovery_scope="calibrate_only",
                    execution_adapter=binding_ref, next_action="resume_original_workflow")

    result = panels.supervise(args.output, loader=study.load_plan, jobs=("calibrate",),
        worker_module="ncm_block8_calibration_recovery", completion_hook=recovered, storage_check=admission)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "recovery_stage_completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
