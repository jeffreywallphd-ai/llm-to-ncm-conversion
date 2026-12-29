"""Prospective observation-counter recovery with an immutable scientific plan."""

from copy import deepcopy
from pathlib import Path
import shutil

from ncm_lab.block8 import panel_evaluation as panels
from ncm_lab.block8.structured_eval.runtime import checked, read, reference, write
from ncm_lab.runtime.budget import BudgetStop


SCHEMA = "block8_spatial_observation_counter_overlay_v1"
CAPS = {
    "state_observation_elements": dict(per_attempt=1000000000, aggregate=10000000000),
    "interpolation_state_observation_elements": dict(per_attempt=1000000000, aggregate=5000000000),
    "spatial_state_observation_elements": dict(per_attempt=1000000000, aggregate=5000000000),
}


def amended_plan(plan, overlay):
    """Create the explicitly registered counter view for an attempt."""
    if overlay.get("schema") != SCHEMA or set(overlay.get("changes", {})) != set(CAPS):
        raise ValueError("the exact three observation-counter declarations are required")
    result = deepcopy(plan)
    for name, current in CAPS.items():
        change = overlay["changes"][name]
        previous = plan["limits"]["extra"][name]
        if (set(change) != {"previous", "current"} or change["previous"] != previous
                or change["current"] != current
                or any(type(value) is not int or value <= 0 for value in previous.values())
                or any(current[key] < previous[key] for key in current)):
            raise ValueError("a counter continuation changed its registered origin or finite ceiling")
        result["limits"]["extra"][name] = dict(current)
    return result


def load_overlay(ref, plan_ref, model_source, budget=None):
    value = checked(ref, budget)
    if value.get("plan") != plan_ref or value.get("model_source_sha256") != model_source:
        raise ValueError("the counter continuation must bind the original plan and scientific executor")
    amended_plan(checked(plan_ref, budget), value)
    return value


def migrate_ledgers(root, ref, budget):
    """Publish declared ceilings while retaining every existing owner and charge."""
    root = Path(root)
    value = checked(ref, budget)
    amended_plan(checked(value["plan"], budget), value)
    records = value["ledger_migration"]
    if set(records) != set(CAPS):
        raise ValueError("all three original counter ledgers require explicit migration records")
    for name in CAPS:
        item = records[name]
        before, after = checked(item["before"], budget), checked(item["after"], budget)
        if (before["caps"] != value["changes"][name]["previous"]
                or after != dict(before, caps=CAPS[name])
                or sum(before["attempts"].values()) != before["total"]
                or any(type(count) is not int or count < 0 for count in before["attempts"].values())):
            raise ValueError("a counter migration changed historical work")
        path = root / "ledgers" / (name + ".json")
        with panels.kernel_lock(path.with_suffix(".lock")):
            current = read(path, budget)
            if current == after:
                continue
            if current != before:
                raise ValueError("a counter changed after its closed-owner snapshot")
            write(path, after, budget=budget, immutable=False)
    return {name: reference(root / "ledgers" / (name + ".json"), budget) for name in CAPS}


def activate_study(study, ref, model_source):
    """Apply the registered resource view to newly constructed owned attempts."""
    root = Path(ref["manifest"]).parent.parent
    plan_ref = reference(root / "plan.json")
    overlay = load_overlay(ref, plan_ref, model_source)
    original = study.SpatialStateRun

    class ContinuedRun(original):
        def __init__(self, output, name, plan):
            if Path(output).resolve() != root:
                raise ValueError("the counter continuation has another experiment owner")
            super().__init__(output, name, amended_plan(plan, overlay))

    study.SpatialStateRun = ContinuedRun
    if "storage" in overlay:
        from ncm_lab.block8 import interface_training, spatial_state_storage

        def admission(output, plan, additional=0):
            if Path(output).resolve() != root:
                raise ValueError("the recovery disk policy has another experiment owner")
            return storage_admission(root, overlay, additional)

        original_training_admission = interface_training.admission

        def training_admission(run, plan, arm, *, staging_copies=2):
            admitted = deepcopy(plan)
            admitted["reserve_free_bytes"] = checked(overlay["storage"]["baseline"])["free_floor"]
            return original_training_admission(run, admitted, arm, staging_copies=staging_copies)

        study.admission = spatial_state_storage.admission = admission
        interface_training.admission = training_admission


def storage_admission(root, overlay, additional=0):
    """Count new live growth alongside the separately preserved failed state."""
    if type(additional) is not int or additional < 0:
        raise ValueError("a finite nonnegative recovery disk request is required")
    root = Path(root).resolve()
    storage = overlay["storage"]
    baseline = checked(storage["baseline"])
    original = checked(storage["original_baseline"])
    if (reference(root / "plan.json") != overlay["plan"]
            or baseline["plan"] != overlay["plan"] or original["plan"] != overlay["plan"]
            or baseline["free_floor"] != 20000000000 or baseline["incremental_limit"] != 22000000000
            or baseline["outside_allowance"] != 1000000000 or baseline["free_bytes"] < 42000000000
            or original["free_floor"] != 30000000000 or original["incremental_limit"] != 22000000000
            or baseline["original_baseline"] != storage["original_baseline"]
            or baseline["preserved_failed_checkpoint"] != storage["failed_checkpoint"]
            or not 0 < baseline["preserved_failure_upper_bytes"] <= 9300000000
            or max(0, original["free_bytes"] - baseline["free_bytes"]) > baseline["preserved_failure_upper_bytes"]):
        raise ValueError("the prospective recovery baseline must account for its complete original retained state")
    free = shutil.disk_usage(root).free
    occupied = max(0, baseline["free_bytes"] - free)
    if free < baseline["free_floor"] + additional or occupied + additional > baseline["incremental_limit"]:
        raise BudgetStop("the finite retained-state recovery disk allowance is exhausted")
    return dict(free_bytes=free, incremental_occupied_bytes=occupied, admitted_additional=additional,
                original_baseline=storage["original_baseline"], recovery_baseline=storage["baseline"],
                preserved_failure_upper_bytes=baseline["preserved_failure_upper_bytes"])


def activate_audit(audit, ref, model_source):
    """Reconcile the registered counter caps during the independent raw audit."""
    root = Path(ref["manifest"]).parent.parent
    overlay = load_overlay(ref, reference(root / "plan.json"), model_source)
    original = audit.previous.counters

    def counters(output, run, plan, attempts, **kwargs):
        if Path(output).resolve() != root:
            raise ValueError("the counter audit has another experiment owner")
        for name, caps in CAPS.items():
            before = checked(overlay["ledger_migration"][name]["before"], run)
            current = read(root / "ledgers" / (name + ".json"), run)
            if current["caps"] != caps or any(current["attempts"].get(owner) != count
                    for owner, count in before["attempts"].items()):
                raise ValueError("the continued audit changed a historical counter owner")
        return original(output, run, amended_plan(plan, overlay), attempts, **kwargs)

    audit.previous.counters = counters
