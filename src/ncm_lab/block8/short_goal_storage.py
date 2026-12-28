"""Prospective disk envelope and closed-file allowlist for three practice roles."""

from pathlib import Path
import shutil

from .separation_storage import cold_load_admission as cold_load_admission, share_closed
from .structured_eval.runtime import checked, reference
from ncm_lab.runtime.budget import BudgetStop


def admission(root, plan, additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError("a finite nonnegative disk request is required")
    root = Path(root)
    baseline = checked(reference(root / "storage-baseline.json"))
    if (baseline["plan"] != reference(root / "plan.json") or baseline["free_floor"] != 30000000000
            or baseline["incremental_limit"] != 31000000000):
        raise ValueError("the registered three-arm physical storage baseline is required")
    free = shutil.disk_usage(root).free
    occupied = max(0, baseline["free_bytes"] - free)
    if free < baseline["free_floor"] + additional or occupied + additional > baseline["incremental_limit"]:
        raise BudgetStop("finite incremental storage or physical free reserve exhausted")
    return dict(free_bytes=free, incremental_occupied_bytes=occupied, admitted_additional=additional)


def closed_cache_exports(run, plan, budget):
    from .short_goal_study import publication
    from .short_goal_training import ARMS

    exports = list(plan["short_goal"]["closed_cache_exports"])
    if len(exports) != 5:
        raise ValueError("the five registered closed predecessor exports are required")
    for arm in ARMS:
        fitted = publication(run.root, "train_" + arm, plan, budget)
        retired = publication(run.root, "retire_train_" + arm, plan, budget)
        if retired is not None:
            if (fitted is None or fitted["completed_steps"] != 1280 or fitted["training_arm"] != arm
                    or fitted["selection"] != "fixed endpoint"):
                raise ValueError("a cache candidate requires its closed fixed endpoint and retirement")
            exports.append(fitted["export"])
    if len(exports) > 8:
        raise ValueError("the closed-cache allowlist exceeds its prospective eight-export bound")
    return exports


def share(run, plan, fitted, retired):
    from . import panel_evaluation as panels

    if (not retired or fitted["completed_steps"] != 1280
            or fitted["training_arm"] not in ("direct", "short_goal", "causal")):
        raise ValueError("a closed fixed endpoint and verified hot-state retirement are required")
    with panels.kernel_lock(Path(plan["checkpoint"]["manifest"]).parent / "sharing.lock"):
        proof = share_closed(run, plan["checkpoint"], fitted["export"], retired)
    storage = admission(run.root, plan)
    # Each remaining fit needs its declared isolated peak plus the physical reserve.
    limit = 5100000000 if fitted["training_arm"] == "short_goal" else 4500000000
    if fitted["training_arm"] != "causal" and storage["incremental_occupied_bytes"] > limit:
        raise BudgetStop("closed-arm and target storage leave insufficient room for the next isolated fit")
    run.save(run.path / "sharing-proof.json", dict(proof, storage=storage))
    ref = reference(run.path / "sharing-proof.json")
    return dict(sharing=ref, artifacts=[ref])
