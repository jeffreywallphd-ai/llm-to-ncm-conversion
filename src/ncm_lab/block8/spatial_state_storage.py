"""Measured physical disk admission and bounded advice for closed export files."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
import stat
import time

from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.training.closed_shards import identity

from .prefix_study import publication
from .separation_storage import host_memory
from .structured_eval.runtime import checked, reference


GIB, MIB = 1024**3, 1024**2


def admission(root, plan, additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError("a finite nonnegative physical storage request is required")
    root = Path(root)
    baseline = checked(reference(root / "storage-baseline.json"))
    floor, growth = (20000000000, 17500000000) if "slot_queries" in plan else (30000000000, 22000000000)
    if "predictive_state" in plan:
        from .predictive_state_storage import validate

        storage = validate(plan)
        floor, growth = storage["free_floor"], storage["incremental_limit"]
    if (baseline["plan"] != reference(root / "plan.json") or baseline["free_floor"] != floor
            or baseline["incremental_limit"] != growth or baseline["outside_allowance"] != 1000000000):
        raise ValueError("the original qualified low-peak physical storage baseline is required")
    free = shutil.disk_usage(root).free
    occupied = max(0, baseline["free_bytes"]-free)
    if free < baseline["free_floor"]+additional or occupied+additional > baseline["incremental_limit"]:
        raise BudgetStop("the declared run-growth or physical free-space reserve is exhausted")
    return dict(free_bytes=free, incremental_occupied_bytes=occupied, admitted_additional=additional)


def closed_cache_exports(run, plan, budget):
    exports = list(plan["spatial_state"]["closed_cache_exports"])
    expected = 10 if "slot_queries" in plan else 8
    if "predictive_state" in plan:
        from .slot_query_training import registered_arms

        registered_arms(plan)
        expected = 12
    arms = tuple(plan["slot_queries"]["models"]) if "slot_queries" in plan else ("interpolation", "spatial")
    if len(exports) != expected:
        raise ValueError("the complete audited unchanged predecessor export inventory is required")
    for arm in arms:
        fitted = publication(run.root,"train_"+arm,plan,budget)
        reloaded = publication(run.root,"reload_"+arm,plan,budget)
        retired = publication(run.root,"retire_train_"+arm,plan,budget)
        if retired is not None:
            if (fitted is None or reloaded is None or not reloaded["normal_loader_verified"]
                    or reloaded["export"] != fitted["export"] or fitted["completed_steps"] != 1280
                    or fitted["training_arm"] != arm or fitted["selection"] != "fixed endpoint"):
                raise ValueError("a new cache source requires its complete endpoint, normal reload and retirement")
            exports.append(fitted["export"])
    if len(exports) > (14 if "predictive_state" in plan else 12):
        raise ValueError("the finite closed-cache export inventory is exhausted")
    return exports


def cold_load_admission(run, plan):
    """Hash one closed shard at a time, then advise its unchanged read-only handle."""
    import torch

    from .interface_evaluation import EvaluationMeter

    started = time.monotonic()
    run.reserve("cache_admission_calls",1)
    run.reserve("cache_metadata_write_bytes",8*MIB)
    budget = EvaluationMeter(run)
    metadata_bytes = entries = advised_bytes = 0
    snapshots = [dict(host_memory(),cuda_free=torch.cuda.mem_get_info()[0])]
    advised, seen = [], set()

    def metadata(ref):
        nonlocal metadata_bytes
        count = Path(ref["manifest"]).stat().st_size
        metadata_bytes += count
        if metadata_bytes > 96*MIB:
            raise BudgetStop("the finite cold-load metadata allowance is exhausted")
        run.reserve("cache_metadata_bytes",count)
        return checked(ref,budget)

    exports = closed_cache_exports(run,plan,budget)
    if min(snapshots[0]["MemFree"],snapshots[0]["cuda_free"]) < 40*GIB:
        for ref in exports:
            exported = metadata(ref)
            weights = metadata(exported["weights"])
            if len(weights["files"]) > 512:
                raise ValueError("a closed export exceeds its declared shard inventory")
            for name,item in weights["files"].items():
                entries += 1
                run.reserve("cache_inventory_entries",1)
                if entries > 8192 or time.monotonic()-started >= 300:
                    raise BudgetStop("the finite cold-load entry or duration allowance is exhausted")
                if Path(name).name != name:
                    raise ValueError("a closed cache shard escaped its checkpoint directory")
                path = Path(exported["weights"]["manifest"]).parent/name
                before = path.lstat()
                if path.resolve()!=path or not stat.S_ISREG(before.st_mode) or before.st_size != item["bytes"]:
                    raise ValueError("an unchanged closed regular cache file is required")
                key = before.st_dev,before.st_ino
                if key in seen:
                    continue
                seen.add(key)
                if len(seen)>4096 or advised_bytes+before.st_size > 96*GIB:
                    raise BudgetStop("the finite cold-load unique-file or byte allowance is exhausted")
                run.reserve("asset_read_bytes",before.st_size+1)
                run.reserve("cache_advised_bytes",before.st_size)
                run.reserve("cache_advised_files",1)
                descriptor = os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
                try:
                    if identity(os.fstat(descriptor)) != identity(before):
                        raise ValueError("the closed cache handle changed before verification")
                    value = sha256()
                    remaining = before.st_size
                    while remaining:
                        run.meter.check()
                        if time.monotonic()-started >= 300:
                            raise BudgetStop("the finite cold-load verification duration is exhausted")
                        data = os.read(descriptor,min(remaining,4*MIB))
                        if not data:
                            raise ValueError("the closed cache file became shorter")
                        value.update(data)
                        remaining -= len(data)
                    if os.read(descriptor,1) or value.hexdigest()!=item["sha256"]:
                        raise ValueError("the closed cache file differs from its verified manifest")
                    if identity(path.lstat())!=identity(before) or identity(os.fstat(descriptor))!=identity(before):
                        raise ValueError("the closed cache file changed before read-only advice")
                    os.posix_fadvise(descriptor,0,before.st_size,os.POSIX_FADV_DONTNEED)
                    if identity(path.lstat())!=identity(before) or identity(os.fstat(descriptor))!=identity(before):
                        raise ValueError("the closed cache file changed during read-only advice")
                finally:
                    os.close(descriptor)
                advised_bytes += before.st_size
                advised.append(dict(path=str(path),bytes=before.st_size,sha256=item["sha256"]))
            snapshots.append(dict(host_memory(),cuda_free=torch.cuda.mem_get_info()[0]))
            if min(snapshots[-1]["MemFree"],snapshots[-1]["cuda_free"]) >= 40*GIB:
                break
    after = snapshots[-1]
    passed = min(after["MemFree"],after["cuda_free"]) >= 40*GIB and after["MemAvailable"] >= 64*GIB
    ordinal = len(list(run.path.glob("cold-load-*.json")))+1
    if ordinal > 2:
        raise BudgetStop("the per-owner cold-load observation allowance is exhausted")
    run.save(run.path/f"cold-load-{ordinal:02d}.json",dict(
        status="passed" if passed else "stopped",observations=snapshots,advised=advised,
        verified_bytes=advised_bytes,metadata_bytes=metadata_bytes,entries=entries,
        elapsed_seconds=time.monotonic()-started,file_contents_changed=False))
    if not passed:
        raise BudgetStop("the measured physical/CUDA free and host-available memory thresholds were not reached")
