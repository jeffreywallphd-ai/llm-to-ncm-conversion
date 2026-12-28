"""Bounded closed-shard sharing and measured unified-memory load admission."""

import os
from pathlib import Path
import shutil
import stat
import time
import uuid

from . import panel_evaluation as panels
from .prefix_storage import Verification, closed_files, identity, properties
from .structured_eval.runtime import checked, reference
from ncm_lab.runtime.budget import BudgetStop


GIB = 1024**3


def admission(root, plan, additional=0):
    if type(additional) is not int or additional < 0:
        raise ValueError("a finite nonnegative disk request is required")
    root = Path(root)
    baseline = checked(reference(root / "storage-baseline.json"))
    if (baseline["plan"] != reference(root / "plan.json") or baseline["free_floor"] != 30_000_000_000
            or baseline["incremental_limit"] != 34_000_000_000):
        raise ValueError("the original separation-study physical storage baseline is required")
    free = shutil.disk_usage(root).free
    occupied = max(0, baseline["free_bytes"] - free)
    if free < baseline["free_floor"] + additional or occupied + additional > baseline["incremental_limit"]:
        raise BudgetStop("finite incremental storage or physical free reserve exhausted")
    return dict(free_bytes=free, incremental_occupied_bytes=occupied, admitted_additional=additional)


def share_closed(run, source, candidate, authority):
    """Verify both entire exports and preserve content and filesystem attributes."""
    verification = Verification(run)
    source_weights, previous = closed_files(source, run, verification)
    candidate_weights, current = closed_files(candidate, run, verification)
    candidates = []
    for name, target in current.items():
        original = previous.get(name)
        if original is not None and original["item"] == target["item"]:
            if properties(original["path"], original["before"]) != properties(target["path"], target["before"]):
                raise ValueError("closed equal-content shards have different filesystem attributes")
            verification.equal(original["path"], target["path"], target["item"]["bytes"])
            candidates.append((original, target))
    run.save(run.path / "sharing-reservation.json", dict(
        source=source, candidate=candidate, authority=authority, byte_comparison=True,
        maximum_links=512, payload_read_bytes=128 * GIB, duration_seconds=3600))
    before = shutil.disk_usage(run.root).free
    linked = []
    for original, target in candidates:
        verification.check()
        left, right = original["path"], target["path"]
        if identity(left.lstat()) != identity(original["before"]) or identity(right.lstat()) != identity(target["before"]):
            raise ValueError("a verified closed shard changed before atomic sharing")
        if os.path.samestat(left.lstat(), right.lstat()):
            continue
        temporary = right.with_name(right.name + ".link-" + uuid.uuid4().hex)
        os.link(left, temporary, follow_symlinks=False)
        try:
            os.replace(temporary, right)
        finally:
            temporary.unlink(missing_ok=True)
        if not os.path.samestat(left.lstat(), right.lstat()):
            raise ValueError("closed-shard atomic sharing failed")
        linked.append(dict(source=str(left), target=str(right), **target["item"],
                           former_blocks=target["before"].st_blocks * 512))
    for folder in {entry["path"].parent for entry in current.values()}:
        descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    seen = set()
    for entry in [*previous.values(), *current.values()]:
        stamp = identity(entry["path"].lstat())
        if stamp not in seen:
            verification.hash(entry["path"], entry["item"])
            seen.add(stamp)
    if reference(source_weights["manifest"]) != source_weights or reference(candidate_weights["manifest"]) != candidate_weights:
        raise ValueError("immutable export manifests changed during sharing")
    return dict(status="completed", source=source, candidate=candidate, authority=authority,
                byte_equality_verified=True, manifests_unchanged=True, links=linked,
                payload_read_bytes=verification.bytes, verified_entries=verification.entries,
                free_before=before, free_after=shutil.disk_usage(run.root).free,
                elapsed_seconds=time.monotonic() - verification.started)


def share_tied(run, plan, fitted, retired):
    if not retired or fitted["completed_steps"] != 768 or fitted["training_arm"] != "tied":
        raise ValueError("the complete tied endpoint and closed successful hot-state retirement are required")
    with panels.kernel_lock(Path(plan["checkpoint"]["manifest"]).parent / "sharing.lock"):
        proof = share_closed(run, plan["checkpoint"], fitted["export"], retired)
    after = admission(run.root, plan)
    run.save(run.path / "sharing-proof.json", dict(proof, storage=after))
    if after["incremental_occupied_bytes"] > 4_500_000_000 or after["free_bytes"] < 59_500_000_000:
        raise BudgetStop("the early arm lacks its declared 29.5-GB remaining peak and free reserve")
    return dict(sharing=reference(run.path / "sharing-proof.json"), artifacts=[reference(run.path / "sharing-proof.json")])


def host_memory():
    values = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines()
              if line.split(":", 1)[0] in ("MemFree", "MemAvailable")}
    if set(values) != {"MemFree", "MemAvailable"}:
        raise ValueError("actual physical-free and available host memory are required")
    return values


def cold_load_admission(run, plan):
    """Advise only explicitly bound closed files, after loader asset validation."""
    import torch

    started = time.monotonic()
    run.reserve("cache_admission_calls", 1)
    from .interface_evaluation import EvaluationMeter

    budget = EvaluationMeter(run)
    before = dict(host_memory(), cuda_free=torch.cuda.mem_get_info()[0])
    snapshots, advised, seen = [before], [], set()
    if "short_goal" in plan:
        from .short_goal_storage import closed_cache_exports

        exports = closed_cache_exports(run, plan, budget)
    else:
        exports = list(plan["early_separation"]["closed_cache_exports"])
        # A completed, retired first arm is also a closed input during later loads.
        from .separation_study import publication

        fitted = publication(run.root, "train_tied", plan, budget)
        retired = publication(run.root, "retire_train_tied", plan, budget)
        if fitted is not None and retired is not None:
            exports.append(fitted["export"])
        if len(exports) > 4:
            raise ValueError("the closed cache export allowlist exceeds its registration")
    advised_bytes = 0
    if min(before["MemFree"], before["cuda_free"]) < 40 * GIB:
        for ref in exports:
            run.meter.check()
            exported = checked(ref, budget)
            weights = checked(exported["weights"], budget)
            if len(weights["files"]) > 512:
                raise ValueError("the closed cache inventory exceeds its bounded shard count")
            for name, item in weights["files"].items():
                if time.monotonic() - started >= 300:
                    raise BudgetStop("finite cold-load cache admission duration exhausted")
                if Path(name).name != name:
                    raise ValueError("a closed cache shard escaped its bound export directory")
                path = Path(exported["weights"]["manifest"]).parent / name
                info = path.lstat()
                if path.resolve() != path or not stat.S_ISREG(info.st_mode) or info.st_size != item["bytes"]:
                    raise ValueError("a closed cache shard changed its declared regular-file binding")
                key = (info.st_dev, info.st_ino)
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > 2048 or advised_bytes + info.st_size > 64 * GIB:
                    raise BudgetStop("finite per-admission closed-cache file or range allowance exhausted")
                run.reserve("cache_advised_bytes", info.st_size)
                run.reserve("cache_advised_files", 1)
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    if identity(os.fstat(descriptor)) != identity(info):
                        raise ValueError("the closed cache file changed before read-only advice")
                    os.posix_fadvise(descriptor, 0, info.st_size, os.POSIX_FADV_DONTNEED)
                    if identity(os.fstat(descriptor)) != identity(info) or identity(path.lstat()) != identity(info):
                        raise ValueError("the closed cache file changed during read-only advice")
                finally:
                    os.close(descriptor)
                advised.append(dict(path=str(path), bytes=info.st_size, sha256=item["sha256"]))
                advised_bytes += info.st_size
            snapshots.append(dict(host_memory(), cuda_free=torch.cuda.mem_get_info()[0]))
            if min(snapshots[-1]["MemFree"], snapshots[-1]["cuda_free"]) >= 40 * GIB:
                break
    after = snapshots[-1]
    passed = min(after["MemFree"], after["cuda_free"]) >= 40 * GIB and after["MemAvailable"] >= 64 * GIB
    ordinal = len(list(run.path.glob("cold-load-*.json"))) + 1
    run.save(run.path / f"cold-load-{ordinal:02d}.json", dict(
        status="passed" if passed else "stopped", observations=snapshots, advised=advised,
        elapsed_seconds=time.monotonic() - started, file_contents_changed=False))
    if not passed:
        raise BudgetStop("the actual physical/CUDA free and available memory cold-load thresholds were not reached")
