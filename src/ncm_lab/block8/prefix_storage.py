"""Incremental disk admission and verified sharing of a closed first endpoint."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
import stat
import time
import uuid

from . import panel_evaluation as panels
from .concentration_plan import owned
from .structured_eval.runtime import checked, reference
from ncm_lab.runtime.budget import BudgetStop


def admission(root, plan, additional=0):
    root = Path(root)
    if type(additional) is not int or additional < 0:
        raise ValueError("a finite nonnegative disk admission is required")
    baseline = checked(reference(root / "storage-baseline.json"))
    if baseline["plan"] != reference(root / "plan.json") or baseline["free_floor"] != 30000000000:
        raise ValueError("the original physical-storage baseline is required")
    current = shutil.disk_usage(root).free
    incremental = max(0, baseline["free_bytes"] - current)
    if current < baseline["free_floor"] + additional or incremental + additional > 36000000000:
        raise BudgetStop("the incremental worker envelope or physical free-space reserve is exhausted")
    return dict(free_bytes=current, incremental_occupied_bytes=incremental, admitted_additional=additional,
                method="Conservative filesystem growth from the sealed post-validation baseline; external reclamation is prohibited during the workflow")


def properties(path, info):
    attrs = {name: os.getxattr(path, name, follow_symlinks=False) for name in os.listxattr(path, follow_symlinks=False)}
    return info.st_dev, info.st_mode, info.st_uid, info.st_gid, attrs


def identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode, info.st_uid, info.st_gid


class Verification:
    def __init__(self, run):
        self.run, self.started = run, time.monotonic()
        self.bytes, self.entries = 0, 0

    def check(self):
        self.run.meter.check()
        if time.monotonic() - self.started >= 3600:
            raise BudgetStop("bounded CPU export-sharing duration exhausted")

    def reserve(self, count):
        self.check()
        self.bytes += count
        if self.bytes > 128 * 1024**3:
            raise BudgetStop("finite closed-shard verification read allowance exhausted")
        self.run.reserve("asset_read_bytes", count)

    def hash(self, path, expected):
        self.reserve(expected["bytes"] + 1)
        before = path.lstat()
        if path.resolve() != path or not stat.S_ISREG(before.st_mode) or before.st_size != expected["bytes"]:
            raise ValueError("an immutable regular shard with its exact declared size is required")
        digest = sha256()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            remaining = expected["bytes"]
            while remaining:
                self.check()
                data = stream.read(min(remaining, 4 * 1024**2))
                if not data:
                    raise ValueError("the immutable shard became shorter")
                digest.update(data)
                remaining -= len(data)
            if stream.read(1):
                raise ValueError("the immutable shard grew beyond its reserved size")
        if digest.hexdigest() != expected["sha256"] or identity(before) != identity(path.lstat()):
            raise ValueError("the closed shard changed during full verification")
        return before

    def equal(self, left, right, size):
        self.reserve(2 * (size + 1))
        with left.open("rb") as a, right.open("rb") as b:
            for _ in range((size + 4 * 1024**2 - 1) // (4 * 1024**2)):
                self.check()
                if a.read(4 * 1024**2) != b.read(4 * 1024**2):
                    raise ValueError("equal-digest closed shards differ under independent byte comparison")
            if a.read(1) or b.read(1):
                raise ValueError("a shard grew during comparison")


def closed_files(export_ref, run, meter):
    export = checked(export_ref)
    weights_ref = export["weights"]
    weights = checked(weights_ref)
    if len(weights["files"]) > 512:
        raise ValueError("bounded original serializer shard layout required")
    result = {}
    for name, item in weights["files"].items():
        if Path(name).name != name:
            raise ValueError("a closed shard must remain in its immutable checkpoint directory")
        path = Path(weights_ref["manifest"]).parent / name
        meter.entries += 1
        if meter.entries > 1024:
            raise BudgetStop("finite source and candidate shard-entry allowance exhausted")
        run.reserve("export_shards", 1)
        before = meter.hash(path, item)
        result[name] = dict(path=path, item=item, before=before)
    return weights_ref, result


def share_local(run, plan, fitted, retired):
    parent_ref = plan["prefix_scan"]["parent"]
    parent_root = Path(parent_ref["manifest"]).parent
    parent = checked(parent_ref)
    if not retired or fitted["completed_steps"] != 768:
        raise ValueError("the first owned fixed endpoint must complete and retire its successful hot state")
    with panels.kernel_lock(parent_root / "worker.lock"):
        prior_ref = reference(parent_root / "results-train_exposure.json")
        prior = owned(parent_ref, parent, "train_exposure", prior_ref)
        audit = checked(plan["prefix_scan"]["parent_audit"])
        if audit["status"] != "passed" or audit["plan"] != parent_ref:
            raise ValueError("the immutable source export requires its completed raw audit")
        verification = Verification(run)
        prior_weights, previous = closed_files(prior["export"], run, verification)
        fitted_weights, current = closed_files(fitted["export"], run, verification)
        candidates = []
        for name, target in current.items():
            source = previous.get(name)
            if source is not None and source["item"] == target["item"]:
                if properties(source["path"], source["before"]) != properties(target["path"], target["before"]):
                    raise ValueError("matching immutable shards have incompatible filesystem metadata")
                verification.equal(source["path"], target["path"], target["item"]["bytes"])
                candidates.append((source, target))
        before_disk = admission(run.root, plan)
        run.save(run.path / "sharing-reservation.json", dict(
            parent=prior_ref, parent_weights=prior_weights, candidate_export=fitted["export"],
            candidate_weights=fitted_weights, retirement=retired, candidate_links=len(candidates),
            maximum_links=512, byte_comparison=True, duration_seconds=3600, payload_read_bytes=128 * 1024**3))
        linked = []
        for source, target in candidates:
            left, right = source["path"], target["path"]
            if identity(left.lstat()) != identity(source["before"]) or identity(right.lstat()) != identity(target["before"]):
                raise ValueError("a verified closed shard changed before its atomic replacement")
            if os.path.samestat(left.lstat(), right.lstat()):
                continue
            temporary = right.with_name(right.name + ".link-" + uuid.uuid4().hex)
            os.link(left, temporary, follow_symlinks=False)
            try:
                os.replace(temporary, right)
            finally:
                temporary.unlink(missing_ok=True)
            if not os.path.samestat(left.lstat(), right.lstat()):
                raise ValueError("the atomic immutable-sharing operation failed")
            linked.append(dict(source=str(left), target=str(right), sha256=target["item"]["sha256"],
                               bytes=target["item"]["bytes"], former_blocks=target["before"].st_blocks * 512))
        for folder in {value["path"].parent for value in current.values()}:
            fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        seen = set()
        for value in [*previous.values(), *current.values()]:
            stamp = identity(value["path"].lstat())
            if stamp not in seen:
                verification.hash(value["path"], value["item"])
                seen.add(stamp)
        if reference(prior_weights["manifest"]) != prior_weights or reference(fitted_weights["manifest"]) != fitted_weights:
            raise ValueError("the source or endpoint manifest changed during lossless sharing")
        after = admission(run.root, plan)
        proof = dict(status="completed", byte_equality_verified=True, parent=prior_ref,
                     endpoint=fitted["export"], manifests_unchanged=True, verified_entries=verification.entries,
                     payload_read_bytes=verification.bytes, links=linked, before=before_disk, after=after,
                     elapsed_seconds=time.monotonic() - verification.started,
                     remaining_peak_bytes=31000000000, first_endpoint_maximum_incremental_bytes=5000000000)
        run.save(run.path / "sharing-proof.json", proof)
        if after["incremental_occupied_bytes"] > 5000000000 or after["free_bytes"] < 61000000000:
            raise BudgetStop("the matched second fit lacks its registered 31-GB peak plus free reserve")
        return dict(sharing=reference(run.path / "sharing-proof.json"), artifacts=[reference(run.path / "sharing-proof.json")])
