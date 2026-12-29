"""Bounded serialization with verified reuse of explicitly closed inference shards."""

from hashlib import sha256
import os
from pathlib import Path
import re
import stat
import uuid

from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import read


def properties(path, info):
    attrs = {name: os.getxattr(path, name, follow_symlinks=False)
             for name in os.listxattr(path, follow_symlinks=False)}
    return info.st_dev, info.st_mode, info.st_uid, info.st_gid, attrs


def identity(info):
    # Adding a verified hard link changes ctime and nlink, while preserving the
    # content identity and attributes checked here and independently hashed.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode, info.st_uid, info.st_gid


def boundary(stage):
    """Trusted fault-injection seam for publication interruptions."""


class ClosedShardReuse:
    """A single-use writer capability constructed by the owning workflow.

    The caller verifies the closed export's owner and holds its writer lock.
    Callbacks enforce that workflow's persisted read, entry and physical-space
    budgets. A source manifest supplies data only.
    """

    def __init__(self, source, *, max_new_bytes, check, reserve_read, reserve_entries, reserve_space):
        if (set(source) != {"schema", "manifest", "sha256"} or source["schema"] != "native_reference_v1"
                or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
                or type(max_new_bytes) is not int or not 1 <= max_new_bytes <= 512*1024**3
                or not all(callable(callback) for callback in (check, reserve_read, reserve_entries, reserve_space))):
            raise ValueError("an owned closed-source capability and finite resource callbacks are required")
        self.source, self.max_new_bytes = dict(source), max_new_bytes
        self.check, self.reserve_read = check, reserve_read
        self.reserve_entries, self.reserve_space = reserve_entries, reserve_space
        self.source_path = Path(source["manifest"])
        if self.source_path.name != "manifest.json":
            raise ValueError("a closed inference manifest is required")
        self.manifest_info = self.regular(self.source_path)
        if self.manifest_info.st_size > 16*1024**2:
            raise ValueError("the closed source manifest exceeds its finite allowance")
        self.hash(self.source_path, dict(bytes=self.manifest_info.st_size, sha256=source["sha256"]))
        self.reserve_read(self.manifest_info.st_size + 1)
        manifest = read(self.source_path)
        self.unchanged(self.source_path, self.manifest_info)
        if (manifest.get("schema") != "native_inference_v1" or not 1 <= len(manifest["files"]) <= 512
                or type(manifest["shard_payload_limit"]) is not int
                or not 1024 <= manifest["shard_payload_limit"] <= 1024**3):
            raise ValueError("a bounded closed inference shard inventory is required")
        self.previous = {}
        for name, item in manifest["files"].items():
            self.reserve_entries(1)
            if (not re.fullmatch(r"shard-[0-9]{6}\.pt", name) or set(item) != {"bytes", "sha256"}
                    or type(item["bytes"]) is not int or not 0 < item["bytes"] <= manifest["shard_payload_limit"]+65536
                    or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
                raise ValueError("a closed source shard has an invalid name, size or digest")
            path = self.source_path.parent / name
            info = self.regular(path, item["bytes"])
            self.previous[name] = dict(path=path, item=dict(item), before=info, properties=properties(path, info))
        self.folder = None
        self.new_bytes = self.shared_bytes = self.temporary_peak_bytes = 0
        self.records = []
        self.completed = False

    def regular(self, path, size=None):
        self.check()
        info = path.lstat()
        if (not path.is_absolute() or path.resolve() != path or not stat.S_ISREG(info.st_mode)
                or size is not None and info.st_size != size):
            raise ValueError("an unchanged regular closed file with its declared size is required")
        return info

    def unchanged(self, path, expected):
        if identity(self.regular(path, expected.st_size)) != identity(expected):
            raise ValueError("a closed serialization file changed identity")

    def hash(self, path, item):
        self.reserve_read(item["bytes"] + 1)
        before = self.regular(path, item["bytes"])
        value = sha256()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            self.unchanged(path, os.fstat(stream.fileno()))
            remaining = item["bytes"]
            while remaining:
                self.check()
                data = stream.read(min(remaining, 4*1024**2))
                if not data:
                    raise ValueError("a closed serialization file became shorter")
                value.update(data)
                remaining -= len(data)
            if stream.read(1):
                raise ValueError("a closed serialization file grew")
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError("a closed file changed during its digest verification")
        self.unchanged(path, before)
        if value.hexdigest() != item["sha256"]:
            raise ValueError("a closed serialization digest differs")
        return before

    def begin(self, folder, shard_bytes):
        if self.folder is not None or not 1024 <= shard_bytes <= 1024**3:
            raise ValueError("the closed-shard capability supports one bounded inference publication")
        self.folder = Path(folder).resolve()
        if (self.folder.is_relative_to(self.source_path.parent)
                or self.folder.stat().st_dev != self.manifest_info.st_dev):
            raise ValueError("closed reuse requires a separate same-filesystem destination")
        self.shard_bytes = shard_bytes
        self.reserve_space(self.max_new_bytes + shard_bytes + 1024**2)
        return self.max_new_bytes + shard_bytes + 1024**2

    def before_write(self, estimate):
        if self.folder is None or not 0 < estimate <= self.shard_bytes + 65536:
            raise ValueError("one bounded temporary shard must be admitted before writing")
        self.reserve_space(estimate + 1024**2)
        self.temporary_peak_bytes = max(self.temporary_peak_bytes, estimate)

    def finish_shard(self, path):
        self.reserve_entries(1)
        info = self.regular(path)
        if info.st_size > self.shard_bytes + 65536:
            raise ValueError("the serialized shard exceeded its bounded wire allowance")
        self.reserve_read(info.st_size + 1)
        value = sha256()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            remaining = info.st_size
            while remaining:
                self.check()
                data = stream.read(min(remaining, 4*1024**2))
                if not data:
                    raise ValueError("the newly serialized shard became shorter")
                value.update(data)
                remaining -= len(data)
            if stream.read(1) or identity(os.fstat(stream.fileno())) != identity(info):
                raise ValueError("the newly serialized shard changed during hashing")
        self.unchanged(path, info)
        item = dict(bytes=info.st_size, sha256=value.hexdigest())
        source = self.previous.get(path.name)
        if source is not None:
            self.unchanged(source["path"], source["before"])
        if source is None or item != source["item"]:
            if self.new_bytes + info.st_size > self.max_new_bytes:
                raise BudgetStop("the qualified unmatched export-byte allowance is exhausted")
            self.new_bytes += info.st_size
            self.records.append(dict(name=path.name, shared=False, **item))
            return item
        left = source["path"]
        if properties(left, source["before"]) != properties(path, info):
            raise ValueError("byte-identical closed shards have incompatible filesystem attributes")
        self.reserve_read(2*(info.st_size+1))
        expected = sha256()
        with os.fdopen(os.open(left, os.O_RDONLY | os.O_NOFOLLOW), "rb") as a, \
                os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as b:
            remaining = info.st_size
            while remaining:
                self.check()
                count = min(remaining, 4*1024**2)
                first, second = a.read(count), b.read(count)
                if len(first) != count or first != second:
                    raise ValueError("equal-digest closed shards differ under byte comparison")
                expected.update(first)
                remaining -= count
            if (a.read(1) or b.read(1) or expected.hexdigest() != item["sha256"]
                    or identity(os.fstat(a.fileno())) != identity(source["before"])
                    or identity(os.fstat(b.fileno())) != identity(info)):
                raise ValueError("a closed shard changed during independent byte verification")
            self.unchanged(left, source["before"])
            self.unchanged(path, info)
            temporary = path.with_name(path.name + ".link-" + uuid.uuid4().hex)
            try:
                boundary("before_link")
                os.link(left, temporary, follow_symlinks=False)
                boundary("after_link")
                self.unchanged(left, source["before"])
                if identity(temporary.lstat()) != identity(source["before"]):
                    raise ValueError("the temporary closed link targets a different inode")
                boundary("before_replace")
                os.replace(temporary, path)
                boundary("after_replace")
            finally:
                temporary.unlink(missing_ok=True)
        self.unchanged(path, source["before"])
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        self.shared_bytes += info.st_size
        self.records.append(dict(name=path.name, shared=True, source=str(left), **item))
        return item

    def complete(self, committed, files):
        if self.completed or len(self.records) != len(files):
            raise ValueError("one complete closed serialization inventory is required")
        self.hash(self.source_path, dict(bytes=self.manifest_info.st_size, sha256=self.source["sha256"]))
        self.unchanged(self.source_path, self.manifest_info)
        for record in self.records:
            path = committed / record["name"]
            item = files[record["name"]]
            self.hash(path, item)
            if record["shared"]:
                source = self.previous[record["name"]]
                self.unchanged(source["path"], source["before"])
                self.unchanged(path, source["before"])
                if properties(source["path"], source["before"]) != source["properties"]:
                    raise ValueError("the closed source attributes changed during publication")
        self.completed = True

    def receipt(self):
        if not self.completed:
            raise ValueError("the closed serialization has not completed its independent verification")
        return dict(schema="native_closed_shard_serialization_v1", source=self.source,
                    new_bytes=self.new_bytes, shared_bytes=self.shared_bytes,
                    temporary_peak_bytes=self.temporary_peak_bytes, max_new_bytes=self.max_new_bytes,
                    true_byte_equality_verified=True, records=list(self.records))
