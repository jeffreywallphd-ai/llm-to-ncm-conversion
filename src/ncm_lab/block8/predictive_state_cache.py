"""Bounded immutable predictive tensors, kept outside the native model API."""

import hashlib
import io
import os
from pathlib import Path
import sys
import uuid

import torch

from .interface_evaluation import EvaluationMeter
from .prefix_study import publication
from .predictive_state_targets import group_key
from .predictive_state_data import validate_cache_joins
from .predictive_state_training import category
from .structured_eval.runtime import canonical, checked


SCHEMA = "block8_predictive_state_cache_v1"
MAX_TENSOR_BYTES = 32*1024**2


def save_rows(run, path, tensor):
    """Publish a closed tensor atomically and retain failed temporary payloads."""
    if (tensor.device.type != "cpu" or tensor.dtype not in (torch.bfloat16, torch.float32)
            or tensor.ndim != 2 or not min(tensor.shape) or tensor.requires_grad
            or not bool(torch.isfinite(tensor).all())):
        raise ValueError("finite detached CPU BF16 or FP32 predictive rows are required")
    if sys.byteorder != "little":
        raise ValueError("predictive raw storage requires the registered little-endian representation")
    path = Path(path).resolve()
    if not path.is_relative_to(run.path.resolve()) or path.exists():
        raise ValueError("a new predictive payload requires its exact owned attempt directory")
    tensor = tensor.contiguous().clone()
    upper = tensor.numel()*tensor.element_size()+65536
    if upper > MAX_TENSOR_BYTES:
        raise ValueError("the predictive tensor exceeds its bounded chunk allowance")
    run.storage(upper)
    run.charge_logical(upper)
    run.reserve("predictive_tensor_files", 1)
    run.reserve("metadata_files", 8)
    stream = io.BytesIO()
    torch.save(tensor, stream)
    payload = stream.getvalue()
    if len(payload) > upper:
        raise ValueError("predictive serialization exceeded its charged wire allowance")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".pending-"+uuid.uuid4().hex)
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, path)
    temporary.unlink()
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return dict(tensor=dict(schema="native_reference_v1", manifest=str(path),
                            sha256=hashlib.sha256(payload).hexdigest()),
                wire_bytes=len(payload), shape=list(tensor.shape), dtype=str(tensor.dtype).removeprefix("torch."),
                raw_storage_byteorder="little", row_stride_bytes=tensor.shape[1]*tensor.element_size(),
                raw_sha256=hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest())


def read_rows(info, budget):
    ref, shape = info["tensor"], info["shape"]
    if (set(ref) != {"schema", "manifest", "sha256"} or ref["schema"] != "native_reference_v1"
            or len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape)
            or info["dtype"] not in ("bfloat16", "float32")
            or info["raw_storage_byteorder"] != "little"
            or type(info["wire_bytes"]) is not int or not 0 < info["wire_bytes"] <= MAX_TENSOR_BYTES):
        raise ValueError("a bounded immutable predictive tensor reference is required")
    element_bytes = 2 if info["dtype"] == "bfloat16" else 4
    if info["row_stride_bytes"] != shape[1]*element_bytes or shape[0]*shape[1]*element_bytes+65536 > MAX_TENSOR_BYTES:
        raise ValueError("the declared predictive tensor geometry exceeds its chunk allowance")
    path = Path(ref["manifest"])
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("the predictive payload must retain its exact absolute regular-file owner")
    budget.charge(asset_read_bytes=info["wire_bytes"], files=1)
    with path.open("rb") as handle:
        if os.fstat(handle.fileno()).st_size != info["wire_bytes"]:
            raise ValueError("the predictive payload changed its sealed wire size")
        payload = handle.read(info["wire_bytes"]+1)
    if len(payload) != info["wire_bytes"] or hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("the predictive payload changed its immutable bytes")
    value = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if (not isinstance(value, torch.Tensor) or list(value.shape) != shape
            or str(value.dtype).removeprefix("torch.") != info["dtype"] or value.requires_grad
            or not bool(torch.isfinite(value).all())
            or hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != info["raw_sha256"]):
        raise ValueError("the predictive tensor differs from its declared finite raw rows")
    return value


def verify_training_payloads(cache, joins, budget):
    """Authenticate every ordered view slice and repeated training occurrence."""
    validate_cache_joins(cache, joins)
    entries, cursor, duplicates = cache["entries"], 0, {}
    for chunk, info in enumerate(cache["chunks"]):
        raw = read_rows(info, budget)
        while cursor < len(entries) and entries[cursor]["chunk"] == chunk:
            entry = entries[cursor]
            length = len(entry["answer_ids"])
            view = raw[entry["offset"]:entry["offset"]+length]
            digest = hashlib.sha256(view.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            predictions = entry["predictions"]
            key = (entry["id"], entry["start"], length)
            identity = digest, predictions
            if (digest != entry["raw_sha256"] or len(predictions) != length
                    or any(type(token) is not int or not 0 <= token < 160000 for token in predictions)
                    or key in duplicates and duplicates[key] != identity):
                raise ValueError("a cached training slice changed its raw bytes or repeated predictive owner")
            duplicates[key] = identity
            cursor += 1
        budget.check()
    if cursor != len(entries) or len(duplicates) != joins["census"]["distinct_views"]:
        raise ValueError("the complete raw training occurrence inventory is required")
    return dict(ordered_views=cursor, distinct_views=len(duplicates), all_view_hashes_verified=True,
                repeated_predictive_bytes_and_labels_exact=True)


class TargetStore:
    """Read one verified chunk at a time and join only sealed training views."""

    def __init__(self, run, plan):
        self.run, self.budget = run, EvaluationMeter(run)
        built = publication(run.root, "teacher_cache", plan, self.budget)
        witness = publication(run.root, "teacher_witness", plan, self.budget)
        manifest = checked(built["cache"], self.budget)
        verification = checked(witness["verification"], self.budget)
        if (manifest["schema"] != SCHEMA or manifest["plan"] != run.plan_ref
                or manifest["teacher"] != plan["checkpoint"] or manifest["draws"] != plan["draws"]
                or witness["cache"] != built["cache"] or witness["status"] != "passed"
                or manifest["supported_rows"] != 33011 or len(manifest["entries"]) != 4608
                or not manifest["duplicate_views_identical"]
                or verification["status"] != "passed" or verification["cache"] != built["cache"]
                or verification["plan"] != run.plan_ref or verification["source"] != manifest["source"]
                or verification["teacher_fingerprint"] != manifest["teacher_fingerprint"]
                or verification["exact_replays"] != 32 or verification["suffix_witnesses"] != 32
                or verification["statistics_max_absolute_drift"] > 2e-6
                or verification["prototype_max_absolute_drift"] > 2e-6
                or not verification["independently_regrouped"]
                or verification["all_training_payloads"] != dict(ordered_views=4608, distinct_views=4346,
                    all_view_hashes_verified=True, repeated_predictive_bytes_and_labels_exact=True)):
            raise ValueError("the complete frozen causal teacher cache and cold witnesses are required")
        self.identity = dict(cache=built["cache"], witness=witness["verification"], teacher=plan["checkpoint"])
        statistics = read_rows(manifest["statistics"], self.budget)
        self.prototypes = read_rows(manifest["prototypes"], self.budget)
        self.mean, self.scale = statistics.unbind(0)
        groups = [tuple(key) for key in manifest["groups"]]
        if (statistics.shape != (2, 4096) or self.prototypes.shape != (544, 4096)
                or statistics.dtype != torch.float32 or self.prototypes.dtype != torch.float32
                or len(groups) != 544 or groups != sorted(set(groups)) or not bool((self.scale > 0).all())
                or not bool((self.prototypes.norm(dim=-1) <= 1+2e-6).all())
                or len(manifest["group_counts"]) != 544 or len(manifest["group_distinct_roots"]) != 544
                or any(type(count) is not int or count < 1 for count in manifest["group_counts"])
                or any(type(count) is not int or count < 1 for count in manifest["group_distinct_roots"])
                or sum(manifest["group_counts"]) != 33011):
            raise ValueError("the fixed train-only FP32 statistics and token prototypes differ")
        self.group_indices = {group_key(*key): index for index, key in enumerate(groups)}
        self.chunks, self.entries = manifest["chunks"], {}
        for entry in manifest["entries"]:
            key = entry["id"], entry["start"], len(entry["answer_ids"])
            if key in self.entries:
                old = self.entries[key]
                if any(old[field] != entry[field] for field in
                       ("id", "start", "answer_ids", "category", "root", "source_row_sha256", "raw_sha256")):
                    raise ValueError("a repeated training view changed its exact teacher or owner")
            else:
                self.entries[key] = entry
        self.cached_index, self.cached_rows = None, None

    def lookup(self, row, draw, answer):
        entry = self.entries.get((row["id"], draw["start"], len(answer)))
        if entry is None:
            raise ValueError("predictive supervision requested an unsupported training window")
        if (entry["answer_ids"] != answer or entry["root"] != row["group_id"]
                or entry["source_row_sha256"] != canonical(row)
                or entry["category"] != category(row, draw)
                or row["split"] not in ("train", "shared", "long_train")):
            raise ValueError("predictive supervision changed its training-only owner, labels or category")
        if self.cached_index != entry["chunk"]:
            self.cached_rows = read_rows(self.chunks[entry["chunk"]], self.budget)
            self.cached_index = entry["chunk"]
        teacher = self.cached_rows[entry["offset"]:entry["offset"]+len(answer)]
        if (teacher.shape != (len(answer), 4096) or teacher.dtype != torch.bfloat16
                or hashlib.sha256(teacher.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != entry["raw_sha256"]):
            raise ValueError("the cached causal predictive rows changed their exact view join")
        indices = [self.group_indices[group_key(entry["category"], slot, token)]
                   for slot, token in enumerate(answer)]
        return teacher, self.prototypes[indices]
