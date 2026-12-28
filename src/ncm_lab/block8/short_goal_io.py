"""Checked bounded row parts shared by preparation, training and recovery."""

import json
from pathlib import Path

from .structured_eval.runtime import canonical, checked, write


SCHEMA = "block8_checked_records_index_v1"
PART_SCHEMA = "block8_checked_records_part_v1"
MAX_PART_BYTES = 12 * 1024**2
MAX_ROWS = 10000
MAX_REFERENCES = 128
KINDS = ("training", "families")


def write_index(root, name, records, kind, metadata, budget=None, *, chunk_size=128):
    if (kind not in KINDS or not isinstance(name, str) or Path(name).name != name
            or not name or not 1 <= chunk_size <= 128 or not 1 <= len(records) <= MAX_ROWS):
        raise ValueError("a bounded owned record index is required")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("record IDs must be unique before sharding")
    refs = []
    for start in range(0, len(records), chunk_size):
        value = dict(schema=PART_SCHEMA, record_kind=kind,
                     records=records[start:start + chunk_size])
        if len((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()) > MAX_PART_BYTES:
            raise ValueError("a new record part exceeds its twelve-MiB allowance")
        refs.append(write(Path(root) / (name + "-parts") / f"part-{len(refs):03d}.json", value, budget=budget))
    if len(refs) > MAX_REFERENCES - 1:
        raise ValueError("the record-part inventory exceeds its finite allowance")
    return write(Path(root) / (name + ".json"), dict(schema=SCHEMA, record_kind=kind,
        metadata=metadata, count=len(records), records_sha256=canonical(records), parts=refs), budget=budget)


def join_index(root, name, refs, kind, metadata, budget=None):
    if (kind not in KINDS or Path(name).name != name or not name
            or not 1 <= len(refs) <= 16):
        raise ValueError("a bounded joined-record index is required")
    records = []
    for ref in refs:
        records.extend(read_index(ref, kind, budget)["records"])
    if not 1 <= len(records) <= MAX_ROWS or len({row["id"] for row in records}) != len(records):
        raise ValueError("joined record owners overlap or exceed the row allowance")
    return write(Path(root) / (name + ".json"), dict(schema=SCHEMA, record_kind=kind,
        metadata=metadata, count=len(records), records_sha256=canonical(records), parts=list(refs)), budget=budget)


def read_index(ref, kind="training", budget=None):
    """Accept legacy flat records and at most two levels of checked row indexes."""
    if kind not in KINDS:
        raise ValueError("unknown checked-record kind")
    seen = set()

    def visit(source, depth):
        identity = canonical(source)
        if depth > 2 or identity in seen or len(seen) >= MAX_REFERENCES:
            raise ValueError("record references repeat, cycle or exceed their depth/inventory bound")
        seen.add(identity)
        value = checked(source, budget)
        if value.get("schema") == SCHEMA:
            parts = value["parts"]
            if (value["record_kind"] != kind or not isinstance(parts, list)
                    or not 1 <= len(parts) < MAX_REFERENCES
                    or type(value["count"]) is not int or not 1 <= value["count"] <= MAX_ROWS):
                raise ValueError("the bounded record-index contract changed")
            rows = []
            for part in parts:
                rows.extend(visit(part, depth + 1)["records"])
                if len(rows) > MAX_ROWS:
                    raise ValueError("joined records exceed the finite row allowance")
            if len(rows) != value["count"] or canonical(rows) != value["records_sha256"]:
                raise ValueError("record-index count or complete ordered digest changed")
            metadata = value["metadata"]
        else:
            rows = value["records"]
            metadata = {key: item for key, item in value.items() if key != "records"}
            if value.get("schema") == PART_SCHEMA:
                if value["record_kind"] != kind or Path(source["manifest"]).stat().st_size > MAX_PART_BYTES:
                    raise ValueError("a new record part changed kind or exceeded its allowance")
            if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
                raise ValueError("bounded flat record rows are required")
        if not isinstance(metadata, dict) or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("record metadata is invalid or record owners repeat")
        return dict(metadata, records=rows)

    return visit(ref, 0)
