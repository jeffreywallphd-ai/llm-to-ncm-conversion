import pytest

from ncm_lab.block8.short_goal_io import MAX_PART_BYTES, SCHEMA, join_index, read_index, write_index
from ncm_lab.block8.structured_eval.runtime import canonical, checked, write


def test_checked_parts_join_with_legacy_rows_and_preserve_order(tmp_path):
    original = write(tmp_path / "old.json", dict(records=[dict(id="old")], fixture=True))
    rows = [dict(id=str(i), prompt_ids=[i], answer_ids=[1, 99]) for i in range(3)]
    new = write_index(tmp_path, "new", rows, "training", dict(fixture=True), chunk_size=2)
    joined = join_index(tmp_path, "corpus", [original, new], "training", dict(fixture=True))
    actual = read_index(joined)
    assert actual["fixture"] is True
    assert actual["records"] == [dict(id="old"), *rows]
    assert checked(joined)["records_sha256"] == canonical(actual["records"])


def test_duplicate_owners_and_repeated_parts_are_rejected(tmp_path):
    one = write_index(tmp_path, "one", [dict(id="a")], "training", dict(fixture=True))
    with pytest.raises(ValueError, match="overlap"):
        join_index(tmp_path, "overlap", [one, one], "training", dict(fixture=True))
    forged = write(tmp_path / "repeated.json", dict(schema=SCHEMA, record_kind="training",
        metadata=dict(fixture=True), count=2, records_sha256=canonical([dict(id="a")] * 2), parts=[one, one]))
    with pytest.raises(ValueError, match="repeat"):
        read_index(forged)


def test_changed_payload_kind_count_and_order_fail(tmp_path):
    index = write_index(tmp_path, "rows", [dict(id="a"), dict(id="b")], "training", dict(fixture=True))
    value = checked(index)
    bad_kind = write(tmp_path / "kind.json", dict(value, record_kind="families"))
    with pytest.raises(ValueError, match="contract"):
        read_index(bad_kind)
    bad_count = write(tmp_path / "count.json", dict(value, count=3))
    with pytest.raises(ValueError, match="count"):
        read_index(bad_count)
    bad_order = write(tmp_path / "order.json", dict(value, records_sha256=canonical([dict(id="b"), dict(id="a")])))
    with pytest.raises(ValueError, match="digest"):
        read_index(bad_order)
    part = value["parts"][0]
    with open(part["manifest"], "ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="changed"):
        read_index(index)


def test_new_part_and_reader_byte_bounds(tmp_path):
    with pytest.raises(ValueError, match="twelve-MiB"):
        write_index(tmp_path, "large", [dict(id="large", payload="x" * MAX_PART_BYTES)],
                    "training", dict(fixture=True))
    path = tmp_path / "oversized.json"
    with path.open("wb") as stream:
        stream.truncate(16 * 1024**2 + 1)
    ref = dict(schema="native_reference_v1", manifest=str(path), sha256="0" * 64)
    with pytest.raises(ValueError, match="bounded"):
        read_index(ref)
    with pytest.raises(ValueError, match="owned"):
        write_index(tmp_path, "../escape", [dict(id="a")], "training", dict(fixture=True))
