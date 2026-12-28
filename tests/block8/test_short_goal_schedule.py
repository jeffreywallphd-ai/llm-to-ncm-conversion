from collections import Counter

import pytest

from ncm_lab.block8 import short_goal_schedule as schedule


def test_exact_old_new_interleave_preserves_both_ordered_streams():
    old = [[dict(id=f"old-{i}-{slot}") for slot in range(8)] for i in range(768)]
    new = [[dict(id=f"new-{i}-{slot}") for slot in range(8)] for i in range(512)]
    result = schedule.interleave(old, new)
    assert len(result) == 1280
    assert [batch for i, batch in enumerate(result) if i % 5 in (0, 2, 4)] == old
    assert [batch for i, batch in enumerate(result) if i % 5 in (1, 3)] == new
    with pytest.raises(ValueError, match="exact 768"):
        schedule.interleave(old[:-1], new)


def test_each_family_receives_all_paired_codes_once_in_matched_roles(monkeypatch):
    families = [dict(id=f"fixture-{size}-{distance}-{i}", split="train", size=size, distance=distance)
                for size in (9, 13) for distance in (10, 12) for i in range(64)]

    def view(family, member, code, arm, quarter):
        return {}, dict(family=family["id"], member=member, code=code, arm=arm, quarter=quarter,
                        stratum=[family["size"], family["distance"]])

    monkeypatch.setattr(schedule, "operation_view", view)
    streams = schedule.additional_stream(families)
    assert set(streams) == {"direct", "short_goal"}
    counts = Counter()
    for far, near in zip(streams["direct"], streams["short_goal"], strict=True):
        assert len(far) == len(near) == 8
        assert len({tuple(row["stratum"]) for row in far}) == 4
        for a, b in zip(far, near, strict=True):
            assert {key: value for key, value in a.items() if key != "arm"} == {
                key: value for key, value in b.items() if key != "arm"}
            counts[a["family"], a["member"], a["code"]] += 1
    assert len(counts) == 256 * 2 * 8 and set(counts.values()) == {1}
