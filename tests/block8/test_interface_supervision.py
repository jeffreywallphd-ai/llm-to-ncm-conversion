"""Small deterministic copy-schedule tests with no model or download."""

from collections import Counter
import random

import pytest

from ncm_lab.block8.interface_data import SUITES, all_views, copy_schedule, measure_schedule, rehearsal_schedule
from ncm_lab.runtime.io import canonical_hash


def test_schedule_contains_every_aligned_structured_view():
    rows = [dict(id=suite, family=suite, prompt_ids=[1, 3], answer_ids=[5]*8+[2]) for suite in SUITES]
    baseline = all_views(rows)
    result = copy_schedule(rows, 16, random.Random(7))
    assert len(result) == 16
    assert {(draw["id"], draw["start"], draw["length"]) for draw in result} == {
        (draw["id"], draw["start"], draw["length"]) for draw in baseline
    }
    assert Counter(draw["id"] for draw in result) == dict.fromkeys(SUITES, 4)
    audit = measure_schedule(rows, [result[:8], result[8:]], [2])
    assert audit["views"] == {"copy": 16}
    assert audit["eos_by_slot"] == {"1": 8}
    assert audit["supervised_positions"] == {"copy": 72}


def test_rehearsal_requires_exact_source_and_excludes_heldout_roots():
    rows = [dict(id=str(i), group_id=f"g{i}", prompt_ids=[1, 4], answer_ids=[9, 2], split=split)
            for i, split in enumerate(("shared", "shared", "long_train", "long_train"))]
    draws = [[dict(id=row["id"], start=0, length=2, record_sha256=canonical_hash(row), pool=pool)
              for row, pool in zip(rows, ("short", "short", "long", "long"), strict=True)]]
    records, selected = rehearsal_schedule(dict(records=rows), draws, {"g0", "g2"}, 2, random.Random(7))
    assert {record["group_id"] for record in records} == {"g1", "g3"}
    assert {draw["pool"] for draw in selected} == {"short", "long"}
    draws[0][1]["record_sha256"] = "changed"
    with pytest.raises(ValueError, match="reference draw changed"):
        rehearsal_schedule(dict(records=rows), draws, {"g0", "g2"}, 2, random.Random(7))
