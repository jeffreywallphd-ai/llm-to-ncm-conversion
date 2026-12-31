"""Software examples exercise genuine endpoints and unchanged rehearsal views."""

from copy import deepcopy

import pytest

from ncm_lab.block8.slot_query_data import census, transform
from ncm_lab.block8.structured_eval.runtime import canonical


def row(identifier, length, family="maze"):
    return dict(id=identifier, group_id="root-"+identifier, family=family, split="train",
                prompt_ids=[1, 4, 7], answer_ids=[8]*(length-1)+[2])


def draw(record, code=None, length=None, start=0):
    value = dict(id=record["id"], record_sha256=canonical(record), pool="copy", start=start,
                 length=len(record["answer_ids"]) if length is None else length)
    if code:
        value["operation"] = dict(code=code, family=record["group_id"], sampled_prefix=True,
                                  true_parent_length=len(record["answer_ids"]))
    return value


def fixture():
    records = [row("near2", 3), row("near4", 5), row("near6", 7), row("member-full", 11),
               row("member-near8", 9), row("left", 3, "graph"), row("right", 4, "graph"), row("old", 8)]
    lookup = {item["id"]: item for item in records}
    batch = [draw(lookup["near2"], "prefix2", 2), draw(lookup["near4"], "prefix4", 4),
             draw(lookup["near6"], "prefix6", 6), draw(lookup["member-near8"], "prefix8", 8),
             draw(lookup["member-full"], "full1-first", 8),
             draw(lookup["member-full"], "full1-terminal", 3, 8),
             draw(lookup["old"]), draw(lookup["old"])]
    return records, [batch, deepcopy(batch)]


def test_fixed_transform_retains_rehearsal_and_true_eos_history():
    records, original = fixture()
    before = deepcopy(original)
    result = transform(records, original, [["left"], ["right"]], [2])
    assert original == before
    assert [value["length"] for value in result[0]] == [3, 5, 7, 8, 3, 1, 8, 8]
    assert [batch[4]["id"] for batch in result] == ["left", "right"]
    assert result[0][5]["id"] == "member-near8" and result[0][5]["start"] == 8
    assert result[0][3] == original[0][3]
    assert result[0][6:] == original[0][6:]
    measured, audit = census(records, result, [2])
    assert measured["views"] == 16 and measured["neos"] == 14
    assert measured["native"]-measured["causal"] == 16*8-measured["nlabels"]+16
    assert sum(audit["eos_by_slot"].values()) == 14


@pytest.mark.parametrize("corrupt", ["eos", "history", "reference", "split"])
def test_transform_rejects_wrong_endpoint_or_training_ownership(corrupt):
    records, original = fixture()
    if corrupt == "eos":
        records[0]["answer_ids"][-1] = 9
        original[0][0]["record_sha256"] = canonical(records[0])
    elif corrupt == "history":
        records[4]["answer_ids"].append(2)
    elif corrupt == "reference":
        original[0][-1]["record_sha256"] = "wrong"
    else:
        records[5]["split"] = "dev"
    with pytest.raises(ValueError):
        transform(records, original, [["left"], ["right"]], [2])
