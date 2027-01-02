"""Current labels and causal predictive indices remain training-only metadata."""

from copy import deepcopy

import pytest

from ncm_lab.block8.predictive_state_data import training_views, validate_cache_joins
from ncm_lab.runtime.io import canonical_hash


def record(name, family="move_copy", answer=None, split="train"):
    return dict(id=name, group_id="root-"+name, family=family, split=split,
                prompt_ids=[1, 4, 7], answer_ids=answer or [8]*8+[9, 2])


def draw(row, start=0, length=8, pool="copy"):
    return dict(id=row["id"], start=start, length=length, pool=pool, record_sha256=canonical_hash(row))


def test_ordered_duplicates_preserve_occurrence_weight_and_causal_pretarget_index():
    row = record("a")
    first, terminal = draw(row), draw(row, 8, 2)
    result = training_views([row], [[first, terminal], [first]], [2])
    assert result["census"]["views"] == 3 and result["census"]["labels"] == 18
    assert result["census"]["source"] == 12+2*10
    assert result["census"]["terminals"] == 1
    assert result["census"]["distinct_views"] == 2 and result["census"]["maximum_multiplicity"] == 2
    assert result["entries"][1]["start"] == 8 and result["entries"][1]["answer_ids"] == [9, 2]
    assert len(result["keys"]) == len(result["roots"]) == 18
    assert result["entries"][0]["update"] == 0 and result["entries"][2]["update"] == 1


def test_puzzle_rehearsal_gets_zero_extra_predictive_targets():
    eligible, puzzle = record("a"), record("b", "sudoku")
    result = training_views([eligible, puzzle], [[draw(eligible), draw(puzzle)]], [2])
    assert result["census"]["views"] == 1 and result["census"]["labels"] == 8
    assert {item["id"] for item in result["entries"]} == {"a"}
    assert all(key[0] == "move_copy" for key in result["keys"])


@pytest.mark.parametrize("length", range(1, 9))
def test_every_true_support_including_eos_only_is_preserved(length):
    row = record("short", answer=[8]*(length-1)+[2])
    result = training_views([row], [[draw(row, length=length, pool="short")]], [2])
    assert result["census"]["labels"] == length
    assert result["census"]["source"] == 3+length-1
    assert result["census"]["terminals"] == 1


def test_heldout_owners_stale_rows_and_artificial_terminal_boundaries_are_rejected():
    heldout = record("a", split="dev")
    with pytest.raises(ValueError, match="training roots"):
        training_views([heldout], [[draw(heldout)]], [2])
    row = record("a")
    stale = deepcopy(row)
    stale["prompt_ids"][1] = 5
    with pytest.raises(ValueError, match="reference draw"):
        training_views([stale], [[draw(row)]], [2])
    invalid = record("a", answer=[8, 2, 8, 2])
    with pytest.raises(ValueError, match="terminal boundaries"):
        training_views([invalid], [[draw(invalid, length=2)]], [2])


def joined_cache():
    row = record("a")
    first, terminal = draw(row), draw(row, 8, 2)
    joins = training_views([row], [[first, terminal], [first]], [2])
    cache = dict(census=joins["census"], groups=[list(key) for key in joins["groups"]],
        chunks=[dict(shape=[10, 8]), dict(shape=[8, 8])],
        group_counts=[joins["keys"].count(key) for key in joins["groups"]],
        group_distinct_roots=[1]*len(joins["groups"]),
        entries=[dict(value, chunk=0 if index < 2 else 1, offset=8 if index == 1 else 0)
                 for index, value in enumerate(joins["entries"])])
    return cache, joins


def test_complete_cache_joins_keep_occurrences_chunk_offsets_and_root_support():
    cache, joins = joined_cache()
    validate_cache_joins(cache, joins)


@pytest.mark.parametrize("corrupt", ["group", "offset", "owner", "root", "count", "extra_chunk", "cross_chunk"])
def test_cache_join_corruption_is_rejected_before_fitting(corrupt):
    cache, joins = joined_cache()
    if corrupt == "group":
        cache["groups"][0][2] += 1
    elif corrupt == "offset":
        cache["entries"][1]["offset"] = 0
    elif corrupt == "owner":
        cache["entries"][0]["id"] = "different"
    elif corrupt == "root":
        cache["group_distinct_roots"][0] = 2
    elif corrupt == "count":
        cache["group_counts"][0] += 1
    elif corrupt == "extra_chunk":
        cache["chunks"].append(dict(shape=[1, 8]))
    else:
        cache["chunks"][0]["shape"][0] = 9
        cache["chunks"][1]["shape"][0] = 9
    with pytest.raises(ValueError, match="predictive|prototype|cache"):
        validate_cache_joins(cache, joins)
