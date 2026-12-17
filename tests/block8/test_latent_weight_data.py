"""Software-only exclusion, true labels and exactly matched objective controls."""

from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from test_coverage_scaling_data import prepared
from ncm_lab.block8 import latent_weight_data as data
from ncm_lab.block8.latent_weight_study import Policy
from ncm_lab.block8.commitment_data import inventory_rows, problem_key
from ncm_lab.inference.export import fixture_tokenizer


def policy():
    return Policy(
        steps=16,
        evaluation_interval=8,
        checkpoint_interval=4,
        confirm_per_family=1,
        retention_per_family=1,
        oracle_per_family=1,
        generation_cap=16,
        bootstrap_resamples=16,
        shard_bytes=4096,
    )


def test_new_confirmation_exclusion_determinism_and_real_eos():
    old = prepared()[0]["records"]
    tok = fixture_tokenizer()
    value = data.prepare(tok, 2, old, policy(), True, lambda **kw: None)
    assert value == data.prepare(tok, 2, old, policy(), True, lambda **kw: None)
    assert len(inventory_rows(value)) == 24
    assert value["counts"] == dict(confirm=8, confirm_retention=16)
    assert {problem_key(r) for r in value["records"] if r["origin"] == "fresh_parameters"}.isdisjoint(
        map(problem_key, old)
    )
    assert value["counts_by_origin"] == dict(fresh_parameters=23, reused_recorded_holdout=1)
    prior = value["records"][0]
    alternative = dict(prior, canonical_prompt=prior["prompt"], prompt="Other wording", group_id="other")
    second = data.prepare(tok, 2, old + [alternative], policy(), True, lambda **kw: None)
    assert problem_key(prior) not in {problem_key(r) for r in second["records"]}
    assert all(r["answer_ids"][-1] == 2 and 2 not in r["answer_ids"][:-1] for r in value["records"])


@pytest.mark.parametrize("kind", ["gold", "group", "tokens", "eos", "summary", "split", "float"])
def test_authored_corpus_corruption_rejected(kind):
    old = prepared()[0]["records"]
    tok = fixture_tokenizer()
    value = data.prepare(tok, 2, old, policy(), True, lambda **kw: None)
    row = value["records"][0]
    if kind == "gold":
        row["answer"] = "changed reference"
    elif kind == "group":
        row["group_id"] = value["records"][1]["group_id"]
    elif kind == "tokens":
        row["prompt_ids"][1] = 5
    elif kind == "eos":
        row["answer_ids"][0] = 2
    elif kind == "summary":
        value["counts"]["confirm"] += 1
    elif kind == "split":
        row["split"] = "shared"
    else:
        row["answer_ids"][0] = 8.0
    with pytest.raises(ValueError):
        data.validate(value, old, policy(), True, tok)


def test_both_arms_use_identical_full_coverage_parent_draws():
    from ncm_lab.block8.coverage_scaling_data import paired_draws

    corpus, _, _, _, parent_policy = prepared()
    parent = dict(
        records=corpus["records"],
        draws=paired_draws(corpus, parent_policy),
        long_ids=corpus["arm_record_ids"]["expanded"],
    )
    draws, audit, ids = data.paired_draws(parent, 16)
    assert draws["replay"] == draws["expanded"] == parent["draws"]["expanded"]
    assert len(ids) == 32 and audit["long_positions"] == 32 * 11
    assert audit["supervised_positions"] == audit["short_positions"] + audit["long_positions"]
    for kind in ("future", "hash", "length", "missing"):
        damaged = deepcopy(parent)
        draw = damaged["draws"]["expanded"][0][4]
        if kind == "future":
            draw["id"] = next(r["id"] for r in corpus["records"] if r["split"] == "confirm")
        elif kind == "hash":
            draw["record_sha256"] = "f" * 64
        elif kind == "length":
            draw["length"] = 9
        else:
            damaged["draws"]["expanded"][-1][4:] = deepcopy(damaged["draws"]["expanded"][0][4:])
        with pytest.raises(ValueError):
            data.paired_draws(damaged, 16)


def test_only_latent_coefficient_changes_and_finite_policy():
    current = Policy()
    low = replace(current, latent_weight=0.01)
    a, b = asdict(current.optimization()), asdict(low.optimization())
    assert a.pop("auxiliary_weight") == 0.1 and b.pop("auxiliary_weight") == 0.01
    assert a == b and a["ar_weight"] == 0.1 and a["accumulation"] == 8
    for change in (
        dict(steps=1001),
        dict(seed=True),
        dict(latent_weight=0),
        dict(latent_weight=float("nan")),
        dict(generation_cap=9),
    ):
        with pytest.raises(ValueError):
            replace(current, **change)


def test_exhausted_code_add_keeps_all_families_and_borrows_only_recorded_holdouts():
    from ncm_lab.block8.curriculum_data import task
    from ncm_lab.runtime.io import canonical_hash

    old = prepared()[0]["records"]
    populated = {}
    for index in range(10000):
        raw = dict(family="code_add", **task("code_add", index, policy().seed, dev=True))
        key = problem_key(raw)
        populated.setdefault(
            key,
            dict(
                id="all-code-add-" + key,
                group_id="held:" + key,
                split="dev",
                prompt_ids=[1, 4],
                answer_ids=[8, 2],
                **raw,
            ),
        )
        if len(populated) == 88:
            break
    assert len(populated) == 88
    previous = old + list(populated.values())
    before = canonical_hash(previous)
    value = data.prepare(fixture_tokenizer(), 2, previous, policy(), True, lambda **kw: None)
    borrowed = [r for r in value["records"] if r["origin"] == "reused_recorded_holdout"]
    assert len(borrowed) == 1 and borrowed[0]["family"] == "code_add"
    fit = {problem_key(r) for r in previous if r["split"] in ("shared", "train")}
    assert problem_key(borrowed[0]) not in fit
    assert borrowed[0]["group_id"] in {r["group_id"] for r in previous}
    for field in ("borrowed_record_sha256", "group_id", "answer_ids", "origin"):
        damaged = deepcopy(value)
        row = next(r for r in damaged["records"] if r["origin"] == "reused_recorded_holdout")
        row[field] = [9, 2] if field == "answer_ids" else "changed"
        with pytest.raises(ValueError):
            data.validate(damaged, previous, policy(), True, fixture_tokenizer())
    borrowed[0]["answer_ids"][0] = 9
    assert canonical_hash(previous) == before
    with pytest.raises(ValueError, match="insufficient recorded"):
        data.reused_code_add([dict(r, split="shared") for r in previous], policy())
