"""Complete synthetic raw-cache reconstruction and normal training lookup."""

from copy import deepcopy

import pytest
import torch

from ncm_lab.block8 import predictive_state_cache
from ncm_lab.block8 import predictive_state_analysis
from ncm_lab.block8.predictive_state_analysis import teacher_tables
from ncm_lab.block8.predictive_state_cache import TargetStore, verify_training_payloads
from ncm_lab.block8.short_goal_audit_statistics import VerifiedBootstrap
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.structured_eval.runtime import canonical
from predictive_fixture import complete_forced_panel, complete_training_cache


@pytest.fixture(scope="module")
def complete_cache(tmp_path_factory):
    return complete_training_cache(tmp_path_factory.mktemp("predictive-raw-cache"))


def test_all_33011_bf16_rows_regroup_and_reconstruct_training_only_statistics(complete_cache):
    run, plan, budget, cache, joins, _, _ = complete_cache
    proof = verify_training_payloads(cache, joins, budget)
    assert proof == dict(ordered_views=4608, distinct_views=4346,
        all_view_hashes_verified=True, repeated_predictive_bytes_and_labels_exact=True)
    values = teacher_tables(run, plan, budget)
    assert values["prototypes"].shape == (544, 4096)
    assert values["mean"].dtype == values["scale"].dtype == values["prototypes"].dtype == torch.float32
    assert values["summary"]["teacher_quality"] == cache["quality"]
    assert values["summary"]["raw_training_payloads"] == proof


def test_normal_target_store_reads_actual_eos_and_full_width_training_views(complete_cache):
    run, plan, _, _, _, records, draws = complete_cache
    store = TargetStore(run, plan)
    rows = {row["id"]: row for row in records}
    for index in (0, 7, 566, 567, 829, 4346, 4607):
        draw, = draws[index]
        row = rows[draw["id"]]
        answer = row["answer_ids"][:draw["length"]]
        teacher, prototypes = store.lookup(row, draw, answer)
        assert teacher.shape == prototypes.shape == (len(answer), 4096)
        assert teacher.dtype == torch.bfloat16 and prototypes.dtype == torch.float32
        assert not teacher.requires_grad and not prototypes.requires_grad
    stale = dict(rows[draws[0][0]["id"]], split="dev")
    with pytest.raises(ValueError, match="training-only owner"):
        store.lookup(stale, draws[0][0], stale["answer_ids"])
    with pytest.raises(ValueError, match="unsupported"):
        store.lookup(dict(stale, id="unseen"), draws[0][0], stale["answer_ids"])


@pytest.mark.parametrize("change", ["teacher", "source", "cold_count", "suffix_count", "all_views", "regroup"])
def test_target_store_rejects_stale_or_incomplete_cold_witness(complete_cache, monkeypatch, change):
    run, plan, _, _, _, _, _ = complete_cache
    checked = predictive_state_cache.checked

    def altered(ref, budget):
        value = checked(ref, budget)
        if value.get("exact_replays") == 32:
            value = deepcopy(value)
            if change == "teacher":
                value["teacher_fingerprint"] = "b"*64
            elif change == "source":
                value["source"] = dict(different=True)
            elif change == "cold_count":
                value["exact_replays"] = 31
            elif change == "suffix_count":
                value["suffix_witnesses"] = 31
            elif change == "all_views":
                value["all_training_payloads"]["ordered_views"] = 4607
            else:
                value["independently_regrouped"] = False
        return value

    monkeypatch.setattr(predictive_state_cache, "checked", altered)
    with pytest.raises(ValueError, match="cold witnesses"):
        TargetStore(run, plan)


def test_complete_five_profile_raw_diagnostic_and_independent_reconstruction(complete_cache, monkeypatch):
    run, plan, budget, _, _, _, _ = complete_cache
    context, profiles = complete_forced_panel(run, plan)
    monkeypatch.setattr(predictive_state_analysis, "profile_for_job",
        lambda _run, _plan, job, _budget: (profiles[job], run.plan_ref, plan))
    budget.resampling = FamilyBootstrap(budget, seed=20270101)
    actual = predictive_state_analysis.forced_summary(run, plan, context, budget)
    assert actual["unique_row_keys_per_profile"] == 11776 and actual["five_way_key_equality"]
    assert actual["principal_rows"] == 512 and actual["principal_complete_adjacent_pairs"] == 256
    for name, value in actual["profiles"].items():
        assert value["all"]["rows"] == 11776
        assert value["principal_independent_later_78"]["families"] == 32
        assert value["principal_independent_later_78/equal"]["rows"] == 116
        assert value["principal_independent_later_78/unequal"]["rows"] == 396
        if name.endswith("-causal"):
            assert value["all"]["conditioning"] == "gold_within_window_history"
    assert actual["profiles"]["spatial-causal"]["all"]["value"] == 1.
    effect = actual["contrasts"]["CTX_minus_AVG"]
    assert effect["difference"] > .05 and effect["interval"][0] > 0
    budget.resampling = VerifiedBootstrap(budget, seed=20270101)
    independently_rebuilt = predictive_state_analysis.forced_summary(run, plan, context, budget)
    assert canonical(independently_rebuilt) == canonical(actual)
    assert not torch.cuda.is_initialized()
