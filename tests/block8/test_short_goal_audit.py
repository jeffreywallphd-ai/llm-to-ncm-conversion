from copy import deepcopy
from types import SimpleNamespace

import pytest

from ncm_lab.block8 import short_goal_comparison
from ncm_lab.block8.short_goal_audit import closure, read_result
from ncm_lab.block8.short_goal_audit_statistics import VerifiedBootstrap, operation_recount, route_length
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.short_goal_decisions import event_change
from ncm_lab.block8.short_goal_statistics import operation_summary
from ncm_lab.block8.structured_eval.runtime import canonical, checked, reference, write
from test_short_goal_statistics import Budget, software_outputs


def test_independent_public_wall_and_operation_recount():
    roster, outputs = software_outputs()
    values = outputs("short_goal-native")
    saved = operation_summary(values, roster, [99], native=True)
    result = operation_recount(values, roster, saved, [99])
    assert result["status"] == "passed" and result["questions"] == 448
    assert result["total_counts"]["dev"]["j2"] == 64
    damaged = deepcopy(saved)
    damaged["totals"]["dev"]["token_j"]["8"] -= 1
    with pytest.raises(ValueError, match="sibling"):
        operation_recount(values, roster, damaged, [99])
    truth = roster["cases"][0]["row"]["truth"]
    assert route_length(truth) == truth["distance"]


def test_independent_draws_and_multiplicity_reductions_cover_zero_and_sparse_support():
    budget = Budget()
    verified, ordinary = VerifiedBootstrap(budget), FamilyBootstrap(Budget())
    meta = dict(a=(1, 2), b=(1, 2), c=(2, 2), d=(2, 2))
    left, right = dict(a=1, b=0, c=1, d=1), dict(a=0, b=1, c=0, d=1)
    assert verified.paired(left, right, meta) == ordinary.paired(left, right, meta)
    assert verified.paired(left, left, meta) == ordinary.paired(left, left, meta)
    numerator = dict(a=(1, 1), b=(0, 0), c=(0, 0), d=(0, 0))
    denominator = dict(a=(0, 1), b=(0, 0), c=(0, 0), d=(0, 0))
    assert verified.ratio(numerator, denominator, meta) == ordinary.ratio(numerator, denominator, meta)
    assert not verified.ratio(numerator, denominator, meta)["defined"]


def test_conditional_event_reduction_retains_all_zero_opportunity_families():
    events = {"one": dict(root="a", failures=True), "two": dict(root="a", failures=False)}
    old = dict(sequence=dict(events={"move_independent_later/late_unequal": events}))
    new = deepcopy(old)
    new["sequence"]["events"]["move_independent_later/late_unequal"]["one"]["failures"] = False
    sequences = dict(pairs=dict(a=dict(pattern="independent", bank="move", length=40),
                                b=dict(pattern="independent", bank="move", length=40)))
    value = event_change(new, old, sequences, "move_independent_later", "late_unequal", FamilyBootstrap(Budget()))
    assert value["families"] == 2 and value["avoided_failures"] == 1
    assert value["whole_family_numerators"]["candidate"]["b"] == [0, 0]
    assert value["undefined_draws"] > 0 and value["interval"] is None


def test_result_parts_round_trip_preserves_complete_mapping_and_rejects_corruption(tmp_path, monkeypatch):
    saved = {}

    def sidecar(run, budget, name, value):
        ref = write(tmp_path / (name + ".json"), value)
        saved[name] = ref
        return ref

    monkeypatch.setattr(short_goal_comparison, "sidecar", sidecar)
    value = {"large": {str(index): "x" * 4096 for index in range(1050)}, "empty": {}}
    ref = short_goal_comparison.save_parts(None, None, "all", value)
    assert checked(ref)["schema"] == "block8_result_parts_v1"
    assert read_result(ref, None) == value
    index = checked(ref)
    index["content_sha256"] = canonical({})
    corrupt = write(tmp_path / "corrupt.json", index)
    with pytest.raises(ValueError, match="ordered content"):
        read_result(corrupt, None)
    assert all(reference(item["manifest"]) == item for item in saved.values())


def test_closure_rejects_incomplete_experiment_before_model_work(tmp_path):
    write(tmp_path / "plan.json", {})
    write(tmp_path / "status.json", dict(status="running", plan=reference(tmp_path / "plan.json"), stage="train_direct"))
    with pytest.raises(ValueError, match="close before audit"):
        closure(tmp_path)


def test_legacy_projection_keeps_actual_prior_aliases_and_removes_unmatched_new_profiles(monkeypatch):
    modes = ("native", "causal")
    rows = {arm + "-" + mode: [dict(real=arm)] for arm in ("direct", "short_goal", "causal", "tied", "early",
        "local", "prefix", "learned_relations", "spatial_input") for mode in modes}
    prior = {name: {} for name in rows if name.startswith(("learned_relations-", "spatial_input-"))}
    context = SimpleNamespace(rows=rows, matched_report=dict(profiles=prior))

    def legacy(view, arm, plan, budget):
        assert arm == "prefix"
        assert view.rows["prefix-native"] == [dict(real="short_goal")]
        assert view.rows["learned_relations-native"] == [dict(real="learned_relations")]
        assert "early-native" not in view.rows and "causal-native" not in view.rows
        return "checked"

    monkeypatch.setattr(short_goal_comparison, "legacy", legacy)
    assert short_goal_comparison.legacy_view(context, "short_goal", {}, None) == "checked"
    assert len(rows) == 18 and context.rows["prefix-native"] == [dict(real="prefix")]


def test_complete_sequence_replay_reconciles_actual_supported_slot_and_event_denominators():
    from ncm_lab.block8.prefix_data import evaluation, generate
    from ncm_lab.block8.short_goal_replay import summary
    from test_prefix_scan import Budget as GenerationBudget, Tokenizer as OriginalTokenizer

    class Tokenizer(OriginalTokenizer):
        def answer(self, text):
            if text[0].isdigit():
                return [2 if letter == "," else 15 + int(letter) for letter in text] + [99]
            return super().answer(text)

    rows, families, _ = generate(Tokenizer(), GenerationBudget(), set(), set())
    roster = evaluation(rows, families)
    outcomes = []
    for case in roster["cases"]:
        target = case["variants"]["legacy"]["answer_ids"]
        outcomes.append(dict(kind="free", record_id=case["id"], generation=dict(token_ids=target, eos_genuine=True)))
        views = []
        for start in range(0, len(target), 8):
            labels = target[start:start + 8]
            views.append(dict(start=start, predictions=labels + [99] * (8 - len(labels)),
                reference_ids=labels, valid_positions=len(labels), correct=[True] * len(labels), token_ce=[0.] * len(labels)))
        outcomes.append(dict(kind="gold_prefix", record_id=case["id"], views=views))
    measured = summary(outcomes, roster["cases"], [99], native=True)
    assert measured["sequence"]["supported_labels"] == 11776
    tables = measured["sequence"]["tables"]
    assert tables["move_independent_later"]["late_pairs"]["unequal"]["opportunities"] == 198
    assert tables["move_independent_later"]["late_pairs"]["equal"]["opportunities"] == 58
    assert sum(slot["supported"] for slot in tables["move_independent_later"]["slots"][:6]) == 1536
    assert tables["move_doubled"]["late_pairs"]["equal"]["opportunities"] == 320
    assert tables["sort"]["late_pairs"]["unequal"]["opportunities"] == 242
    assert tables["sort"]["late_pairs"]["equal"]["opportunities"] == 14
    assert tables["sort"]["sorting_numbers"]["within_canvas"]["numbers"] == 1792
    assert tables["sort"]["sorting_numbers"]["across_canvases"]["numbers"] == 256
