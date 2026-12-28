from collections import Counter
from copy import deepcopy

import pytest

from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.short_goal_data import materialize
from ncm_lab.block8.short_goal_graph import configurations, spanning_tree
from ncm_lab.block8.short_goal_replay import summary as replay_summary
from ncm_lab.block8.short_goal_statistics import (
    acquisition, causal_advantage, choice_gates, execution_gates, operation_summary, specificity,
)
from ncm_lab.block8.structured_eval.runtime import canonical
from ncm_lab.block8.structured_eval.serialization_data import score_output
from test_short_goal_data import Budget as DataBudget, Tokenizer


class Words(Tokenizer):
    def prompt(self, text):
        return [1000 + int(canonical(word)[:8], 16) for word in text.split()]


class Budget:
    def __init__(self):
        self.used = Counter()

    def charge(self, **amounts):
        self.used.update(amounts)
        assert self.used["bootstrap_draws"] <= 5000000
        assert self.used["scalar_reductions"] <= 20000000


def bases():
    budget, tokenizer = DataBudget(), Words()
    budget.caps.update(trees=512, solver_nodes=10000000, candidates=100000,
                       tokenizer_positions=5000000)
    result = {}
    for size in (9, 13):
        for distance in (10, 12):
            for index in range(64):
                tree, rejected = spanning_tree(size, index, budget)
                for candidate in configurations(size, index, tree, rejected, distance, budget):
                    key = size, distance, candidate["non_toward"]
                    if key in result:
                        continue
                    family, _ = materialize(candidate, "dev", tokenizer, budget, set(), set())
                    if family is not None:
                        result[key] = family
                if all((size, distance, value) in result for value in (False, True)):
                    break
    assert len(result) == 8
    return result, tokenizer


def software_outputs():
    templates, tokenizer = bases()
    cases, entries = [], []

    def rename(case, root, suffix, split):
        value = deepcopy(case)
        value.update(id=root + "-" + suffix, root_id=root)
        value["row"].update(id=value["id"], root_id=root, split=split)
        value["operation"]["split"] = split
        return value

    for split, count in (("dev", 8), ("train", 4)):
        for (size, distance, non_toward), template in sorted(templates.items()):
            for index in range(count):
                root = f"fixture-{split}-{size}-{distance}-{non_toward}-{index}"
                horizon = (2, 4, 6, 8)[index % 4]
                full = [rename(member["full"], root, "full" + str(i), split)
                        for i, member in enumerate(template["cases"])]
                near = [rename(member["near"][str(horizon)], root, "near" + str(i), split)
                        for i, member in enumerate(template["cases"])]
                cases.extend([*full, *near])
                entry = dict(id=root, split=split, size=size, distance=distance, non_toward=non_toward,
                             horizon=horizon, full=[case["id"] for case in full], near=[case["id"] for case in near])
                if split == "dev":
                    neutral = rename(template["nuisance_case"], root, "neutral", split)
                    cases.append(neutral)
                    entry.update(nuisance=neutral["id"], nuisance_member=template["neutral"]["member"])
                entries.append(entry)
    roster = dict(cases=cases, families=entries, fixture=True, scientific_model_calls=0)
    lookup = {case["id"]: case for case in cases}
    opposite = {key: entry["full"][1 - member] for entry in entries
                for member, key in enumerate(entry["full"])}

    def outputs(profile, *, wrong=False):
        native = profile.endswith("-native")
        rows = []
        for case in cases:
            reference = lookup[opposite[case["id"]]]["row"]["reference"] if wrong and case["id"] in opposite else case["row"]["reference"]
            tokens = tokenizer.answer(reference)
            body = dict(profile=profile, record_id=case["id"], kind="free", text=reference,
                generation=dict(token_ids=tokens, stop_reason="eos", eos_genuine=True, censored=False,
                                software_simulation=True, backbone_calls=0),
                score=score_output(case["row"], reference, True, "legacy"))
            rows.append(body)
            if native:
                target = case["variants"]["legacy"]["answer_ids"]
                views = []
                for start in range(0, len(target), 8):
                    labels = target[start:start + 8]
                    predicted = tokens[:8] if start == 0 else labels
                    predicted = predicted + [99] * (8 - len(predicted))
                    correct = [a == b for a, b in zip(predicted, labels, strict=False)]
                    views.append(dict(start=start, reference_ids=labels, predictions=predicted,
                        valid_positions=len(labels), correct=correct,
                        token_ce=[0. if value else 1. for value in correct]))
                rows.append(dict(profile=profile, record_id=case["id"], kind="gold_prefix", views=views))
        return rows

    assert len(cases) == 448 and len(entries) == 96
    return roster, outputs


@pytest.fixture(scope="module")
def software_matrix():
    return software_outputs()


def test_complete_nine_profile_operation_matrix_has_exact_denominators(software_matrix):
    roster, outputs = software_matrix
    profiles = [name + "-" + mode for name in ("direct", "short_goal", "causal", "spatial_input")
                for mode in ("native", "causal")] + ["original-causal"]
    total = 0
    for profile in profiles:
        rows = outputs(profile)
        native = profile.endswith("-native")
        result = operation_summary(rows, roster, [99], native=native)
        assert result["totals"]["dev"]["j"]["2"] == 64
        assert result["totals"]["dev"]["token_j"]["8"] == 64
        assert result["totals"]["dev"]["individual_optimal"] == 128
        assert result["totals"]["train"]["near_raw_exact"] == 32
        assert result["totals"]["dev"]["near_raw_exact"] == 64
        assert result["replay_available"] == native
        total += len(rows)
    assert total == 5824


def test_primary_execution_acquisition_specificity_and_zero_effect_gates(software_matrix):
    roster, outputs = software_matrix
    own = operation_summary(outputs("short_goal-native"), roster, [99], native=True)
    other = operation_summary(outputs("direct-native", wrong=True), roster, [99], native=True)
    bootstrap = FamilyBootstrap(Budget())
    choice = choice_gates(own, other, other, bootstrap)
    assert choice["passed"] and choice["primary"]["net"] == 64
    assert execution_gates(own, other, other, bootstrap)["passed"]
    assert specificity(own)["passed"] and acquisition(own)["passed"]
    assert all(acquisition(own)["near_raw_prefix"].values())
    assert acquisition(other)["failed_acquisition_at_dose"]
    tied = choice_gates(own, own, own, bootstrap)
    assert tied["ceiling_limited"] and not tied["passed"]
    assert tied["primary"]["point_bootstrap_interval"] == [0., 0.]
    assert causal_advantage(own, other, bootstrap)["flagged"]
    assert not causal_advantage(own, own, bootstrap)["flagged"]


def test_corrupt_missing_and_duplicate_records_are_rejected(software_matrix):
    roster, outputs = software_matrix
    values = outputs("direct-native")
    with pytest.raises(ValueError, match="complete"):
        operation_summary(values[:-1], roster, [99], native=True)
    with pytest.raises(ValueError, match="duplicate"):
        operation_summary([*values, values[0]], roster, [99], native=True)
    corrupted = deepcopy(values)
    corrupted[0]["score"]["syntax"] = False
    with pytest.raises(ValueError, match="rescored"):
        operation_summary(corrupted, roster, [99], native=True)
    with pytest.raises(ValueError, match="complete"):
        operation_summary(values, roster, [99], native=False)


def test_replay_keeps_empty_slots_and_checks_free_history_identity(software_matrix):
    roster, outputs = software_matrix
    values = outputs("direct-native")
    result = replay_summary(values, roster["cases"], [99], native=True)
    assert result["applicable"] and result["queries"] == 448
    assert all(value["free"] is None and value["replay"] is None for value in result["first_errors"].values())
    assert any(slot["supported"] == 0 for table in result["task_canvas_slots"] for slot in table["slots"])
    assert all("eos_correct" in slot and "content_correct" in slot
               for table in result["task_canvas_slots"] for slot in table["slots"])
    corrupted = deepcopy(values)
    view = next(row["views"][0] for row in corrupted if row["kind"] == "gold_prefix")
    view["predictions"][0] = 42
    view["correct"][0] = False
    with pytest.raises(ValueError, match="identical visible"):
        replay_summary(corrupted, roster["cases"], [99], native=True)
    causal = replay_summary(outputs("original-causal"), roster["cases"], [99], native=False)
    assert causal["applicable"] is False and not causal["task_canvas_slots"]


def test_missing_eos_and_invalid_trailing_text_do_not_get_primary_credit(software_matrix):
    roster, outputs = software_matrix
    values = outputs("direct-native")
    first = values[0]
    case = next(case for case in roster["cases"] if case["id"] == first["record_id"])
    first["generation"].update(token_ids=first["generation"]["token_ids"][:-1],
                               stop_reason="length", eos_genuine=False, censored=True)
    first["score"] = score_output(case["row"], first["text"], False, "legacy")
    result = operation_summary(values, roster, [99], native=True)
    observed = result["individuals"][first["record_id"]]
    assert observed["raw_prefix"]["2"] and not observed["prefix"]["2"]
    assert observed["raw_correct_path_missing_eos"]
    first["text"] += ",bad"
    first["score"] = score_output(case["row"], first["text"], False, "legacy")
    result = operation_summary(values, roster, [99], native=True)
    assert result["individuals"][first["record_id"]]["syntax"] is False
