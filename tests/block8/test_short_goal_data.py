from collections import Counter

import pytest

from ncm_lab.block8.goal_state_data import training_row
from ncm_lab.block8.maze_orientation_data import topology
from ncm_lab.block8.short_goal_data import HORIZONS, materialize
from ncm_lab.block8.short_goal_graph import configurations, spanning_tree
from ncm_lab.block8.spatial_input_serialization import parse_table


class Budget:
    def __init__(self):
        self.used = Counter()
        self.caps = dict(trees=64, candidates=10000, solver_nodes=4000000,
                         tokenizer_positions=1000000)

    def charge(self, **amounts):
        for name, amount in amounts.items():
            assert name in self.caps and type(amount) is int and amount >= 0
            self.used[name] += amount
            assert self.used[name] <= self.caps[name]


class Tokenizer:
    eos_ids = [99]

    def __init__(self):
        self.inner = self
        self.fragments = {10 + i: move for i, move in enumerate("NESW")}
        self.fragments.update({20 + i: "," + move for i, move in enumerate("NESW")})
        self.tokens = {value: key for key, value in self.fragments.items()}

    def prompt(self, text):
        return [1000 + ord(value) for value in text]

    def answer(self, text):
        values = text.split(",")
        return [self.tokens[values[0]], *[self.tokens["," + value] for value in values[1:]], 99]

    def decode(self, values, **_):
        return "".join(self.fragments[value] for value in values)


def candidates(budget):
    for index in range(32):
        tree, removed = spanning_tree(9, index, budget)
        yield from configurations(9, index, tree, removed, 10, budget)


def accepted(split="train"):
    budget, tokenizer = Budget(), Tokenizer()
    for configuration in candidates(budget):
        family, _ = materialize(configuration, split, tokenizer, budget, set(), set())
        if family is not None:
            return family, budget, tokenizer
    pytest.fail("the bounded software fixture cannot materialize a family")


def test_full_and_near_questions_have_only_public_goal_changes():
    family, _, tokenizer = accepted()
    for member in family["cases"]:
        full = member["full"]
        source = full["variants"]["legacy"]
        assert len(source["answer_ids"]) == 11 and source["answer_ids"][-1] == 99
        board, start, _ = parse_table(source["prompt"])
        for horizon in HORIZONS:
            case = member["near"][str(horizon)]
            near = case["variants"]["legacy"]
            assert parse_table(near["prompt"])[:2] == (board, start)
            assert len(near["prompt_ids"]) == len(source["prompt_ids"])
            assert len(near["answer_ids"]) == horizon + 1
            assert near["answer_ids"][:horizon] == source["answer_ids"][:horizon]
            assert near["answer_ids"][horizon] in tokenizer.eos_ids
            row = training_row(case)
            assert row["group_id"] == family["id"] and row["split"] == "train"
            assert row["answer_ids"] == near["answer_ids"]


def test_tracking_family_includes_one_route_preserving_nuisance():
    family, _, _ = accepted("dev")
    case = family["nuisance_case"]
    source = family["cases"][family["neutral"]["member"]]["full"]
    assert case["row"]["reference"] == source["row"]["reference"]
    assert case["root_id"] == source["root_id"]
    assert case["variants"]["legacy"]["prompt_ids"] != source["variants"]["legacy"]["prompt_ids"]
    assert len(case["variants"]["legacy"]["prompt_ids"]) == len(source["variants"]["legacy"]["prompt_ids"])
    assert case["row"]["truth"]["goal"] == source["row"]["truth"]["goal"]
    assert case["row"]["truth"]["start"] == source["row"]["truth"]["start"]
    assert len(family["prompt_hashes"]) == 11


def test_prior_topology_and_prompt_exclusions_apply_to_whole_family():
    family, budget, tokenizer = accepted()
    root = topology(family["members"][0]["board"])
    value, reason = materialize(family, "train", tokenizer, budget, {root}, set())
    assert value is None and reason == "prior_or_cross_family_topology"
    value, reason = materialize(family, "train", tokenizer, budget, set(), {family["prompt_hashes"][0]})
    assert value is None and reason == "duplicate_serialized_question"


def test_unequal_goal_token_lengths_reject_before_acceptance():
    class GoalLengths(Tokenizer):
        def __init__(self):
            super().__init__()
            self.original = None

        def prompt(self, text):
            goal = text.splitlines()[-3]
            if self.original is None:
                self.original = goal
            return super().prompt(text) + ([] if goal == self.original else [1])

    family, budget, _ = accepted()
    value, reason = materialize(family, "train", GoalLengths(), budget, set(), set())
    assert value is None and reason == "near_prompt_length"


def test_materialization_rejects_unregistered_split():
    family, budget, tokenizer = accepted()
    with pytest.raises(ValueError, match="training and tracking"):
        materialize(family, "test", tokenizer, budget, set(), set())


def test_sampled_prefix_support_keeps_the_true_parent_eos():
    from ncm_lab.block8.curriculum_data import parts
    from ncm_lab.block8.short_goal_schedule import operation_view

    family, _, tokenizer = accepted()
    for code, horizon in enumerate(HORIZONS, 4):
        far, far_view = operation_view(family, 0, code, "direct", 0)
        near, near_view = operation_view(family, 0, code, "short_goal", 0)
        _, far_input, far_labels = next(parts(far, far_view, 8))
        _, near_input, near_labels = next(parts(near, near_view, 8))
        assert far_labels == near_labels and len(far_labels) == horizon
        assert not set(far_labels) & set(tokenizer.eos_ids)
        assert far["answer_ids"][-1] == near["answer_ids"][-1] == 99
        assert len(far["answer_ids"]) == 11 and len(near["answer_ids"]) == horizon + 1
        assert far_view["operation"]["true_parent_length"] == 11
        assert near_view["operation"]["true_parent_length"] == horizon + 1
        assert far_view["operation"]["sampled_prefix"] is True
        assert len(far_input) == len(near_input) and far_input != near_input


def test_full_route_repeats_have_the_identical_real_terminal_support():
    from ncm_lab.block8.curriculum_data import parts
    from ncm_lab.block8.short_goal_schedule import operation_view

    family, _, _ = accepted()
    for code in range(4):
        far, far_view = operation_view(family, 1, code, "direct", 2)
        near, near_view = operation_view(family, 1, code, "short_goal", 2)
        assert far == near and far_view == near_view
        start, context, labels = next(parts(far, far_view, 8))
        assert context == far["prompt_ids"] + far["answer_ids"][:start]
        assert (labels[-1] == 99) == (code in (1, 3))
        assert far_view["operation"]["sampled_prefix"] is False
