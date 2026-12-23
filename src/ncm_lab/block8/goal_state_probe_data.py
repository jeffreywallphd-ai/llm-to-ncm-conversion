"""Freeze first-canvas mechanism questions and scoring-only state labels."""

from collections import defaultdict

from .constraint_data import token_layout
from .goal_state_data import SEED
from .goal_state_targets import maze_states, operations
from .structured_eval.runtime import canonical


def from_training(row):
    return dict(id=row["id"], root_id=row["group_id"], suite=row["family"], role="fit_probe",
                difficulty=row["difficulty"], cap=row["cap"], row=row["evaluation_row"],
                variants=dict(legacy=dict(prompt_ids=row["prompt_ids"], answer_ids=row["answer_ids"])))


def first_state(case, tokenizer, budget):
    source = case["row"]
    variant, = case["variants"].values()
    family = case["suite"]
    result = dict(eligible=0, early=[], middle=[], late=[])
    labels = dict(first_move=None, alternatives=None, distance=None)
    if family in ("maze", "sudoku"):
        row = dict(family=family, evaluation_row=source, answer_ids=variant["answer_ids"])
        layout = token_layout(row, tokenizer, budget)
        trace = maze_states(source, budget) if family == "maze" else None
        result = operations(row, dict(start=0, length=min(8, len(variant["answer_ids"]))), layout, budget, trace)
        if result["early"]:
            labels["alternatives"] = next(field["value"] for field in result["early"][0]["fields"]
                                          if field["name"] == "alternatives")
        if family == "maze":
            labels.update(first_move=trace[0]["move"], distance=trace[0]["distance"])
    elif family == "graph":
        truth = source["truth"]
        count = len({right for left, right in truth["edges"] if left == truth["start"]})
        labels["alternatives"] = min(count, 3) - 1 if count else None
    return dict(relation=result, probe_labels=labels)


def build_probe_panel(corpus, panel, old_panel, legacy, tokenizer, budget):
    groups = defaultdict(list)
    for pair in panel["pairs"]:
        if pair["split"] == "train":
            groups[pair["size"], pair["distance"], pair["pivot"]].append(pair)
    selected = [pair for key in sorted(groups) for pair in sorted(
        groups[key], key=lambda pair: canonical([SEED, "probe_train", pair["root"]]))[:8]]
    if len(selected) != 64 or len(groups) != 8:
        raise ValueError("mechanism probes require eight whole training pairs per registered cell")
    ids = {key for pair in selected for key in pair["members"]}
    cases = [("train", from_training(row)) for row in corpus["records"] if row["id"] in ids]
    cases.extend(("goal", case) for case in panel["cases"] if case["role"] == "solve")
    edited_ids = {key for pair in old_panel["edits"] for key in pair["members"]}
    cases.extend(("wall", case) for case in old_panel["cases"] if case["id"] in edited_ids)
    cases.extend((suite, case) for suite in ("sudoku", "graph") for case in legacy
                 if (case["suite"], case["role"]) == (suite, "solve"))
    cases.extend(("sort", case) for case in legacy if (case["suite"], case["difficulty"]) == ("language", "sort16"))
    if len(cases) != 352 or len({case["id"] for _, case in cases}) != 352:
        raise ValueError("the intact mechanism roster must contain 352 distinct questions")
    records = [dict(cohort=cohort, case=case, **first_state(case, tokenizer, budget)) for cohort, case in cases]
    return dict(schema="block8_goal_state_probe_roster_v1", records=records,
                selected_training_roots=sorted(pair["root"] for pair in selected),
                train_selection="eight smallest canonical([20261223, probe_train, root]) per size/distance/pivot",
                taps=[2, 9, 15], masks=dict(early=[0, 8], middle=[12, 20], late=[24, 32]),
                intact_calls=352, ablated_calls=672, total_calls=1024)
