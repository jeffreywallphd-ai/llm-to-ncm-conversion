"""Regression checks for paired answer parsing and immutable resume."""

import json

import pytest

from ncm_lab.block8.structured_eval.runtime import canonical
from ncm_lab.block8.structured_eval.serialization_data import (
    format_answer, parse_answer, question, score_output,
)
from ncm_lab.block8.structured_eval.serialization_execution import case_tasks
from ncm_lab.block8.structured_eval.serialization_plan import bounds


@pytest.mark.parametrize("suite,value,truth", [
    ("sudoku", [[(r*3+r//3+c) % 9+1 for c in range(9)] for r in range(9)], {}),
    ("graph", "v7", {"options": ["v1", "v7"], "target": "v7"}),
    ("maze", ["E", "S"], {"maze": [[".", "."], ["#", "."]], "start": [0, 0], "goal": [1, 1], "distance": 2}),
    ("conceptarc", [[1, 2], [3, 4]], {"output": [[1, 2], [3, 4]]}),
])
def test_serializations_round_trip_and_enforce_eos(suite, value, truth):
    if suite == "sudoku":
        truth = dict(puzzle=value, solution=value)
    row = dict(suite=suite, truth=truth)
    row["reference"] = format_answer(row, value, "legacy")
    for encoding in ("legacy", "compact"):
        formatted = format_answer(row, value, encoding)
        assert parse_answer(row, formatted, encoding) == value
        assert score_output(row, formatted, True, encoding)["complete"]
        assert not score_output(row, formatted, False, encoding)["admitted"]
        assert not score_output(row, "answer: "+formatted, True, encoding)["syntax"]


def test_valid_syntax_does_not_imply_correct_answer():
    graph = dict(suite="graph", truth=dict(options=["v1", "v7"], target="v7"), reference="v7")
    result = score_output(graph, "A", True, "compact")
    assert result["admitted"] and not result["complete"] and result["errors"] == ["wrong_target"]
    puzzle = dict(suite="conceptarc", truth=dict(output=[[1]]), reference="[[1]]")
    assert score_output(puzzle, "2", True, "compact")["admitted"]
    with pytest.raises(ValueError):
        parse_answer(puzzle, "12\n1", "compact")
    with pytest.raises(ValueError):
        parse_answer(puzzle, "[[true]]", "legacy")


def test_copy_control_preserves_source_and_solve_has_no_supplied_target():
    source = dict(suite="conceptarc", truth=dict(output=[[1, 1]]), reference="[[1,1]]",
                  prompt='Infer the mapping. Return only a matrix.\nExamples:[]\nInput:[[2,3]]')
    same, solve = question(source, "solve", 0)
    copied, copy_prompt = question(source, "copy", 0)
    assert same == source and "Input:[[2,3]]" in solve
    assert "[[1,1]]" not in solve
    assert json.loads(copied["reference"]) == [[2, 3]]
    assert "[[2,3]]" in copy_prompt and source["truth"]["output"] == [[1, 1]]


def test_budget_counts_two_causal_streams_native_and_oracle():
    cases = [dict(suite="graph", cap=40, variants={"compact": dict(prompt_ids=[1]*10)})]
    assert bounds(cases) == dict(cases=4, model_calls=90, source_positions=2700,
                                 answer_positions=160, canvas_positions=80, sandbox_calls=0)


def test_resume_checks_full_case_contract(tmp_path):
    class Budget:
        def charge(self, **_):
            pass

    parent = {"test_plan": "bound"}
    profile = dict(id="uniform", mode="native", fingerprint="a"*64)
    case = dict(id="id", root_id="root", suite="graph", role="solve", difficulty="simple",
                variants={"compact": dict(prompt_ids=[1, 2], answer_ids=[3, 4])})
    roster = {"cases": [case]}
    _, _, path, contract, identity, cached = case_tasks(parent, profile, roster, tmp_path, Budget())[0]
    assert cached is None
    path.parent.mkdir(parents=True)
    value = dict(contract=contract, body=identity, sha256=canonical(identity))
    path.write_text(json.dumps(value))
    assert case_tasks(parent, profile, roster, tmp_path, Budget())[0][-1] == identity
    value["body"]["weights_sha256"] = "different"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="digest or scientific identity"):
        case_tasks(parent, profile, roster, tmp_path, Budget())
