"""Finite training-only state fitting fixtures and independent numerical replay."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ncm_lab.block8.spatial_input_serialization import render_table
from ncm_lab.block8.spatial_state_fit import SCHEMA, distances, fit, propagate, training_cases
from ncm_lab.block8.structured_eval.runtime import canonical
from ncm_lab.embedded.relation_input import MAZE_PREFIX, PREFIX, SUFFIX, PublicGraph
from ncm_lab.embedded.spatial_state import SpatialState
from test_spatial_state import maze


class Budget:
    def __init__(self):
        self.used = Counter()

    def charge(self, **work):
        self.used.update(work)
        assert all(0 <= amount <= 1000000 for amount in self.used.values())


def certificate():
    graph = maze()
    case = dict(id="software-fixture", graph=asdict(graph),
                distances=[list(range(7)), list(range(6, -1, -1))], route=list(range(7)), occurrences=1)
    return dict(schema=SCHEMA, cases=[case], location_labels=7, ordered_training_sha256=canonical([case]))


def test_fixed_fit_determinism_full_dose_frozen_fp32_and_actual_deployment_parity():
    before = torch.get_rng_state().clone()
    first_budget, second_budget = Budget(), Budget()
    first, second = fit(certificate(), first_budget), fit(certificate(), second_budget)
    assert canonical(first) == canonical(second) and first_budget.used == second_budget.used
    assert torch.equal(before, torch.get_rng_state())
    assert first_budget.used["state_transition_steps"] == 128
    assert first_budget.used["state_address_steps"] == 512
    assert len(first["transition_losses"]) == 128 and len(first["address_losses"]) == 512
    assert first["address_losses"][-1] < first["address_losses"][0]
    assert all(value["count"] > 0 for value in first["support"])
    model = SpatialState(first["coefficients_fp32"], read="spatial")
    actual = model.read_graph(maze())
    assert actual.first_hits.tolist() == first["training"][0]["predicted_hits"]
    assert first["acquisition"]["hit_errors"] == 0 and first["acquisition"]["top_one_correct"] == 7
    assert all(value["rank"] == 1 for value in first["locations"])
    assert all(value["zero_initialization_mass"] == 1/7 for value in first["locations"])
    for expected, observed in zip(first["locations"], actual.attention[:7], strict=True):
        assert abs(float(observed[expected["target_vertex"]])-expected["mass"]) <= 2e-5
    assert first["training"][0]["false_positive_by_round"] == [0]*70
    assert first["training"][0]["false_negative_by_round"] == [0]*70


def test_independent_torch_fp64_optimizers_reproduce_final_fp32_parameter_bytes():
    saved = fit(certificate(), Budget())
    patterns = torch.tensor([[1., -1., -1.], [1., -1., 1.], [1., 1., -1.], [1., 1., 1.]], dtype=torch.float64)
    targets = torch.tensor([-1., 1., 1., 1.], dtype=torch.float64)
    transition = torch.zeros(3, dtype=torch.float64)
    for _ in range(128):
        transition -= .1*(patterns*(patterns @ transition-targets)[:, None]).mean(0)
    start, goal = torch.arange(7), torch.arange(6, -1, -1)
    times = torch.arange(7)
    fields = torch.stack(((start[None, :]-times[:, None]).square(),
                          (goal[None, :]-(6-times[:, None])).square()), dim=-1).double()
    address = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([address], lr=.1, betas=(.9, .999), eps=1e-8)
    for _ in range(512):
        optimizer.zero_grad()
        scores = (fields*address).sum(-1)
        loss = (scores.logsumexp(-1)-scores.diag()).mean()
        loss.backward()
        optimizer.step()
    actual = torch.cat((transition, address.detach())).float().numpy().tobytes()
    assert actual == np.asarray(saved["coefficients_fp32"], dtype=np.float32).tobytes()


def test_directed_cycle_unreachable_and_zero_threshold_have_no_fallback():
    graph = PublicGraph("graph", ("v0", "v1", "v2", "v3"), ((0, 1, 4), (1, 0, 4), (2, 1, 4)), 0, (1, 2))
    assert distances(graph, 0, Budget()) == [0, 1, 71, 71]
    final, hits, history = propagate(graph, np.zeros(3, dtype=np.float64), Budget())
    assert hits.tolist() == [[0, 71, 71, 71]] and np.count_nonzero(final) == 0
    assert history.shape == (70, 1, 4) and np.count_nonzero(history) == 0
    _, learned, _ = propagate(graph, np.array([.5, .5, .5]), Budget())
    assert learned.tolist() == [[0, 1, 71, 71]]


def training_fixture():
    board = [["#"]*9 for _ in range(9)]
    for row in range(1, 8, 2):
        for column in range(1, 8):
            board[row][column] = "."
        if row < 7:
            board[row+1][7 if row in (1, 5) else 1] = "."
    actions = list("E"*6+"SS"+"W"*6+"SS"+"E"*6+"SS"+"W"*6)
    reference = ",".join(actions)
    text = render_table(board, [1, 1], [7, 1])
    body_ids = [*MAZE_PREFIX[len(PREFIX):], 17]
    prompt = [*PREFIX, *body_ids, *SUFFIX]
    move_tokens = {"E":11,"S":12,"W":13,"N":14}
    answer = [10]+[move_tokens[move] for move in actions[1:]]+[99]
    fragments = {10:"E",11:",E",12:",S",13:",W",14:",N"}

    def decode(ids, **options):
        if len(ids)==1 and ids[0] in fragments:
            return fragments[ids[0]]
        assert ids == body_ids
        return text

    tokenizer = SimpleNamespace(inner=SimpleNamespace(decode=decode), eos_ids=[99],
                                prompt=lambda value: prompt if value == text else [],
                                answer=lambda value: answer if value == reference else [])
    row = dict(id="selected", split="train", group_id="software-fixture", family="maze", prompt_ids=prompt,
               answer_ids=answer, evaluation_row=dict(split="train", suite="maze", reference=reference,
                    truth=dict(maze=board, start=[1, 1], goal=[7, 1], distance=30)))
    draw = dict(id=row["id"], record_sha256=canonical(row), start=0, length=8)
    return row, draw, tokenizer


def test_certification_selects_actual_training_records_and_replays_complete_route():
    row, draw, tokenizer = training_fixture()
    unused = dict(id="unused-heldout", split="dev")
    inactive = [dict(id="inactive-"+split, split=split, prompt_ids=[1,5,7], answer_ids=[99])
                for split in ("shared", "long_train")]
    batch = [draw]+[dict(id=item["id"],record_sha256=canonical(item),start=0,length=1) for item in inactive]
    result = training_cases([row, unused, *inactive], [batch], tokenizer, Budget())
    assert result["selected_records"] == 3 and result["census"] == dict(maze=1,inactive=2)
    assert result["location_labels"] == 31 and result["evaluation_answers_read"] == 0
    case, = result["cases"]
    assert case["route"][0] == case["graph"]["anchors"][0] and case["route"][-1] == case["graph"]["source"]
    assert case["occurrences"] == 1
    corrupted = deepcopy(row)
    corrupted["split"] = "dev"
    bad_draw = dict(draw, record_sha256=canonical(corrupted))
    with pytest.raises(ValueError, match="only use training"):
        training_cases([corrupted], [[bad_draw]], tokenizer, Budget())
    with pytest.raises(ValueError, match="reference draw"):
        training_cases([row], [[dict(draw, record_sha256="0"*64)]], tokenizer, Budget())


def test_fit_rejects_changed_certificate_and_inconsistent_distances():
    value = certificate()
    value["ordered_training_sha256"] = "0"*64
    with pytest.raises(ValueError, match="certificate"):
        fit(value, Budget())
    value = certificate()
    value["cases"][0]["distances"][0][1] = 0
    value["ordered_training_sha256"] = canonical(value["cases"])
    with pytest.raises(ValueError, match="inconsistent"):
        fit(value, Budget())
