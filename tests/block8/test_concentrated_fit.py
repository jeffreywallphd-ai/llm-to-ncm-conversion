"""Tests for exact donor placement and base-bound selected recovery."""

import copy

import pytest
import torch

from ncm_lab.block8.concentration_data import placements, stratum
from ncm_lab.block8.interface_recovery import layout_fingerprint, restore_selected, select_payload
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW


def test_donors_follow_temporal_bins_and_nearest_maze_context():
    rows = {name: dict(prompt_ids=[0]*length) for name, length in
            (("x", 10), ("y", 15), ("a", 10), ("b", 32), ("c", 37), ("d", 15))}
    focal = {("x", 0), ("y", 0)}
    donors = [(step, 0, {"id": name}) for step, name in enumerate(("a", "b", "c", "d"))]
    group = ("maze", "size9", 0, 8, False)
    demand = {("x", 0): 1, ("y", 0): 1}
    assignments = list(placements(focal, donors, demand, rows, 7, group))
    assert [position for position, _ in assignments] == [(0, 0), (3, 0)]
    assert {key for _, key in assignments} == focal
    assert assignments == list(placements(focal, donors, demand, rows, 7, group))
    with pytest.raises(ValueError, match="inadequate exact-matched donors"):
        list(placements(focal, donors[:1], demand, rows, 7, group))


def test_difficulty_and_terminal_status_bind_donor_strata():
    row = dict(family="sudoku", difficulty="clues40", answer_ids=[3]*15+[2])
    first, last = dict(start=0, length=8), dict(start=8, length=8)
    assert stratum(row, first, [2]) == ("sudoku", "clues40", 0, 8, False)
    assert stratum(row, last, [2]) == ("sudoku", "clues40", 8, 8, True)
    assert stratum(dict(row, difficulty="clues35"), last, [2]) != stratum(row, last, [2])


def test_selected_recovery_round_trip_keeps_the_frozen_base_and_buffers(tmp_path):
    import random

    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)).to(torch.bfloat16)
    model[0].requires_grad_(False)
    model.register_buffer("step_buffer", torch.tensor([1], dtype=torch.int32))
    fresh = copy.deepcopy(model)
    active = dict((name, param) for name, param in model.named_parameters() if param.requires_grad)
    optimizer = TiledAdamW(active.items(), lr=0.001, new_lr=0.01, tile_elements=4)
    fresh_optimizer = TiledAdamW(((name, param) for name, param in fresh.named_parameters() if param.requires_grad),
                                 lr=0.001, new_lr=0.01, tile_elements=4)
    with torch.no_grad():
        model[1].weight.fill_(0.5)
        model.step_buffer.fill_(9)
    assert layout_fingerprint(model) == layout_fingerprint(fresh)
    full = recovery_payload(model, optimizer, "identity", {}, {"step": 1}, random.Random(1))
    selected = select_payload(full, model, optimizer, {"model": "verified"})
    assert set(selected["model"]) == {"1.weight", "1.bias"}
    saved = save_checkpoint(tmp_path/"checkpoint", selected, shard_bytes=1024)
    reader = CheckpointReader(saved["manifest"], identity="identity")
    restore_selected(reader, fresh, fresh_optimizer)
    assert all(torch.equal(value, fresh.state_dict()[key]) for key, value in model.state_dict().items())

    entries = reader.field("model")["items"]
    entries.append(entries[0])
    with pytest.raises(ValueError, match="coverage or order"):
        restore_selected(reader, fresh, fresh_optimizer)
