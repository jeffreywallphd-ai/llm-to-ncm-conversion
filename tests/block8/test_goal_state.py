"""Software-only checks for verified supervision and unchanged native geometry."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.goal_state_data import kruskal, paired_routes, requests
from ncm_lab.block8.goal_state_loss import basis_identity, capture_native_codes, readout_basis, relation_loss
from ncm_lab.block8.goal_state_plan import ARMS, JOBS, PASS_COUNTS, limits
from ncm_lab.block8.goal_state_statistics import individual_goal, paired_statistics
from ncm_lab.block8.goal_state_targets import (
    RESOLUTIONS, TAPS, alternative_fields, domains, field, maze_states, operations, sudoku_entry,
)
from ncm_lab.block8.maze_orientation_data import certify_route
from ncm_lab.block8.structured_eval.runtime import write
from ncm_lab.runtime.io import canonical_hash


class Budget:
    def __init__(self):
        self.used = Counter()

    def charge(self, **work):
        self.used.update(work)
        assert sum(self.used.values()) < 2_000_000


def test_goal_loader_admits_bounded_large_metadata_and_rejects_tampering(tmp_path, monkeypatch):
    from ncm_lab.block8 import interface_study, panel_evaluation

    large = tmp_path / "large.json"
    large_ref = write(large, dict(payload="x" * (9 * 1024**2)))
    with pytest.raises(ValueError, match="over-budget"):
        panel_evaluation.checked(large_ref)
    state = {key: large_ref for key in (
        "overlay", "panel", "selection", "states", "probes", "original_target_corpus", "original_targets")}
    state["relation_coefficients"] = dict(exposure=0.0, state_supervised=0.05)
    plan = dict(schema=interface_study.GOAL_SCHEMA, origin="real_model", limits=limits(),
                inventory=dict(joint_parameters=1), selected_recovery_bytes=10,
                initial_executor={}, optimization=dict(steps=1500), goal_state=state,
                **{key: large_ref for key in ("corpus", "draws", "evaluation_roster", "decision", "checkpoint", "baseline")})
    plan["identity"] = canonical_hash(plan)
    write(tmp_path / "plan.json", plan)
    monkeypatch.setattr(interface_study, "verified_executor", lambda *_: None)
    assert interface_study.load_plan(tmp_path)[1] == plan

    oversized = tmp_path / "oversized.json"
    with oversized.open("wb") as stream:
        stream.truncate(16 * 1024**2 + 1)
    plan["goal_state"]["states"] = dict(large_ref, manifest=str(oversized), sha256="0" * 64)
    plan["identity"] = canonical_hash({key: value for key, value in plan.items() if key != "identity"})
    write(tmp_path / "plan.json", plan, immutable=False)
    with pytest.raises(ValueError, match="over-budget"):
        interface_study.load_plan(tmp_path)

    plan["goal_state"]["states"] = large_ref
    plan["identity"] = canonical_hash({key: value for key, value in plan.items() if key != "identity"})
    write(tmp_path / "plan.json", plan, immutable=False)
    with large.open("r+b") as stream:
        stream.seek(32)
        stream.write(b"y")
    with pytest.raises(ValueError, match="changed"):
        interface_study.load_plan(tmp_path)


def test_training_setup_verifies_large_goal_corpus_before_model_entry(tmp_path, monkeypatch):
    from ncm_lab.block8 import interface_training

    corpus = tmp_path / "corpus.json"
    corpus_ref = write(corpus, dict(records=[], payload="x" * (9 * 1024**2)))
    settings = write(tmp_path / "settings.json", {})
    plan = dict(corpus=corpus_ref, inputs=dict(settings=settings), optimization={},
                seed=1, checkpoint=settings, original_dataset=settings)
    loaded = []
    original_read = interface_training.read

    def read_metadata(path):
        value = original_read(path)
        loaded.append(path)
        return value

    def model_entry(*_):
        assert corpus in loaded
        raise RuntimeError("fixture reached model entry after corpus verification")

    monkeypatch.setattr(interface_training, "admission", lambda *_, **__: None)
    monkeypatch.setattr(interface_training, "read", read_metadata)
    monkeypatch.setattr(interface_training, "warm_model", model_entry)
    monkeypatch.setattr(interface_training.torch, "manual_seed", lambda *_: None)
    monkeypatch.setattr(interface_training.random, "seed", lambda *_: None)
    run = SimpleNamespace(reserve=lambda *_: None)
    with pytest.raises(RuntimeError, match="after corpus verification"):
        interface_training.setup(run, plan, "exposure")
    with pytest.raises(ValueError, match="over-budget"):
        interface_training.setup(run, plan, "joint_copy")

    oversized = tmp_path / "oversized.json"
    with oversized.open("wb") as stream:
        stream.truncate(16 * 1024**2 + 1)
    with pytest.raises(ValueError, match="over-budget"):
        interface_training.setup(run, dict(plan, corpus=dict(corpus_ref, manifest=str(oversized))), "exposure")
    with corpus.open("r+b") as stream:
        stream.seek(64)
        stream.write(b"y")
    with pytest.raises(ValueError, match="changed"):
        interface_training.setup(run, plan, "exposure")


def test_kruskal_goal_pairs_preserve_tree_and_equal_distance():
    budget = Budget()
    board = kruskal(9, 0, budget)
    assert board == kruskal(9, 0, budget)
    found = []
    for r in range(1, 8, 2):
        for c in range(1, 8, 2):
            for distance, pivot, _, row in paired_routes(board, (r, c), budget):
                _, _, left, right, a, b = row
                assert len(left) == len(right) == distance
                assert left[:pivot] == right[:pivot] and left[pivot] != right[pivot]
                assert certify_route(board, (r, c), a, budget) == left
                assert certify_route(board, (r, c), b, budget) == right
                found.append(row)
    assert found
    assert Counter(split for split, *_ in requests(9)) == dict(dev=32, train=96)
    with pytest.raises(ValueError, match="bounded"):
        kruskal(17, 0, budget)


def test_verified_maze_state_tracks_position_and_no_revisit():
    budget = Budget()
    board = kruskal(9, 1, budget)
    path = certify_route(board, (1, 1), (7, 7), budget)
    source = dict(reference=",".join(path), truth=dict(maze=board, start=[1, 1], goal=[7, 7], distance=len(path)))
    states = maze_states(source, budget)
    assert len(states) == len(path) and states[0]["position"] == (1, 1)
    assert all(state["exits"][state["move"]] for state in states)
    broken = dict(source, reference="W," + source["reference"])
    with pytest.raises(ValueError, match="reference transition"):
        maze_states(broken, budget)


def sudoku_fixture():
    solution = [[(r * 3 + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)]
    puzzle = [row[:] for row in solution]
    for r, c in ((0, 0), (0, 1), (3, 0)):
        puzzle[r][c] = 0
    return dict(truth=dict(puzzle=puzzle, solution=solution))


def test_simultaneous_sudoku_round_and_earlier_blocks():
    budget, source = Budget(), sudoku_fixture()
    layout = [(cell, cell, str(value)) for cell, value in enumerate(v for row in source["truth"]["solution"] for v in row)]
    before, after = sudoku_entry(source, layout, 0, budget)
    assert before[0] == {1, 2} and after[0] == {1}
    assert before[1] == after[1] == {2}
    before_later, _ = sudoku_entry(source, layout, 2, budget)
    assert before_later[0] == {1} and before_later[1] == {2}
    invalid = [value for row in source["truth"]["solution"] for value in row]
    invalid[0] = 0
    invalid[1] = 1
    with pytest.raises(ValueError, match="contradicts"):
        domains(invalid, budget)


def test_sparse_token_alignment_masks_syntax_padding_and_eos():
    source = sudoku_fixture()
    row = dict(family="sudoku", evaluation_row=source)
    target = operations(row, dict(start=0, length=6), [(5, 0, "1"), (7, 1, "2")], Budget())
    assert target["eligible"] == 1
    assert target["late"] == [dict(slot=5, fields=[field("digit", 0)])]
    assert [entry["slot"] for entry in target["middle"]] == [4]
    assert operations(row, dict(start=0, length=5), [(5, 0, "1")], Budget())["eligible"] == 0
    with pytest.raises(ValueError, match="supported alternative"):
        alternative_fields([False] * 4, "exits")


def code_fixture():
    codes = [torch.randn(1, 4, 384, requires_grad=True) for _ in range(16)]
    for tap, size in zip(TAPS, RESOLUTIONS, strict=True):
        codes[tap] = torch.randn(1, size, 384, requires_grad=True)
    return codes


def relation_fixture():
    return dict(eligible=1, early=[dict(slot=0, fields=[field("alternatives", 1)])],
                middle=[dict(slot=5, fields=[field("row", 2), field("exits", [True, False, True, False])])],
                late=[dict(slot=7, fields=[field("move", 3)])])


def test_fixed_readout_and_all_three_supervised_depth_gradients():
    basis, codes = readout_basis(), code_fixture()
    assert basis_identity(basis) == basis_identity(readout_basis())
    assert not basis.requires_grad
    loss, components = relation_loss(codes, relation_fixture(), basis)
    assert set(components) == {"state_early", "state_middle", "state_late"}
    assert loss.isfinite()
    loss.backward()
    assert all(codes[tap].grad is not None and codes[tap].grad.norm() > 0 for tap in TAPS)
    assert all(code.grad is None for i, code in enumerate(codes) if i not in TAPS)


def test_zero_coefficient_preserves_loss_and_gradients_exactly():
    codes = code_fixture()
    base = sum(code.square().mean() for code in codes)
    expected = torch.autograd.grad(base, codes, retain_graph=True)
    extra, _ = relation_loss(codes, relation_fixture(), readout_basis())
    actual = torch.autograd.grad(base + 0.0 * extra, codes)
    assert torch.equal(base, base + 0.0 * extra)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    empty, _ = relation_loss(code_fixture(), None, readout_basis())
    assert empty.requires_grad and empty.item() == 0


def test_native_capture_has_no_target_inputs_and_restores_hook():
    class Model(torch.nn.Module):
        def forward(self, prompt_input_ids, prompt_attention_mask):
            return SimpleNamespace(cumulative_codes=code_fixture())

    model = Model()
    with capture_native_codes(model) as captured:
        output = model(torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3, dtype=torch.bool))
        assert captured["codes"] is output.cumulative_codes
    assert not model._forward_hooks and not captured
    with pytest.raises(RuntimeError), capture_native_codes(model):
        raise RuntimeError("fixture")
    assert not model._forward_hooks


def test_goal_study_has_finite_work_and_all_registered_profiles():
    caps = limits()
    assert sum(PASS_COUNTS.values()) == 3096
    assert len(JOBS) == 18 and set(ARMS) == {"exposure", "state_supervised"}
    assert caps["extra"]["goal_fit_updates"]["aggregate"] == 3250
    assert caps["aggregate_storage"] == 54_000_000_000
    assert all(value > 0 for key, value in caps.items() if key != "extra")


def test_paired_statistics_preserve_whole_families_and_sparse_bounds():
    budget = Budget()
    left = {str(i): False for i in range(64)}
    metadata = {key: int(key) % 16 for key in left}
    zero = paired_statistics(left, left, metadata, budget)
    assert zero["net"] == 0 and .045 < zero["zero_discordance_probability_upper_95"] < .047
    right = dict(left)
    for key in list(left)[:6]:
        left[key] = True
    changed = paired_statistics(left, right, metadata, budget)
    assert changed["net"] == changed["gains"] == 6 and changed["losses"] == 0
    assert changed["exact_discordant_sign_probability"] == .03125
    with pytest.raises(ValueError, match="identical"):
        paired_statistics(left, {}, metadata, budget)


def test_independent_goal_score_accepts_valid_nonoptimal_routes():
    budget = Budget()
    board = kruskal(9, 1, budget)
    path = certify_route(board, (1, 1), (7, 7), budget)
    source = dict(suite="maze", reference=",".join(path), truth=dict(maze=board, start=[1, 1], goal=[7, 7], distance=len(path)))
    ids = list(range(len(path))) + [999]
    case = dict(row=source, variants=dict(legacy=dict(answer_ids=ids)))
    body = dict(text=source["reference"], generation=dict(token_ids=ids), score=dict(syntax=True, admitted=True, complete=True))
    exact = individual_goal(body, case)
    assert exact["j8"] and exact["solved"] and exact["optimal"]
    inverse = dict(N="S", E="W", S="N", W="E")
    longer = path[0] + inverse[path[0]] + path
    nonoptimal = individual_goal(dict(body, text=",".join(longer)), case)
    assert nonoptimal["solved"] and not nonoptimal["optimal"] and nonoptimal["revisits"] >= 1
