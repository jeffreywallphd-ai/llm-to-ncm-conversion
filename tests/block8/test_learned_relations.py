"""Synthetic software checks for the public parser and learned recurrence."""

from dataclasses import replace
import inspect
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8 import relation_study
from ncm_lab.block8.relation_data import certify
from ncm_lab.block8.relation_diagnostics import prediction_tensors
from ncm_lab.block8.relation_loss import operation_loss
from ncm_lab.block8.relation_work import reserve
from ncm_lab.block8.spatial_input_serialization import render_table
from ncm_lab.embedded.relation_input import (
    GRAPH_PREFIX, MAZE_PREFIX, PREFIX, SUFFIX, PublicGraph, RelationParser,
    directed_graph, graph_question, table_graph,
)
from ncm_lab.embedded.relations import LearnedRelations, soft_read, suppress_relation_read


def path_graph():
    return PublicGraph("maze", ((1, 1), (1, 2), (1, 3)),
                       ((0, 1, 1), (1, 0, 3), (1, 2, 1), (2, 1, 3)), 2, (0,))


def graph():
    return PublicGraph("graph", ("v0", "v1", "v2", "v3"),
                       ((0, 1, 4), (2, 3, 4)), 0, (1, 3))


def table():
    board = [["#"] * 9 for _ in range(9)]
    for index, row in enumerate(range(1, 8, 2)):
        for column in range(1, 8):
            board[row][column] = "."
        if row < 7:
            board[row + 1][7 if index % 2 == 0 else 1] = "."
    return render_table(board, [1, 1], [7, 1])


class Decoder:
    def __init__(self, text, body_ids):
        self.text, self.body_ids = text, body_ids

    def decode(self, ids, **kwargs):
        assert ids == self.body_ids
        assert kwargs == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return self.text


class Budget:
    def __init__(self):
        self.used = {}

    def charge(self, **work):
        for key, count in work.items():
            self.used[key] = self.used.get(key, 0) + count
            assert self.used[key] <= 1000000


def test_public_table_reconstructs_all_cells_without_a_route():
    value = table_graph(table())
    assert len(value.vertices) == 31
    assert len(value.edges) == 60
    assert value.vertices[value.source] == (7, 1)
    assert value.vertices[value.anchors[0]] == (1, 1)
    assert replace(value, offset=8).identity() == value.identity()


def test_directed_input_keeps_edge_orientation_and_option_order():
    text = graph_question([["v0", "v1"], ["v2", "v1"]], "v0", ["v1", "v2"])
    value = directed_graph(text)
    assert value.edges == ((0, 1, 4), (2, 1, 4))
    assert value.anchors == (1, 2)
    with pytest.raises(ValueError):
        directed_graph(text.replace('"v2", "v1"', '"v0", "v1"'))
    with pytest.raises(ValueError):
        directed_graph(text.replace(", ", ","))


def test_parser_reads_visible_offset_and_ignores_nonmatching_prompts():
    body = list(MAZE_PREFIX[len(PREFIX):]) + [17]
    ids = list(PREFIX) + body + list(SUFFIX)
    parser = RelationParser(Decoder(table(), body))
    assert parser.parse(ids).offset == 0
    assert parser.parse(ids + [42] * 8).offset == 8
    assert RelationParser(None).parse([1, 2, 3]) is None
    with pytest.raises(ValueError):
        parser.parse(ids[:-1])
    with pytest.raises(ValueError):
        RelationParser(None).parse(ids)
    with pytest.raises(ValueError):
        parser.parse(ids + [42] * 89)


def test_public_graph_bounds_precede_tensor_allocation():
    with pytest.raises(ValueError):
        replace(graph(), vertices=tuple(f"v{x}" for x in range(72)))
    with pytest.raises(ValueError):
        replace(graph(), edges=((0, 9, 4),))
    with pytest.raises(ValueError):
        replace(path_graph(), offset=89)


def test_private_initialization_fp32_and_zero_bridge():
    before = torch.get_rng_state().clone()
    module = LearnedRelations()
    assert torch.equal(before, torch.get_rng_state())
    assert len(list(module.parameters())) == 5
    assert sum(p.numel() for p in module.parameters()) == 4135
    saved = {name: value.detach().clone() for name, value in module.named_parameters()}
    module.to(dtype=torch.bfloat16)
    assert all(value.dtype == torch.float32 and torch.equal(value, saved[name])
               for name, value in module.named_parameters())
    residual, predictions = module([path_graph(), graph()], return_aux=True)
    assert residual.shape == (2, 8, 384) and residual.dtype == torch.float32
    assert torch.count_nonzero(residual) == 0
    assert predictions[0].reach_logits.shape == (64, 3)
    assert predictions[0].relation_logits.shape == (64, 3, 6)
    assert predictions[0].addresses.shape == (8, 3)
    assert predictions[1].addresses is None
    assert predictions[0].work["rounds"] == 64


def test_uniform_operation_objective_and_all_round_supervision():
    value = path_graph()
    reach = torch.zeros(64, 3, requires_grad=True)
    relation = torch.zeros(64, 3, 6, requires_grad=True)
    prediction = SimpleNamespace(graph=value, reach_logits=reach, relation_logits=relation)
    target = dict(public_identity=value.identity(), distances=[2, 1, 0], classes=[1, 1, 4])
    loss, metrics = operation_loss(prediction, target)
    assert float(loss.detach()) == pytest.approx(1.0)
    assert int(metrics["operation_frontier_positions"]) == 3
    loss.backward()
    assert torch.isfinite(reach.grad).all() and bool(reach.grad.abs().sum(1).gt(0).all())
    assert torch.isfinite(relation.grad).all() and bool(relation.grad.abs().sum((1, 2)).gt(0).all())


def test_native_read_gradient_reaches_only_the_last_recurrent_round():
    module = LearnedRelations()
    with torch.no_grad():
        module.bridge.weight.fill_(0.01)
    outputs = []

    def capture(_module, _inputs, output):
        output.retain_grad()
        outputs.append(output)

    hook = module.message.register_forward_hook(capture)
    try:
        residual, _ = module([graph()])
        residual.sum().backward()
    finally:
        hook.remove()
    assert len(outputs) == 64
    assert all(output.grad is None for output in outputs[:-1])
    assert outputs[-1].grad is not None and bool(outputs[-1].grad.abs().sum() > 0)


def test_node_permutation_and_one_hop_geometry():
    module = LearnedRelations()
    original = graph()
    altered = replace(original, edges=((0, 1, 4), (3, 2, 4)))
    left, right = module.process(original), module.process(altered)
    assert torch.equal(left.reach_logits[0], right.reach_logits[0])
    permutation = [2, 0, 3, 1]
    remapped = {old: new for new, old in enumerate(permutation)}
    permuted = PublicGraph("graph", tuple(original.vertices[i] for i in permutation),
                           tuple((remapped[a], remapped[b], d) for a, b, d in original.edges),
                           remapped[original.source], tuple(remapped[i] for i in original.anchors))
    output = module.process(permuted)
    torch.testing.assert_close(output.reach_logits, left.reach_logits[:, permutation])
    torch.testing.assert_close(output.read, left.read)


def test_soft_read_preserves_probability_and_every_destination_support():
    value = path_graph()
    logits = torch.full((3, 6), -4.0, requires_grad=True)
    with torch.no_grad():
        logits[0, 1] = logits[1, 1] = logits[2, 4] = 4
    classes = torch.tensor([[4, 1, 5], [3, 4, 1], [5, 3, 4]])
    read, addresses, steps = soft_read(value, torch.ones(3), logits.softmax(-1), logits, classes)
    assert steps == 7 and read.shape == (8, 9)
    torch.testing.assert_close(addresses.sum(-1), torch.ones(8))
    assert bool(addresses[1:].gt(0).all())
    read[:, 1].sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_suppression_resets_after_failure_and_keeps_the_full_processor():
    model = SimpleNamespace(relations=LearnedRelations())
    with pytest.raises(RuntimeError), suppress_relation_read(model):
        residual, predictions = model.relations([path_graph()], return_aux=True)
        assert predictions[0].work["rounds"] == 64 and torch.count_nonzero(residual) == 0
        raise RuntimeError("trusted fixture interruption")
    assert model.relations.suppressed is False


def test_reservations_use_public_routing_and_full_case_before_work():
    used = {}

    def record(key, count):
        used[key] = used.get(key, 0) + count

    run = SimpleNamespace(reserve=record)
    reserve(run, list(MAZE_PREFIX) + [17] + list(SUFFIX), canvases=12)
    assert used["relation_canvases"] == 12 and used["relation_rounds"] == 768
    assert used["relation_address_steps"] == 612
    assert used["relation_node_rounds"] == 12 * 64 * 71
    reserve(run, list(GRAPH_PREFIX) + [17] + list(SUFFIX), canvases=5)
    assert used["relation_canvases"] == 17 and used["relation_address_steps"] == 612
    with pytest.raises(ValueError):
        reserve(run, list(MAZE_PREFIX) + [17] + list(SUFFIX), canvases=13)


def test_independent_certifier_checks_directed_target():
    value = graph()
    truth = dict(edges=[["v0", "v1"], ["v2", "v3"]], start="v0",
                 options=["v1", "v3"], target="v1", distance=1)
    row = dict(suite="graph", truth=truth, reference="v1")
    record, _ = certify("fixture", value, row, Budget())
    assert record["distances"] == [0, 1, -1, -1]
    with pytest.raises(ValueError):
        certify("fixture", value, dict(row, reference="v3"), Budget())


def test_graph_and_maze_diagnostic_tensor_capture(tmp_path):
    model = LearnedRelations()
    _, predictions = model([graph(), path_graph()], return_aux=True)
    for prediction in predictions:
        captured = prediction_tensors(prediction)
        assert all(value.dtype == torch.float32 and value.device.type == "cpu"
                   and not value.requires_grad for value in captured.values())
        path = tmp_path / (prediction.graph.kind + ".pt")
        torch.save(captured, path)
        restored = torch.load(path, weights_only=True)
        assert all(torch.equal(value, restored[name]) for name, value in captured.items())
        if prediction.graph.kind == "graph":
            assert prediction.addresses is None
            assert captured["addresses"].shape == (0, 4)
        else:
            assert torch.equal(captured["addresses"], prediction.addresses)
            prediction.addresses = None
            with pytest.raises(ValueError, match="maze diagnostic"):
                prediction_tensors(prediction)


@pytest.mark.parametrize("changed", [None, "model", "capture", "outcome"])
def test_diagnostic_executor_scope_rejects_scientific_changes(tmp_path, monkeypatch, changed):
    names = ("ncm_lab/block8/relation_study.py", "ncm_lab/block8/relation_diagnostics.py")
    old_study = 'def worker(plan):\n    return checked(plan["initial_executor"])\n'
    new_study = ('import ast\nfrom hashlib import sha256\ndef worker(plan):\n'
                 '    return checked(selected_executor(root, plan))\n')
    expression = ('{key: getattr(operation, key).detach().cpu().contiguous() for key in ('
                  '"reach_logits", "relation_logits", "reach", "relations", "addresses", "read")}')
    old_diagnostic = "def capture(operation):\n    return " + expression + "\n"
    new_diagnostic = inspect.getsource(prediction_tensors) + "\ndef capture(operation):\n    return prediction_tensors(operation)\n"
    if changed == "capture":
        new_diagnostic = new_diagnostic.replace("new_empty", "new_zeros")
    if changed == "outcome":
        new_diagnostic += "\ndef score():\n    return True\n"
    before, after = {}, {}
    for label, contents, result in (("old", (old_study, old_diagnostic), before),
                                     ("new", (new_study, new_diagnostic), after)):
        directory = tmp_path / label
        for name, text in zip(names, contents, strict=True):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        result.update(source_root=str(directory), files=dict.fromkeys(names, label))
    if changed == "model":
        before["files"]["ncm_lab/embedded/model.py"] = "old"
        after["files"]["ncm_lab/embedded/model.py"] = "new"
    monkeypatch.setattr(relation_study, "verified_executor", lambda root, ref: {"old": before, "new": after}[ref])
    if changed is None:
        assert set(relation_study._executor_changes(tmp_path, "old", "new")) == set(names)
    else:
        with pytest.raises(ValueError):
            relation_study._executor_changes(tmp_path, "old", "new")


@pytest.mark.parametrize("recovery", [False, True])
def test_recovery_dispatch_and_separate_finite_metadata_allowance(tmp_path, monkeypatch, recovery):
    (tmp_path / "metadata-read-reservations.json").write_text("{}")
    if recovery:
        (tmp_path / "executor-current.json").write_text("{}")
    calls = []
    monkeypatch.setattr(relation_study, "metadata_admission", lambda root, caps: calls.append((root, caps)))
    relation_study._admit_metadata(tmp_path)
    directory, caps = calls[0]
    assert len(calls) == 1
    assert caps["per_invocation"] * caps["max_invocations"] == caps["aggregate"]
    if recovery:
        assert directory == tmp_path / "diagnostic-recovery"
        assert caps["max_invocations"] == 8 and caps["aggregate"] == 1024**3
        assert relation_study.recovery_jobs(tmp_path) == ("diagnostics", "compare")
        assert relation_study._recovery_metadata(tmp_path)["prior"]["sha256"]
    else:
        assert directory == tmp_path and caps == relation_study.INTAKE_CAPS
        assert relation_study.recovery_jobs(tmp_path) == relation_study.JOBS
