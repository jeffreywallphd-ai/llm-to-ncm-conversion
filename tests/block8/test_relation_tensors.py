"""Actual tiny-Qwen integration fixtures for the optional operation extension."""

from collections import Counter
from copy import deepcopy
import os
import random
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_supervision import select_parameters
from ncm_lab.block8.model import load_model
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.relation_data import certify
from ncm_lab.block8.relation_diagnostics import prediction_tensors
from ncm_lab.block8.relation_loss import criterion
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss, load_export
from ncm_lab.embedded.relation_input import PublicGraph
from ncm_lab.embedded.relations import SPEC
from ncm_lab.runtime.io import canonical_hash
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit actual tensor gate while the GPU owner is idle")


class Parser:
    """Synthetic graph routing for a 64-token tiny vocabulary."""
    def parse(self, ids):
        if ids[1] == 4:
            return PublicGraph("graph", ("v0", "v1", "v2"), ((0, 1, 4),), 0, (1, 2))
        return None


def fixture_model(settings):
    settings = deepcopy(settings)
    settings["architecture"]["latent_width"] = 384
    settings["training"]["shard_bytes"] = 4 * 1024**2
    model = load_model(settings)
    model.enable_relations(SPEC)
    model.relation_parser = Parser()
    return model, settings


def operation_context(model):
    graph = Parser().parse([1, 4])
    row = dict(suite="graph", reference="v1", truth=dict(edges=[["v0", "v1"]], start="v0",
                                                        options=["v1", "v2"], target="v1", distance=1))
    target, _ = certify("active", graph, row, SimpleNamespace(charge=lambda **work: None))
    return SimpleNamespace(model=model, operation_targets={"active": target}, operation_support=Counter())


def objective(model, context, marker=4):
    target = torch.zeros(1, 8, 384)
    scales = {str(level): [1.] * 384 for level in range(1, 32, 2)}
    with physical_updates(model) as updates:
        loss, metrics, counts = example_loss(model, [1, marker, 7], [8, 9, 2], target, scales, Training(),
                                            native_aux_criterion=criterion(context, "active" if marker == 4 else "inactive"))
    assert len(updates) == 32 and len(counts) == 16
    assert target.grad is None and not target.requires_grad
    return loss, metrics


def optimizer_for(model):
    selected = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    names = [name for name in selected if name.startswith("relations.")]
    optimizer.groups[1]["names"] = [name for name in optimizer.groups[1]["names"] if name not in names]
    optimizer.groups.append(dict(name="relations", names=names, lr=.003))
    return optimizer


def test_actual_qwen_operation_parity_geometry_and_gradients(block8_fixture):
    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["latent_width"] = 384
    torch.manual_seed(1729)
    model = load_model(settings).eval()
    inputs = [torch.tensor([[1, marker, 7]]) for marker in (4, 5)]
    with torch.no_grad():
        baseline = [model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True) for ids in inputs]
        model.enable_relations(SPEC)
        model.relation_parser = Parser()
        current = [model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True) for ids in inputs]
    for before, after in zip(baseline, current, strict=True):
        assert torch.equal(before.answer_states, after.answer_states)
        assert all(torch.equal(a, b) for a, b in zip(before.cumulative_codes, after.cumulative_codes, strict=True))
        assert before.trace == after.trace
    assert current[0].relations[0].reach_logits.shape == (64, 3)
    assert current[1].relations is None
    selected = select_parameters(model, "joint_copy")
    assert Counter(name.startswith("backbone.") for name in selected) == {True: 72, False: 184}
    context = operation_context(model)
    captured = []
    hook = model.register_forward_pre_hook(lambda _module, args: captured.append(args[0].tolist()))
    try:
        model.train()
        loss, metrics = objective(model, context)
        loss.backward()
        assert metrics["operation_loss"].isfinite()
        assert all(value.grad is not None and value.grad.isfinite().all() for value in selected.values())
        assert all(value.grad is None for value in model.parameters() if not value.requires_grad)
        assert context.operation_support["active_canvases"] == 1
        model.zero_grad(set_to_none=True)
        inactive, _ = objective(model, context, 5)
        inactive.backward()
        assert all(value.grad is not None and value.grad.count_nonzero() == 0 for value in model.relations.parameters())
        assert captured == [[[1, 4, 7]], [[1, 5, 7]]]
    finally:
        hook.remove()


def test_actual_qwen_mixed_three_group_shards_and_normal_export(block8_fixture, tmp_path):
    from ncm_lab.block8.runtime import Attempt
    from ncm_lab.inference.export import fixture_tokenizer

    model, settings = fixture_model(block8_fixture["settings"])
    model.to(dtype=torch.bfloat16).train()
    optimizer = optimizer_for(model)
    context = operation_context(model)
    sampler = random.Random(10)
    loss, _ = objective(model, context)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    assert {parameter.dtype for parameter in model.relations.parameters()} == {torch.float32}
    assert len(optimizer.groups) == 3 and len(optimizer.state) == 256
    payload = recovery_payload(model, optimizer, "mixed-fixture", dict(fixture=True), dict(step=1), sampler)
    saved = save_checkpoint(tmp_path / "recovery", payload, shard_bytes=4 * 1024**2)
    reader = CheckpointReader(saved["manifest"], identity="mixed-fixture")
    second, _ = fixture_model(block8_fixture["settings"])
    second.to(dtype=torch.bfloat16).train()
    restored = optimizer_for(second)
    reader.load_model(second)
    reader.load_optimizer(restored)
    restore_rng(reader.materialize(reader.field("rng")), sampler)
    for left, right in zip(model.parameters(), second.parameters(), strict=True):
        assert left.dtype == right.dtype and torch.equal(left, right)
    assert optimizer.state_dict()["groups"] == restored.state_dict()["groups"]
    for name, state in optimizer.state.items():
        for key, value in state.items():
            other = restored.state[name][key]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
    # Continue both restored tensor states through an active then inactive view.
    for marker in (4, 5):
        states = []
        for actual, opt in ((model, optimizer), (second, restored)):
            value, _ = objective(actual, operation_context(actual), marker)
            value.backward()
            opt.step()
            opt.zero_grad()
            states.append({name: parameter.detach().clone() for name, parameter in actual.named_parameters()})
        assert all(torch.equal(value, states[1][name]) for name, value in states[0].items())
    settings["dtype"] = "bfloat16"
    settings["budget"].update(max_storage_bytes=512 * 1024**2, max_phase_storage_bytes=1024**3)
    settings["identity"] = canonical_hash({key: value for key, value in settings.items() if key != "identity"})
    run = Attempt(tmp_path / "export-owner", "generator", settings)
    data = SimpleNamespace(sha256="software-fixture", manifest=dict(template_sha256=canonical_hash(fixture_tokenizer().chat_template)))
    try:
        exported = _save_candidate(model, settings, data, run, EXPORT, 3, None, dict(fixture=True))
        loaded, tokenizer, manifest = load_export(exported["manifest"], "cpu")
        assert manifest["metadata"]["relation_module"] == SPEC
        assert loaded.relation_parser.tokenizer is tokenizer
        assert {parameter.dtype for parameter in loaded.relations.parameters()} == {torch.float32}
        for left, right in zip(model.parameters(), loaded.parameters(), strict=True):
            assert left.dtype == right.dtype and torch.equal(left, right)
        model.eval()
        ids = torch.tensor([[1, 5, 7]])
        with torch.no_grad():
            assert torch.equal(model(ids, ids.bool()).answer_states, loaded(ids, ids.bool()).answer_states)
    finally:
        run.meter.close()


def test_actual_qwen_graph_diagnostic_capture(block8_fixture, tmp_path):
    model, _ = fixture_model(block8_fixture["settings"])
    model.to(dtype=torch.bfloat16).eval()
    ids = torch.tensor([[1, 4, 7]])
    with torch.inference_mode(), physical_updates(model) as updates:
        result = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    assert len(updates) == 32 and len(result.cumulative_codes) == 16
    prediction, = result.relations
    assert prediction.addresses is None
    captured = prediction_tensors(prediction)
    assert captured["addresses"].shape == (0, 3)
    assert captured["reach_logits"].shape == (64, 3)
    assert captured["relation_logits"].shape == (64, 3, 6)
    path = tmp_path / "graph-diagnostic.pt"
    torch.save(captured, path)
    restored = torch.load(path, weights_only=True)
    assert all(torch.equal(value, restored[name]) for name, value in captured.items())
