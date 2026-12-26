"""Actual tiny-Qwen geometry, objective, normal exports and sharded continuation."""

from copy import deepcopy
from collections import Counter
import os
import random
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_supervision import select_parameters
from ncm_lab.block8.model import load_model
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.prefix_training import backbone_observation
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss, load_export
from ncm_lab.embedded.prefix_scan import specification
from ncm_lab.runtime.io import canonical_hash, implementation_hash
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.losses import chunked_ce
from ncm_lab.training.optimizer import TiledAdamW


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit actual tensor gate while the scientific GPU owner is idle")


def fixture_model(settings, route, width=384):
    settings = deepcopy(settings)
    settings["architecture"]["latent_width"] = width
    settings["training"]["shard_bytes"] = 4 * 1024**2
    model = load_model(settings)
    model.enable_prefix_scan(specification(route))
    return model, settings


def loss(model, answer=(8, 9, 2), criterion=None):
    fine = torch.zeros(1, 8, 384, requires_grad=True)
    scales = {str(level): [1.] * 384 for level in range(1, 32, 2)}
    value, metrics, counts = example_loss(model, [1, 4, 7], list(answer), fine, scales, Training(),
                                          native_criterion=criterion)
    return value, metrics, counts, fine


def optimizer_for(model):
    selected = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    names = [name for name in selected if name.startswith("prefix_scan.")]
    optimizer.groups[1]["names"] = [name for name in optimizer.groups[1]["names"] if name not in names]
    optimizer.groups.append(dict(name="prefix_scan", names=names, lr=3e-4))
    return optimizer


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_actual_one_traversal_geometry_zero_output_and_full_backbone_gradients(block8_fixture, route):
    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["latent_width"] = 384
    torch.manual_seed(1729)
    model = load_model(settings).eval()
    ids = torch.tensor([[1, 4, 7], [1, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    with torch.no_grad():
        baseline = model(ids, mask, return_aux=True)
        model.enable_prefix_scan(specification(route))
        current = model(ids, mask, return_aux=True)
    assert torch.equal(baseline.answer_states, current.answer_states)
    assert all(torch.equal(a, b) for a, b in zip(baseline.cumulative_codes, current.cumulative_codes, strict=True))
    assert baseline.trace == current.trace
    layers, normalized, source = [], [], []

    def layer_hook(index):
        def capture(_module, args, kwargs):
            hidden = args[0]
            attention = kwargs["attention_mask"]
            positions = kwargs["position_ids"]
            expected_slots = 4 if index <= 8 else model.architecture.resolutions[2 * (index - 8) - 1] if index < 24 else 8
            assert hidden.shape == (2, 3 + expected_slots, model.backbone.config.hidden_size)
            assert attention.shape == (2, 1, 3 + expected_slots, 3 + expected_slots)
            assert positions.shape == (2, 3 + expected_slots)
            assert torch.isneginf(attention[:, :, :3, 3:]).all()
            assert torch.isneginf(attention[1, :, 3:, 2]).all()
            assert (attention[:, :, 3:, 3:] == 0).all()
            layers.append(index)
        return capture

    hooks = [layer.register_forward_pre_hook(layer_hook(index), with_kwargs=True)
             for index, layer in enumerate(model.backbone.model.layers)]
    hooks.append(model.prefix_scan.register_forward_hook(lambda _m, _a, out: source.append(out.detach().clone())))
    hooks.append(model.backbone.model.norm.register_forward_pre_hook(lambda _m, args: normalized.append(args[0].detach().clone())))
    try:
        with torch.no_grad(), physical_updates(model) as updates:
            result = model(ids, mask, return_aux=True)
        assert layers == list(range(36)) and len(updates) == 32 and len(result.cumulative_codes) == 16
        assert torch.equal(source[0], normalized[0])
    finally:
        for hook in hooks:
            hook.remove()
    model.train()
    model.set_phase("full")
    with torch.no_grad():
        model.prefix_scan.O.normal_(std=.02, generator=torch.Generator().manual_seed(73))
    value, _, counts, target = loss(model)
    value.backward()
    assert len(counts) == 16 and target.grad is None
    assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in model.parameters())
    assert all(any(parameter.grad.count_nonzero() for parameter in layer.parameters()) for layer in model.backbone.model.layers)
    assert model.backbone.model.embed_tokens.weight.grad.count_nonzero()
    assert model.backbone.lm_head.weight.grad.count_nonzero()
    assert all(parameter.grad.count_nonzero() for parameter in model.prefix_scan.parameters())


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_actual_partial_labels_eos_and_prompt_only_inputs(block8_fixture, route):
    model, _ = fixture_model(block8_fixture["settings"], route)
    model.eval()
    observed, states = [], []
    hook = model.register_forward_pre_hook(lambda _m, args: observed.append(args[0].tolist()))
    after = model.register_forward_hook(lambda _m, _a, result: states.append(result.answer_states.detach().clone()))
    try:
        for length in range(1, 9):
            answer = [8] * (length - 1) + [2]

            def criterion(head, hidden, labels, valid):
                assert labels.tolist() == [answer + [-100] * (8 - length)]
                assert valid.tolist() == [[True] * length + [False] * (8 - length)]
                value = chunked_ce(head, hidden, labels, valid, 8)
                return value, value.new_zeros(()), {}

            with torch.no_grad():
                value, _, counts, target = loss(model, answer, criterion)
            assert value.isfinite() and len(counts) == 16 and target.grad is None
        assert observed == [[[1, 4, 7]]] * 8
        assert all(torch.equal(value, states[0]) for value in states)
    finally:
        hook.remove()
        after.remove()


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_actual_mixed_dtype_three_group_shards_and_exact_continuation(block8_fixture, tmp_path, route):
    model, _ = fixture_model(block8_fixture["settings"], route)
    model.to(dtype=torch.bfloat16).train()
    optimizer = optimizer_for(model)
    sampler = random.Random(73)

    def update(current, selected):
        selected.zero_grad()
        value, _, _, _ = loss(current)
        value.backward()
        assert all(parameter.grad is not None for parameter in selected.parameters.values())
        selected.step(selected.check_gradients())
        selected.zero_grad()
        return float(value.detach())

    update(model, optimizer)
    identity = canonical_hash(dict(route=route, fixture=True))
    payload = recovery_payload(model, optimizer, identity, dict(route=route), dict(step=1), sampler)
    saved = save_checkpoint(tmp_path / "recovery", payload, shard_bytes=4 * 1024**2)
    reader = CheckpointReader(saved["manifest"], identity=identity)
    other, _ = fixture_model(block8_fixture["settings"], route)
    other.to(dtype=torch.bfloat16).train()
    restored = optimizer_for(other)
    reader.load_model(other)
    reader.load_optimizer(restored)
    rng = reader.materialize(reader.field("rng"))
    restore_rng(rng, sampler)
    expected_loss = update(model, optimizer)
    restore_rng(rng, sampler)
    actual_loss = update(other, restored)
    assert actual_loss == expected_loss
    assert len(optimizer.parameters) == len(optimizer.state) == 262 and len(optimizer.groups) == 3
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters(), strict=True))
    assert {parameter.dtype for parameter in other.prefix_scan.parameters()} == {torch.float32}
    for name in optimizer.state:
        assert optimizer.state[name]["step"] == restored.state[name]["step"]
        assert torch.equal(optimizer.state[name]["exp_avg"], restored.state[name]["exp_avg"])
        assert torch.equal(optimizer.state[name]["exp_avg_sq"], restored.state[name]["exp_avg_sq"])
    with pytest.raises(ValueError):
        CheckpointReader(saved["manifest"], identity=canonical_hash(dict(route="different", fixture=True)))


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_actual_checkpointed_original_layer_replay_counts(block8_fixture, route):
    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = True
    model, _ = fixture_model(settings, route, width=8)
    model.train()
    used = Counter()
    run = SimpleNamespace(reserve=lambda key, count: used.update({key: count}))
    context = SimpleNamespace(model=model)
    with backbone_observation(run, context) as execution:
        for length in range(1, 9):
            context.prefix_execution_phase = "forward"
            targets = torch.zeros(1, 8, 8)
            scales = {str(level): [1.] * 8 for level in range(1, 32, 2)}
            objective, _, counts = example_loss(model, [1, 4, 7], [8] * (length - 1) + [2], targets,
                                                 scales, Training())
            assert len(counts) == 16
            context.prefix_execution_phase = "backward"
            (objective / 8).backward()
    assert execution == dict(forward=[16] * 36, backward=[16] * 36)
    assert used == dict(training_original_forward_layers=576, training_original_backward_replay_layers=576)
    assert not hasattr(context, "prefix_execution_phase")


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_actual_normal_export_reload_and_diagnostic_export_rejection(block8_fixture, tmp_path, route):
    from ncm_lab.block8.runtime import Attempt
    from ncm_lab.inference.export import fixture_tokenizer

    model, settings = fixture_model(block8_fixture["settings"], route, width=8)
    model.to(dtype=torch.bfloat16).eval()
    settings = dict(settings, implementation_sha256=implementation_hash(), dtype="bfloat16")
    settings["budget"].update(max_storage_bytes=512 * 1024**2, max_phase_storage_bytes=1024**3)
    settings["identity"] = canonical_hash({key: value for key, value in settings.items() if key != "identity"})
    tokenizer = fixture_tokenizer()
    data = SimpleNamespace(sha256="fixture", manifest=dict(template_sha256=canonical_hash(tokenizer.chat_template)))
    run = Attempt(tmp_path / "experiment", "generator", settings)
    try:
        exported = _save_candidate(model, settings, data, run, EXPORT, 1, None, dict(fixture=True))
        restored, _, manifest = load_export(exported["manifest"], "cpu")
        assert manifest["metadata"]["prefix_scan"] == specification(route)
        assert restored.prefix_scan.specification() == specification(route)
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters(), strict=True))
        ids = torch.tensor([[1, 4, 7]])
        with torch.inference_mode():
            assert torch.equal(model(ids, torch.ones_like(ids)).answer_states,
                               restored(ids, torch.ones_like(ids)).answer_states)
            with model.prefix_scan.diagnostic():
                with pytest.raises(ValueError, match="ordinary affine-prefix"):
                    _save_candidate(model, settings, data, run, EXPORT, 2, None, dict(fixture=True))
            with pytest.raises(ValueError, match="cached native"):
                model.forward_cached_context(ids, torch.ones_like(ids), None)
        from ncm_lab.block8.curriculum_training import model_fingerprint
        from ncm_lab.block8.structured_eval.execution import validate_generation
        from ncm_lab.block8.structured_eval.profiles import POLICY, RealBackend
        from ncm_lab.block8.structured_eval.runtime import write

        used = Counter()
        budget = SimpleNamespace(charge=lambda **work: used.update(work), check=lambda: None, durable=lambda: None,
                                 run=SimpleNamespace(reserve=lambda key, count: used.update({key: count})))
        profile = dict(id=route + "-native", mode="native", kind="adapted", export=exported,
                       settings=write(tmp_path / "settings.json", settings), prefix_scan=specification(route),
                       architecture=model.architecture.to_dict(), fingerprint=model_fingerprint(model))
        plan = dict(fixture=True, tokenizer=dict(eos_ids=[2], template_sha256=canonical_hash(tokenizer.chat_template),
                    vocab_sha256=canonical_hash(tokenizer.get_vocab())), max_context_tokens=96, inference_policy=POLICY)
        backend = RealBackend(profile, plan, budget, tensor_fixture=True)
        try:
            generated = backend.generate([1, 4, 7], 8)
            validate_generation(generated, profile, plan, 8, True)
            assert generated["backbone_calls"] == 1 and generated["hierarchy_updates"] == 32
            assert generated["prefix_scan_work"]["canvases"] == 1 and used["prefix_canvases"] == 1
            backend.profile = dict(profile, id=route + "-causal", mode="causal")
            causal = backend.generate([1, 4, 7], 8)
            validate_generation(causal, backend.profile, plan, 8, True)
            assert causal["hierarchy_updates"] == 0 and used["prefix_canvases"] == 1
        finally:
            backend.close()
    finally:
        run.meter.close()
