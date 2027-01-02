"""Actual Qwen geometry, gradient, export and recovery checks for child queries."""

from copy import deepcopy
from collections import Counter
from dataclasses import replace
import os
import random
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.interface_supervision import select_parameters
from ncm_lab.block8.runtime import Attempt
from ncm_lab.block8.training import EXPORT, _save_candidate, load_export
from ncm_lab.config.architecture import BLOCK8_RESOLUTIONS
from ncm_lab.embedded.early_separation import require_unintervened
from ncm_lab.embedded.slot_queries import specification
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW
from test_spatial_state_tensors import fixture_model, loss


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit actual tensor and recovery gate")


def objective(model, ids, mask):
    result = model(ids, mask, return_aux=True)
    labels = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 2]], device=ids.device).expand(ids.shape[0], -1)
    logits = model.backbone.lm_head(result.answer_states)
    ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
    return ce+.1*sum(value.square().mean() for value in result.cumulative_codes)/16, result


@pytest.mark.parametrize("phase", ["backward", None])
def test_placement_after_calibration_backward_uses_forward_work_and_restores_phase(block8_fixture, phase):
    from ncm_lab.block8.slot_query_diagnostics import placement_proof

    model, _ = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification("late", model.backbone.config.hidden_size))
    context = SimpleNamespace(model=model, arm="slotlate", records={
        "placement": dict(id="placement", prompt_ids=[1, 4, 7], answer_ids=[8]*8+[2])})
    if phase is not None:
        context.prefix_execution_phase = phase
    plan = dict(slot_queries=dict(models=dict(slotlate=model.slot_queries.specification())),
        spatial_state=dict(models=dict(slotlate=model.spatial_state.specification())))
    charged = Counter()
    run = SimpleNamespace(plan=plan, reserve=lambda key, amount: charged.update({key: amount}),
        charge=lambda **_amounts: None, meter=SimpleNamespace(check=lambda: None))
    draws = [dict(id="placement", start=0, length=8,
        record_sha256=canonical_hash(context.records["placement"]))]*8
    proof = placement_proof(run, context, draws)
    assert proof["status"] == "passed" and len(proof["views"]) == 8
    assert charged["native_canvases"] == 16
    assert charged["native_original_layers"] == 16*36
    assert charged["native_answer_row_layers"] == 16*288
    assert charged["native_hierarchy_updates"] == 16*32
    assert charged["native_backward_original_layers"] == 0
    assert not model.slot_queries.offsets.count_nonzero()
    assert getattr(context, "prefix_execution_phase", None) == phase
    assert ("prefix_execution_phase" in vars(context)) == (phase is not None)
    assert model.native_work_observer is None and model.geometry_observer is None


def test_failed_placement_restores_stale_phase_offsets_and_observers(block8_fixture, monkeypatch):
    from ncm_lab.block8.slot_query_diagnostics import placement_proof

    model, _ = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification("late", model.backbone.config.hidden_size))
    context = SimpleNamespace(model=model, arm="slotlate", prefix_execution_phase="backward",
        records={"placement": dict(id="placement", prompt_ids=[1, 4, 7], answer_ids=[8]*8+[2])})
    plan = dict(slot_queries=dict(models=dict(slotlate=model.slot_queries.specification())),
        spatial_state=dict(models=dict(slotlate=model.spatial_state.specification())))
    run = SimpleNamespace(plan=plan, reserve=lambda *_amounts: None, charge=lambda **_amounts: None,
        meter=SimpleNamespace(check=lambda: None))

    def interrupted(*_args, **_kwargs):
        raise RuntimeError("placement fixture interruption")

    monkeypatch.setattr(model.backbone.model.layers[0], "forward", interrupted)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        placement_proof(run, context, [dict(id="placement", start=0, length=8,
            record_sha256=canonical_hash(context.records["placement"]))]*8)
    assert context.prefix_execution_phase == "backward"
    assert not model.slot_queries.offsets.count_nonzero()
    assert model.native_work_observer is None and model.geometry_observer is None


@pytest.mark.parametrize("mode", ["early", "late"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_actual_fp64_zero_map_full_gradients_and_all_native_shapes(block8_fixture, mode, checkpointing, monkeypatch):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    # Qualify the exact-arithmetic construction in FP64. Qwen's production
    # RMS and eager softmax explicitly accumulate in FP32 even after .double().
    # Deployment arithmetic has a separate full-size BF16 numerical gate.
    original_softmax = torch.nn.functional.softmax
    original_norm = Qwen3RMSNorm.forward

    def precise_softmax(value, dim=None, _stacklevel=3, dtype=None):
        if value.dtype == torch.float64:
            dtype = torch.float64
        return original_softmax(value, dim=dim, _stacklevel=_stacklevel, dtype=dtype)

    def precise_norm(module, value):
        if value.dtype == torch.float64:
            return module.weight*value*torch.rsqrt(value.square().mean(-1, keepdim=True)+module.variance_epsilon)
        return original_norm(module, value)

    monkeypatch.setattr(torch.nn.functional, "softmax", precise_softmax)
    monkeypatch.setattr(Qwen3RMSNorm, "forward", precise_norm)
    baseline, _ = fixture_model(block8_fixture["settings"], extension=False)
    baseline.architecture = replace(baseline.architecture, activation_checkpointing=checkpointing)
    baseline.double().train()
    dense = deepcopy(baseline)
    dense.enable_slot_queries(specification(mode, dense.backbone.config.hidden_size))
    ids = torch.tensor([[1, 4, 7], [1, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    before = torch.get_rng_state().clone()
    expected_loss, expected = objective(baseline, ids, mask)
    expected_loss.backward()
    torch.set_rng_state(before)
    updates = []
    dense.diagnostic_observer = lambda level, slots, *args: updates.append((level, slots))
    actual_loss, actual = objective(dense, ids, mask)
    actual_loss.backward()
    assert torch.allclose(actual.answer_states, expected.answer_states, atol=1e-9, rtol=1e-8)
    assert torch.allclose(actual_loss, expected_loss, atol=1e-9, rtol=1e-8)
    assert [row["answer_positions"] for row in actual.trace] == [8]*36
    assert updates == list(enumerate(BLOCK8_RESOLUTIONS))
    assert [value.shape[1] for value in actual.cumulative_codes] == list(BLOCK8_RESOLUTIONS[1::2])
    for left, right in zip(actual.cumulative_codes, expected.cumulative_codes, strict=True):
        assert torch.allclose(left, right, atol=1e-9, rtol=1e-8)
    for name, original in baseline.named_parameters():
        current = dict(dense.named_parameters())[name]
        assert (original.grad is None) == (current.grad is None), name
        if original.grad is not None:
            difference = (original.grad-current.grad).abs()
            assert torch.allclose(original.grad, current.grad, atol=1e-9, rtol=1e-8), (
                name, float(difference.max()), float(original.grad.abs().max()))
    assert dense.slot_queries.offsets.grad is not None
    assert dense.slot_queries.offsets.grad.abs().sum() > 0


def test_actual_dense_roles_match_at_zero_and_nonzero_ports_have_correct_ownership(block8_fixture):
    baseline, _ = fixture_model(block8_fixture["settings"], extension=False)
    early, late = deepcopy(baseline), deepcopy(baseline)
    for model, mode in ((early, "early"), (late, "late")):
        model.enable_slot_queries(specification(mode, model.backbone.config.hidden_size))
        model.eval().requires_grad_(False)
    ids = torch.tensor([[1, 4, 7]])
    with torch.inference_mode():
        original = early(ids, ids.bool(), return_aux=True)
        other = late(ids, ids.bool(), return_aux=True)
        assert torch.equal(original.answer_states, other.answer_states)
        assert all(torch.equal(a, b) for a, b in zip(original.cumulative_codes, other.cumulative_codes, strict=True))
        width = early.backbone.config.hidden_size
        offsets = .01*((torch.arange(4)[:, None]+torch.arange(width)[None, :]) % 7-3)
        early.slot_queries.offsets.copy_(offsets)
        late.slot_queries.offsets.copy_(offsets)
        events = []
        with early.slot_queries.observation(events.append):
            changed = early(ids, ids.bool())
        assert [(event["site"], event["gate"]) for event in events] == [("entry", 1), ("late", 0)]
        assert not torch.equal(changed.answer_states, original.answer_states)
        with early.slot_queries.diagnostic("crossover"):
            assert torch.equal(early(ids, ids.bool()).answer_states, late(ids, ids.bool()).answer_states)
            with pytest.raises(ValueError, match="diagnostic slot"):
                require_unintervened(early)
        with early.slot_queries.diagnostic("zero"):
            assert torch.equal(early(ids, ids.bool()).answer_states, original.answer_states)
        with early.slot_queries.diagnostic("folded"):
            folded = early(ids, ids.bool())
            assert [row["answer_positions"] for row in folded.trace] == [4]*12+[5]*4+[6]*4+[7]*3+[8]*13
        assert not early.slot_queries.diagnostic_active


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 6, 7, 8])
def test_actual_all_supported_lengths_keep_teacher_targets_detached(block8_fixture, length):
    model, _ = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification("early", model.backbone.config.hidden_size))
    model.train()
    value, metrics = loss(model, length=length)
    value.backward()
    assert torch.isfinite(value) and metrics["text_ce"] > 0
    assert model.slot_queries.offsets.grad is not None
    assert model.spatial_state.transition.grad is None and model.spatial_state.address.grad is None
    assert all(parameter.grad is not None for name, parameter in model.named_parameters()
               if parameter.requires_grad and name != "backbone.lm_head.weight")


def test_actual_bf16_sharded_continuation_and_normal_slot_export(block8_fixture, tmp_path):
    model, settings = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification("late", model.backbone.config.hidden_size))
    model.to(dtype=torch.bfloat16).train()
    selected = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    sampler = random.Random(19)
    def update(current, opt):
        current.train()
        value, _ = loss(current)
        value.backward()
        opt.step()
        opt.zero_grad()
        return float(value.detach())
    update(model, optimizer)
    saved = save_checkpoint(tmp_path/"recovery", recovery_payload(model, optimizer, "slot-fixture", {}, dict(step=1), sampler),
                            shard_bytes=4*1024**2)
    other, _ = fixture_model(block8_fixture["settings"])
    other.enable_slot_queries(specification("late", other.backbone.config.hidden_size))
    other.to(dtype=torch.bfloat16).train()
    restored = TiledAdamW(select_parameters(other, "joint_copy").items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    reader = CheckpointReader(saved["manifest"], identity="slot-fixture")
    reader.load_model(other)
    reader.load_optimizer(restored)
    rng = reader.materialize(reader.field("rng"))
    restore_rng(rng, sampler)
    expected = update(model, optimizer)
    restore_rng(rng, sampler)
    assert update(other, restored) == expected
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters(), strict=True))
    assert model.slot_queries.offsets.dtype == torch.float32
    assert optimizer.rounding_draws == restored.rounding_draws
    settings["dtype"] = "bfloat16"
    settings["budget"].update(max_storage_bytes=512*1024**2, max_phase_storage_bytes=1024**3)
    settings["identity"] = canonical_hash({key: value for key, value in settings.items() if key != "identity"})
    run = Attempt(tmp_path/"export-owner", "generator", settings)
    data = SimpleNamespace(sha256="software-fixture", manifest=dict(template_sha256=canonical_hash(fixture_tokenizer().chat_template)))
    try:
        exported = _save_candidate(model, settings, data, run, EXPORT, 2, None, dict(fixture=True))
        loaded, _, manifest = load_export(exported["manifest"], "cpu")
        assert manifest["metadata"]["slot_queries"] == model.slot_queries.specification()
        assert loaded.slot_queries.specification() == model.slot_queries.specification()
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), loaded.parameters(), strict=True))
        model.eval()
        ids = torch.tensor([[1, 5, 7]])
        with torch.no_grad():
            assert torch.equal(model(ids, ids.bool()).answer_states, loaded(ids, ids.bool()).answer_states)
    finally:
        run.meter.close()


@pytest.mark.parametrize("mode", ["early", "late"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_actual_slot_work_and_independent_geometry_observers(block8_fixture, mode, checkpointing):
    from ncm_lab.block8.separation_geometry import observed as geometry_observed
    from ncm_lab.block8.slot_query_work import observed

    model, _ = fixture_model(block8_fixture["settings"])
    model.architecture = replace(model.architecture, activation_checkpointing=checkpointing)
    model.enable_slot_queries(specification(mode, model.backbone.config.hidden_size))
    model.train()
    charges = Counter()
    def reserve(key, amount):
        assert type(amount) is int and amount >= 0
        charges[key] += amount
    run = SimpleNamespace(reserve=reserve, plan=dict(
        spatial_state=dict(models={mode: model.spatial_state.specification()}),
        slot_queries=dict(models={mode: model.slot_queries.specification()})))
    context = SimpleNamespace(model=model, arm=mode, prefix_execution_phase="forward")
    ids = torch.tensor([[1, 4, 7]])
    with geometry_observed(model, run) as geometry, observed(run, context, expected_views=1) as work:
        value, _ = objective(model, ids, ids.bool())
        context.prefix_execution_phase = "backward"
        value.backward()
    assert len(geometry) == 1 and geometry[0]["answer_row_layers"] == 288
    assert geometry[0]["compact_cells"] == 184 and len(geometry[0]["updates"]) == 32
    assert charges["native_answer_row_layers"] == 288
    assert charges["native_backward_answer_row_layers"] == 288*int(checkpointing)
    assert charges["slot_port_calls"] == charges["slot_port_gradient_calls"] == 2
    assert len(work["slot_queries"]["ports"]) == 2
    assert model.native_work_observer is model.geometry_observer is model.diagnostic_observer is None
    assert model.spatial_state.observer is None


@pytest.mark.parametrize("mode", ["early", "late"])
def test_actual_nonzero_placement_proof_and_callback_cleanup(block8_fixture, mode):
    from ncm_lab.block8.slot_query_diagnostics import placement_proof

    model, _ = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification(mode, model.backbone.config.hidden_size))
    rows = [dict(id=str(index), prompt_ids=[1, 4 if index % 2 else 5, 7], answer_ids=[8, 2])
            for index in range(8)]
    draws = [dict(id=row["id"], record_sha256=canonical_hash(row), start=0, length=2) for row in rows]
    charges = Counter()
    def reserve(key, amount):
        charges[key] += amount
    run = SimpleNamespace(reserve=reserve, charge=lambda **work: None,
        meter=SimpleNamespace(check=lambda: None), plan=dict(
            spatial_state=dict(models={mode: model.spatial_state.specification()}),
            slot_queries=dict(models={mode: model.slot_queries.specification()})))
    context = SimpleNamespace(model=model, arm=mode, records={row["id"]: row for row in rows})
    proof = placement_proof(run, context, draws)
    assert proof["status"] == "passed" and len(proof["views"]) == 8
    assert charges["calibration_native_calls"] == 16
    assert model.slot_queries.offsets.count_nonzero() == 0
    assert model.native_work_observer is model.geometry_observer is model.diagnostic_observer is None
    assert model.spatial_state.observer is None


def test_selected_twelve_layer_parameters_and_four_optimizer_groups(block8_fixture):
    from ncm_lab.block8.slot_query_training import optimizer_group, select, selected_names
    from ncm_lab.block8.spatial_state_training import optimizer_group as spatial_group

    model, _ = fixture_model(block8_fixture["settings"])
    model.enable_slot_queries(specification("early", model.backbone.config.hidden_size))
    active = select_parameters(model, "joint_copy")
    names = selected_names(model)
    expected = {name: value for name, value in active.items() if name in names}
    inventory = dict(joint_names=names, joint_parameters=sum(value.numel() for value in expected.values()),
                     fp32_selected_parameters=sum(value.numel() for value in expected.values()
                                                  if value.dtype == torch.float32))
    selected = select(model, active, inventory)
    assert len(selected) == 205
    assert model.backbone.model.layers[4].self_attn.q_proj.weight.requires_grad is False
    assert model.backbone.model.layers[16].self_attn.q_proj.weight.requires_grad is True
    assert model.spatial_state.transition.requires_grad is False
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    spatial_group(model, optimizer)
    optimizer_group(model, optimizer)
    assert [group["name"] for group in optimizer.groups][-2:] == ["spatial_state", "slot_queries"]
    assert optimizer.groups[-1]["names"] == ["slot_queries.offsets"]
    assert [group["lr"] for group in optimizer.groups] == [2e-6, 2e-5, .003, .003]
    assert set(name for group in optimizer.groups for name in group["names"]) == set(selected)
