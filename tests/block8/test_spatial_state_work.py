"""Actual projection work and inference trace capture on tiny Qwen fixtures."""

from collections import Counter
import os
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.spatial_state_work import observed
from ncm_lab.block8.short_goal_work import observed as original_observed
from test_spatial_state_tensors import fixture_model, loss


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit tensor gate while the scientific GPU owner is idle")


def context_for(model):
    used = Counter()
    spec = model.spatial_state.specification()
    run = SimpleNamespace(plan=dict(spatial_state=dict(models={spec["read"]: spec})),
                          reserve=lambda key, count: used.update({key: count}))
    context = SimpleNamespace(model=model, arm=spec["read"], prefix_execution_phase="forward")
    return run, context, used


@pytest.mark.parametrize("replay", [False, True])
def test_state_work_records_every_native_projection_and_gradient(block8_fixture, replay):
    settings = block8_fixture["settings"]
    settings["architecture"]["activation_checkpointing"] = replay
    model, _ = fixture_model(settings)
    model.train()
    run, context, used = context_for(model)
    with observed(run, context, expected_views=1) as work:
        value, _ = loss(model)
        context.prefix_execution_phase = "backward"
        value.backward()
    state = work["spatial_state"]
    assert work["actual"]["canvases"] == 1
    assert work["packets"][0]["backward"] == [int(replay)]*36
    assert state["actual"]["processor_calls"] == 1
    assert used["state_node_rounds"] == 70*3 and used["state_dense_incidence_terms"] == 70*3*3
    assert used["state_projection_products"] == used["state_projection_gradient_products"] == 8*7*384
    assert used["state_projection_calls"] == used["state_projection_gradient_calls"] == 1
    assert state["observations"][0]["fp32_state_projection_norm"] == 0
    assert model.spatial_state.projection.grad.count_nonzero()
    assert model.spatial_state.observer is None and model.diagnostic_observer is None


def test_frozen_inference_records_actual_rounds_first_hits_and_all_used_rows(block8_fixture):
    model, _ = fixture_model(block8_fixture["settings"])
    model.requires_grad_(False).eval()
    run, context, used = context_for(model)
    context.arm = "spatial-native"
    with torch.inference_mode(), observed(run, context, expected_views=2, backward=False) as work:
        for marker in (4, 5):
            ids = torch.tensor([[1, marker, 7]])
            model(ids, torch.ones_like(ids, dtype=torch.bool))
    assert used["state_projection_calls"] == used["state_processor_calls"] == 2
    assert used["state_projection_gradient_calls"] == 0
    first, second = work["spatial_state"]["observations"]
    active, = first["reads"]
    inactive, = second["reads"]
    assert active["first_hits"] == [[0, 1, 71]]
    assert len(active["round_state_bitsets"]) == 70
    assert active["round_state_bitsets"] == [[3]]*70
    assert active["states_bitsets"] == [3]
    assert active["used_read"] == [[0.]*5+[1., 0.]]*8
    assert inactive["kind"] == "other" and inactive["used_read"] == [[0.]*7]*8
    assert second["fp32_state_projection_norm"] == 0


def test_original_observer_rejects_unregistered_state_and_cleanup_is_exact(block8_fixture):
    model, _ = fixture_model(block8_fixture["settings"])
    run, context, _ = context_for(model)
    with pytest.raises(ValueError, match="isolated"):
        with original_observed(run, context):
            pass
    hooks = (dict(model._forward_hooks), dict(model._forward_pre_hooks))
    with pytest.raises(RuntimeError, match="injected"):
        with observed(run, context):
            raise RuntimeError("injected")
    assert hooks == (dict(model._forward_hooks), dict(model._forward_pre_hooks))
    assert model.spatial_state.observer is None and model.diagnostic_observer is None


@pytest.mark.parametrize("read", ["interpolation", "spatial"])
@pytest.mark.parametrize("marker", [4, 5])
def test_real_generation_preserves_state_observations_and_all_native_outputs(block8_fixture, read, marker):
    from ncm_lab.block8.coverage_scaling_inference import generate_committing
    from ncm_lab.block8.structured_eval.profiles import RealBackend

    model, _ = fixture_model(block8_fixture["settings"], read=read)
    model.to(dtype=torch.bfloat16).requires_grad_(False).eval()
    with torch.no_grad():
        model.spatial_state.projection.fill_(.03)
    run, _, used = context_for(model)
    profile = dict(id=read + "-native", mode="native")
    plan = dict(short_goal={}, spatial_state=run.plan["spatial_state"], max_context_tokens=64)
    backend = RealBackend.__new__(RealBackend)
    backend.model, backend.torch, backend.fixture = model, torch, True
    backend.profile, backend.plan = profile, plan
    backend.eos, backend.blocked = [2], []
    backend.budget = SimpleNamespace(run=run, charge=lambda **work: used.update(work), check=lambda: None)
    states = []

    def select_tokens(_module, _args, output):
        logits = torch.full_like(output, -100)
        logits[..., 8] = 100
        return logits

    hooks = [model.backbone.lm_head.register_forward_hook(select_tokens),
             model.register_forward_hook(lambda _module, _args, output: states.append(output.answer_states.clone()))]
    try:
        expected = generate_committing(model, [1, marker, 7], dict(max_new_tokens=16, max_blocks=2), [2],
                                       commit_tokens=8, max_context_tokens=64)
        generated = backend.generate([1, marker, 7], 16)
    finally:
        for hook in hooks:
            hook.remove()
    assert generated["token_ids"] == expected["token_ids"] == [8] * 16
    assert len(states) == 4 and all(torch.equal(a, b) for a, b in zip(states[:2], states[2:], strict=True))
    assert generated["hierarchy_updates"] == 64 and generated["backbone_calls"] == 2
    assert generated["original_native_work"]["canvases"] == 2
    state = generated["spatial_state_work"]
    assert state["actual"]["projection_calls"] == state["actual"]["processor_calls"] == 2
    assert state["actual"].get("projection_gradient_calls", 0) == 0
    assert state["actual"]["observation_elements"] == 2 * (4 * 8 * 384 + 8 * 8)
    assert len(state["observations"]) == 2 and all(len(packet["reads"]) == 1 for packet in state["observations"])
    assert all((packet["fp32_state_projection_norm"] > 0) == (marker == 4) for packet in state["observations"])
    assert model.spatial_state.observer is None and model.diagnostic_observer is None
    assert model.native_work_observer is None and model.geometry_observer is None
