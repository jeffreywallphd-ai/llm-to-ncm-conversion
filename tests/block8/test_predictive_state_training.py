"""Exercise reference isolation and actual native backpropagation for state losses."""

from copy import deepcopy
import os

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.model import load_model
from ncm_lab.block8.predictive_state_targets import normalize
from ncm_lab.block8.predictive_state_training import criterion, gradient_probe
from ncm_lab.block8.training import example_loss
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.embedded.slot_queries import specification
from ncm_lab.training.losses import chunked_ce


def base(head, states, labels, valid):
    value = chunked_ce(head, states, labels, valid, 8)
    return value, value.new_zeros(()), {}


def targets(count, width):
    raw = ((torch.arange(count*width).reshape(count, width) % 13)-6).to(torch.bfloat16)
    mean, scale = torch.zeros(width), torch.ones(width)
    means = normalize(raw, mean, scale).mean(0, keepdim=True).expand(count, -1).clone()
    return raw, means, mean, scale


@pytest.mark.parametrize("length", range(1, 9))
def test_true_support_eos_and_zero_coefficient_exact_loss_and_gradient(length):
    head = torch.nn.Linear(8, 19, bias=False).requires_grad_(False)
    states = torch.arange(64).reshape(1, 8, 8).float().div(63).requires_grad_()
    labels = torch.full((1, 8), -100, dtype=torch.long)
    labels[0, :length] = torch.tensor([8]*(length-1)+[2])
    valid = labels.ne(-100)
    expected = base(head, states, labels, valid)[0]
    expected_gradient, = torch.autograd.grad(expected, states, retain_graph=True)
    for role in ("trajavg", "trajctx"):
        text, extra, observed = criterion(base, *targets(length, 8), role, 0.)(head, states, labels, valid)
        actual = text+extra
        actual_gradient, = torch.autograd.grad(actual, states, retain_graph=True)
        assert torch.equal(actual, expected) and torch.equal(actual_gradient, expected_gradient)
        assert observed["predictive_applied_loss"] == 0
        assert actual_gradient[0, length:].count_nonzero() == 0


def test_context_and_mean_have_different_gradients_without_mutating_frozen_targets():
    head = torch.nn.Linear(8, 19, bias=False).requires_grad_(False)
    states = torch.arange(64).reshape(1, 8, 8).float().div(63).requires_grad_()
    labels = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 2]])
    frozen = targets(8, 8)
    before = [value.clone() for value in frozen]
    gradients = []
    for role in ("trajavg", "trajctx"):
        text, extra, _ = criterion(base, *frozen, role, 1.)(head, states, labels, labels.ne(-100))
        gradients.append(torch.autograd.grad(text+extra, states, retain_graph=True)[0])
    assert not torch.equal(*gradients)
    assert all(torch.equal(a, b) for a, b in zip(frozen, before, strict=True))
    assert all(value.grad is None for value in frozen)


def test_gradient_interface_probe_leaves_model_parameter_gradients_untouched():
    head = torch.nn.Linear(8, 19, bias=False)
    states = torch.arange(64).reshape(1, 8, 8).float().div(63).requires_grad_()
    labels = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 2]])
    observed = []

    def record(actual, text, contextual, average, _measurements):
        observed.append(gradient_probe(actual, text, contextual, average))

    text, extra, _ = criterion(base, *targets(8, 8), "trajctx", 1., record=record)(
        head, states, labels, labels.ne(-100))
    assert head.weight.grad is None and states.grad is None
    assert observed[0]["interface"] == "post_final_norm_pre_head"
    assert observed[0]["ce_norm"] > 0
    assert observed[0]["context"]["norm"] > 0 and observed[0]["average"]["norm"] > 0
    (text+extra).backward()
    assert head.weight.grad is not None and states.grad is not None


@pytest.mark.parametrize("checkpointing", [False, True])
def test_actual_36_layer_native_api_is_reference_independent_and_all_taps_remain(block8_fixture, checkpointing):
    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = checkpointing
    torch.manual_seed(761)
    model = load_model(settings).train()
    prompt = torch.tensor([[1, 4, 7]])
    with torch.no_grad():
        before = model(prompt, prompt.bool(), return_aux=True)
    width, latent = model.backbone.config.hidden_size, model.architecture.latent_width
    fine = torch.zeros(1, 8, latent, requires_grad=True)
    scales = {str(level): [1.]*latent for level in range(1, 32, 2)}
    loss, _, counts = example_loss(model, prompt[0].tolist(), [8, 9, 2], fine, scales, Training(),
        native_criterion=criterion(base, *targets(3, width), "trajctx", 1.))
    loss.backward()
    assert len(counts) == 16 and fine.grad is None
    assert all(model.backbone.model.layers[index].self_attn.v_proj.weight.grad is not None
               for index in range(36))
    assert all(bool(torch.isfinite(value.grad).all()) for value in model.parameters() if value.grad is not None)
    with torch.no_grad():
        after = model(prompt, prompt.bool(), return_aux=True)
    assert torch.equal(before.answer_states, after.answer_states)
    assert before.trace == after.trace and len(after.trace) == 36
    assert len(after.cumulative_codes) == 16


def test_target_join_rejects_interior_support_holes_and_wrong_row_count():
    head = torch.nn.Linear(8, 19, bias=False).requires_grad_(False)
    states = torch.zeros(1, 8, 8, requires_grad=True)
    labels = torch.tensor([[8, -100, 2, -100, -100, -100, -100, -100]])
    with pytest.raises(ValueError, match="true supported"):
        criterion(base, *targets(2, 8), "trajctx", 1.)(head, states, labels, labels.ne(-100))


@pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1", reason="Explicit full hierarchy tensor gate")
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("role", ["trajavg", "trajctx"])
@pytest.mark.parametrize("length", [1, 3, 8])
def test_live_loss_preserves_dense_eight_rows_all_32_updates_and_16_losses(
        block8_fixture, checkpointing, role, length):
    from test_spatial_state_tensors import fixture_model

    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = checkpointing
    torch.manual_seed(769)
    model, _ = fixture_model(settings)
    model.enable_slot_queries(specification("late", 8))
    model.train()
    teacher = targets(length, 8)
    fine = torch.zeros(1, 8, 384, requires_grad=True)
    scales = {str(level): [1.]*384 for level in range(1, 32, 2)}
    observed = []
    handle = model.register_forward_hook(lambda _module, _args, value: observed.append(value))
    try:
        with physical_updates(model) as updates:
            value, _, counts = example_loss(model, [1, 4, 7], [8]*(length-1)+[2], fine, scales, Training(),
                native_criterion=criterion(base, *teacher, role, 1.))
        value.backward()
    finally:
        handle.remove()
    assert len(observed) == 1 and len(updates) == 32 and len(counts) == 16
    assert [row["answer_positions"] for row in observed[0].trace] == [8]*36
    assert observed[0].answer_states.shape == (1, 8, 8)
    assert len(observed[0].cumulative_codes) == 16
    assert model.slot_queries.offsets.grad is not None and bool(torch.isfinite(model.slot_queries.offsets.grad).all())
    assert all(model.backbone.model.layers[index].self_attn.v_proj.weight.grad is not None
               for index in range(36))
    assert fine.grad is None and all(item.grad is None for item in teacher)
