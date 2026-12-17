"""Actual software tensors for the proposed native position-loss intervention."""

from dataclasses import asdict

import pytest
import torch
from torch.nn import functional as F

from ncm_lab.block8.config import Training
from ncm_lab.block8.model import load_model
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.position_objective import (
    PositionTraining, content_weights, native_ce, position_example_loss,
)
from ncm_lab.block8.training import example_loss


@pytest.mark.parametrize("length", [1, 2, 4, 7, 8])
@pytest.mark.parametrize("terminal", [False, True])
def test_weights_preserve_each_view_content_eos_and_padding(length, terminal):
    labels = torch.full((1, 8), -100, dtype=torch.long)
    labels[0, :length] = 5
    if terminal:
        labels[0, length-1] = 2
    valid = labels.ne(-100)
    weights = content_weights(labels, valid, (2, 3), "linear_late")
    content = valid & labels.ne(2)
    assert torch.allclose(weights.sum(), torch.tensor(float(length)))
    assert torch.allclose(weights[content].sum(), content.sum().float())
    assert not weights[~valid].any() and not weights.requires_grad
    if terminal:
        assert weights[0, length-1] == 1
    if int(content.sum()) > 1:
        assert bool((weights[content][1:] > weights[content][:-1]).all())
    assert torch.equal(content_weights(labels, valid, (2, 3), "uniform"), valid.float())


def test_rejects_holes_interior_eos_duplicate_eos_and_missing_policy():
    for answer in ([2, 5], [2, 2]):
        labels = torch.tensor([list(answer)+[-100]*6])
        with pytest.raises(ValueError, match="genuine EOS"):
            content_weights(labels, labels.ne(-100), (2,), "linear_late")
    labels = torch.tensor([[5, -100, 5, -100, -100, -100, -100, -100]])
    with pytest.raises(ValueError, match="right-padded"):
        content_weights(labels, labels.ne(-100), (2,), "linear_late")
    for eos in ((), (2, 2), [2], (True,)):
        with pytest.raises(ValueError, match="EOS"):
            PositionTraining(eos_ids=eos)
    with pytest.raises(ValueError, match="weighting"):
        PositionTraining(eos_ids=(2,), slot_weighting="unreviewed")


@pytest.mark.parametrize("mode", ["uniform", "linear_late"])
@pytest.mark.parametrize("length", [1, 5, 8])
def test_chunked_value_gradient_and_unweighted_observation(mode, length):
    torch.manual_seed(4)
    states = torch.randn(1, 8, 6, requires_grad=True)
    head = torch.nn.Linear(6, 13, bias=False)
    labels = torch.full((1, 8), -100, dtype=torch.long)
    labels[0, :length] = torch.tensor(([5, 6, 7, 8, 9, 10, 11][:length-1])+[2])
    valid = labels.ne(-100)
    loss, observed = native_ce(head, states, labels, valid, 2, eos_ids=(2,), mode=mode)
    errors = F.cross_entropy(head(states[valid]).float(), labels[valid], reduction="none")
    expected = (errors*content_weights(labels, valid, (2,), mode)[valid]).mean()
    assert torch.allclose(loss, expected, atol=1e-6)
    assert torch.allclose(observed, errors.mean(), atol=1e-6) and not observed.requires_grad
    actual_gradients = torch.autograd.grad(loss, (states, head.weight), retain_graph=True)
    expected_gradients = torch.autograd.grad(expected, (states, head.weight))
    for actual, desired in zip(actual_gradients, expected_gradients):
        assert torch.allclose(actual, desired, atol=1e-6)
    assert not actual_gradients[0][~valid].any()


@pytest.mark.parametrize("mode", ["uniform", "linear_late"])
def test_real_full_hierarchy_gradients_and_prompt_only_boundary(block8_fixture, mode, monkeypatch):
    torch.manual_seed(12)
    model = load_model(block8_fixture["settings"])
    model.train()
    target = torch.randn(1, 8, model.architecture.latent_width, requires_grad=True)
    scales = {str(i): 1. for i in range(1, 32, 2)}
    options = PositionTraining(eos_ids=(2,), slot_weighting=mode, head_chunk=2)
    seen = []
    forward = model.forward

    def guarded(*args, **kwargs):
        assert len(args) == 2 and set(kwargs) == {"return_aux"}
        assert args[0].tolist() == [[1, 4, 5]] and args[1].dtype == torch.bool
        seen.append(True)
        result = forward(*args, **kwargs)
        assert result.answer_states.shape[:2] == (1, 8)
        return result

    monkeypatch.setattr(model, "forward", guarded)
    with physical_updates(model) as updates:
        loss, components, counts = position_example_loss(
            model, [1, 4, 5], [6, 7, 8, 2], target, scales, options
        )
    loss.backward()
    assert len(seen) == 1 and len(updates) == 32 and len(counts) == 16
    assert target.grad is None and components["native_uniform_ce"].requires_grad is False
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.backbone.parameters())
    assert model.gates.grad.numel() == 32 and bool(model.gates.grad.isfinite().all())
    assert bool((model.gates.grad != 0).all())
    assert options.auxiliary_weight == .1 and options.ar_weight == .1


def test_uniform_hook_preserves_old_full_objective_and_all_parameter_gradients(block8_fixture):
    torch.manual_seed(9)
    model = load_model(block8_fixture["settings"])
    target = torch.randn(1, 8, model.architecture.latent_width)
    scales = {str(i): 1. for i in range(1, 32, 2)}
    options = PositionTraining(eos_ids=(2,), head_chunk=2)
    ordinary = Training(**{k: v for k, v in asdict(options).items() if k not in ("eos_ids", "slot_weighting")})
    baseline, _, counts = example_loss(model, [1, 4, 5], [6, 7, 2], target, scales, ordinary)
    parameters = tuple(model.parameters())
    original_gradients = torch.autograd.grad(baseline, parameters)
    proposed, components, proposed_counts = position_example_loss(
        model, [1, 4, 5], [6, 7, 2], target, scales, options
    )
    proposed_gradients = torch.autograd.grad(proposed, parameters)
    assert torch.equal(baseline, proposed) and counts == proposed_counts
    assert torch.equal(components["native_uniform_ce"], components["text_ce"])
    for previous, current in zip(original_gradients, proposed_gradients):
        assert torch.equal(previous, current)
