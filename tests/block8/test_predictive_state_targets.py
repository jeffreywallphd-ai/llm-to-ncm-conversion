"""Analytical checks for training-only predictive supervision and its control."""

from itertools import permutations

import pytest
import torch

from ncm_lab.block8.predictive_state_targets import (
    alignment_losses,
    channel_statistics,
    group_key,
    normalize,
    prototype_means,
    state_losses,
)


def raw_rows():
    return torch.tensor([[1., 3., 5.], [2., 1., 4.], [5., 2., 1.],
                         [4., 6., 2.], [1., 3., 5.]], dtype=torch.bfloat16)


def test_statistics_and_prototypes_use_reloaded_rows_and_occurrence_weights():
    rows = raw_rows()
    mean, scale = channel_statistics([rows[:2], rows[2:]], len(rows), rows.shape[1])
    expected = rows.double()
    variance = expected.var(dim=0, correction=0)
    torch.testing.assert_close(mean, expected.mean(dim=0).float(), rtol=0, atol=0)
    torch.testing.assert_close(scale, variance.sqrt().float(), rtol=0, atol=0)
    keys = [group_key("move_copy", slot, 8) for slot in (0, 1, 0, 1, 0)]
    roots = ["a", "a", "b", "b", "a"]
    groups = tuple(sorted(set(keys)))
    values, counts, owners = prototype_means([rows[:3], rows[3:]], keys, roots, groups, mean, scale)
    normalized = normalize(rows, mean, scale, require_nonzero=True)
    wanted = torch.stack([normalized[[0, 2, 4]].double().mean(0),
                          normalized[[1, 3]].double().mean(0)]).float()
    torch.testing.assert_close(values, wanted, rtol=0, atol=0)
    assert counts == [3, 2] and owners == [2, 2]
    assert bool((values.norm(dim=-1) < 1).all())


def test_independent_chunk_regrouping_preserves_fp32_targets():
    rows = raw_rows()
    first = channel_statistics([rows], 5, 3)
    second = channel_statistics([rows[:1], rows[1:4], rows[4:]], 5, 3)
    for actual, expected in zip(first, second, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    keys = [group_key("sort16", index % 2, 9) for index in range(5)]
    roots = [f"root-{index}" for index in range(5)]
    groups = tuple(sorted(set(keys)))
    a, ac, ar = prototype_means([rows], keys, roots, groups, *first)
    b, bc, br = prototype_means([rows[:2], rows[2:]], keys, roots, groups, *second)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=0)
    assert ac == bc and ar == br


def test_unnormalized_mean_has_exact_expected_permutation_loss_and_gradient():
    targets = torch.tensor([[1., 0., 0.], [0., .6, .8], [-.6, .8, 0.]], dtype=torch.float64)
    student = torch.tensor([[.3, .5, .7], [.7, -.2, .1], [.4, .1, -.2]],
                           dtype=torch.float64, requires_grad=True)
    control = targets.mean(dim=0, keepdim=True).expand_as(targets)
    average = alignment_losses(student, control).mean()
    expected = torch.stack([alignment_losses(student, targets[list(order)]).mean()
                            for order in permutations(range(3))]).mean()
    torch.testing.assert_close(average, expected, atol=1e-12, rtol=0)
    actual_gradient, = torch.autograd.grad(average, student, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, student)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-12, rtol=0)
    assert float(control[0].norm()) < 1


def test_grouped_permutations_do_not_mix_category_slot_or_actual_token():
    assert len({group_key(category, slot, token)
                for category in ("move_copy", "sort16") for slot in (0, 1) for token in (8, 9)}) == 8
    for category, slot, token in (("sudoku", 0, 8), ("short", 8, 9), ("short", 0, -100)):
        with pytest.raises(ValueError):
            group_key(category, slot, token)


def test_live_loss_has_student_gradients_and_detached_teacher_statistics_and_means():
    teacher = raw_rows()
    mean, scale = channel_statistics([teacher], 5, 3)
    prototypes = normalize(teacher, mean, scale).mean(0, keepdim=True).expand_as(teacher).float()
    student = (teacher.float()+.2).requires_grad_()
    contextual, average = state_losses(student, teacher, prototypes, mean, scale)
    assert contextual.shape == average.shape == (5,)
    contextual.mean().backward()
    assert student.grad is not None and bool(torch.isfinite(student.grad).all())
    assert float(student.grad.abs().sum()) > 0
    assert teacher.grad is None and mean.grad is None and scale.grad is None and prototypes.grad is None


def test_singleton_same_token_group_has_identical_contextual_and_control_target():
    teacher = torch.tensor([[1., 3., 5.]], dtype=torch.bfloat16)
    mean, scale = torch.zeros(3), torch.ones(3)
    prototypes, counts, roots = prototype_means([teacher], [("short", 0, 2)], ["one"],
                                               (("short", 0, 2),), mean, scale)
    student = torch.tensor([[3., 4., 2.]], requires_grad=True)
    contextual, average = state_losses(student, teacher, prototypes, mean, scale)
    torch.testing.assert_close(contextual, average, rtol=0, atol=0)
    assert counts == roots == [1]


def test_constant_channels_have_finite_declared_scale_floor():
    rows = torch.tensor([[1., 2., 4.], [1., 4., 8.]], dtype=torch.bfloat16)
    mean, scale = channel_statistics([rows], 2, 3)
    assert scale[0] > 0 and scale[0] < scale[1]
    assert bool(torch.isfinite(normalize(rows, mean, scale)).all())
    all_constant = torch.ones(2, 3, dtype=torch.bfloat16)
    mean, scale = channel_statistics([all_constant], 2, 3)
    assert torch.equal(scale, torch.full((3,), 1e-6))
    with pytest.raises(ValueError, match="zero normalized"):
        normalize(all_constant, mean, scale, require_nonzero=True)


@pytest.mark.parametrize("count", [4, 6])
def test_statistics_reject_missing_or_extra_occurrences(count):
    with pytest.raises(ValueError):
        channel_statistics([raw_rows()], count, 3)


def test_training_inputs_reject_nonfinite_live_or_unfrozen_target_rows():
    teacher = raw_rows()
    mean, scale = channel_statistics([teacher], 5, 3)
    student = teacher.float().requires_grad_()
    with pytest.raises(ValueError):
        channel_statistics([teacher.float()], 5, 3)
    with pytest.raises(ValueError):
        channel_statistics([teacher.float().requires_grad_()], 5, 3)
    with pytest.raises(ValueError):
        normalize(student, mean.requires_grad_(), scale)
    mean = mean.detach()
    with pytest.raises(ValueError):
        state_losses(student, teacher, torch.zeros_like(student, requires_grad=True), mean, scale)
    with pytest.raises(ValueError):
        normalize(student*float("nan"), mean, scale)
    with pytest.raises(ValueError):
        alignment_losses(student, torch.zeros_like(student, requires_grad=True))
