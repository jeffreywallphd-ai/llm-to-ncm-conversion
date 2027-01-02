"""Signed residual scores retain raw-state and whole-family denominators."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ncm_lab.block8.predictive_state_statistics import alignment_contrast, residual_components, sum_alignment
from ncm_lab.block8.predictive_state_targets import normalize
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap


def test_raw_state_alignment_matches_independent_fp64_numpy_reconstruction():
    raw = torch.tensor([[1., 3., 5.], [2., 1., 4.], [5., 2., 1.]], dtype=torch.bfloat16)
    candidate = raw.flip(0)
    mean, scale = torch.zeros(3), torch.ones(3)
    prototypes = normalize(raw, mean, scale).mean(0, keepdim=True).expand(3, -1).clone()
    actual, denominator = residual_components(candidate, raw, prototypes, mean, scale)
    student = normalize(candidate, mean, scale).numpy().astype(np.float64)-prototypes.numpy().astype(np.float64)
    teacher = normalize(raw, mean, scale).numpy().astype(np.float64)-prototypes.numpy().astype(np.float64)
    np.testing.assert_allclose(actual, (student*teacher).sum(axis=-1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(denominator, (teacher*teacher).sum(axis=-1), rtol=0, atol=1e-14)
    self_numerator, self_denominator = residual_components(raw, raw, prototypes, mean, scale)
    assert self_numerator == self_denominator
    assert sum_alignment(list(zip(self_numerator, self_denominator, strict=True)))["value"] == 1


def test_signed_ratio_uses_family_sums_and_resampled_energy_denominators():
    budget = SimpleNamespace(charge=lambda **_work: None)
    bootstrap = FamilyBootstrap(budget, seed=20270101)
    left = dict(a=[2., 1.], b=[-1., 3.], c=[.7, 2.], d=[.2, 4.])
    right = dict(a=[1., 1.], b=[-.5, 3.], c=[.1, 2.], d=[-.2, 4.])
    metadata = dict.fromkeys(left, "same_stratum")
    result = alignment_contrast(left, right, metadata, bootstrap)
    assert result["left"] == pytest.approx(1.9/10)
    assert result["right"] == pytest.approx(.4/10)
    keys, matrix, _ = bootstrap.matrix(metadata)
    values = np.asarray([[*left[key], *right[key]] for key in keys], dtype=np.float64)
    counts = np.asarray([np.bincount(row, minlength=len(keys)) for row in matrix], dtype=np.float64)
    sums = counts@values
    expected = np.sort(sums[:, 0]/sums[:, 1]-sums[:, 2]/sums[:, 3])
    np.testing.assert_allclose(result["interval"], [expected[124], expected[4874]], rtol=0, atol=1e-14)
    assert result["defined"] and result["families"] == 4
    assert result["ratio_recomputed_within_resample"]


def test_zero_energy_and_swapped_support_are_rejected():
    bootstrap = FamilyBootstrap(SimpleNamespace(charge=lambda **_work: None), seed=20270101)
    with pytest.raises(ValueError, match="zero teacher"):
        alignment_contrast(dict(a=[0., 0.]), dict(a=[0., 0.]), dict(a="s"), bootstrap)
    with pytest.raises(ValueError, match="identical"):
        alignment_contrast(dict(a=[1., 1.]), dict(b=[1., 1.]), dict(a="s"), bootstrap)
    with pytest.raises(ValueError, match="no teacher"):
        sum_alignment([[0., 0.]])
