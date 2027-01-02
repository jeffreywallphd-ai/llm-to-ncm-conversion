"""Selected-gradient delivery is distinct from the final-state local probe."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.predictive_state_calibration import selected_gradient_delivery


def gradients():
    names = ("backbone.weight", "hierarchy.weight", "spatial_state.projection", "slot_queries.offsets")
    active = {name: torch.nn.Parameter(torch.zeros(3)) for name in names}
    baseline = {name: torch.tensor([1., 2., 3.]) for name in names}
    for value in active.values():
        value.grad = torch.tensor([2., 1., 4.])
    return active, baseline


def test_selected_auxiliary_increment_has_exact_finite_group_norms_and_work():
    active, baseline = gradients()
    used = Counter()
    run = SimpleNamespace(reserve=lambda key, count: used.update({key: count}),
                          meter=SimpleNamespace(check=lambda: None))
    before = {key: value.grad.clone() for key, value in active.items()}
    result = selected_gradient_delivery(run, active, baseline)
    assert result["all"]["auxiliary_increment_norm"] == pytest.approx(12**.5)
    assert result["all"]["base_norm"] == pytest.approx(56**.5)
    for key in ("backbone", "hierarchy", "spatial", "slot"):
        assert result[key]["auxiliary_increment_norm"] == pytest.approx(3**.5)
        assert result[key]["auxiliary_base_cosine"] == pytest.approx(2/(42**.5))
    assert used == dict(state_observation_elements=48, scalar_reductions=96)
    assert all(torch.equal(before[key], value.grad) for key, value in active.items())


@pytest.mark.parametrize("corrupt", ["missing", "nonfinite", "inactive_slot"])
def test_selected_delivery_rejects_missing_or_inactive_target_path(corrupt):
    active, baseline = gradients()
    if corrupt == "missing":
        active["hierarchy.weight"].grad = None
    elif corrupt == "nonfinite":
        active["hierarchy.weight"].grad[0] = float("nan")
    else:
        active["slot_queries.offsets"].grad = baseline["slot_queries.offsets"].clone()
    run = SimpleNamespace(reserve=lambda *_: None, meter=SimpleNamespace(check=lambda: None))
    with pytest.raises(ValueError, match="gradient|offset"):
        selected_gradient_delivery(run, active, baseline)
