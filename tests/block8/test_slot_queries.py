"""Algebraic qualification of coarse geometry and signed physical child queries."""

from collections import Counter

import pytest
import torch

from ncm_lab.embedded.geometry import attention_geometry, intervals, resize
from ncm_lab.embedded.slot_queries import SlotQueries, specification


@pytest.mark.parametrize("slots", range(4, 9))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_dense_key_mass_positions_and_padding_match_each_coarse_parent(slots, dtype):
    module = SlotQueries(specification("early", 3))
    prompt = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    actual, positions = module.attention(prompt, slots, dtype)
    coarse, old_positions = attention_geometry(prompt, slots, 8, dtype)
    left, right = intervals(8, slots)
    parents = torch.repeat_interleave(torch.arange(slots), right-left)
    assert actual.shape == (2, 1, 11, 11) and positions.shape == (2, 11)
    assert torch.equal(positions[:, :3], old_positions[:, :3])
    assert torch.equal(positions[:, 3:], old_positions[:, 3+parents])
    assert torch.isneginf(actual[:, :, :3, 3:]).all()
    assert torch.isneginf(actual[1, :, 3:, 2]).all()
    for parent in range(slots):
        mass = actual[0, 0, 3, 3+left[parent]:3+right[parent]].double().exp().sum()
        tolerance = .002 if dtype == torch.bfloat16 else 1e-7
        assert abs(float(mass)-1) <= tolerance
    assert torch.equal(actual[:, :, 3:, :3], coarse[:, :, 3:4, :3].expand(-1, -1, 8, -1))


@pytest.mark.parametrize("source,destination", [(4, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 8)])
def test_hidden_difference_survives_nonnested_and_equal_resolution_updates(source, destination):
    module = SlotQueries(specification("early", 3))
    hidden = torch.arange(48, dtype=torch.float64).reshape(2, 8, 3)/17
    mean = module.mean(hidden, source)
    bridge = torch.arange(2*destination*3, dtype=torch.float64).reshape(2, destination, 3)/100
    coarse = resize(mean, destination, 8)+bridge
    actual = module.restore(hidden, mean, coarse, bridge, destination)
    if source == destination:
        expected = hidden+resize(bridge, 8, 8)
    else:
        expected = resize(coarse, 8, 8)+(hidden-resize(mean, 8, 8))
    assert torch.equal(actual, expected)
    assert module.mean(hidden, 8).dtype == torch.float64


@pytest.mark.parametrize("mode", ["early", "late"])
def test_two_ports_have_connected_gradients_with_detached_rms_and_matched_work(mode):
    module = SlotQueries(specification(mode, 3))
    with torch.no_grad():
        module.offsets.fill_(.2)
    hidden = torch.ones(2, 8, 3, dtype=torch.float64, requires_grad=True)
    weights = torch.arange(1, 9, dtype=torch.float64)[None, :, None].expand_as(hidden)
    events = []
    with module.work_observation(events.append):
        entry = module.port(hidden, "entry")
        result = module.port(entry, "late")
        (result*weights).sum().backward()
    assert torch.equal(hidden.grad, weights)
    assert module.offsets.grad is not None and module.offsets.grad.abs().sum() > 0
    assert Counter(event["kind"] for event in events) == Counter(port=2, port_gradient=2)
    assert [event["gate"] for event in events if event["kind"] == "port"] == (
        [1, 0] if mode == "early" else [0, 1])
    assert all(event["elements"] == 48 for event in events)


def test_zero_initialization_rng_and_fp32_values_survive_surrounding_dtype_changes():
    before = torch.get_rng_state().clone()
    module = SlotQueries(specification("early", 5))
    assert torch.equal(before, torch.get_rng_state())
    assert module.offsets.shape == (4, 5) and module.offsets.count_nonzero() == 0
    with torch.no_grad():
        module.offsets.copy_(torch.arange(20).reshape(4, 5)*.01234567)
    original = module.offsets.detach().clone()
    for dtype in (torch.bfloat16, torch.float64, torch.float32):
        module.to(dtype=dtype)
        assert module.offsets.dtype == torch.float32 and torch.equal(module.offsets, original)


def test_frozen_interventions_reverse_only_last_pair_and_restore_after_failure():
    module = SlotQueries(specification("early", 3)).eval().requires_grad_(False)
    with torch.no_grad():
        module.offsets.fill_(.1)
    hidden = torch.ones(1, 8, 3)
    with torch.inference_mode():
        intact = module.port(hidden, "entry")
        with module.diagnostic("sham"):
            assert torch.equal(module.port(hidden, "entry"), intact)
        with module.diagnostic("zero"):
            assert torch.equal(module.port(hidden, "entry"), hidden)
        with module.diagnostic("reverse"):
            current = module.port(hidden, "entry")
            assert torch.equal(current[:, :6], intact[:, :6])
            assert torch.equal(current[:, 6:], intact[:, [7, 6]])
        with module.diagnostic("crossover"):
            assert module.mode() == "late"
            assert torch.equal(module.port(hidden, "entry"), hidden)
            assert torch.equal(module.port(hidden, "late"), intact)
        with pytest.raises(RuntimeError, match="fixture interruption"):
            with module.diagnostic("folded"):
                assert not module.dense()
                raise RuntimeError("fixture interruption")
        assert not module.diagnostic_active and module.dense()
        with module.diagnostic():
            with pytest.raises(ValueError, match="one registered"):
                with module.diagnostic():
                    pass
    with pytest.raises(ValueError, match="frozen"):
        with module.diagnostic():
            pass


@pytest.mark.parametrize("bad", [None, {}, dict(mode="other", hidden_width=3),
                                  dict(specification("early", 3), extra=True)])
def test_corrupt_or_partial_specs_are_rejected(bad):
    with pytest.raises(ValueError):
        SlotQueries(bad)
