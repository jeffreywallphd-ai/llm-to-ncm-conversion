"""Software fixtures for the fixed learned-state computation and native read."""

from dataclasses import replace

import pytest
import torch

from ncm_lab.embedded.relation_input import PublicGraph
from ncm_lab.embedded.spatial_state import SpatialState


COEFFICIENTS = (.5, .5, .5, -3.1234567, -4.2345678)


def maze(offset=0):
    vertices = ((1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1))
    edges = tuple(edge for index in range(6) for edge in ((index, index + 1, 0), (index + 1, index, 1)))
    return PublicGraph("maze", vertices, edges, 6, (0,), offset)


def test_state_construction_precision_and_rng():
    before = torch.get_rng_state().clone()
    model = SpatialState(COEFFICIENTS, read="spatial")
    assert torch.equal(before, torch.get_rng_state())
    original = {name: value.detach().clone() for name, value in model.named_parameters()}
    model.to(dtype=torch.bfloat16)
    assert all(value.dtype == torch.float32 and torch.equal(value, original[name])
               for name, value in model.named_parameters())
    assert model.projection.shape == (384, 7) and model.projection.count_nonzero() == 0
    assert model.transition.requires_grad is False and model.address.requires_grad is False
    assert model.projection.requires_grad is True
    assert sum(value.numel() for value in model.parameters()) == 2693


@pytest.mark.parametrize("values", [(0,) * 4, (0,) * 6, (0, 0, 0, 0, float("nan")),
                                    (0, 0, 0, 0, float("inf")), (0, 0, 0, 0, 1e100)])
def test_state_rejects_invalid_coefficients(values):
    with pytest.raises(ValueError):
        SpatialState(values, read="spatial")


def test_seventy_synchronous_rounds_orientation_unreachable_and_empty_edges():
    model = SpatialState(COEFFICIENTS, read="spatial")
    graph = PublicGraph("graph", ("v0", "v1", "v2", "v3"), ((0, 1, 4), (1, 0, 4), (2, 1, 4)),
                        0, (1, 2), 100)
    result = model.read_graph(graph)
    assert result.first_hits.tolist() == [[0, 1, 71, 71]]
    assert result.states.tolist() == [[1., 1., 0., 0.]]
    assert result.spatial[:, 5:].tolist() == [[1., 0.]] * 8
    assert result.spatial[:, :5].count_nonzero() == 0
    assert torch.equal(result.spatial, result.interpolation)
    isolated = model.read_graph(replace(graph, edges=()))
    assert isolated.first_hits.tolist() == [[0, 71, 71, 71]]


def test_maze_first_hits_soft_locations_and_independent_fp64_read():
    model = SpatialState(COEFFICIENTS, read="spatial")
    result = model.read_graph(maze())
    assert result.first_hits.tolist() == [list(range(7)), list(range(6, -1, -1))]
    assert int(result.predicted_distance) == 6
    assert result.attention.shape == (9, 7)
    hits = torch.tensor(result.first_hits.tolist(), dtype=torch.float64)
    times = torch.arange(9, dtype=torch.float64).clamp(max=6)
    scores = (hits[0] - times[:, None]).square() * float(model.address[0])
    scores += (hits[1] - (6 - times[:, None])).square() * float(model.address[1])
    expected = scores.softmax(-1) @ (torch.tensor(maze().vertices, dtype=torch.float64) - 2)
    assert torch.allclose(result.locations.double(), expected, atol=2e-5, rtol=0)
    assert torch.equal(result.spatial[:, 4], result.interpolation[:, 4])
    assert result.spatial[:, 4].tolist() == [0.] * 6 + [1.] * 2
    assert not torch.equal(result.spatial[:, :4], result.interpolation[:, :4])
    assert torch.equal(result.interpolation[0, :2], torch.tensor([-1., -1.]))
    assert torch.equal(result.interpolation[6:, :2], torch.tensor([[1., -1.]] * 2))
    assert torch.equal(result.spatial[1:, :2], result.spatial[:-1, 2:4])


def test_visible_history_offsets_and_terminal_saturation():
    model = SpatialState(COEFFICIENTS, read="interpolation")
    initial = model.read_graph(maze())
    continued = model.read_graph(maze(3))
    assert torch.equal(continued.spatial[:5], initial.spatial[3:])
    assert torch.equal(continued.interpolation[:5], initial.interpolation[3:])
    for offset in (64, 88):
        final = model.read_graph(maze(offset))
        assert final.spatial[:, 4].tolist() == [1.] * 8
        assert torch.equal(final.locations, final.locations[:1].expand_as(final.locations))
        assert torch.equal(final.interpolation[:, :2], torch.tensor([[1., -1.]] * 8))
    with pytest.raises(ValueError):
        maze(89)


def test_failed_acquisition_preserves_zeros_and_uniform_read():
    model = SpatialState((0.,) * 5, read="spatial")
    result = model.read_graph(maze())
    assert result.states.count_nonzero() == 0
    assert result.first_hits.tolist() == [[0, 71, 71, 71, 71, 71, 71], [71, 71, 71, 71, 71, 71, 0]]
    assert int(result.predicted_distance) == 71
    assert torch.equal(result.attention, torch.full((9, 7), 1 / 7))
    assert result.spatial[:, 4].count_nonzero() == 0


@pytest.mark.parametrize("read", ["spatial", "interpolation"])
def test_projection_gradients_inactive_zeros_and_work_census(read):
    model = SpatialState(COEFFICIENTS, read=read)
    events = []
    model.observer = events.append
    residual, auxiliary = model([maze(), None], return_aux=True)
    assert residual.shape == (2, 8, 384) and residual.count_nonzero() == 0
    assert auxiliary[1].spatial.count_nonzero() == 0
    residual.sum().backward()
    assert model.projection.grad.isfinite().all() and model.projection.grad.count_nonzero()
    assert model.transition.grad is None and model.address.grad is None
    assert events[0]["dense_incidence_terms"] == 70 * 2 * 7 * 7
    assert events[0]["location_queries"] == 9 and events[1]["rounds"] == 0
    assert [event for event in events if event["kind"] == "projection"] == [
        dict(kind="projection", rows=16, inputs=7, outputs=384)]
    assert events[-1] == dict(kind="projection_gradient", rows=16, inputs=7, outputs=384)
    model.zero_grad(set_to_none=True)
    inactive, _ = model([None])
    inactive.sum().backward()
    assert model.projection.grad is not None and model.projection.grad.count_nonzero() == 0
    with pytest.raises(ValueError):
        model.project(torch.zeros(1, 7, 7))


@pytest.mark.parametrize("read", ["spatial", "interpolation"])
def test_frozen_interventions_use_only_public_donor_state_at_recipient_offset(read):
    model = SpatialState(COEFFICIENTS, read=read).eval()
    original = maze(3)
    vertices = ((1, 1), (2, 1), (2, 2), (2, 3), (3, 3), (3, 2), (3, 1))
    donor = replace(maze(), vertices=vertices)
    with torch.no_grad():
        model.projection.copy_(torch.arange(2688).view(384, 7).float()*.001)
    with torch.inference_mode():
        intact, ordinary = model([original], return_aux=True)
        with model.diagnostic("zero"):
            zero, hidden = model([original], return_aux=True)
            assert zero.count_nonzero() == 0
            assert torch.equal(hidden[0].used_read, ordinary[0].used_read)
        with model.diagnostic("crossover"):
            _, changed = model([original], return_aux=True)
            opposite = ordinary[0].interpolation if read == "spatial" else ordinary[0].spatial
            assert torch.equal(changed[0].used_read, opposite)
        with model.diagnostic("donor", donor=donor):
            swapped, hidden = model([original], return_aux=True)
            assert torch.equal(hidden[0].used_read[:, 4:], ordinary[0].used_read[:, 4:])
            expected = getattr(model.read_graph(replace(donor, offset=3)), read)
            assert torch.equal(hidden[0].used_read[:, :4], expected[:, :4])
            if read == "interpolation":
                assert torch.equal(swapped, intact) and torch.equal(hidden[0].used_read, ordinary[0].used_read)
            else:
                assert not torch.equal(hidden[0].used_read[:, :4], ordinary[0].used_read[:, :4])
        assert not model.diagnostic_active


def test_interventions_reject_training_nesting_wrong_kind_and_export():
    from types import SimpleNamespace
    from ncm_lab.embedded.early_separation import require_unintervened

    model = SpatialState(COEFFICIENTS, read="spatial")
    with pytest.raises(ValueError, match="frozen"):
        with model.diagnostic():
            pass
    model.eval()
    with torch.inference_mode(), model.diagnostic():
        with pytest.raises(ValueError, match="frozen"):
            with model.diagnostic():
                pass
        with pytest.raises(ValueError, match="export"):
            require_unintervened(SimpleNamespace(spatial_state=model))
    with torch.inference_mode(), model.diagnostic("donor", donor=maze()):
        with pytest.raises(ValueError, match="task kind"):
            model([PublicGraph("graph", ("v0", "v1"), (), 0, (0, 1))])
    with torch.inference_mode():
        with pytest.raises(ValueError, match="frozen"):
            with model.diagnostic("intact", donor="unused"):
                pass
