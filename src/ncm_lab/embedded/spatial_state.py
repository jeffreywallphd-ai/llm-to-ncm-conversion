"""Frozen learned graph state and a native final-refinement projection."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from .relation_input import MAX_ADDRESS, MAX_ARCS, MAX_NODES, SCHEMA as INPUT_SCHEMA, PublicGraph


SCHEMA = "block8_spatial_state_v1"
READS = ("interpolation", "spatial")
ROUNDS = 70
UNREACHED = 71


@dataclass(frozen=True)
class SpatialRead:
    spatial: torch.Tensor
    interpolation: torch.Tensor
    states: torch.Tensor
    first_hits: torch.Tensor
    attention: torch.Tensor | None
    locations: torch.Tensor | None
    predicted_distance: torch.Tensor | None
    graph: PublicGraph | None = None
    used_read: torch.Tensor | None = None
    condition: str = "intact"
    donor_read: object | None = None
    history: torch.Tensor | None = None


class SpatialState(nn.Module):
    """Execute the prescribed state computation independently of answer labels."""

    def __init__(self, coefficients, *, read, width=384):
        super().__init__()
        values = tuple(float(value) for value in coefficients)
        if (len(values) != 5 or not all(math.isfinite(value) and abs(value) <= torch.finfo(torch.float32).max
                                       for value in values)
                or read not in READS or width != 384):
            raise ValueError("the registered five-coefficient Block8 state is required")
        self.read_kind = read
        self.transition = nn.Parameter(torch.tensor(values[:3], dtype=torch.float32), requires_grad=False)
        self.address = nn.Parameter(torch.tensor(values[3:], dtype=torch.float32), requires_grad=False)
        self.projection = nn.Parameter(torch.zeros(width, 7, dtype=torch.float32))
        self.observer = None
        self._diagnostic = ContextVar("spatial_state_diagnostic", default=None)

    @property
    def diagnostic_active(self):
        return self._diagnostic.get() is not None

    @contextmanager
    def diagnostic(self, condition="intact", *, donor=None):
        if (self.training or torch.is_grad_enabled() or self.diagnostic_active
                or condition not in ("intact", "zero", "crossover", "donor")
                or (condition == "donor") != isinstance(donor, PublicGraph)
                or condition != "donor" and donor is not None):
            raise ValueError("one frozen public-input state diagnostic is required")
        token = self._diagnostic.set(dict(condition=condition, donor=donor))
        try:
            yield
        finally:
            self._diagnostic.reset(token)

    def _apply(self, function, recurse=True):
        # The small operation and its bridge retain their declared precision
        # when the surrounding pretrained generator changes device or dtype.
        def preserve_fp32(value):
            destination = function(value)
            if value.is_floating_point() and destination.dtype != torch.float32:
                return value.to(device=destination.device, dtype=torch.float32)
            return destination

        return super()._apply(preserve_fp32, recurse=recurse)

    def specification(self):
        return dict(schema=SCHEMA, input_schema=INPUT_SCHEMA, read=self.read_kind,
                    rounds=ROUNDS, width=384, read_width=7, update=32,
                    max_nodes=MAX_NODES, max_arcs=MAX_ARCS, max_address=MAX_ADDRESS,
                    coefficients=[*self.transition.detach().cpu().tolist(),
                                  *self.address.detach().cpu().tolist()])

    @torch.no_grad()
    def read_graph(self, graph, *, capture_history=False):
        device = self.projection.device
        if graph is None:
            if self.observer is not None:
                self.observer(dict(kind="processor", task="other", nodes=0, incidences=0,
                                   channels=0, rounds=0, location_queries=0))
            zeros = torch.zeros(8, 7, dtype=torch.float32, device=device)
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return SpatialRead(zeros, zeros.clone(), empty, empty, None, None, None)
        if not isinstance(graph, PublicGraph):
            raise ValueError("the state requires a graph parsed from the public prompt")
        count = len(graph.vertices)
        if (count > MAX_NODES or len(graph.edges) > MAX_ARCS
                or graph.kind == "maze" and graph.offset + 7 > MAX_ADDRESS):
            raise ValueError("the state exceeds its declared public geometry")
        seeds = (graph.anchors[0], graph.source) if graph.kind == "maze" else (graph.source,)
        if self.observer is not None:
            self.observer(dict(kind="processor", task=graph.kind, nodes=count,
                               incidences=len(graph.edges), channels=len(seeds), rounds=ROUNDS,
                               dense_incidence_terms=ROUNDS * len(seeds) * count * count,
                               location_queries=9 if graph.kind == "maze" else 0))
        with torch.autocast(device_type=device.type, enabled=False):
            states = torch.zeros(len(seeds), count, dtype=torch.float32, device=device)
            states[torch.arange(len(seeds), device=device), torch.tensor(seeds, device=device)] = 1
            hits = torch.full_like(states, UNREACHED, dtype=torch.int64)
            hits[states.bool()] = 0
            edges = torch.tensor([(left, right) for left, right, _ in graph.edges],
                                 dtype=torch.int64, device=device).reshape(-1, 2)
            incidence = torch.zeros(count, count, dtype=torch.bool, device=device)
            incidence[edges[:, 1], edges[:, 0]] = True
            history = []
            for step in range(1, ROUNDS + 1):
                incoming = torch.where(incidence[None, :, :], states[:, None, :], 0.0).amax(dim=-1)
                logits = (self.transition[0] + self.transition[1] * (2 * states - 1)
                          + self.transition[2] * (2 * incoming - 1))
                states = (logits > 0).to(torch.float32)
                if capture_history:
                    history.append(states.bool())
                hits = torch.where((hits == UNREACHED) & states.bool(), step, hits)
            history = torch.stack(history) if capture_history else None
            spatial = torch.zeros(8, 7, dtype=torch.float32, device=device)
            interpolation = torch.zeros_like(spatial)
            if graph.kind == "graph":
                spatial[:, 5:] = states[0, list(graph.anchors)]
                interpolation.copy_(spatial)
                return SpatialRead(spatial, interpolation, states, hits, None, None, None, history=history)
            coordinates = torch.tensor(graph.vertices, dtype=torch.float32, device=device)
            center = (coordinates.max() + 1) / 2
            coordinates = coordinates - center
            distance = hits[0, graph.source]
            times = torch.arange(graph.offset, graph.offset + 9, device=device)
            query = torch.minimum(times, distance)
            offsets = torch.stack((hits[0][None, :] - query[:, None],
                                   hits[1][None, :] - (distance - query)[:, None]), dim=-1)
            scores = (offsets.to(torch.float32).square() * self.address).sum(dim=-1)
            attention = scores.softmax(dim=-1)
            locations = attention @ coordinates
            start, goal = coordinates[graph.anchors[0]], coordinates[graph.source]
            fraction = query.to(torch.float32) / distance.clamp(min=1).to(torch.float32)
            straight = start + fraction[:, None] * (goal - start)
            straight = torch.where(distance == 0, goal.expand_as(straight), straight)
            spatial[:, :2], spatial[:, 2:4] = locations[:-1], locations[1:]
            interpolation[:, :2], interpolation[:, 2:4] = straight[:-1], straight[1:]
            terminal = (times[:-1] >= distance).to(torch.float32)
            spatial[:, 4], interpolation[:, 4] = terminal, terminal
            if not (torch.isfinite(scores).all() and torch.isfinite(locations).all()
                    and torch.isfinite(straight).all()):
                raise ValueError("the learned spatial read produced a nonfinite value")
            return SpatialRead(spatial, interpolation, states, hits, attention, locations, distance, history=history)

    def project(self, reads):
        if reads.ndim != 3 or reads.shape[1:] != (8, 7) or reads.device != self.projection.device:
            raise ValueError("the native spatial bridge requires batch by eight by seven reads")
        if self.observer is not None:
            self.observer(dict(kind="projection", rows=reads.shape[0] * 8, inputs=7, outputs=384))
        with torch.autocast(device_type=reads.device.type, enabled=False):
            result = F.linear(reads.to(torch.float32), self.projection)
        if result.requires_grad and self.observer is not None:
            observer = self.observer
            expected_shape = tuple(result.shape)
            rows = reads.shape[0]*8

            def gradient_work(gradient):
                if tuple(gradient.shape) != expected_shape:
                    raise ValueError("the state projection gradient changed its declared geometry")
                observer(dict(kind="projection_gradient", rows=rows, inputs=7, outputs=384))

            result.register_hook(gradient_work)
        return result

    def forward(self, graphs, *, return_aux=False):
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise ValueError("the frozen state and its trainable bridge require FP32")
        diagnostic = self._diagnostic.get()
        if diagnostic is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError("state interventions cannot enter a training or gradient-enabled forward")
        condition = "intact" if diagnostic is None else diagnostic["condition"]
        predictions, reads = [], []
        for graph in graphs:
            prediction = self.read_graph(graph, capture_history=self.observer is not None)
            selected = getattr(prediction, self.read_kind)
            donor_read = None
            if condition == "crossover":
                if graph is None or graph.kind != "maze":
                    raise ValueError("the coordinate crossover requires a public table maze")
                selected = prediction.interpolation if self.read_kind == "spatial" else prediction.spatial
            if condition == "donor":
                donor = diagnostic["donor"]
                if graph is None or graph.kind != donor.kind:
                    raise ValueError("a state donor must share the recipient's public task kind")
                donor_graph = replace(donor,offset=graph.offset)
                donor_read = replace(self.read_graph(donor_graph,capture_history=self.observer is not None),
                                     graph=donor_graph)
                selected = selected.clone()
                donor_features = getattr(donor_read, self.read_kind)
                if graph.kind == "maze":
                    selected[:, :4] = donor_features[:, :4]
                else:
                    selected[:, 5:] = donor_features[:, 5:]
            reads.append(selected)
            predictions.append(replace(prediction, graph=graph, used_read=selected,
                                       condition=condition, donor_read=donor_read))
        if self.observer is not None:
            self.observer(dict(kind="read", predictions=tuple(predictions)))
        residual = self.project(torch.stack(reads))
        if condition == "zero":
            residual = torch.zeros_like(residual)
        return residual, tuple(predictions) if return_aux else None
