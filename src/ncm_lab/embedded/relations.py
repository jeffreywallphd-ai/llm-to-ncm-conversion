"""Learned public-relation updates and continuous reads for the final refinement."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .relation_input import MAX_ADDRESS, MAX_ARCS, MAX_NODES, SCHEMA as INPUT_SCHEMA


SPEC = dict(schema="block8_learned_relations_v1", input_schema=INPUT_SCHEMA,
            rounds=64, hidden_width=32, read_width=9, compact_width=384,
            max_nodes=MAX_NODES, max_arcs=MAX_ARCS, max_address=MAX_ADDRESS,
            initialization_seed=20261225, update=32, previous_states="detached")


@dataclass
class RelationPrediction:
    graph: object
    reach_logits: torch.Tensor
    relation_logits: torch.Tensor
    reach: torch.Tensor
    relations: torch.Tensor
    addresses: torch.Tensor | None
    read: torch.Tensor
    work: dict


def incidences(graph, device):
    count = len(graph.vertices)
    incoming = torch.zeros(count, count, device=device, dtype=torch.float32)
    directions = torch.zeros(4, count, count, device=device, dtype=torch.float32)
    classes = torch.full((count, count), 5, device=device, dtype=torch.long)
    diagonal = torch.arange(count, device=device)
    classes[diagonal, diagonal] = 4
    if graph.edges:
        edges = torch.tensor(graph.edges, device=device, dtype=torch.long)
        left, right, direction = edges.unbind(-1)
        incoming[right, left] = 1
        if graph.kind == "maze":
            directions[direction, left, right] = 1
            classes[left, right] = direction
    source = torch.zeros(count, device=device, dtype=torch.float32)
    source[graph.source] = 1
    return incoming, directions, classes, source


def soft_read(graph, reach, relations, logits, classes):
    field = torch.cat((reach[:, None], relations), -1)
    if graph.kind == "graph":
        options = reach[list(graph.anchors)].expand(8, 2)
        return torch.cat((field.new_zeros(8, 7), options), -1), None, 0
    counts = F.one_hot(classes, num_classes=6).sum(1)
    multiplicity = counts.gather(1, classes).float()
    transition = (logits.gather(1, classes) - multiplicity.log()).softmax(-1)
    here = F.one_hot(torch.tensor(graph.anchors[0], device=field.device), len(graph.vertices)).float()
    states = [here]
    for _ in range(graph.offset + 7):
        here = here @ transition
        states.append(here)
    addresses = torch.stack(states)
    slots = addresses[graph.offset:graph.offset + 8] @ field
    return torch.cat((slots, slots.new_zeros(8, 2)), -1), addresses, graph.offset + 7


class LearnedRelations(nn.Module):
    def __init__(self, spec=None):
        super().__init__()
        if spec is not None and spec != SPEC:
            raise ValueError("the exact registered learned-relation specification is required")
        # Construction and dedicated initialization preserve the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            self.message = nn.Sequential(
                nn.Linear(13, 32, device="cpu", dtype=torch.float32), nn.SiLU(),
                nn.Linear(32, 7, device="cpu", dtype=torch.float32),
            )
            self.bridge = nn.Linear(9, 384, bias=False, device="cpu", dtype=torch.float32)
            generator = torch.Generator(device="cpu").manual_seed(SPEC["initialization_seed"])
            for layer in (self.message[0], self.message[2]):
                nn.init.xavier_uniform_(layer.weight, gain=1, generator=generator)
                nn.init.zeros_(layer.bias)
            nn.init.zeros_(self.bridge.weight)
        self.suppressed = False
        self.work_observer = None

    def _apply(self, fn, recurse=True):
        def preserve_fp32(value):
            destination = fn(value)
            if value.is_floating_point() and destination.dtype != torch.float32:
                return value.to(device=destination.device, dtype=torch.float32)
            return destination

        return super()._apply(preserve_fp32, recurse=recurse)

    def specification(self):
        return dict(SPEC)

    def process(self, graph):
        device = self.bridge.weight.device
        incoming, directions, classes, source = incidences(graph, device)
        reach, relation = source, source.new_zeros(len(source), 6)
        reach_logits, relation_logits = [], []
        for _ in range(SPEC["rounds"]):
            previous_reach, previous_relation = reach.detach(), relation.detach()
            values = torch.cat((source[:, None], previous_reach[:, None], previous_relation,
                                (incoming @ previous_reach)[:, None],
                                (directions @ previous_reach).transpose(0, 1)), -1)
            output = self.message(values)
            a, logits = output[:, 0], output[:, 1:]
            reach, relation = a.sigmoid(), logits.softmax(-1)
            reach_logits.append(a)
            relation_logits.append(logits)
        read, addresses, steps = soft_read(graph, reach, relation, logits, classes)
        nodes, arcs = len(graph.vertices), len(graph.edges)
        work = dict(active_canvases=1, rounds=64, node_rounds=64 * nodes, arc_rounds=64 * arcs,
                    transition_entries=nodes**2 if graph.kind == "maze" else 0,
                    address_steps=steps, slot_projections=8,
                    dense_message_terms=5 * nodes**2 * 64, dense_address_terms=steps * nodes**2)
        if self.work_observer is not None:
            self.work_observer(work)
        return RelationPrediction(graph, torch.stack(reach_logits), torch.stack(relation_logits),
                                  reach, relation, addresses, read, work)

    def forward(self, graphs, *, return_aux=False):
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise ValueError("learned relation parameters and computation require FP32")
        predictions, reads = [], []
        with torch.autocast(device_type=self.bridge.weight.device.type, enabled=False):
            for graph in graphs:
                prediction = self.process(graph) if graph is not None else None
                predictions.append(prediction)
                reads.append(prediction.read if prediction is not None else self.bridge.weight.new_zeros(8, 9))
            residual = self.bridge(torch.stack(reads))
            if self.suppressed:
                residual = residual * 0
        return residual, tuple(predictions) if return_aux else None


@contextmanager
def suppress_relation_read(model):
    if model.relations is None or model.relations.suppressed:
        raise ValueError("the diagnostic requires an intact learned-relation model")
    model.relations.suppressed = True
    try:
        yield
    finally:
        model.relations.suppressed = False
