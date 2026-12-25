"""Training-only certified labels for learned public-relation predictions."""

import math
from collections import Counter

import torch
from torch.nn import functional as F

from .structured_eval.runtime import checked


COEFFICIENT = 0.25
LEARNING_RATE = 3e-3


def configure(context, plan):
    spec = plan["learned_relations"]
    labels = checked(spec["training_labels"])
    if (labels["corpus"] != plan["corpus"] or labels["draws"] != plan["draws"]
            or spec["coefficient"] != COEFFICIENT or spec["learning_rate"] != LEARNING_RATE):
        raise ValueError("the operation criterion requires its exact train-only contract")
    context.operation_targets = {row["id"]: row for row in labels["records"]}
    context.operation_spec = spec
    context.operation_support = Counter()


def operation_loss(prediction, target):
    if prediction.graph.identity() != target["public_identity"]:
        raise ValueError("the operation target differs from the actual public prompt graph")
    reach_logits, relation_logits = prediction.reach_logits, prediction.relation_logits
    distances = torch.tensor(target["distances"], device=reach_logits.device, dtype=torch.long)[None]
    rounds = torch.arange(1, 65, device=reach_logits.device)[:, None]
    if reach_logits.shape != (64, distances.numel()) or relation_logits.shape != (64, distances.numel(), 6):
        raise ValueError("the operation output lost its actual node/round geometry")
    reached = (distances >= 0) & (distances <= rounds)
    reach = F.binary_cross_entropy_with_logits(reach_logits, reached.float(), reduction="none") / math.log(2)
    relation = reach.new_zeros(())
    value = reach
    if prediction.graph.kind == "maze":
        directions = torch.tensor(target["classes"], device=reach.device, dtype=torch.long)[None]
        truth = torch.where(reached, directions, 5)
        relation = F.cross_entropy(relation_logits.flatten(0, 1), truth.flatten(), reduction="none")
        relation = relation.reshape_as(reach) / math.log(6)
        value = (reach + relation) / 2
    frontier = (distances > 0) & ((rounds == distances) | (rounds == distances - 1))
    if not bool(frontier.any()):
        raise ValueError("every registered active operation needs first-arrival support")
    frontier_loss = value[frontier].mean()
    loss = (value.mean() + frontier_loss) / 2
    return loss, dict(operation_loss=loss, operation_reach=reach.mean(),
                      operation_relation=relation.mean(), operation_frontier=frontier_loss,
                      operation_nodes=reach.new_tensor(distances.numel()),
                      operation_frontier_positions=frontier.sum())


def criterion(context, row_id):
    target = context.operation_targets.get(row_id)

    def evaluate(output):
        predictions = output.relations
        if predictions is not None and len(predictions) != 1:
            raise ValueError("the matched operation loss requires one actual training view")
        prediction = predictions[0] if predictions is not None else None
        if (prediction is None) != (target is None):
            raise ValueError("public operation activation and sealed training membership differ")
        if prediction is None:
            zero = sum(parameter.sum() * 0 for parameter in context.model.relations.parameters())
            return zero, dict(operation_loss=zero, operation_reach=zero,
                              operation_relation=zero, operation_frontier=zero)
        loss, metrics = operation_loss(prediction, target)
        context.operation_support.update(prediction.work)
        context.operation_support.update(nodes=int(metrics.pop("operation_nodes")),
                                         frontier_positions=int(metrics.pop("operation_frontier_positions")))
        return COEFFICIENT * loss, metrics

    return evaluate
