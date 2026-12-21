"""Train the native canvas on supported tuples without changing its forward API."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


MODES = ("projection", "joint_legal")


def legal_nll(log_probs, slots, tuples, domains, mode):
    """Negative log mass of legal tuples or their Cartesian projection."""
    if mode == "joint_legal":
        return -torch.logsumexp(log_probs[slots, tuples].sum(dim=1), dim=0)
    if mode == "projection":
        return -torch.stack([
            torch.logsumexp(log_probs[slot, allowed], dim=0)
            for slot, allowed in zip(slots, domains, strict=True)
        ]).sum()
    raise ValueError("unknown structured constraint objective")


def constrained_ce(head, states, labels, valid, support):
    """Share the native head projection between CE and the additional loss."""
    selected = states[valid]
    targets = labels[valid]
    if labels.shape != valid.shape or states.shape[:2] != labels.shape or not 1 <= targets.numel() <= 8:
        raise ValueError("the constraint objective requires one native label view")
    slots = torch.tensor(support["slots"], device=states.device)
    tuples = torch.tensor(support["tuples"], device=states.device)
    domains = tuple(torch.tensor(values, device=states.device) for values in support["domains"])

    def score(values, weight, truth, active, legal, *projected):
        probabilities = F.log_softmax(F.linear(values, weight).float(), dim=-1)
        text = F.nll_loss(probabilities, truth)
        joint = legal_nll(probabilities, active, legal, projected, "joint_legal") / truth.numel()
        projection = legal_nll(probabilities, active, legal, projected, "projection") / truth.numel()
        reference = -probabilities[active, truth[active]].sum() / truth.numel()
        return text, projection, joint, reference

    args = (selected, head.weight, targets, slots, tuples, *domains)
    if torch.is_grad_enabled():
        return checkpoint(score, *args, use_reentrant=False)
    return score(*args)


def criterion(head, states, labels, valid, *, support, mode, family):
    text, projection, joint, reference = constrained_ce(head, states, labels, valid, support)
    values = torch.stack((projection, joint-projection, reference-joint)).detach()
    if not bool(torch.isfinite(values).all()) or bool((values < -1e-5).any()):
        raise ValueError("legal mass must lie between the full distribution and reference tuple")
    extra = joint if mode == "joint_legal" else projection
    return text, extra, {
        f"{family}_projection_nll": projection.detach(),
        f"{family}_joint_nll": joint.detach(),
        f"{family}_reference_ce": reference.detach(),
    }
