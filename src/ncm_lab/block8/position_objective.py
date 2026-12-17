"""Loss-only redistribution across physical8 slots; the forward API stays prompt-only."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ncm_lab.block8.config import Training
from ncm_lab.training.losses import auxiliary_loss, chunked_ce

MODES = ("uniform", "linear_late")


@dataclass(frozen=True, kw_only=True)
class PositionTraining(Training):
    eos_ids: tuple[int, ...]
    slot_weighting: str = "uniform"

    def __post_init__(self):
        super().__post_init__()
        if (self.slot_weighting not in MODES or not isinstance(self.eos_ids, tuple)
                or not self.eos_ids or len(set(self.eos_ids)) != len(self.eos_ids)
                or any(type(i) is not int or i < 0 for i in self.eos_ids)):
            raise ValueError("explicit unique EOS IDs and reviewed slot weighting required")


def content_weights(labels, valid, eos_ids, mode):
    """Each row retains n_valid weight, including exactly unit weight for its EOS."""
    if (mode not in MODES or labels.ndim != 2 or labels.shape[-1] != 8
            or valid.shape != labels.shape or valid.dtype != torch.bool
            or labels.dtype != torch.long or valid.device != labels.device
            or not eos_ids or any(type(i) is not int or i < 0 for i in eos_ids)):
        raise ValueError("physical8 integer labels/boolean masks and explicit EOS required")
    length = valid.sum(-1, keepdim=True)
    slots = torch.arange(8, device=labels.device)[None, :]
    if (bool((length == 0).any()) or not torch.equal(valid, slots < length)
            or bool((labels[valid] < 0).any()) or bool((labels[~valid] != -100).any())):
        raise ValueError("nonempty right-padded true labels required")
    eos = torch.zeros_like(valid)
    for token in eos_ids:
        eos |= valid & labels.eq(token)
    if bool((eos.sum(-1) > 1).any()) or bool((eos & (slots != length-1)).any()):
        raise ValueError("a genuine EOS may occur only once at the final valid position")
    if mode == "uniform":
        return valid.float()
    content = valid & ~eos
    raw = 1 + slots.float()/7
    denominator = (raw*content).sum(-1, keepdim=True).clamp_min(1)
    return torch.where(content, raw*content.sum(-1, keepdim=True)/denominator, eos.float())


def native_ce(head, states, labels, valid, chunk_positions, *, eos_ids, mode):
    weights = content_weights(labels, valid, eos_ids, mode)
    if chunk_positions <= 0 or states.shape[:2] != labels.shape:
        raise ValueError("aligned states and positive head chunk required")
    if mode == "uniform":
        # Exact old reduction/backward path for the control, including head row geometry.
        loss = chunked_ce(head, states, labels, valid, chunk_positions)
        return loss, loss.detach()
    selected, truth, selected_weights = states[valid], labels[valid], weights[valid]
    total = states.new_zeros((), dtype=torch.float32)
    uniform = total.detach().clone()
    for start in range(0, truth.numel(), chunk_positions):
        x = selected[start:start+chunk_positions]
        y = truth[start:start+chunk_positions]
        w = selected_weights[start:start+chunk_positions]

        def loss(values, weight, targets, token_weights):
            errors = F.cross_entropy(F.linear(values, weight).float(), targets, reduction="none")
            return (errors*token_weights).sum(), errors.detach().sum()

        part, observed = (checkpoint(loss, x, head.weight, y, w, use_reentrant=False)
                          if torch.is_grad_enabled() else loss(x, head.weight, y, w))
        total = total + part
        uniform = uniform + observed
    return total/truth.numel(), uniform/truth.numel()


def position_example_loss(model, context, answer, fine_targets, scales, policy):
    if not isinstance(policy, PositionTraining):
        raise ValueError("recovery-bound position objective policy required")
    # Compose the existing primitives without editing the historical generator
    # objective or its source-compatibility boundary.
    device = next(model.parameters()).device
    ids = torch.tensor([context], device=device, dtype=torch.long)
    labels = torch.full((1, 8), -100, device=device, dtype=torch.long)
    labels[0, :len(answer)] = torch.tensor(answer, device=device)
    valid = labels.ne(-100)
    output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    text, uniform = native_ce(model.backbone.lm_head, output.answer_states, labels, valid,
                             policy.head_chunk, eos_ids=policy.eos_ids, mode=policy.slot_weighting)
    fine_targets = fine_targets.detach().to(dtype=next(model.parameters()).dtype)
    latent, _, counts = auxiliary_loss(output.cumulative_codes, fine_targets, valid,
                                      model.architecture.resolutions, scales)
    ar = text.new_zeros(())
    if policy.ar_weight:
        from ncm_lab.embedded.cache import causal_text_states

        clean = torch.tensor([context + answer[:-1]], device=device)
        states = causal_text_states(model.backbone, clean,
            checkpoint_layers=model.training and model.architecture.activation_checkpointing)[:, len(context)-1:]
        truth = torch.tensor([answer], device=device)
        ar = chunked_ce(model.backbone.lm_head, states, truth, torch.ones_like(truth, dtype=torch.bool),
                        policy.head_chunk)
    return (text + policy.auxiliary_weight*latent + policy.ar_weight*ar,
            dict(text_ce=text, native_uniform_ce=uniform.detach(), latent_loss=latent, ar_ce=ar), counts)
