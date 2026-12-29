"""Selective fitting for the matched Block8 copy-supervision experiment."""

import torch

from ncm_lab.embedded.cache import causal_text_states
from ncm_lab.training.losses import chunked_ce


ARMS = ("causal_copy", "joint_copy")


def select_parameters(model, arm):
    """Use the same existing Q/V matrices in both arms and keep export geometry."""
    if arm not in ARMS:
        raise ValueError("unknown registered copy-supervision arm")
    ordered = dict(model.named_parameters())
    projections = {
        f"backbone.model.layers.{index}.self_attn.{projection}_proj.weight"
        for index in range(model.architecture.blocks)
        for projection in ("q", "v")
    }
    frozen_state = {"spatial_state.transition", "spatial_state.address"}
    hierarchy = {name for name in ordered if not name.startswith("backbone.") and name not in frozen_state}
    if not projections <= ordered.keys() or not hierarchy:
        raise ValueError("expected Q/V matrices and physical hierarchy parameters are required")
    enabled = projections | hierarchy if arm == "joint_copy" else projections
    for name, parameter in ordered.items():
        parameter.requires_grad_(name in enabled)
        parameter.grad = None
    return {name: parameter for name, parameter in ordered.items() if name in enabled}


def causal_copy_loss(model, context, answer, head_chunk, *, observer=None):
    """Score the same eight-slot label view under teacher-forced causal next tokens."""
    if not context or not 1 <= len(answer) <= model.architecture.canvas:
        raise ValueError("causal copy fitting requires one nonempty native label view")
    device = next(model.parameters()).device
    inputs = torch.tensor([context+answer[:-1]], device=device, dtype=torch.long)
    states = causal_text_states(model.backbone, inputs,
        checkpoint_layers=model.training and model.architecture.activation_checkpointing)[:, len(context)-1:]
    labels = torch.tensor([answer], device=device, dtype=torch.long)
    if states.shape[:2] != labels.shape:
        raise ValueError("causal copy label alignment differs from the native view")
    loss = chunked_ce(model.backbone.lm_head, states, labels, torch.ones_like(labels, dtype=torch.bool), head_chunk)
    if observer is not None:
        observer(model.backbone.lm_head, states, labels)
    return loss
