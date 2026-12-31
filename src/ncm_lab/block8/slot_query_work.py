"""Expanded native geometry and bounded scalar observations of child ports."""

from collections import Counter
from contextlib import contextmanager

import torch

from .spatial_state_work import observed as state_observed


def training_summary(work):
    ports = {}
    for site in ("entry", "late"):
        entries = [entry for entry in work["ports"] if entry["site"] == site]
        if len(entries) != 8 or any(entry["condition"] != "intact" for entry in entries):
            raise ValueError("a training port summary requires all eight unintervened views")
        gates = {entry["gate"] for entry in entries}
        if len(gates) != 1 or any(entry["relative_offset_norm"] is None for entry in entries):
            raise ValueError("a training port omitted its matched gate or measured input norm")
        ports[site] = dict(gate=entries[0]["gate"], relative_offset_norms=[entry["relative_offset_norm"] for entry in entries])
    return dict(actual=work["actual"], reserved=work["reserved"], placement=work["ports"][0]["mode"], ports=ports)


@contextmanager
def observed(run, context, *, expected_views=8, backward=True):
    module = context.model.slot_queries
    arm = context.arm.split("-", 1)[0]
    if (module is None or arm not in run.plan["slot_queries"]["models"]
            or module.specification() != run.plan["slot_queries"]["models"][arm]):
        raise ValueError("the exact registered slot placement is required")
    actual, reserved, ports = Counter(), Counter(), []

    def consume(key, amount):
        if actual[key]+amount > reserved[key]:
            raise ValueError("actual slot work exceeded its precharged physical canvas")
        actual[key] += amount

    def begin(_model, args, kwargs):
        if not module.dense():
            return
        ids = args[0] if args else kwargs["prompt_input_ids"]
        batch, prompt = ids.shape
        elements = batch*8*module.specification()["hidden_width"]
        resolutions = context.model.architecture.resolutions
        changes = sum(left != right for left, right in zip((4, *resolutions[:-1]), resolutions, strict=True))
        amounts = dict(slot_attention_mask_elements=batch*36*(prompt+8)**2,
            slot_geometry_elements=elements*(4*len(resolutions)+2*changes+12+2*int(backward and torch.is_grad_enabled())),
            slot_port_calls=2, slot_port_gradient_calls=2*int(backward and torch.is_grad_enabled()),
            state_observation_elements=2*(2*elements+batch*8)*int(backward))
        for key, amount in amounts.items():
            run.reserve(key, amount)
            reserved[key] += amount

    def work(event):
        kind = event["kind"]
        if kind == "attention":
            consume("slot_attention_mask_elements", event["mask_elements"])
        elif kind in ("mean", "transition", "bridge"):
            consume("slot_geometry_elements", event["elements"]*(4 if kind == "transition" else 2))
        elif kind in ("port", "port_gradient"):
            consume("slot_"+kind+"_calls", 1)
            consume("slot_geometry_elements", event["elements"]*(6 if kind == "port" else 1))
        else:
            raise ValueError("an unregistered slot operation executed")

    def observe(event):
        before, after, scale = event["before"], event["after"], event["scale"]
        relative = None
        if backward:
            consume("state_observation_elements", 2*before.numel()+scale.numel())
            with torch.no_grad():
                baseline = float(before.float().norm())
                difference = float((after.float()-before.float()).norm())
                relative = difference/max(baseline, 1e-30)
        ports.append(dict(site=event["site"], mode=event["mode"], condition=event["condition"],
                          gate=event["gate"], relative_offset_norm=relative))

    handle = context.model.register_forward_pre_hook(begin, with_kwargs=True)
    try:
        with module.work_observation(work), module.observation(observe), state_observed(
                run, context, expected_views=expected_views, backward=backward) as native:
            yield native
            canvases = native["actual"]["canvases"]
            expected_ports = 2*len(native["packets"]) if module.dense() else 0
            expected_gradients = expected_ports if backward and torch.is_grad_enabled() else 0
            if (actual != reserved or actual["slot_port_calls"] != expected_ports or len(ports) != expected_ports
                    or actual["slot_port_gradient_calls"] != expected_gradients
                    or native["actual"]["answer_row_layers"] != canvases*(288 if module.dense() else 217)):
                raise ValueError("the actual slot ports, gradient ports or row-layer census differ")
            native["slot_queries"] = dict(actual=dict(actual), reserved=dict(reserved), ports=ports)
    finally:
        handle.remove()
