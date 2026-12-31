"""Precharged state computation, projection gradients and original native geometry."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256

import torch

from .short_goal_work import observed as native_observed


@contextmanager
def observed(run, context, *, expected_views=8, backward=True):
    model = context.model
    module = model.spatial_state
    arm = context.arm.split("-", 1)[0]
    slot_study = "slot_queries" in run.plan
    slot_queries = slot_study and getattr(model, "slot_queries", None) is not None
    arms = tuple(run.plan["slot_queries"]["models"]) if slot_study else ("interpolation", "spatial")
    if (module is None or module.observer is not None or arm not in arms
            or module.specification() != run.plan["spatial_state"]["models"][arm]
            or module.transition.requires_grad or module.address.requires_grad
            or backward and not module.projection.requires_grad):
        raise ValueError("the registered frozen state and its selected native projection are required")
    actual, observations = Counter(), []
    previous_diagnostic = model.diagnostic_observer
    delta, projected, read_rows = None, None, None

    def reserve(**amounts):
        for name, amount in amounts.items():
            run.reserve("state_"+name, int(amount))
        actual.update(amounts)

    def event(value):
        nonlocal read_rows
        if value["kind"] == "processor":
            nodes, channels, rounds = value["nodes"], value["channels"], value["rounds"]
            if (not 0 <= nodes <= 71 or channels not in (0, 1, 2) or rounds not in (0, 70)
                    or value["location_queries"] not in (0, 9)):
                raise ValueError("the actual state computation changed its declared geometry")
            reserve(processor_calls=1, node_rounds=nodes*channels*rounds,
                    dense_incidence_terms=value.get("dense_incidence_terms", 0),
                    location_scores=nodes*value["location_queries"],
                    coordinate_products=2*nodes*value["location_queries"])
        elif value["kind"] in ("projection", "projection_gradient"):
            if value["rows"] % 8 or value["inputs"] != 7 or value["outputs"] != 384:
                raise ValueError("the actual state projection changed its declared geometry")
            prefix = value["kind"]
            reserve(**{prefix+"_calls": value["rows"]//8,
                       prefix+"_products": value["rows"]*7*384})
        elif value["kind"] == "read":
            read_rows = None if backward else [trace(prediction, first=not observations)
                                               for prediction in value["predictions"]]
        else:
            raise ValueError("an unregistered state-work event was observed")

    def trace(prediction, *, first):
        graph = prediction.graph
        count = prediction.used_read.numel()
        if first and graph is not None:
            count += (prediction.spatial.numel()+prediction.interpolation.numel()+prediction.states.numel()
                      + prediction.first_hits.numel()+prediction.history.numel())
        if prediction.attention is not None:
            count += prediction.attention.numel()+prediction.locations.numel()+3*prediction.attention.shape[0]
        reserve(trace_values=count)
        reads = prediction.used_read.detach().cpu().contiguous()
        row = dict(kind="other" if graph is None else graph.kind, offset=0 if graph is None else graph.offset,
                   public_identity=None if graph is None else graph.identity(), condition=prediction.condition,
                   used_read=reads.tolist(), used_read_sha256=sha256(reads.numpy().tobytes()).hexdigest(),
                   predicted_distance=None if prediction.predicted_distance is None else int(prediction.predicted_distance))
        if first and graph is not None:
            def bitset(values):
                return sum(int(value) << index for index, value in enumerate(values))

            row.update(states_bitsets=[bitset(values) for values in prediction.states.cpu().tolist()],
                round_state_bitsets=[[bitset(values) for values in step] for step in prediction.history.cpu().tolist()],
                first_hits=prediction.first_hits.cpu().tolist(), spatial=prediction.spatial.cpu().tolist(),
                interpolation=prediction.interpolation.cpu().tolist())
        if prediction.attention is not None:
            attention = prediction.attention.double()
            entropy = -(attention*attention.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(-1)
            row.update(attention=prediction.attention.cpu().tolist(),
                       attention_argmax=prediction.attention.argmax(-1).cpu().tolist(),
                       attention_max_mass=prediction.attention.amax(-1).cpu().tolist(),
                       attention_entropy=entropy.cpu().tolist(),locations=prediction.locations.cpu().tolist())
        if prediction.donor_read is not None:
            row["donor_predicted_distance"] = (None if prediction.donor_read.predicted_distance is None
                                               else int(prediction.donor_read.predicted_distance))
            row["donor_public_identity"] = prediction.donor_read.graph.identity()
            row["donor_visible_offset"] = prediction.donor_read.graph.offset
        return row

    def capture_delta(_module, _args, output):
        nonlocal delta
        delta = output.detach()

    def capture_projection(_module, _args, output):
        nonlocal projected
        projected = output[0].detach()

    def refinement(level, slots, hidden, compact, residual, bridge, gate):
        if level == 31:
            if delta is None or projected is None or projected.shape != residual.shape:
                raise ValueError("the final state projection lacks its actual native residual witness")
            reserve(observation_elements=4*residual.numel()+bridge.numel())
            with torch.no_grad():
                original_norm = float((gate*delta).float().norm())
                projection_norm = float(projected.float().norm())
                observations.append(dict(original_gated_delta_norm=original_norm,
                    fp32_state_projection_norm=projection_norm,
                    cast_state_projection_norm=float(projected.to(residual).float().norm()),
                    projection_to_original_norm=projection_norm/max(original_norm, 1e-30),
                    combined_compact_residual_norm=float(residual.float().norm()),
                    combined_hidden_bridge_norm=float(bridge.float().norm())))
                if read_rows is not None:
                    observations[-1]["reads"] = read_rows
        if previous_diagnostic is not None:
            previous_diagnostic(level, slots, hidden, compact, residual, bridge, gate)

    hooks = [model.refinements[-1].network.register_forward_hook(capture_delta),
             module.register_forward_hook(capture_projection)]
    module.observer = event
    model.diagnostic_observer = refinement
    try:
        with native_observed(run, context, expected_views=expected_views, backward=backward,
                             allow_spatial_state=True, allow_slot_queries=slot_queries) as work:
            yield work
            canvases = work["actual"]["canvases"]
            expected_gradients = canvases if backward and torch.is_grad_enabled() else 0
            if (actual["projection_calls"] != canvases or actual["processor_calls"] < canvases
                    or actual["projection_gradient_calls"] != expected_gradients
                    or len(observations) != len(work["packets"])):
                raise ValueError("actual state work omitted a projection, gradient or final residual")
            work["spatial_state"] = dict(actual=dict(actual), observations=observations)
    finally:
        for hook in hooks:
            hook.remove()
        module.observer = None
        model.diagnostic_observer = previous_diagnostic
