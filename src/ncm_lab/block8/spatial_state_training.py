"""Frozen state initialization, the FP32 projection group and bounded exports."""

from pathlib import Path

import torch

from ncm_lab.training.closed_shards import ClosedShardReuse

from . import panel_evaluation as panels
from .interface_evaluation import EvaluationMeter
from .latent_weight_recovery import fingerprint_tree
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import reference, source_identity


ARMS = ("interpolation", "spatial")
SELECTED_BYTES = 8148430656


def initialize(run, model, arm, tokenizer):
    spec = run.plan["spatial_state"]
    if arm not in ARMS:
        raise ValueError("one of the independently initialized spatial-state roles is required")
    before = torch.get_rng_state().clone()
    model.enable_spatial_state(spec["models"][arm], tokenizer)
    if not torch.equal(before, torch.get_rng_state()):
        raise ValueError("adding the frozen state changed the caller's CPU RNG")
    added = {name: value for name, value in model.named_parameters() if name.startswith("spatial_state.")}
    actual = fingerprint_tree(added, run.meter.check)
    if (actual != spec["initialized_parameters"] or len(added) != 3
            or sum(value.numel() for value in added.values()) != 2693
            or any(value.dtype != torch.float32 for value in added.values())
            or model.spatial_state.transition.requires_grad or model.spatial_state.address.requires_grad
            or model.spatial_state.projection.count_nonzero()):
        raise ValueError("the added frozen coefficients and zero FP32 projection differ from registration")
    run.save(run.path / "spatial-state-initialization.json", dict(
        base_fingerprint=run.plan["expected_initial_fingerprint"], added_parameters=actual,
        model_spec=spec["models"][arm], state_fit=spec["state_fit"], caller_rng_unchanged=True))


def optimizer_group(model, optimizer):
    names = [name for name in optimizer.parameters if name.startswith("spatial_state.")]
    if names != ["spatial_state.projection"] or optimizer.parameters[names[0]].shape != (384, 7):
        raise ValueError("only the single FP32 spatial projection enters the third optimizer group")
    if model.spatial_state.transition.requires_grad or model.spatial_state.address.requires_grad:
        raise ValueError("the learned state coefficients must remain frozen during text fitting")
    optimizer.groups[1]["names"].remove(names[0])
    optimizer.groups.append(dict(name="spatial_state", names=names, lr=.003))


def before_update(context):
    context.spatial_projection_before = context.model.spatial_state.projection.detach().clone()


def after_update(run, context, metric):
    projection = context.model.spatial_state.projection
    run.reserve("state_observation_elements", 3*projection.numel())
    with torch.no_grad():
        change = float((projection-context.spatial_projection_before).norm())
    del context.spatial_projection_before
    result = dict(metric, projection_parameter_change_norm=change)
    return result


def export_with_closed_shards(run, context, configured, data, extra):
    from .training import EXPORT, _save_candidate

    spec, budget = run.plan["spatial_state"], EvaluationMeter(run)
    storage = spec["storage"]
    qualification = bounded_input(storage["serializer_qualification"], budget)
    layout = bounded_input(storage["layout"], budget)
    current = source_identity()
    if (qualification["status"] != "passed" or qualification["source_export"] != run.plan["checkpoint"]
            or any(current.get(name) != value for name, value in qualification["critical_source"].items())
            or layout["source_export"] != run.plan["checkpoint"]
            or layout["unmatched_wire_upper_bytes"] > storage["max_export_new_bytes"]
            or not 1 <= storage["max_export_new_bytes"] <= 2100000000):
        raise ValueError("the complete exact-source serializer and physical-layout qualification is required")
    previous = bounded_input(spec["predecessor"], budget)
    audit = bounded_input(spec["predecessor_audit"], budget)
    source_export = previous["checkpoint"]
    if "slot_queries" in run.plan:
        source_export = audit["exports"]["spatial"]["export"]
        if (run.plan["slot_queries"]["parent_arm"] != "spatial"
                or audit["exports"]["spatial"]["fingerprint"] != run.plan["expected_initial_fingerprint"]
                or context.model.spatial_state.specification() != previous["spatial_state"]["models"]["spatial"]):
            raise ValueError("the slot study requires the exact independently audited spatial endpoint")
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or source_export != run.plan["checkpoint"]):
        raise ValueError("closed reuse requires the audited unchanged common-start export")
    with panels.kernel_lock(Path(run.plan["checkpoint"]["manifest"]).parent / "sharing.lock"):
        parent = bounded_input(run.plan["checkpoint"], budget)
        if parent["weights"] != qualification["source_weights"]:
            raise ValueError("the qualified closed source weight binding changed")
        reuse = ClosedShardReuse(parent["weights"], max_new_bytes=storage["max_export_new_bytes"],
            check=run.meter.check, reserve_read=lambda count: run.reserve("asset_read_bytes", count),
            reserve_entries=lambda count: run.reserve("export_shards", count), reserve_space=run.storage)
        exported = _save_candidate(context.model, configured, data, run, EXPORT, context.state["step"], None,
                                   extra, closed_shards=reuse)
        proof = run.path / "closed-export-serialization.json"
        run.save(proof, dict(reuse.receipt(), export=exported,
                            qualification=storage["serializer_qualification"], layout=storage["layout"],
                            closed_source_authority=spec["predecessor_audit"]))
    return exported, reference(proof)
