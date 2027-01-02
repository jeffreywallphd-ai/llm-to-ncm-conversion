"""Matched slot-query initialization, selected weights and optimizer groups."""

import torch

from .latent_weight_recovery import fingerprint_tree
from .predictive_state_targets import ROLES, STUDY_SCHEMA


ARMS = ("slotlate", "slotearly")
LAYERS = (0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35)
SELECTED_PARAMETERS = 311542432
SELECTED_BYTES = 3115462464
METRIC_ROW_BYTES = 24000
METRIC_TRACE_BYTES = 32*1024**2


def registered_arms(plan):
    if "predictive_state" in plan or plan.get("schema") == STUDY_SCHEMA:
        if ("predictive_state" not in plan or plan.get("schema") != STUDY_SCHEMA
                or set(plan["slot_queries"]["models"]) != set(ROLES)
                or any(value["mode"] != "late" for value in plan["slot_queries"]["models"].values())):
            raise ValueError("predictive fits require their distinct registered late-placement roles")
        return ROLES
    return ARMS


def selected_names(model):
    projections = {
        f"backbone.model.layers.{index}.self_attn.{kind}_proj.weight"
        for index in LAYERS for kind in ("q", "v")
    }
    frozen = {"spatial_state.transition", "spatial_state.address"}
    hierarchy = {name for name, _ in model.named_parameters()
                 if not name.startswith("backbone.") and name not in frozen}
    return sorted(projections | hierarchy)


def initialize(run, model, arm):
    spec = run.plan["slot_queries"]
    if (arm not in registered_arms(run.plan) or model.spatial_state is None or model.slot_queries is not None
            or model.spatial_state.specification() != run.plan["spatial_state"]["models"][arm]):
        raise ValueError("the closed spatial parent and one registered slot placement are required")
    before = torch.get_rng_state().clone()
    model.enable_slot_queries(spec["models"][arm])
    if not torch.equal(before, torch.get_rng_state()):
        raise ValueError("adding zero child queries changed the caller's CPU RNG")
    added = {name: value for name, value in model.named_parameters() if name.startswith("slot_queries.")}
    actual = fingerprint_tree(added, run.meter.check)
    if (actual != spec["initialized_parameters"] or list(added) != ["slot_queries.offsets"]
            or added["slot_queries.offsets"].dtype != torch.float32
            or added["slot_queries.offsets"].count_nonzero()):
        raise ValueError("the new child matrix differs from its sealed zero FP32 initialization")
    run.save(run.path / "slot-query-initialization.json", dict(
        base_fingerprint=run.plan["expected_initial_fingerprint"], added_parameters=actual,
        model_spec=spec["models"][arm], caller_rng_unchanged=True))


def select(model, active, inventory):
    expected = selected_names(model)
    if expected != inventory["joint_names"] or not set(expected) <= active.keys():
        raise ValueError("the exact twelve-layer Q/V and native tensor inventory is required")
    chosen = set(expected)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in chosen)
        parameter.grad = None
    selected = {name: parameter for name, parameter in active.items() if name in chosen}
    if (sum(parameter.numel() for parameter in selected.values()) != inventory["joint_parameters"]
            or sum(parameter.numel() for parameter in selected.values()
                   if parameter.dtype == torch.float32) != inventory["fp32_selected_parameters"]):
        raise ValueError("the selected native values or FP32 recovery inventory differ")
    return selected


def optimizer_group(model, optimizer):
    name = "slot_queries.offsets"
    if (name not in optimizer.parameters or model.slot_queries is None
            or optimizer.parameters[name] is not model.slot_queries.offsets
            or model.slot_queries.offsets.dtype != torch.float32):
        raise ValueError("the single FP32 child matrix must enter its own optimizer group")
    optimizer.groups[1]["names"].remove(name)
    optimizer.groups.append(dict(name="slot_queries", names=[name], lr=.003))


def before_update(context):
    context.slot_offsets_before = context.model.slot_queries.offsets.detach().clone()


def after_update(run, context, metric):
    offsets = context.model.slot_queries.offsets
    run.reserve("state_observation_elements", 3*offsets.numel())
    with torch.no_grad():
        change = float((offsets-context.slot_offsets_before).norm())
        norm = float(offsets.norm())
    del context.slot_offsets_before
    return dict(metric, slot_parameter_change_norm=change, slot_parameter_norm=norm)
