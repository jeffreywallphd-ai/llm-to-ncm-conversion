"""Full-size no-loss reproduction and selected-gradient delivery gates."""

from copy import deepcopy
import math

import torch

from .curriculum_training import model_fingerprint
from .interface_training import resident_hashes, setup, update
from .predictive_state_targets import ROLES
from .predictive_state_training import criterion
from .slot_query_calibration import (
    causal, compare_outputs, digest, enable, gradient_comparison, gradient_reference, native, selected,
)
from .slot_query_diagnostics import placement_proof
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import canonical, reference
from ncm_lab.training.checkpoints import restore_rng, rng_state
from ncm_lab.training.losses import chunked_ce


def target_factory(run, context, coefficient):
    def base(head, states, labels, valid):
        loss = chunked_ce(head, states, labels, valid, context.options.head_chunk)
        return loss, loss.new_zeros(()), {}

    def prepare(row, draw, answer):
        teacher, averages = context.predictive_targets.lookup(row, draw, answer)
        run.reserve("predictive_target_rows", len(answer))
        run.reserve("predictive_vector_elements", len(answer)*teacher.shape[-1]*24)
        run.reserve("predictive_scalar_operations", len(answer)*teacher.shape[-1]*96)
        return criterion(base, teacher, averages, context.predictive_targets.mean,
                         context.predictive_targets.scale, context.arm, coefficient)

    return prepare


def gradient_digest(run, active):
    return digest({name: value.grad for name, value in active.items()}, run)


def selected_gradient_delivery(run, active, baseline):
    """Measure the auxiliary increment against the existing selected objective."""
    if set(active) != set(baseline):
        raise ValueError("the auxiliary comparison changed the selected parameter inventory")
    count = sum(value.numel() for value in active.values())
    run.reserve("state_observation_elements", 4*count)
    run.reserve("scalar_reductions", 8*count)
    totals = {name: [0., 0., 0.] for name in ("all", "backbone", "hierarchy", "spatial", "slot")}
    for name, parameter in active.items():
        if parameter.grad is None:
            raise ValueError("the predictive objective omitted a selected gradient")
        group = ("backbone" if name.startswith("backbone.") else
                 "slot" if name.startswith("slot_queries.") else
                 "spatial" if name.startswith("spatial_state.") else "hierarchy")
        old, current = baseline[name].flatten(), parameter.grad.detach().flatten()
        for start in range(0, current.numel(), 1048576):
            left = old[start:start+1048576].double()
            increment = current[start:start+1048576].double().cpu()-left
            if not bool(left.isfinite().all() and increment.isfinite().all()):
                raise ValueError("a selected predictive gradient contains nonfinite values")
            terms = (float(left.dot(left)), float(increment.dot(increment)), float(left.dot(increment)))
            for key in ("all", group):
                totals[key] = [a+b for a, b in zip(totals[key], terms, strict=True)]
            run.meter.check()
    result = {}
    for name, (base_square, extra_square, product) in totals.items():
        denominator = math.sqrt(base_square*extra_square)
        result[name] = dict(base_norm=math.sqrt(base_square), auxiliary_increment_norm=math.sqrt(extra_square),
            auxiliary_to_base_ratio=math.sqrt(extra_square/base_square) if base_square else None,
            auxiliary_base_cosine=product/denominator if denominator else None)
    if result["all"]["auxiliary_increment_norm"] <= 0 or result["slot"]["auxiliary_increment_norm"] <= 0:
        raise ValueError("the live predictive loss did not reach the selected weights and late slot offsets")
    return result


def zero_equal(expected, actual):
    for left, right in zip(expected["views"], actual["views"], strict=True):
        if any(left[key] != right[key] for key in ("id", "start", "length", "predictions", "ce", "states", "codes", "loss")):
            raise ValueError("zero predictive coefficient changed the old native output or exact objective")
        if any(left["components"][key] != right["components"][key] for key in ("text_ce", "latent_loss", "ar_ce")):
            raise ValueError("zero predictive coefficient changed an existing loss component")
    if expected["rng"] != actual["rng"] or expected["native_work"] != actual["native_work"]:
        raise ValueError("zero predictive coefficient changed native work or caller RNG")


def execute(run, plan):
    run.reserve("calibration_model_loads", 1)
    run.reserve("asset_read_bytes", 128*1024**3)
    context = setup(run, plan, ROLES[0], staging_copies=0)
    model, original = context.model, context.model.slot_queries
    initial = model_fingerprint(model, run.meter.check)
    buffers = digest(dict(model.named_buffers()), run)
    initial_rng = rng_state(context.sampler)
    targets = bounded_input(plan["spatial_state"]["targets"])
    public = [draw for batch in plan["spatial_state"]["calibration_batches"] for draw in batch]
    if len(public) != 40:
        raise ValueError("the no-loss geometry gate requires all forty original calibration windows")
    all_draws = bounded_input(plan["draws"])
    train_entries = list(context.predictive_targets.entries.values())
    extra = [entry for name in ("move_copy", "sort16", "long", "short")
             for entry in [item for item in train_entries if item["category"] == name][:8]]
    if len(extra) != 32:
        raise ValueError("each eligible training category needs eight preselected delivery witnesses")
    extra_draws = [all_draws[entry["update"]][entry["microview"]] for entry in extra]
    evidence = {}
    try:
        enable(model, None)
        restore_rng(initial_rng, context.sampler)
        baseline, active = native(run, context, public, targets, training=True)
        baseline_gradients = gradient_reference(run, active)
        model.zero_grad(set_to_none=True)
        with torch.inference_mode():
            baseline_inference, _ = native(run, context, public, targets, training=False)
        restore_rng(initial_rng, context.sampler)
        causal_baseline = causal(run, context, public)
        model.zero_grad(set_to_none=True)
        enable(model, plan["slot_queries"]["models"][ROLES[0]])
        restore_rng(initial_rng, context.sampler)
        dense, active = native(run, context, public, targets, training=True)
        evidence["geometry_training"] = dict(compare_outputs(baseline, dense),
            shared_gradients=gradient_comparison(run, active, baseline_gradients))
        offset_gradient = float(model.slot_queries.offsets.grad.float().norm())
        if not math.isfinite(offset_gradient) or offset_gradient <= 0:
            raise ValueError("the zero late-query geometry omitted its finite nonzero offset gradient")
        evidence["geometry_training"]["offset_gradient_norm"] = offset_gradient
        del baseline_gradients
        model.zero_grad(set_to_none=True)
        with torch.inference_mode():
            dense_inference, _ = native(run, context, public, targets, training=False)
        evidence["geometry_inference"] = compare_outputs(baseline_inference, dense_inference)
        restore_rng(initial_rng, context.sampler)
        causal_dense = causal(run, context, public)
        if causal_dense != causal_baseline:
            raise ValueError("zero late offsets changed the exact causal branch")
        evidence["exact_causal_parity"] = True
        model.zero_grad(set_to_none=True)
        restore_rng(initial_rng, context.sampler)
        no_loss, active = native(run, context, extra_draws, targets, training=True)
        original_gradient = gradient_digest(run, active)
        run.reserve("state_observation_elements", sum(value.numel() for value in active.values()))
        no_loss_gradients = {name: value.grad.detach().float().cpu().clone() for name, value in active.items()}
        evidence["zero_coefficient"] = {}
        live_gradients = {}
        for arm in ROLES:
            context.arm = arm
            model.zero_grad(set_to_none=True)
            restore_rng(initial_rng, context.sampler)
            zero, active = native(run, context, extra_draws, targets, training=True,
                                  criterion_factory=target_factory(run, context, 0.))
            zero_equal(no_loss, zero)
            if gradient_digest(run, active) != original_gradient:
                raise ValueError("zero predictive coefficient changed selected full-size gradients")
            evidence["zero_coefficient"][arm] = dict(status="passed", windows=32,
                supported=sum(draw["length"] for draw in extra_draws), selected_gradient=original_gradient,
                unchanged_native_states=True, unchanged_existing_losses=True, unchanged_rng=True)
            model.zero_grad(set_to_none=True)
            restore_rng(initial_rng, context.sampler)
            live, active = native(run, context, extra_draws, targets, training=True,
                                  criterion_factory=target_factory(run, context, 1.))
            for old, current in zip(no_loss["views"], live["views"], strict=True):
                if any(old[key] != current[key] for key in ("predictions", "ce", "states", "codes")):
                    raise ValueError("training-only targets changed the pre-update native emission")
            actual = gradient_digest(run, active)
            if actual == original_gradient:
                raise ValueError("the live predictive objective failed to reach selected full-size parameters")
            live_gradients[arm] = actual
            evidence.setdefault("live_coefficient", {})[arm] = dict(selected_gradient=actual,
                parameter_tensors=len(active), unchanged_preupdate_outputs=True,
                selected_gradient_delivery=selected_gradient_delivery(run, active, no_loss_gradients),
                contextual_loss=sum(row["components"]["predictive_context_loss"] for row in live["views"])/32,
                mean_loss=sum(row["components"]["predictive_average_loss"] for row in live["views"])/32)
        if live_gradients[ROLES[0]] == live_gradients[ROLES[1]]:
            raise ValueError("context-specific and mean targets have identical selected gradient delivery")
        del no_loss_gradients
        if model_fingerprint(model, run.meter.check) != initial or digest(dict(model.named_buffers()), run) != buffers:
            raise ValueError("zero-update qualification changed model parameters or buffers")
        model.zero_grad(set_to_none=True)
        evidence["placement"] = placement_proof(run, context, extra_draws[:8])
        model.slot_queries = original
        context.arm = ROLES[0]
        selected(model, plan)
        restore_rng(initial_rng, context.sampler)
        context.predictive_coefficient = 0.
        if hasattr(context, "prefix_execution_phase"):
            del context.prefix_execution_phase
        mixed = plan["short_goal"]["mixed_gate"]
        untouched = resident_hashes(run, context, buffers=True)
        before_state = deepcopy(context.state)
        before_optimizer = deepcopy(context.optimizer.state_dict())
        before_summary = deepcopy(context.optimizer.last_update_summary)
        run.reserve("state_observation_elements", 2*sum(value.numel() for value in context.optimizer.parameters.values()))
        before_parameters = {name: value.detach().cpu().clone() for name, value in context.optimizer.parameters.items()}
        run.reserve("predictive_calibration_updates", 1)
        run.reserve("calibration_native_calls", 8)
        run.reserve("calibration_anchor_calls", 8)
        run.reserve("calibration_backward_calls", 8)
        trace = dict(hierarchy_updates=[], view_losses=[])
        try:
            metric = update(run, context, mixed, targets, gate=True, trace=trace)
            state = resident_hashes(run, context, buffers=True)
            original_state = dict(context.state)
            original_state.pop("predictive_gradient_samples", None)
            state["training"] = canonical(original_state)
            previous = bounded_input(plan["predictive_state"]["no_loss_gate"])["result"]
            if state != previous["before"]:
                raise ValueError("the no-loss first update differs from the frozen Y selected model, optimizer or RNG")
            evidence["frozen_y_first_update"] = dict(status="passed", before=state,
                original_gate=plan["predictive_state"]["no_loss_gate"], metric=metric,
                gradients_before_clipping=trace["gradients_before_clipping"],
                gradients_after_clipping=trace["gradients_after_clipping"],
                model_optimizer_rng_and_buffers_exact=True,
                excluded_training_metadata=["predictive_gradient_samples"])
        finally:
            with torch.no_grad():
                for name, value in context.optimizer.parameters.items():
                    value.copy_(before_parameters[name])
            context.optimizer.groups = before_optimizer["groups"]
            context.optimizer.state = before_optimizer["state"]
            context.optimizer.rounding_draws = before_optimizer["rounding_draws"]
            context.optimizer.generator.set_state(before_optimizer["rounding_rng"])
            context.optimizer.last_update_summary = before_summary
            context.optimizer.zero_grad()
            context.state = before_state
            context.predictive_coefficient = 1.
            restore_rng(initial_rng, context.sampler)
        if resident_hashes(run, context, buffers=True) != untouched:
            raise ValueError("the disposable no-loss witness failed to restore its untouched calibration owner")
        evidence["frozen_y_first_update"]["calibration_owner_restored"] = True
    finally:
        model.slot_queries = original
        model.zero_grad(set_to_none=True)
    run.save(run.path/"predictive-state-qualification.json", dict(status="passed", evidence=evidence,
        source=plan["initial_executor"], initial_dense_fingerprint=initial,
        selected_parameters=311542432, total_parameters=8250619557, full_8b_optimizer_proven=False,
        disposable_optimizer_updates=1, fixed_fitting_steps_per_role=1280))
    proof = reference(run.path/"predictive-state-qualification.json")
    return dict(status="passed", qualification=proof, zero_coefficient_exact=True,
                fixed_initial_outputs=True, live_targets_reach_selected_parameters=True, artifacts=[proof])
