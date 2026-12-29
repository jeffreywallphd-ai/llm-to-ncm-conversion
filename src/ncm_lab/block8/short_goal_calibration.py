"""Zero-update same-computation qualification of the instrumented objectives."""

from contextlib import nullcontext
from pathlib import Path

import torch

from . import panel_evaluation as panels
from .curriculum_data import parts
from .curriculum_training import model_fingerprint
from .interface_supervision import causal_copy_loss, select_parameters
from .interface_training import setup
from .latent_weight_recovery import fingerprint_tree
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .prefix_training import backbone_observation
from .separation_geometry import observed as geometry_observed
from .short_goal_training import causal_observer, observation
from .short_goal_work import observed
from .structured_eval.runtime import reference
from .training import example_loss
from ncm_lab.runtime.io import canonical_hash, read
from ncm_lab.training.checkpoints import restore_rng, rng_state
from ncm_lab.training.precision import check_gradients


def padded_target(run, context, row, draw, targets):
    value = read(panels.checked(targets["targets"][row["id"]]))
    tensor = value["tensor"]
    run.reserve("asset_read_bytes", 2 * Path(tensor["manifest"]).stat().st_size)
    fine = torch.load(panels.checked(tensor), map_location="cpu", weights_only=True)["fine"]
    if (fine.shape != (len(row["answer_ids"]), context.model.architecture.latent_width)
            or fine.dtype != torch.float32 or fine.requires_grad or not bool(fine.isfinite().all())):
        raise ValueError("the complete contextual FP32 target is required for parity")
    result = torch.zeros(1, 8, fine.shape[-1], device=context.settings["device"],
                         dtype=next(context.model.parameters()).dtype)
    result[0, :draw["length"]] = fine[draw["start"]:draw["start"] + draw["length"]].to(result)
    return result


def batch(run, context, draws, targets, *, causal, instrumented, native_role=None,
          expected_names=None, comparison_names=None):
    model = context.model
    selected = select_parameters(model, "causal_copy" if causal else "joint_copy")
    expected = run.plan["inventory"]["causal_names" if causal else "joint_names"]
    if expected_names is not None:
        expected = expected_names
    if sorted(selected) != expected or len(draws) != 8:
        raise ValueError("the exact selected subset and eight complete views are required")
    context.arm = native_role or ("causal" if causal else "direct")
    context.short_goal_views = []
    model.zero_grad(set_to_none=True)
    model.train()
    positions = sum(draw["length"] for draw in draws)
    details, captured, inputs, codes, answers = [], [], [], [], []
    current = {}

    def capture_inputs(_module, args):
        inputs.append(args[0].detach().cpu().tolist()[0])

    @torch.no_grad()
    def capture_head(_module, _args, states):
        if instrumented or current.get("captured"):
            return
        current["captured"] = True
        run.reserve("diagnostic_head_applications", 1)
        answer, prefix = current["answer"], current["prefix"]
        visible = states[:, len(prefix) - 1:] if causal else states
        logits = model.backbone.lm_head(visible.detach()).float()[0, :len(answer)]
        labels = torch.tensor(answer, device=logits.device)
        captured.append(dict(predictions=logits.argmax(-1).tolist(),
                             ce_by_slot=torch.nn.functional.cross_entropy(logits, labels, reduction="none").tolist()))

    def capture_codes(_module, _args, output):
        codes.append(canonical_hash(fingerprint_tree(output.cumulative_codes, run.meter.check)))
        if comparison_names is not None:
            answers.append(canonical_hash(fingerprint_tree(output.answer_states,run.meter.check)))

    hooks = [model.backbone.model.embed_tokens.register_forward_pre_hook(capture_inputs),
             model.backbone.model.norm.register_forward_hook(capture_head),
             model.register_forward_hook(capture_codes)]
    geometry = nullcontext([]) if causal else geometry_observed(model, run)
    native_observer = observed
    if getattr(model,"spatial_state",None) is not None:
        from .spatial_state_work import observed as spatial_observed

        native_observer = spatial_observed
    native_work = native_observer(run,context) if instrumented else nullcontext(None)
    try:
        with backbone_observation(run, context) as layers, geometry as shapes, native_work as work:
            for draw in draws:
                row = context.records[draw["id"]]
                [(start, prefix, answer)] = parts(row, draw, 8)
                context.prefix_execution_phase = "forward"
                current.clear()
                current.update(answer=answer, prefix=prefix, captured=False)
                first_input, first_code = len(inputs), len(codes)
                if causal:
                    run.reserve("calibration_anchor_calls", 1)
                    run.charge(source=len(prefix) + len(answer) - 1, answer=len(answer), steps=1)
                    observer = causal_observer(run, context, row, draw, answer) if instrumented else None
                    loss = causal_copy_loss(model, prefix, answer, context.options.head_chunk, observer=observer)
                    components, counts = dict(causal_ce=loss), []
                else:
                    target = padded_target(run, context, row, draw, targets)
                    run.reserve("calibration_native_calls", 1)
                    run.reserve("calibration_anchor_calls", 1)
                    run.charge(source=len(prefix) + 8, answer=len(answer), canvas=8, steps=1)
                    run.charge(source=len(prefix) + len(answer) - 1, answer=len(answer), steps=1)
                    criterion_context = observation(run, context, row, draw, answer) if instrumented else nullcontext(None)
                    with criterion_context as criterion, physical_updates(model) as updates:
                        loss, components, counts = example_loss(model, prefix, answer, target,
                            targets["scales"], context.options, native_criterion=criterion)
                    if len(updates) != 32 or len(counts) != 16:
                        raise ValueError("parity skipped an actual refinement or cumulative latent loss")
                wanted_inputs = [prefix + answer[:-1]] if causal else [prefix, prefix + answer[:-1]]
                if inputs[first_input:] != wanted_inputs or len(codes) - first_code != int(not causal):
                    raise ValueError("an objective changed the native prompt-only or causal shifted inputs")
                context.prefix_execution_phase = "backward"
                run.reserve("calibration_backward_calls", 1)
                run.charge(steps=1)
                (loss * (len(answer) / positions)).backward()
                packet = (context.short_goal_views[-1] if instrumented else captured[-1])
                details.append(dict(id=row["id"], start=start, length=len(answer), loss=float(loss.detach()),
                    components={name: float(value.detach()) for name, value in components.items()},
                    counts=counts, predictions=packet["predictions"], ce_by_slot=packet["ce_by_slot"],
                    native_ids=prefix if not causal else None, causal_ids=prefix + answer[:-1]))
        if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
            raise ValueError("a frozen parameter acquired a parity gradient")
        report = check_gradients(selected.values(), context.options.optimizer_tile_elements)
        norms = {name: check_gradients([value for key, value in selected.items()
                                      if key.startswith("backbone.") == backbone],
                                      context.options.optimizer_tile_elements).norm
                 for name, backbone in (("backbone", True), ("hierarchy", False))}
        if norms["backbone"] <= 0 or (not causal and norms["hierarchy"] <= 0) or (causal and norms["hierarchy"] != 0):
            raise ValueError("the selected objective has missing or unexpected group gradients")
        fingerprint_names = list(selected) if comparison_names is None else comparison_names
        if not set(fingerprint_names) <= selected.keys():
            raise ValueError("the comparison gradient roster must be selected by the actual model")
        result = dict(views=details, geometry=shapes, original_layer_execution=layers,
            code_fingerprints=codes, selected_names=sorted(selected), norm=report.norm, group_norms=norms,
            gradients_before_clipping=canonical_hash(fingerprint_tree(
                {name:selected[name].grad for name in fingerprint_names}, run.meter.check)),
            rng=canonical_hash(fingerprint_tree(rng_state(context.sampler), run.meter.check)),
            native_work=None if work is None else dict(work["actual"]))
        if comparison_names is not None:
            module = getattr(model,"spatial_state",None)
            result.update(gradient_fingerprint_names=sorted(fingerprint_names),
                answer_state_fingerprints=answers,
                shared_gradient_norm=check_gradients([selected[name] for name in fingerprint_names],
                                                     context.options.optimizer_tile_elements).norm,
                projection_gradient_norm=0. if module is None else float(module.projection.grad.float().norm()))
        return result
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)


def execute(run, plan, targets):
    run.reserve("calibration_model_loads", 1)
    run.reserve("asset_read_bytes", 128 * 1024**3)
    context = setup(run, plan, "direct", staging_copies=0)
    before = model_fingerprint(context.model, run.meter.check)
    buffers = canonical_hash(fingerprint_tree(dict(context.model.named_buffers()), run.meter.check))
    stamp = parameter_stamp(context.model)
    spec = plan["short_goal"]
    batches = (spec["mixed_gate"], spec["stress_gate"],
               spec["operation_gate"]["direct"], spec["operation_gate"]["short_goal"])
    if sum(map(len, batches)) != 32:
        raise ValueError("the complete 32-view original and operation calibration is required")
    refs = []
    compared = ("views", "geometry", "original_layer_execution", "code_fingerprints", "selected_names",
                "norm", "group_norms", "gradients_before_clipping", "rng")
    for index, draws in enumerate(batches):
        for causal in (False, True):
            state = rng_state(context.sampler)
            original = batch(run, context, draws, targets, causal=causal, instrumented=False)
            restore_rng(state, context.sampler)
            candidate = batch(run, context, draws, targets, causal=causal, instrumented=True)
            if any(original[key] != candidate[key] for key in compared):
                raise ValueError("same-objective instrumentation changed the zero-update computation")
            path = run.path / (f"parity-{index}-" + ("causal" if causal else "native") + ".json")
            run.save(path, dict(status="passed", batch=index, objective="causal" if causal else "native",
                               original=original, instrumented=candidate))
            refs.append(reference(path))
    after = model_fingerprint(context.model, run.meter.check)
    if (before != after or before != plan["expected_initial_fingerprint"] or parameter_stamp(context.model) != stamp
            or canonical_hash(fingerprint_tree(dict(context.model.named_buffers()), run.meter.check)) != buffers):
        raise ValueError("zero-update calibration changed the original checkpoint")
    return dict(status="passed", actual_views=32, objectives=2, instrumented_comparisons=8,
                optimizer_updates=0, initial_fingerprint=before, final_fingerprint=after, artifacts=refs)
