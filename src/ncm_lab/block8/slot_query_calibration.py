"""Full-size zero-update arithmetic, shared-gradient and placement qualification."""

import math

import torch

from .curriculum_data import parts
from .curriculum_training import model_fingerprint
from .interface_supervision import causal_copy_loss
from .interface_training import setup
from .latent_weight_recovery import fingerprint_tree
from .opd_training import physical_updates
from .separation_geometry import observed as geometry_observed
from .short_goal_calibration import padded_target
from .slot_query_plan import ARMS
from .slot_query_work import observed as slot_observed
from .spatial_input_plan import bounded_input
from .spatial_state_work import observed as state_observed
from .structured_eval.runtime import reference
from .training import example_loss
from ncm_lab.runtime.io import canonical_hash
from ncm_lab.training.checkpoints import restore_rng, rng_state


def digest(value, run):
    return canonical_hash(fingerprint_tree(value, run.meter.check))


def enable(model, spec):
    model.slot_queries = None
    if spec is not None:
        model.enable_slot_queries(spec)


def selected(model, plan, *, causal=False):
    names = set(plan["inventory"]["causal_names" if causal else "joint_names"])
    ordered = dict(model.named_parameters())
    if model.slot_queries is None:
        names.discard("slot_queries.offsets")
    if not names <= ordered.keys():
        raise ValueError("calibration requires the exact shared selected tensor inventory")
    for name, value in ordered.items():
        value.requires_grad_(name in names)
        value.grad = None
    return {name: value for name, value in ordered.items() if name in names}


def native(run, context, draws, targets, *, training, criterion_factory=None):
    model = context.model
    active = selected(model, run.plan)
    model.train(training)
    total = sum(draw["length"] for draw in draws)
    packets, current = [], {}
    blocked = sorted(set(context.tokenizer.all_special_ids)-set(run.plan["eos_ids"]))

    @torch.no_grad()
    def output(_module, _args, value):
        answer = current["answer"]
        run.reserve("calibration_head_applications", 1)
        run.reserve("state_observation_elements", value.answer_states.numel())
        logits = model.backbone.lm_head(value.answer_states).float()[0, :len(answer)]
        labels = torch.tensor(answer, device=logits.device)
        current["ce"] = torch.nn.functional.cross_entropy(logits, labels, reduction="none").tolist()
        if blocked:
            logits[:, blocked] = -torch.inf
        current["predictions"] = logits.argmax(-1).tolist()
        current["states"] = digest(value.answer_states, run)
        current["codes"] = digest(value.cumulative_codes, run)

    observer = state_observed if model.slot_queries is None else slot_observed
    handle = model.register_forward_hook(output)
    try:
        with geometry_observed(model, run) as geometry, observer(
                run, context, expected_views=len(draws), backward=training) as work:
            for draw in draws:
                row = context.records[draw["id"]]
                [(_, prefix, answer)] = parts(row, draw, 8)
                current.clear()
                current["answer"] = answer
                context.prefix_execution_phase = "forward"
                run.reserve("calibration_native_calls", 1)
                run.charge(source=len(prefix)+8, answer=len(answer), canvas=8, steps=1)
                if training:
                    target = padded_target(run, context, row, draw, targets)
                    run.reserve("calibration_anchor_calls", 1)
                    run.charge(source=len(prefix)+len(answer)-1, answer=len(answer), steps=1)
                    native_criterion = None if criterion_factory is None else criterion_factory(row, draw, answer)
                    with physical_updates(model) as updates:
                        loss, components, counts = example_loss(model, prefix, answer, target,
                            targets["scales"], context.options, native_criterion=native_criterion)
                    if len(updates) != 32 or len(counts) != 16:
                        raise ValueError("the zero-update objective omitted hierarchy work or supported targets")
                    context.prefix_execution_phase = "backward"
                    run.reserve("calibration_backward_calls", 1)
                    run.charge(steps=1)
                    (loss*(len(answer)/total)).backward()
                    objective = dict(loss=float(loss.detach()),
                                     components={key: float(value.detach()) for key, value in components.items()})
                else:
                    ids = torch.tensor([prefix], device=next(model.parameters()).device)
                    model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
                    objective = {}
                packets.append(dict(id=row["id"], start=draw["start"], length=len(answer),
                    predictions=current["predictions"], ce=current["ce"], states=current["states"],
                    codes=current["codes"], **objective))
        if training and any(value.grad is None for value in active.values()):
            raise ValueError("a selected calibration parameter omitted its actual gradient")
        if any(value.grad is not None for value in model.parameters() if not value.requires_grad):
            raise ValueError("a frozen calibration parameter acquired a gradient")
        return dict(views=packets, geometry=geometry, native_work=dict(work["actual"]),
                    pooled_ce=sum(sum(row["ce"]) for row in packets)/total,
                    rng=digest(rng_state(context.sampler), run)), active
    finally:
        handle.remove()


def gradient_reference(run, active):
    shared = {name: value for name, value in active.items() if name != "slot_queries.offsets"}
    run.reserve("state_observation_elements", sum(value.numel() for value in shared.values()))
    return {name: value.grad.detach().float().cpu().clone() for name, value in shared.items()}


def gradient_comparison(run, active, baseline):
    run.reserve("state_observation_elements", 2*sum(value.numel() for value in baseline.values()))
    run.reserve("scalar_reductions", 6*sum(value.numel() for value in baseline.values()))
    accumulators = {name: [0., 0., 0.] for name in ("all", "backbone", "hierarchy", "spatial")}
    for name, original in baseline.items():
        current = active[name].grad.detach().flatten()
        reference_values = original.flatten()
        group = "backbone" if name.startswith("backbone.") else (
            "spatial" if name == "spatial_state.projection" else "hierarchy")
        for start in range(0, current.numel(), 1048576):
            left = reference_values[start:start+1048576].double()
            right = current[start:start+1048576].double().cpu()
            if not bool(left.isfinite().all() and right.isfinite().all()):
                raise ValueError("the shared native gradient contains nonfinite values")
            terms = [float(left.dot(right)), float(left.dot(left)), float(right.dot(right))]
            for key in ("all", group):
                accumulators[key] = [a+b for a, b in zip(accumulators[key], terms, strict=True)]
            run.meter.check()
    result = {}
    for name, (product, old_square, new_square) in accumulators.items():
        if min(old_square, new_square) <= 0:
            raise ValueError("an expected shared native gradient group is inactive")
        cosine = product/math.sqrt(old_square*new_square)
        ratio = math.sqrt(new_square/old_square)
        if cosine < .90 or not .75 <= ratio <= 4/3:
            raise ValueError("the deployed dense geometry exceeds the registered shared-gradient tolerance")
        result[name] = dict(cosine=cosine, norm_ratio=ratio)
    return result


def compare_outputs(baseline, candidate):
    left = [token for row in baseline["views"] for token in row["predictions"]]
    right = [token for row in candidate["views"] for token in row["predictions"]]
    agreement = sum(a == b for a, b in zip(left, right, strict=True))/len(left)
    drift = candidate["pooled_ce"]-baseline["pooled_ce"]
    if agreement < .95 or abs(drift) > .10:
        raise ValueError("the deployed dense geometry exceeds its supported greedy or CE tolerance")
    return dict(supported_positions=len(left), greedy_agreement=agreement, pooled_ce_drift=drift)


def causal(run, context, draws):
    active = selected(context.model, run.plan, causal=True)
    context.model.train()
    total, packets = sum(draw["length"] for draw in draws), []
    for draw in draws:
        row = context.records[draw["id"]]
        [(_, prefix, answer)] = parts(row, draw, 8)
        run.reserve("calibration_anchor_calls", 1)
        run.charge(source=len(prefix)+len(answer)-1, answer=len(answer), steps=1)
        loss = causal_copy_loss(context.model, prefix, answer, context.options.head_chunk)
        run.reserve("calibration_backward_calls", 1)
        run.charge(steps=1)
        (loss*(len(answer)/total)).backward()
        packets.append(float(loss.detach()))
    return dict(losses=packets, gradients=digest({name: value.grad for name, value in active.items()}, run),
                rng=digest(rng_state(context.sampler), run))


def execute(run, plan):
    run.reserve("calibration_model_loads", 1)
    run.reserve("asset_read_bytes", 128*1024**3)
    context = setup(run, plan, "slotlate", staging_copies=0)
    model, original = context.model, context.model.slot_queries
    before = model_fingerprint(model, run.meter.check)
    buffers = digest(dict(model.named_buffers()), run)
    initial_rng = rng_state(context.sampler)
    targets = bounded_input(plan["spatial_state"]["targets"])
    draws = [draw for batch in plan["spatial_state"]["calibration_batches"] for draw in batch]
    if not 32 <= len(draws) <= 40:
        raise ValueError("the complete bounded public calibration roster is required")
    evidence, dense_training, dense_inference = [], None, None
    try:
        enable(model, None)
        restore_rng(initial_rng, context.sampler)
        baseline, active = native(run, context, draws, targets, training=True)
        gradients = gradient_reference(run, active)
        model.zero_grad(set_to_none=True)
        with torch.inference_mode():
            baseline_inference, _ = native(run, context, draws, targets, training=False)
        model.zero_grad(set_to_none=True)
        restore_rng(initial_rng, context.sampler)
        causal_baseline = causal(run, context, draws)
        model.zero_grad(set_to_none=True)
        baseline_path = run.path/"baseline-numerics.json"
        run.save(baseline_path, dict(training=baseline, inference=baseline_inference, causal=causal_baseline))
        evidence.append(reference(baseline_path))
        for arm in ARMS:
            context.arm = arm
            enable(model, plan["slot_queries"]["models"][arm])
            restore_rng(initial_rng, context.sampler)
            trained, active = native(run, context, draws, targets, training=True)
            comparison = compare_outputs(baseline, trained)
            comparison["shared_gradients"] = gradient_comparison(run, active, gradients)
            offset_gradient = float(model.slot_queries.offsets.grad.float().norm())
            if not math.isfinite(offset_gradient) or offset_gradient <= 0:
                raise ValueError("both placements require a finite nonzero learned-offset gradient")
            shared_digest = digest({name: value.grad for name, value in active.items()
                                    if name != "slot_queries.offsets"}, run)
            packet = dict(views=trained["views"], gradients=shared_digest, rng=trained["rng"])
            if dense_training is not None and dense_training != packet:
                raise ValueError("the two zero-offset dense roles differ in exact shared training arithmetic")
            dense_training = packet
            model.zero_grad(set_to_none=True)
            with torch.inference_mode():
                inferred, _ = native(run, context, draws, targets, training=False)
            comparison["inference"] = compare_outputs(baseline_inference, inferred)
            if dense_inference is not None and dense_inference != inferred["views"]:
                raise ValueError("the two zero-offset dense roles differ in exact inference arithmetic")
            dense_inference = inferred["views"]
            restore_rng(initial_rng, context.sampler)
            causal_candidate = causal(run, context, draws)
            if causal_candidate != causal_baseline:
                raise ValueError("the child module changed the exact same-weight causal control")
            model.zero_grad(set_to_none=True)
            path = run.path/("zero-numerics-"+arm+".json")
            run.save(path, dict(status="passed", arm=arm, training=trained, inference=inferred,
                comparison=comparison, offset_gradient_norm=offset_gradient,
                exact_causal_parity=True, shared_gradient_fingerprint=shared_digest))
            evidence.append(reference(path))
        del gradients
        from .slot_query_diagnostics import placement_proof

        for arm in ARMS:
            context.arm = arm
            enable(model, plan["slot_queries"]["models"][arm])
            proof = placement_proof(run, context, draws[:8])
            path = run.path/("nonzero-placement-"+arm+".json")
            run.save(path, proof)
            evidence.append(reference(path))
    finally:
        model.slot_queries = original
        model.zero_grad(set_to_none=True)
        restore_rng(initial_rng, context.sampler)
    if (model_fingerprint(model, run.meter.check) != before or digest(dict(model.named_buffers()), run) != buffers
            or context.optimizer.state or context.optimizer.rounding_draws):
        raise ValueError("zero-update calibration changed model values, buffers or untouched optimizer state")
    return dict(status="passed", optimizer_updates=0, calibration_views=len(draws),
                dense_roles_mutually_exact=True, exact_causal_parity=True,
                initial_fingerprint=before, final_fingerprint=before, artifacts=evidence)
