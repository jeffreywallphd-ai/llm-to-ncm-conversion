"""Full-hierarchy memorization gate and matched hard-anchor/full-distribution updates."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
import random

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ncm_lab.block8.opd_data import open_data, load_labels, target_tensors
from ncm_lab.block8.pilot import warm_model, published_result
from ncm_lab.block8.pilot_eval import evaluate, checked_report
from ncm_lab.block8.runtime import admission, checked, charge_write
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss
from ncm_lab.embedded.cache import causal_text_states
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.io import atomic_json, canonical_hash, read, reference, implementation_hash
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.losses import auxiliary_loss
from ncm_lab.training.optimizer import TiledAdamW


@contextmanager
def physical_updates(model):
    """Observe real refinements independently of the 36 backbone-layer trace."""
    previous = model.diagnostic_observer
    observed = []

    def observer(level, slots, hidden, compact, residual, bridge, gate):
        if (
            level != len(observed)
            or level >= 32
            or slots != model.architecture.resolutions[level]
            or hidden.shape[1] != slots
            or compact.shape[1] != slots
        ):
            raise ValueError("hierarchy refinement order or actual position geometry changed")
        observed.append(dict(update=level, positions=slots))
        if previous is not None:
            previous(level, slots, hidden, compact, residual, bridge, gate)

    model.diagnostic_observer = observer
    try:
        yield observed
        if len(observed) != 32:
            raise ValueError("all 32 physical hierarchy refinements required")
    finally:
        model.diagnostic_observer = previous


def checkpoint_memory(model):
    """Return unused CUDA cache to shared RAM before streaming a full recovery."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        return dict(device=str(device), cache_released=False)
    torch.cuda.synchronize(device)
    before = dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device))
    torch.cuda.empty_cache()
    after = dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device))
    return dict(device=str(device), cache_released=True, before=before, after=after)


def full_kl(head, states, log_targets, chunk_positions=8):
    """Exact forward KL over the entire vocabulary, averaged over valid positions."""
    if (
        states.ndim != 2
        or log_targets.ndim != 2
        or states.shape[0] != log_targets.shape[0]
        or not states.shape[0]
    ):
        raise ValueError("KL target/state position mismatch")
    if (
        log_targets.requires_grad
        or log_targets.dtype != torch.float32
        or log_targets.shape[-1] != head.weight.shape[0]
    ):
        raise ValueError("detached FP32 full-vocabulary teacher log probabilities required")
    if not 1 <= chunk_positions <= 8 or not bool(log_targets.isfinite().all()):
        raise ValueError("finite bounded KL targets required")
    total = states.new_zeros((), dtype=torch.float32)
    for start in range(0, states.shape[0], chunk_positions):

        def term(x, weight, teacher):
            predicted = F.linear(x, weight).float().log_softmax(-1)
            return F.kl_div(predicted, teacher, log_target=True, reduction="sum")

        args = (
            states[start : start + chunk_positions],
            head.weight,
            log_targets[start : start + chunk_positions].detach(),
        )
        total = total + (
            checkpoint(term, *args, use_reentrant=False) if torch.is_grad_enabled() else term(*args)
        )
    return total / states.shape[0]


def distribution_loss(model, context, tokens, values, scales, options, eos_ids=()):
    """Only committed context enters the native forward API; teacher data stay external."""
    length = len(tokens)
    if not context or not 1 <= length <= 8:
        raise ValueError("bounded OPD block required")
    device = next(model.parameters()).device
    ids = torch.tensor([context], device=device)
    with physical_updates(model) as updates:
        output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    if len(output.trace) != model.architecture.blocks or len(output.cumulative_codes) != 16:
        raise ValueError("all 32 physical hierarchy updates and sixteen targets required")
    teacher = values["log_probs"].detach()
    if teacher.shape[0] != length or values["fine"].shape != (length, model.architecture.latent_width):
        raise ValueError("OPD target lengths differ from the actual scored block")
    text = full_kl(model.backbone.lm_head, output.answer_states[0, :length], teacher, options.head_chunk)
    fine = torch.zeros(1, 8, model.architecture.latent_width, device=device, dtype=output.answer_states.dtype)
    fine[0, :length] = values["fine"].detach().to(fine.dtype)
    valid = torch.arange(8, device=device)[None] < length
    latent, _, counts = auxiliary_loss(
        output.cumulative_codes, fine, valid, model.architecture.resolutions, scales
    )
    clean = torch.tensor([context + tokens[:-1]], device=device)
    states = causal_text_states(
        model.backbone,
        clean,
        checkpoint_layers=model.training and model.architecture.activation_checkpointing,
    )[0, len(context) - 1 :]
    ar = full_kl(model.backbone.lm_head, states, teacher, options.head_chunk)
    with torch.no_grad():
        logits = model.backbone.lm_head(output.answer_states[0, :length]).float()
        logp = logits.log_softmax(-1)
        native_top1 = logits.argmax(-1)
        diagnostics = dict(
            physical_updates=len(updates),
            teacher_probability_of_student_top1=float(teacher.exp().gather(-1, native_top1[:, None]).mean()),
            student_eos_probability=float(logp.exp()[:, list(eos_ids)].sum(-1).mean()) if eos_ids else 0.0,
            teacher_eos_probability=float(teacher.exp()[:, list(eos_ids)].sum(-1).mean()) if eos_ids else 0.0,
            student_entropy=float(-(logp.exp() * logp).sum(-1).mean()),
            teacher_entropy=float(-(teacher.exp() * teacher).sum(-1).mean()),
            teacher_top1_agreement=float(logits.argmax(-1).eq(teacher.argmax(-1)).float().mean()),
            maximum_confidence=float(logp.exp().amax(-1).mean()),
        )
    return (
        text + options.auxiliary_weight * latent + options.ar_weight * ar,
        dict(native_kl=text, latent_loss=latent, ar_kl=ar),
        counts,
        diagnostics,
    )


@torch.inference_mode()
def overfit_measure(run, model, data, plan, policy, step, weights):
    path = run.root / "overfit" / f"step-{step:06d}.json"
    if path.exists():
        saved = read(path)
        if saved["plan"] != run.plan_ref or saved["weights"] != weights:
            raise ValueError("overfit report plan or exact weights changed")
        return saved
    model.eval()
    counts, correct, slot_counts, slot_correct = 0, 0, Counter(), Counter()
    exact, eos_correct, eos_total, ce_total = 0, 0, 0, 0.0
    rows = []
    for view in plan["overfit_views"]:
        context, truth = data.view(view["parent"], view["start"])
        run.meter.charge(source=len(context) + 8, answer=len(truth), canvas=8, steps=1)
        ids = torch.tensor([context], device=next(model.parameters()).device)
        with physical_updates(model) as updates:
            output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
        if len(output.trace) != model.architecture.blocks or len(output.cumulative_codes) != 16:
            raise ValueError("overfit probe skipped a physical hierarchy update")
        logits = model.backbone.lm_head(output.answer_states)[0].float()
        pred = logits.argmax(-1).tolist()
        matching = [p == t for p, t in zip(pred, truth)]
        ce_total += float(
            F.cross_entropy(logits[: len(truth)], torch.tensor(truth, device=ids.device), reduction="sum")
        )
        counts += len(truth)
        correct += sum(matching)
        exact += int(all(matching))
        for i, value in enumerate(matching):
            slot_counts[i] += 1
            slot_correct[i] += int(value)
        if view["role"] == "terminal":
            eos_total += 1
            first = next((i for i, t in enumerate(pred) if t in plan["eos_ids"]), None)
            eos_correct += int(first == len(truth) - 1)
        rows.append(
            dict(
                **view,
                predicted_ids=pred,
                reference_ids=truth,
                exact=all(matching),
                updates=len(updates),
            )
        )
    value = dict(
        plan=run.plan_ref,
        step=step,
        weights=weights,
        examples=len(rows),
        positions=counts,
        token_accuracy=correct / counts,
        exact_block_accuracy=exact / len(rows),
        mean_ce=ce_total / counts,
        eos_accuracy=eos_correct / eos_total,
        slot_accuracy=[slot_correct[i] / slot_counts[i] for i in range(8)],
        cases=rows,
        scope="held-in reference-prefix memorization; not held-out or complete-answer quality",
    )
    value["passes"] = (
        value["token_accuracy"] >= policy.gate_token_accuracy
        and value["exact_block_accuracy"] >= policy.gate_exact_accuracy
        and value["eos_accuracy"] >= policy.gate_eos_accuracy
        and min(value["slot_accuracy"]) >= policy.gate_slot_accuracy
        and value["mean_ce"] <= policy.gate_max_ce
    )
    run.save_json(path, value)
    run.event(
        "overfit_evaluation",
        step=step,
        token_accuracy=value["token_accuracy"],
        exact_block_accuracy=value["exact_block_accuracy"],
        eos_accuracy=value["eos_accuracy"],
        passes=value["passes"],
    )
    return value


def train(run, plan, settings, policy, arm, start, end):
    overfit = arm == "overfit"
    options = policy.optimization(overfit)
    configured = dict(
        settings,
        training=asdict(options),
        identity=plan["identity"],
        implementation_sha256=implementation_hash(),
    )
    base, targets, data = open_data(plan, settings)
    try:
        admission(run, configured, training=True, kind="generator", data=base)
        torch.manual_seed(policy.seed)
        model, tokenizer = warm_model(plan, settings)
        optimizer = TiledAdamW(
            model.named_parameters(),
            lr=options.learning_rate,
            new_lr=options.new_learning_rate,
            weight_decay=options.weight_decay,
            tile_elements=options.optimizer_tile_elements,
            seed=options.optimizer_seed,
        )
        schedule = Schedule(options.steps, options.warmup_steps, options.minimum_lr_ratio)
        peaks = [g["lr"] for g in optimizer.groups]
        sampler = random.Random(policy.seed)
        metadata = dict(
            schema="block8_opd_recovery_v1",
            plan=run.plan_ref,
            arm=arm,
            checkpoint=plan["checkpoint"],
            prepared=plan["prepared"],
            codec=plan["codec"],
            optimization=asdict(options),
            protocol=plan["supervision"],
            draw_plan_sha256=canonical_hash(plan["draws"]),
            overfit_views_sha256=canonical_hash(plan["overfit_views"]),
        )
        identity = canonical_hash(metadata)
        sidecar = run.root / f"recovery-{arm}.json"
        state = dict(
            step=0,
            scheduler=schedule.state(peaks, 0),
            seen_views=[],
            seen_parents=[],
            anchor_positions=0,
            distill_positions=0,
            terminal_anchors=0,
            consecutive_passes=0,
            last_overfit_step=-1,
            last_evaluated_step=0,
            gate_passed=False,
            completed_labels={},
        )
        recovery = None
        if sidecar.exists():
            saved = read(sidecar)
            recovery = saved["checkpoint"]
            reader = CheckpointReader(checked(recovery), identity=identity, check=run.meter.check)
            if reader.materialize(reader.field("metadata")) != metadata:
                raise ValueError("OPD recovery contract changed")
            reader.load_model(model)
            state = reader.materialize(reader.field("training"))
            if state["scheduler"] != schedule.state(peaks, state["step"]):
                raise ValueError("OPD recovery scheduler differs")
            if state["step"]:
                schedule.apply(optimizer, peaks, state["step"])
            reader.load_optimizer(optimizer)
            restore_rng(reader.materialize(reader.field("rng")), sampler)
            if saved.get("evaluated_step") == state["step"]:
                checked_report(saved["evaluation"])
                state["last_evaluated_step"] = state["step"]
            if overfit and saved.get("overfit_state", {}).get("step") == state["step"]:
                update = saved["overfit_state"]
                report = read(checked(update["report"]))
                if report["weights"] != recovery:
                    raise ValueError("overfit recovery measurement uses different weights")
                for key in ("consecutive_passes", "last_overfit_step", "gate_passed"):
                    state[key] = update[key]
        if not (0 <= state["step"] <= end) or (not overfit and state["step"] < start):
            raise ValueError("OPD chunk cannot skip or rewind completed updates")
        seen = set(state["seen_parents"])
        views = set(map(tuple, state["seen_views"]))
        labels = {}
        label_ref = None
        if not overfit:
            result_ref = published_result(run.root, f"{arm}-label-{end:06d}")
            if not result_ref:
                raise ValueError("training needs a sealed teacher-target job")
            expected = read(checked(result_ref))["labels"]
            checked(expected)
            labels, label_ref = load_labels(run.root, arm, end, run.plan_ref)
            if label_ref != expected:
                raise ValueError("teacher target manifest differs from sealed job")
            if str(end) in state["completed_labels"] and state["completed_labels"][str(end)] != label_ref:
                raise ValueError("recovery used different frozen targets")
            state["completed_labels"][str(end)] = label_ref
        scales = read(checked(plan["prepared"]))["scales"]

        def save():
            nonlocal recovery
            state["seen_parents"], state["seen_views"] = sorted(seen), sorted(views)
            memory = checkpoint_memory(model)
            run.event("checkpoint_writing", step=state["step"], allocator=memory)
            payload = recovery_payload(model, optimizer, identity, metadata, state, sampler)
            value = save_checkpoint(
                run.path / "checkpoints", payload, meter=run.meter, shard_bytes=options.shard_bytes
            )
            recovery = reference(value["manifest"])
            atomic_json(
                sidecar, dict(checkpoint=recovery, step=state["step"], gate_passed=state["gate_passed"])
            )
            run.event("recovery_checkpoint", step=state["step"], checkpoint=recovery)
            versions = sorted(
                (run.path / "checkpoints").glob("version-*/manifest.json"), key=lambda p: p.stat().st_mtime_ns
            )
            for obsolete in versions[:-2]:
                import shutil

                shutil.rmtree(obsolete.parent)

        def check_overfit():
            report = overfit_measure(
                run, model, data, plan, policy, state["step"], recovery or plan["checkpoint"]
            )
            if state["last_overfit_step"] != state["step"]:
                state["consecutive_passes"] = state["consecutive_passes"] + 1 if report["passes"] else 0
                state["last_overfit_step"] = state["step"]
            state["gate_passed"] = state["consecutive_passes"] >= policy.gate_consecutive
            if recovery is not None and read(sidecar)["step"] == state["step"]:
                value = read(sidecar)
                value["gate_passed"] = state["gate_passed"]
                value["overfit_state"] = dict(
                    step=state["step"],
                    report=reference(run.root / "overfit" / f"step-{state['step']:06d}.json"),
                    consecutive_passes=state["consecutive_passes"],
                    last_overfit_step=state["last_overfit_step"],
                    gate_passed=state["gate_passed"],
                )
                atomic_json(sidecar, value)
            model.train()
            return report

        def development():
            run.weights = recovery
            cap = policy.full_eval_tokens if state["step"] == policy.steps else policy.short_eval_tokens
            report = evaluate(
                run, model, tokenizer, data, plan, policy, f"{arm}-step-{state['step']:06d}", cap
            )
            state["last_evaluated_step"] = state["step"]
            atomic_json(
                sidecar,
                dict(
                    checkpoint=recovery, step=state["step"], evaluated_step=state["step"], evaluation=report
                ),
            )
            model.train()
            return report

        last_report = None
        if overfit:
            if (
                state["step"] == 0
                or state["step"] % policy.overfit_eval_interval == 0
                or state["step"] == end
            ):
                last_report = check_overfit()
            else:
                last_report = read(run.root / "overfit" / f"step-{state['last_overfit_step']:06d}.json")
        elif state["step"] == end and (end % policy.validation_interval == 0 or end == policy.steps):
            last_report = development()
        estimator = StepEstimate(options.steps, state["step"])
        model.train()
        while state["step"] < end and not state["gate_passed"]:
            optimizer.zero_grad()
            totals = Counter()
            diagnostics = Counter()
            drawn = []
            current_step = state["step"] + 1
            selected = (
                [
                    {
                        **plan["overfit_views"][
                            ((current_step - 1) * options.accumulation + i) % len(plan["overfit_views"])
                        ],
                        "id": ((current_step - 1) * options.accumulation + i),
                        "role": "overfit",
                    }
                    for i in range(options.accumulation)
                ]
                if overfit
                else [row for row in plan["draws"] if row["step"] == current_step]
            )
            if len(selected) != options.accumulation:
                raise ValueError("incomplete matched microbatch schedule")
            for draw in selected:
                parent = data.parent(draw["parent"])
                if not overfit and parent.identity != draw["parent_sha256"]:
                    raise ValueError("paired parent record changed")
                if draw["role"] == "distill":
                    query, target = labels[draw["id"]]
                    if query["draw"] != draw:
                        raise ValueError("teacher query differs from paired draw plan")
                    context, answer = query["context"], query["tokens"]
                    values = target_tensors(target, settings["device"])
                    run.meter.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
                    run.meter.charge(source=len(context) + len(answer) - 1, answer=len(answer), steps=1)
                    loss, parts, counts, stats = distribution_loss(
                        model, context, answer, values, scales, options, plan["eos_ids"]
                    )
                    for key, value in stats.items():
                        diagnostics[key] += value / (options.accumulation // 2)
                    state["distill_positions"] += len(answer)
                else:
                    context, answer = data.view(draw["parent"], draw["start"])
                    raw = data.target(draw["parent"], parent)[draw["start"] : draw["start"] + 8]
                    fine = torch.zeros(
                        1,
                        8,
                        raw.shape[-1],
                        device=settings["device"],
                        dtype=getattr(torch, settings["dtype"]),
                    )
                    fine[0, : len(answer)] = raw.to(fine.device, dtype=fine.dtype)
                    run.meter.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
                    run.meter.charge(source=len(context) + len(answer) - 1, answer=len(answer), steps=1)
                    with physical_updates(model):
                        loss, parts, counts = example_loss(model, context, answer, fine, scales, options)
                    state["anchor_positions"] += len(answer)
                    state["terminal_anchors"] += int(draw["role"] == "terminal_anchor")
                if not bool(torch.isfinite(loss)) or len(counts) != 16:
                    raise ValueError("finite loss and all sixteen hierarchy losses required")
                (loss / options.accumulation).backward()
                totals["objective"] += float(loss.detach()) / options.accumulation
                for key, value in parts.items():
                    denominator = (
                        options.accumulation if overfit or key == "latent_loss" else options.accumulation // 2
                    )
                    totals[key] += float(value.detach()) / denominator
                seen.add(draw["parent"])
                views.add((draw["parent"], draw["start"]))
                drawn.append(
                    dict(
                        id=draw["id"],
                        parent=draw["parent"],
                        role=draw["role"],
                        start=draw["start"],
                        positions=len(answer),
                    )
                )
            gradient = optimizer.check_gradients()
            gate_gradients = model.gates.grad.detach().float().tolist()
            gradient.clip_(options.gradient_clip)
            schedule.apply(optimizer, peaks, current_step)
            optimizer.step(gradient)
            optimizer.zero_grad()
            state["step"] = current_step
            state["scheduler"] = schedule.state(peaks, current_step)
            metric = dict(
                step=current_step,
                losses=dict(totals),
                diagnostics=dict(diagnostics),
                gradient_norm=gradient.norm,
                gates=model.gates.detach().float().tolist(),
                gate_gradients=gate_gradients,
                scheduler=state["scheduler"],
                progress=estimator.advance(current_step),
                anchor_positions=state["anchor_positions"],
                distill_positions=state["distill_positions"],
                terminal_anchors=state["terminal_anchors"],
                draws=drawn,
                unique_parents=len(seen),
                unique_reference_views=len(views),
            )
            charge_write(run, 16384)
            with (run.path / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
                stream.flush()
            print(format_step("opd_" + arm, metric, options.steps), flush=True)
            run.event("optimizer_step", step=current_step, target=options.steps)
            if overfit and current_step % policy.overfit_eval_interval == 0:
                save()
                last_report = check_overfit()
            if (
                current_step == min(10, end)
                or current_step % options.checkpoint_interval == 0
                or current_step == end
                or state["gate_passed"]
            ):
                if recovery is None or read(sidecar)["step"] != current_step:
                    save()
            if not overfit and (
                current_step % policy.validation_interval == 0 or current_step == policy.steps
            ):
                if recovery is None or read(sidecar)["step"] != current_step:
                    save()
                last_report = development()
        if overfit:
            if state["last_overfit_step"] != state["step"]:
                last_report = check_overfit()
            if recovery is None or read(sidecar)["step"] != state["step"]:
                save()
            return dict(
                gate_passed=state["gate_passed"],
                completed_steps=state["step"],
                checkpoint=recovery,
                measurement=reference(run.root / "overfit" / f"step-{state['step']:06d}.json"),
                arm_initialization="Both arms still initialize from original step20000, never overfit weights.",
            )
        result = dict(
            completed_steps=state["step"],
            checkpoint=recovery,
            labels=label_ref,
            anchor_positions=state["anchor_positions"],
            distill_positions=state["distill_positions"],
            terminal_anchors=state["terminal_anchors"],
            unique_parents=len(seen),
            full_backbone_trainable=all(p.requires_grad for p in model.backbone.parameters()),
            hierarchy_updates=32,
            teacher_or_codec_loaded_during_training=False,
        )
        if end == policy.steps:
            if last_report is None:
                last_report = development()
            result["evaluation"] = last_report
            result["final_export"] = _save_candidate(
                model,
                configured,
                data,
                run,
                EXPORT,
                policy.steps,
                read(checked_report(last_report))["mean_reference_ce"],
                dict(
                    parent_checkpoint=plan["checkpoint"],
                    base_completed_steps=plan["base_completed_steps"],
                    cumulative_completed_steps=plan["base_completed_steps"] + policy.steps,
                    training_arm=arm,
                    opd_plan=run.plan_ref,
                    supervision=plan["supervision"],
                    codec=plan["codec"],
                ),
            )
        return result
    finally:
        targets.close()
        base.close()
