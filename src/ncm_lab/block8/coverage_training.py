"""Full-backbone mixed Block8 fitting with exact sharded recovery."""

from collections import Counter
from dataclasses import asdict
import json
import random
from types import SimpleNamespace

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.coverage_evaluation import evaluate, workflow_result
from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.curriculum_training import corpus, model_fingerprint, prune_recoveries
from ncm_lab.block8.long8_training import training_admission, verify_export
from ncm_lab.block8.opd_training import checkpoint_memory, physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW


def train(run, plan, policy, arm, *, admission_fn=None, loss_fn=None):
    from ncm_lab.block8.coverage_study import ARMS
    result = workflow_result(plan)
    if arm not in ARMS:
        raise ValueError("known paired coverage arm required")
    sidecar = run.root/f"recovery-{arm}.json"
    if sidecar.exists() and read(sidecar).get("retired_after_success"):
        completed = read(sidecar)["completed_result"]
        for ref in completed["artifacts"]:
            runtime.checked(ref)
        verify_export(run, completed["export"])
        prune_recoveries(run, arm, retire=completed["export"])
        return completed
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    options = policy.optimization()
    configured = dict(settings, training=asdict(options), identity=plan["identity"], implementation_sha256=implementation_hash())
    run.charge_logical(65536)
    (admission_fn or training_admission)(run, configured, plan)
    labels = result(run.root, "targets", plan)
    if not labels or not labels["teacher_frozen"] or not labels["codec_frozen"]:
        raise ValueError("original frozen teacher/codec targets required")
    records = {r["id"]:r for r in corpus(plan)["records"]}
    random.seed(policy.seed)
    torch.manual_seed(policy.seed)
    sampler = random.Random(policy.seed)
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings)
    optimizer = TiledAdamW(model.named_parameters(), lr=options.learning_rate, new_lr=options.new_learning_rate,
        weight_decay=options.weight_decay, tile_elements=options.optimizer_tile_elements, seed=options.optimizer_seed)
    schedule = Schedule(options.steps, options.warmup_steps, options.minimum_lr_ratio)
    peaks = [g["lr"] for g in optimizer.groups]
    metadata = dict(schema="block8_coverage_full_recovery_v1", plan=run.plan_ref, arm=arm,
        initial=plan["checkpoint"], corpus=plan["corpus"], targets=reference(run.root/"results-targets.json"),
        optimization=asdict(options), draws=canonical_hash(plan["draws"][arm]), commit_tokens=8)
    identity = canonical_hash(metadata)
    state = dict(step=0, supervised_positions=0, terminal_anchors=0, short_positions=0, long_positions=0,
        scheduler=schedule.state(peaks, 0), evaluations=[])
    recovery = None
    if sidecar.exists():
        saved = read(sidecar)
        reader = CheckpointReader(runtime.checked(saved["checkpoint"]), identity=identity, check=run.meter.check)
        if reader.materialize(reader.field("metadata")) != metadata:
            raise ValueError("coverage recovery semantic contract changed")
        reader.load_model(model)
        state = reader.materialize(reader.field("training"))
        if state["scheduler"] != schedule.state(peaks, state["step"]):
            raise ValueError("coverage recovery scheduler changed")
        if state["step"]:
            schedule.apply(optimizer, peaks, state["step"])
        reader.load_optimizer(optimizer)
        restore_rng(reader.materialize(reader.field("rng")), sampler)
        recovery = saved["checkpoint"]
    else:
        fingerprint = model_fingerprint(model, run.meter.check)
        if fingerprint != plan["expected_initial_fingerprint"]:
            raise ValueError("coverage arm initial parameters differ from common650 export")
        run.event("loaded_initial_weights", weights_sha256=fingerprint, optimizer="fresh")

    def save():
        nonlocal recovery
        run.event("checkpoint_writing", step=state["step"], allocator=checkpoint_memory(model))
        saved = save_checkpoint(run.path/"checkpoints", recovery_payload(model, optimizer, identity, metadata, state, sampler),
            meter=run.meter, shard_bytes=options.shard_bytes)
        recovery = reference(saved["manifest"])
        run.save(sidecar, dict(checkpoint=recovery, step=state["step"]), replace=True)
        prune_recoveries(run, arm, recovery)
        run.event("recovery_checkpoint", step=state["step"], checkpoint=recovery)

    def measure():
        widths = (1, 8) if state["step"] == options.steps else (8,)
        ref = evaluate(run, model, tokenizer, plan, policy, arm, state["step"], widths=widths)
        if ref not in state["evaluations"]:
            state["evaluations"].append(ref)
        run.event("coverage_evaluation", step=state["step"], summary=read(runtime.checked(ref))["summaries"])
        model.train()

    estimator = StepEstimate(options.steps, state["step"])
    model.train()
    while state["step"] < options.steps:
        step = state["step"]+1
        batch = plan["draws"][arm][step-1]
        positions = sum(d["length"] for d in batch)
        optimizer.zero_grad()
        totals = Counter()
        for draw in batch:
            row = records[draw["id"]]
            allowed = (row["split"] == "shared" if draw["pool"] == "short" else
                row["split"] == "long_train" and row["id"] in plan["arm_record_ids"][arm]
                if "arm_record_ids" in plan else row["split"] == arm)
            if not allowed:
                raise ValueError("only the arm's sealed training groups may enter fitting")
            target = read(runtime.checked(labels["targets"][row["id"]]))
            fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
            if fine.requires_grad or fine.shape != (len(row["answer_ids"]), model.architecture.latent_width):
                raise ValueError("aligned detached reference targets required")
            for start, context, answer in parts(row, draw, 8):
                values = torch.zeros(1, 8, fine.shape[-1], device=settings["device"], dtype=next(model.parameters()).dtype)
                values[0, :len(answer)] = fine[start:start+len(answer)].to(values)
                # Same bounded native, causal-auxiliary and backward work units as the gate.
                run.charge(source=len(context)+8, answer=len(answer), canvas=8, steps=1)
                run.charge(source=len(context)+len(answer)-1, answer=len(answer), steps=1)
                with physical_updates(model):
                    loss, components, counts = (loss_fn or example_loss)(model, context, answer, values, labels["scales"], options)
                if not bool(loss.isfinite()) or len(counts) != 16:
                    raise ValueError("finite full32-update/16-loss objective required")
                weight = len(answer)/positions
                run.charge(steps=1)
                (loss*weight).backward()
                for key, value in components.items():
                    totals[key] += float(value.detach())*weight
                totals["objective"] += float(loss.detach())*weight
            state["terminal_anchors"] += int(row["answer_ids"][draw["start"]+draw["length"]-1] in plan["eos_ids"])
            state[draw["pool"]+"_positions"] += draw["length"]
        gradient = optimizer.check_gradients()
        gate_gradients = model.gates.grad.detach().float().tolist()
        gradient.clip_(options.gradient_clip)
        schedule.apply(optimizer, peaks, step)
        optimizer.step(gradient)
        optimizer.zero_grad()
        state["step"], state["scheduler"] = step, schedule.state(peaks, step)
        state["supervised_positions"] += positions
        metric = dict(step=step, commit_tokens=8, losses=dict(totals), gradient_norm=gradient.norm,
            gate_gradients=gate_gradients, scheduler=state["scheduler"], progress=estimator.advance(step),
            draws=batch, supervised_positions=state["supervised_positions"], terminal_anchors=state["terminal_anchors"],
            short_positions=state["short_positions"], long_positions=state["long_positions"], native_views=len(batch))
        run.charge_logical(32768)
        with (run.path/"metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metric, allow_nan=False)+"\n")
            stream.flush()
        display = plan.get("design", {}).get("progress_names", {}).get(arm, "coverage_"+arm)
        text = format_step(display, metric, options.steps)
        if "native_uniform_ce" in totals:
            text += f" native_uniform_ce={totals['native_uniform_ce']:.6g}"
        print(text, flush=True)
        run.event("optimizer_step", step=step, target=options.steps, commit_tokens=8)
        if step % policy.evaluation_interval == 0 or step == options.steps:
            measure()
        if step == min(10, options.steps) or step % policy.checkpoint_interval == 0 or step == options.steps:
            save()
    if not state["evaluations"] or read(runtime.checked(state["evaluations"][-1]))["step"] != options.steps:
        measure()
    if not recovery or read(sidecar)["step"] != options.steps:
        save()
    if state["supervised_positions"] != plan["draw_audit"]["supervised_positions"] or state["terminal_anchors"] != plan["draw_audit"]["terminal_anchors"]:
        raise ValueError("completed exposure differs from paired schedule")
    exported = _save_candidate(model, configured,
        SimpleNamespace(sha256=plan["corpus"]["sha256"], manifest=dict(template_sha256=corpus(plan)["template_sha256"])),
        run, EXPORT, state["step"], None,
        dict(coverage_plan=run.plan_ref, initial=plan["checkpoint"], codec=plan["codec"], training_arm=arm,
            selection_rule="Fixed completed-update endpoint; development never selects", selection_loss_scope="unused; fixed endpoint"))
    verification = verify_export(run, exported)
    completed = dict(completed_steps=state["step"], evaluations=state["evaluations"], initial_evaluation=result(run.root,"initial",plan)["evaluation"],
        supervised_positions=state["supervised_positions"], terminal_anchors=state["terminal_anchors"],
        short_positions=state["short_positions"], long_positions=state["long_positions"],
        initialization=plan["checkpoint"], export=exported, export_integrity=verification,
        recovery_manifest=recovery, recovery_retired_after_success=True, selection="fixed endpoint",
        artifacts=[*state["evaluations"], exported])
    run.save(sidecar, dict(retired_after_success=True, step=state["step"], final_export=exported,
        recovery_manifest=recovery, completed_result=completed), replace=True)
    prune_recoveries(run, arm, retire=exported)
    return completed
