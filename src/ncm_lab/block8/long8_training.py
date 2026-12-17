"""Eight-token long-answer fitting, separated from held-out interpretation."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.curriculum_training import corpus, model_fingerprint, prune_recoveries, score_answer
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.opd_training import checkpoint_memory, physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.runtime import admission
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss
from ncm_lab.block8.transfer_evaluation import hierarchy
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import (
    CheckpointReader,
    INFERENCE,
    recovery_payload,
    restore_rng,
    save_checkpoint,
)
from ncm_lab.training.optimizer import TiledAdamW


def gate_passes(summary, policy):
    train = summary["train"]
    return train["complete_correct"] >= policy.minimum_gate and (
        not policy.require_all_code
        or train["code_complete_correct"] == train["code_cases"] == 4 * policy.train_per_family
    )


def training_admission(run, settings, plan):
    """Reuse the shared inventory, then admit this workflow's actual retention.

    The shared training estimate reserves three recoveries and three exports.
    This workflow keeps one active recovery until its replacement commits, then
    prunes it; a final export is verified before retiring recovery. Preserved
    failed states already occupy the root and are charged by run.storage().
    """
    if plan["retention"] != dict(
        latest_full_recoveries_per_active_stage=1,
        retire_optimizer_after_successful_export=True,
        preserve_failed_attempts=True,
        scope="New experiment only; never earlier runs.",
    ):
        raise ValueError("reviewed long8 checkpoint retention required")
    inventory = admission(run, settings, training=False)
    parameter_item = 2 if settings["dtype"] == "bfloat16" else 4
    recovery = inventory["parameters"] * (parameter_item + 8)
    minimum = inventory["minimum_declared_memory_bytes"] + recovery
    # Two complete recoveries, one export, and bounded manifest/metadata headroom.
    staging = 2 * recovery + inventory["weights_bytes"] + 64 * 1024**2
    capacity = inventory["memory_capacity"]["effective_capacity_bytes"]
    blockers = []
    if capacity is None or minimum > capacity:
        blockers.append("full training state and activation reserve exceed known capacity")
    reserve = max(plan["reserve_free_bytes"], settings["resources"]["reserve_free_bytes"])
    if shutil.disk_usage(run.path).free < staging + reserve:
        blockers.append("insufficient recovery staging and free-disk reserve")
    value = dict(
        schema="block8_long8_training_admission_v1",
        inventory=reference(run.path / "admission.json"),
        parameters=inventory["parameters"],
        minimum_declared_memory_bytes=minimum,
        memory_capacity=inventory["memory_capacity"],
        full_recovery_bytes=recovery,
        additional_staging_bytes=staging,
        staging_recoveries=2,
        staging_exports=1,
        reserve_free_bytes=reserve,
        blockers=blockers,
        scope="Declared state inventory; actual activation/recovery peaks remain measured separately. Existing failed states count against phase storage and free space.",
    )
    run.save(run.path / "training-admission.json", value)
    if blockers:
        raise ValueError("long8 training admission blocked: " + "; ".join(blockers))
    # Includes existing attempt/root bytes, both phase caps, and receipt reserve.
    run.storage(staging)
    return value


@torch.inference_mode()
def evaluate(run, model, tokenizer, plan, policy, step):
    model.eval()
    stamp = parameter_stamp(model)
    fingerprint = model_fingerprint(model, run.meter.check)
    directory = run.root / "evaluations" / f"gate-step-{step:06d}-{fingerprint[:16]}"
    manifest = directory / "manifest.json"
    if manifest.exists():
        value = read(manifest)
        if value["weights_sha256"] != fingerprint:
            raise ValueError("long-gate evaluation weights changed")
        for ref in value["cases"]:
            runtime.checked(ref)
        return reference(manifest)
    rows = corpus(plan)["records"]
    outcomes = []
    refs = []
    suppressed = sorted(
        (set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size)))
        - set(plan["eos_ids"])
    )
    context_cap = read(runtime.checked(plan["inputs"]["settings"]))["data"]["max_context_tokens"]
    for index, row in enumerate(rows, 1):
        path = directory / (row["id"] + ".json")
        contract = canonical_hash([run.plan_ref, fingerprint, row, 8, policy.generation_cap])
        if path.exists():
            saved = read(path)
            if saved["contract"] != contract or canonical_hash(saved["row"]) != saved["sha256"]:
                raise ValueError("long-gate committed evaluation changed")
            outcome = saved["row"]
        else:
            with hierarchy(model) as observed:
                generated = generate_committing(
                    model,
                    row["prompt_ids"],
                    dict(max_new_tokens=policy.generation_cap, max_blocks=policy.generation_cap // 8),
                    plan["eos_ids"],
                    commit_tokens=8,
                    max_context_tokens=context_cap,
                    suppressed_ids=suppressed,
                    charge=run.charge,
                )
            if observed != list(enumerate(model.architecture.resolutions)) * generated["blocks"]:
                raise ValueError("all native hierarchy updates required in complete long answers")
            text = tokenizer.decode(generated["token_ids"], skip_special_tokens=True)
            scoring = score_answer(text, row, plan["sandbox"], run.charge)
            outcome = dict(
                id=row["id"],
                split=row["split"],
                family=row["family"],
                group_id=row["group_id"],
                domain=row["domain"],
                generation=generated,
                text=text,
                **scoring,
                complete_correct=scoring["task_correct"] and generated["stop_reason"] == "eos",
                exact_reference=generated["token_ids"] == row["answer_ids"],
            )
            run.save(path, dict(contract=contract, row=outcome, sha256=canonical_hash(outcome)))
        outcomes.append(outcome)
        refs.append(reference(path))
        run.event("evaluation_case", step=step, completed=index, total=len(rows), commit_tokens=8)
    summaries = {}
    for split in ("train", "dev"):
        chosen = [r for r in outcomes if r["split"] == split]
        code = [r for r in chosen if r["domain"] == "code"]
        summaries[split] = dict(
            examples=len(chosen),
            complete_correct=sum(r["complete_correct"] for r in chosen),
            eos=sum(r["generation"]["eos_genuine"] for r in chosen),
            code_cases=len(code),
            code_pass=sum(r["code"].get("passed") is True for r in code),
            code_complete_correct=sum(r["complete_correct"] for r in code),
            code_unadmitted=sum(not r["code"].get("executed") for r in code),
            exact_reference=sum(r["exact_reference"] for r in chosen),
        )
    if parameter_stamp(model) != stamp:
        raise ValueError("long-answer evaluation changed parameters")
    run.save(
        manifest,
        dict(
            weights_sha256=fingerprint,
            plan=run.plan_ref,
            step=step,
            commit_tokens=8,
            cases=refs,
            summaries=summaries,
            gate_passes=gate_passes(summaries, policy),
            scope="Held-in full8 complete-answer learnability; dev is separate and never decides stopping.",
        ),
    )
    return reference(manifest)


def verify_export(run, exported):
    value = read(runtime.checked(exported))
    weights = runtime.checked(value["weights"])
    manifest = read(weights)
    size = sum(v["bytes"] for v in manifest["files"].values())
    if not 0 < size <= 20000000000 or len(manifest["files"]) > 10000:
        raise ValueError("bounded final export verification required")
    reader = CheckpointReader(
        weights, expected_kind=INFERENCE, identity=value["identity"], check=run.meter.check
    )
    reader.field("model")
    for name, sha in value["tokenizer_files"].items():
        path = (Path(exported["manifest"]).parent / "tokenizer" / name).resolve()
        if (
            path.parent != (Path(exported["manifest"]).parent / "tokenizer").resolve()
            or digest(path, run.meter.check) != sha
        ):
            raise ValueError("long-answer final tokenizer changed")
    return dict(
        all_weight_shard_hashes_verified=True,
        tokenizer_hashes_verified=True,
        shards=len(manifest["files"]),
        bytes=size,
    )


def train(run, plan, policy):
    from ncm_lab.block8.long8 import result

    sidecar = run.root / "recovery-gate.json"
    if sidecar.exists() and read(sidecar).get("retired_after_success"):
        completed = read(sidecar)["completed_result"]
        for ref in completed["artifacts"]:
            runtime.checked(ref)
        verify_export(run, completed["export"])
        prune_recoveries(run, "gate", retire=completed["export"])
        return completed
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    options = policy.optimization()
    configured = dict(
        settings,
        training=asdict(options),
        identity=plan["identity"],
        implementation_sha256=implementation_hash(),
    )
    run.charge_logical(65536)
    training_admission(run, configured, plan)
    labels = result(run.root, "targets", plan)
    if not labels or not labels["teacher_frozen"] or not labels["codec_frozen"]:
        raise ValueError("sealed frozen pointwise targets required")
    records = {r["id"]: r for r in corpus(plan)["records"]}
    torch.manual_seed(policy.seed)
    sampler = random.Random(policy.seed)
    model, tokenizer = warm_model(
        dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings
    )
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
    metadata = dict(
        schema="block8_long8_full_recovery_v1",
        plan=run.plan_ref,
        initial=plan["checkpoint"],
        corpus=plan["corpus"],
        targets=reference(run.root / "results-targets.json"),
        optimization=asdict(options),
        draws=canonical_hash(plan["draws"]),
        commit_tokens=8,
    )
    identity = canonical_hash(metadata)
    state = dict(
        step=0,
        supervised_positions=0,
        terminal_anchors=0,
        scheduler=schedule.state(peaks, 0),
        consecutive=0,
        gate_passed=False,
        last_gate_step=-1,
        evaluations=[],
    )
    recovery = None
    if sidecar.exists():
        saved = read(sidecar)
        reader = CheckpointReader(
            runtime.checked(saved["checkpoint"]), identity=identity, check=run.meter.check
        )
        if reader.materialize(reader.field("metadata")) != metadata:
            raise ValueError("long8 recovery semantic contract changed")
        reader.load_model(model)
        state = reader.materialize(reader.field("training"))
        if state["scheduler"] != schedule.state(peaks, state["step"]):
            raise ValueError("long8 recovery scheduler changed")
        if state["step"]:
            schedule.apply(optimizer, peaks, state["step"])
        reader.load_optimizer(optimizer)
        restore_rng(reader.materialize(reader.field("rng")), sampler)
        recovery = saved["checkpoint"]
    else:
        fingerprint = model_fingerprint(model, run.meter.check)
        if fingerprint != plan["expected_initial_fingerprint"]:
            raise ValueError("long8 initial parameters differ from direct500")
        run.event("loaded_initial_weights", weights_sha256=fingerprint)

    def save():
        nonlocal recovery
        run.event("checkpoint_writing", step=state["step"], allocator=checkpoint_memory(model))
        saved = save_checkpoint(
            run.path / "checkpoints",
            recovery_payload(model, optimizer, identity, metadata, state, sampler),
            meter=run.meter,
            shard_bytes=options.shard_bytes,
        )
        recovery = reference(saved["manifest"])
        run.save(sidecar, dict(checkpoint=recovery, step=state["step"]), replace=True)
        prune_recoveries(run, "gate", recovery)
        run.event("recovery_checkpoint", step=state["step"], checkpoint=recovery)

    def measure():
        ref = evaluate(run, model, tokenizer, plan, policy, state["step"])
        if ref not in state["evaluations"]:
            state["evaluations"].append(ref)
        value = read(runtime.checked(ref))
        if state["last_gate_step"] != state["step"]:
            state["consecutive"] = state["consecutive"] + 1 if value["gate_passes"] else 0
            state["gate_passed"] = state["consecutive"] >= policy.consecutive_gate
            state["last_gate_step"] = state["step"]
            run.event(
                "long8_gate",
                step=state["step"],
                passed=state["gate_passed"],
                consecutive=state["consecutive"],
                train=value["summaries"]["train"],
                dev=value["summaries"]["dev"],
            )
        model.train()

    if state["step"] == 0:
        measure()
    estimator = StepEstimate(options.steps, state["step"])
    model.train()
    while state["step"] < options.steps and not state["gate_passed"]:
        step = state["step"] + 1
        batch = plan["draws"][step - 1]
        positions = sum(d["length"] for d in batch)
        optimizer.zero_grad()
        totals = Counter()
        for draw in batch:
            row = records[draw["id"]]
            if row["split"] != "train" or not row["gate"]:
                raise ValueError("dev examples must not enter training")
            target = read(runtime.checked(labels["targets"][row["id"]]))
            fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)[
                "fine"
            ]
            if fine.requires_grad or fine.shape != (len(row["answer_ids"]), model.architecture.latent_width):
                raise ValueError("aligned detached full reference targets required")
            for start, context, answer in parts(row, draw, 8):
                values = torch.zeros(
                    1, 8, fine.shape[-1], device=settings["device"], dtype=next(model.parameters()).dtype
                )
                values[0, : len(answer)] = fine[start : start + len(answer)].to(values)
                run.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
                run.charge(source=len(context) + len(answer) - 1, answer=len(answer), steps=1)
                with physical_updates(model):
                    loss, components, counts = example_loss(
                        model, context, answer, values, labels["scales"], options
                    )
                if not bool(loss.isfinite()) or len(counts) != 16:
                    raise ValueError("finite full-hierarchy loss required")
                weight = len(answer) / positions
                run.charge(steps=1)
                (loss * weight).backward()
                for key, value in components.items():
                    totals[key] += float(value.detach()) * weight
                totals["objective"] += float(loss.detach()) * weight
            state["terminal_anchors"] += int(
                row["answer_ids"][draw["start"] + draw["length"] - 1] in plan["eos_ids"]
            )
        gradient = optimizer.check_gradients()
        gate_gradients = model.gates.grad.detach().float().tolist()
        gradient.clip_(options.gradient_clip)
        schedule.apply(optimizer, peaks, step)
        optimizer.step(gradient)
        optimizer.zero_grad()
        state["step"], state["scheduler"] = step, schedule.state(peaks, step)
        state["supervised_positions"] += positions
        metric = dict(
            step=step,
            commit_tokens=8,
            losses=dict(totals),
            gradient_norm=gradient.norm,
            gate_gradients=gate_gradients,
            scheduler=state["scheduler"],
            progress=estimator.advance(step),
            draws=batch,
            supervised_positions=state["supervised_positions"],
            terminal_anchors=state["terminal_anchors"],
            native_views=len(batch),
        )
        run.charge_logical(16384)
        with (run.path / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metric, allow_nan=False) + "\n")
            stream.flush()
        print(format_step("long8_gate", metric, options.steps), flush=True)
        run.event("optimizer_step", step=step, target=options.steps, commit_tokens=8)
        if step % policy.evaluation_interval == 0 or step == options.steps:
            measure()
        if (
            step == min(10, options.steps)
            or step % options.checkpoint_interval == 0
            or step == options.steps
            or state["gate_passed"]
        ):
            save()
    if not recovery or read(sidecar)["step"] != state["step"]:
        save()
    completed = dict(
        gate_passed=state["gate_passed"],
        completed_steps=state["step"],
        evaluations=state["evaluations"],
        supervised_positions=state["supervised_positions"],
        terminal_anchors=state["terminal_anchors"],
        initialization=plan["checkpoint"],
        artifacts=list(state["evaluations"]),
        recovery=recovery,
        export=None,
    )
    if not state["gate_passed"]:
        completed["artifacts"].append(recovery)
        return completed  # Scientific negative outcome; preserve full recovery, do not silently extend.
    exported = _save_candidate(
        model,
        configured,
        SimpleNamespace(
            sha256=plan["corpus"]["sha256"], manifest=dict(template_sha256=corpus(plan)["template_sha256"])
        ),
        run,
        EXPORT,
        state["step"],
        0.0,
        dict(
            long8_plan=run.plan_ref,
            codec=plan["codec"],
            initial=plan["checkpoint"],
            selection_rule="Two consecutive prespecified held-in full8 complete-answer passes; dev never selects",
        ),
    )
    verification = verify_export(run, exported)
    completed.update(export=exported, export_integrity=verification, recovery_retired_after_success=True)
    completed["artifacts"].append(exported)
    run.save(
        sidecar,
        dict(
            retired_after_success=True,
            step=state["step"],
            final_export=exported,
            recovery_manifest=recovery,
            completed_result=completed,
        ),
        replace=True,
    )
    prune_recoveries(run, "gate", retire=exported)
    return completed


def report(run, plan, policy):
    from ncm_lab.block8.long8 import result

    value = result(run.root, "gate", plan)
    if not value:
        raise ValueError("completed long8 gate required")
    evaluations = [read(runtime.checked(ref)) for ref in value["evaluations"]]
    history = [
        dict(
            step=v["step"], passes=v["gate_passes"], train=v["summaries"]["train"], dev=v["summaries"]["dev"]
        )
        for v in evaluations
    ]
    consecutive = 0
    passed = False
    for row in history:
        if row["passes"] != gate_passes(dict(train=row["train"]), policy):
            raise ValueError("gate scoring changed")
        consecutive = consecutive + 1 if row["passes"] else 0
        passed |= consecutive >= policy.consecutive_gate
    if (
        passed != value["gate_passed"]
        or passed != (consecutive >= policy.consecutive_gate)
        or (not passed and value["completed_steps"] != policy.steps)
    ):
        raise ValueError("long gate stopping contract changed")
    return dict(
        gate_passed=passed,
        advance_to_broader_training=passed,
        completed_steps=value["completed_steps"],
        history=history,
        supervised_positions=value["supervised_positions"],
        terminal_anchors=value["terminal_anchors"],
        export=value["export"],
        artifacts=[reference(run.root / "results-gate.json")],
        scope="Held-in full8 long-answer learnability and separate small shared-family dev observation; not broad quality, a recipe win or a speedup.",
    )
