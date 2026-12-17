"""Two-process full optimizer save/restore gate; gate weights never seed quality arms."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import random

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.coverage_scaling_admission import training_admission
from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.opd_training import checkpoint_memory, physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.training import example_loss
from ncm_lab.runtime.io import canonical_hash, read, reference
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import (
    CheckpointReader,
    recovery_payload,
    restore_rng,
    rng_state,
    save_checkpoint,
)
from ncm_lab.training.optimizer import TiledAdamW


def fingerprint_tree(value, check=lambda: None):
    """Hash actual resident values, including every moment and private/global RNG byte."""
    if isinstance(value, torch.Tensor):
        flat = value.detach().reshape(-1)
        h = hashlib.sha256()
        tile = max(1, (4 * 1024**2) // value.element_size())
        for start in range(0, flat.numel(), tile):
            check()
            raw = flat[start : start + tile].to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
            h.update(raw)
        return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=h.hexdigest())
    if isinstance(value, dict):
        return {
            str(k): fingerprint_tree(v, check)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (tuple, list)):
        return [fingerprint_tree(v, check) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError("unsupported resident recovery fingerprint value")


def resident(model, optimizer, state, sampler, check=lambda: None):
    parts = dict(
        model=fingerprint_tree(model.state_dict(keep_vars=True), check),
        optimizer=fingerprint_tree(optimizer.state_dict(), check),
        rng=fingerprint_tree(rng_state(sampler), check),
        training=state,
    )
    count = sum(p.numel() for p in model.parameters())
    active = sum(optimizer.parameters[n].numel() for n in optimizer.state)
    if count != active:
        raise ValueError("gate must populate full-parameter optimizer moments")
    return dict(
        hashes={k: canonical_hash(v) for k, v in parts.items()},
        parameters=count,
        moment_elements=2 * active,
        optimizer_parameters=len(optimizer.state),
        rounding_draws=optimizer.rounding_draws,
        step=state["step"],
    )


def update(run, plan, options, model, optimizer, schedule, peaks, sampler, state, step):
    from ncm_lab.block8.curriculum_training import corpus
    from ncm_lab.block8.latent_weight_study import result

    targets = result(run.root, "targets", plan)
    records = {r["id"]: r for r in corpus(plan)["records"]}
    batch = plan["draws"]["replay"][step - 1]
    positions = sum(d["length"] for d in batch)
    optimizer.zero_grad()
    model.train()
    for draw in batch:
        row = records[draw["id"]]
        if row["split"] not in ("shared", "long_train"):
            raise ValueError("gate fitting rows only")
        target = read(runtime.checked(targets["targets"][row["id"]]))
        fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
        if fine.requires_grad or fine.shape != (len(row["answer_ids"]), model.architecture.latent_width):
            raise ValueError("gate detached aligned targets required")
        for start, context, answer in parts(row, draw, 8):
            values = torch.zeros(
                1,
                8,
                fine.shape[-1],
                device=next(model.parameters()).device,
                dtype=next(model.parameters()).dtype,
            )
            values[0, : len(answer)] = fine[start : start + len(answer)].to(values)
            run.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
            run.charge(source=len(context) + len(answer) - 1, answer=len(answer), steps=1)
            with physical_updates(model):
                loss, _, counts = example_loss(model, context, answer, values, targets["scales"], options)
            if not bool(loss.isfinite()) or len(counts) != 16:
                raise ValueError("finite all32 gate objective required")
            run.charge(steps=1)
            (loss * (len(answer) / positions)).backward()
    report = optimizer.check_gradients()
    gates = model.gates.grad.detach().float().tolist()
    if len(gates) != 32:
        raise ValueError("all32 gate gradients required")
    report.clip_(options.gradient_clip)
    schedule.apply(optimizer, peaks, step)
    optimizer.step(report)
    optimizer.zero_grad()
    state.update(
        step=step,
        scheduler=schedule.state(peaks, step),
        supervised_positions=state["supervised_positions"] + positions,
    )
    run.event("recovery_gate_update", step=step, total=2, gradient_norm=report.norm)
    return dict(step=step, gradient_norm=report.norm, gate_gradients=gates, labels=positions)


def restore_admission(run, settings, plan):
    """Admit full-state continuation with no additional checkpoint output.

    The saved payload already occupies disk. This job hashes/restores it and
    performs one update; the separate save and quality jobs still require their
    unchanged two-atomic-recovery disk allowance.
    """
    import shutil
    from ncm_lab.block8.latent_weight_study import result, selected_executor
    from ncm_lab.block8.runtime import admission

    saved = result(run.root, "recovery_save", plan)
    if run.name != "recovery_restore" or not saved:
        raise ValueError("read-only checkpoint admission is confined to the owned restore gate")
    path = runtime.checked(saved["checkpoint"])
    if not path.resolve().is_relative_to((run.root / "attempts/recovery_save").resolve()):
        raise ValueError("restore gate requires its own saved checkpoint")
    manifest = read(path)
    retained = 0
    for name, item in manifest["files"].items():
        if Path(name).name != name or (path.parent / name).stat().st_size != item["bytes"]:
            raise ValueError("owned saved recovery payload size/path changed")
        retained += item["bytes"]
    inventory = admission(run, settings, training=False)
    item_bytes = 2 if settings["dtype"] == "bfloat16" else 4
    state_bytes = inventory["parameters"] * (item_bytes + 8)
    minimum = inventory["minimum_declared_memory_bytes"] + state_bytes
    capacity = inventory["memory_capacity"]["effective_capacity_bytes"]
    metadata = 64 * 1024**2
    reserve = max(plan["reserve_free_bytes"], settings["resources"]["reserve_free_bytes"])
    free = shutil.disk_usage(run.path).free
    blockers = []
    if capacity is None or minimum > capacity:
        blockers.append("full optimizer/gradient/activation state exceeds known memory capacity")
    if free < reserve + metadata:
        blockers.append("restore metadata output and disk reserve exceed available space")
    value = dict(
        schema="block8_owned_restore_only_admission_v1",
        checkpoint=saved["checkpoint"],
        retained_checkpoint_bytes=retained,
        parameters=inventory["parameters"],
        minimum_declared_memory_bytes=minimum,
        memory_capacity=inventory["memory_capacity"],
        additional_disk_bytes=metadata,
        available_disk_bytes=free,
        reserve_free_bytes=reserve,
        blockers=blockers,
        executor=selected_executor(run.root, plan),
        scope="Full8B restore and continued update; no new full checkpoint. Save/quality atomic staging and every existing non-time cap unchanged",
    )
    run.save(run.path / "restore-admission.json", value)
    if blockers:
        raise ValueError("restore-only admission blocked: " + "; ".join(blockers))
    run.storage(metadata)
    return value


def _gate_phase(run, phase):
    """Persist only a named operational milestone, without tensor/RNG access."""
    if phase not in (
        "warm_start_started", "warm_start_verified", "checkpoint_verify_started",
        "checkpoint_verified", "model_restored", "optimizer_restore_started",
        "optimizer_restored", "rng_restore_started", "rng_restored",
        "cache_release_started", "cache_released", "resident_check_started",
        "resident_check_completed",
    ):
        raise ValueError("unreviewed gate milestone")
    run.event("recovery_gate_phase", phase=phase)


def _gate_diagnostics():
    """Allow an explicit SIGUSR1 traceback; no periodic signal or timer."""
    from contextlib import contextmanager

    @contextmanager
    def tracing():
        import faulthandler
        import signal
        import sys

        faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
        try:
            yield
        finally:
            faulthandler.unregister(signal.SIGUSR1)

    return tracing()


def execute(run, plan, policy, restore):
    from ncm_lab.block8.latent_weight_study import result

    settings = read(runtime.checked(plan["inputs"]["settings"]))
    options = policy.optimization()
    configured = dict(settings, training=asdict(options))
    run.charge_logical(65536)
    if restore:
        restore_admission(run, configured, plan)
    else:
        training_admission(run, configured, plan)
    random.seed(policy.seed)
    torch.manual_seed(policy.seed)
    sampler = random.Random(policy.seed)
    _gate_phase(run, "warm_start_started")
    model, _ = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings)
    if model_fingerprint(model, run.meter.check) != plan["expected_initial_fingerprint"]:
        raise ValueError("gate common initial parameters differ")
    _gate_phase(run, "warm_start_verified")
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
        schema="block8_full_optimizer_feasibility_v1",
        plan=run.plan_ref,
        initial=plan["checkpoint"],
        optimization=asdict(options),
        draws=canonical_hash(plan["draws"]["replay"][:2]),
        targets=reference(run.root / "results-targets.json"),
        scope="Disposable gate only; never a quality-arm initializer",
    )
    identity = canonical_hash(metadata)
    state = dict(step=0, supervised_positions=0, scheduler=schedule.state(peaks, 0))
    checkpoint = None
    if restore:
        with _gate_diagnostics():
            previous = result(run.root, "recovery_save", plan)
            checkpoint = previous["checkpoint"]
            _gate_phase(run, "checkpoint_verify_started")
            reader = CheckpointReader(runtime.checked(checkpoint), identity=identity, check=run.meter.check)
            _gate_phase(run, "checkpoint_verified")
            if reader.materialize(reader.field("metadata")) != metadata:
                raise ValueError("gate recovery metadata differs")
            reader.load_model(model)
            _gate_phase(run, "model_restored")
            state = reader.materialize(reader.field("training"))
            if state["step"] != 1 or state["scheduler"] != schedule.state(peaks, 1):
                raise ValueError("saved gate step/schedule differs")
            if (
                reader.materialize(reader.field("scheduler")) != state["scheduler"]
                or reader.materialize(reader.field("scaler")) is not None
            ):
                raise ValueError("gate top-level schedule/scaler differs")
            schedule.apply(optimizer, peaks, 1)
            _gate_phase(run, "optimizer_restore_started")
            reader.load_optimizer(optimizer)
            _gate_phase(run, "optimizer_restored")
            _gate_phase(run, "rng_restore_started")
            restore_rng(reader.materialize(reader.field("rng")), sampler)
            _gate_phase(run, "rng_restored")
            _gate_phase(run, "cache_release_started")
            checkpoint_memory(model)
            _gate_phase(run, "cache_released")
            _gate_phase(run, "resident_check_started")
            loaded = resident(model, optimizer, state, sampler, run.meter.check)
            _gate_phase(run, "resident_check_completed")
            if loaded != previous["resident"]:
                raise ValueError("actual resident model/moments/RNG/schedule changed on restore")
            run.event("actual_resident_restore_verified", step=1, parameters=loaded["parameters"])
            observed = update(run, plan, options, model, optimizer, schedule, peaks, sampler, state, 2)
            continued = resident(model, optimizer, state, sampler, run.meter.check)
            if continued["hashes"]["model"] == loaded["hashes"]["model"]:
                raise ValueError("continued gate update did not change parameters")
            return dict(
                restored_resident=loaded,
                expected_resident=previous["resident"],
                continued_resident=continued,
                continued_update=observed,
                exact_resident_restore=True,
                checkpoint=checkpoint,
                optimizer_updates_this_job=1,
                completed_gate_updates=2,
                artifacts=[checkpoint],
                scope="Exact resident restore before step2 and finite continuation; subsequent CUDA trajectory equivalence unmeasured",
            )
    observed = update(run, plan, options, model, optimizer, schedule, peaks, sampler, state, 1)
    checkpoint_memory(model)
    before = resident(model, optimizer, state, sampler, run.meter.check)
    saved = save_checkpoint(
        run.path / "checkpoints",
        recovery_payload(model, optimizer, identity, metadata, state, sampler),
        meter=run.meter,
        shard_bytes=options.shard_bytes,
    )
    after = resident(model, optimizer, state, sampler, run.meter.check)
    if before != after:
        raise ValueError("checkpoint writing changed resident training state")
    checkpoint = reference(saved["manifest"])
    run.event("recovery_gate_saved", step=1, checkpoint=checkpoint)
    return dict(
        checkpoint=checkpoint,
        resident=after,
        update=observed,
        optimizer_updates_this_job=1,
        artifacts=[checkpoint],
        scope="Full state for fresh-process gate only; not a quality checkpoint",
    )


def retire(run, plan):
    from ncm_lab.block8.latent_weight_study import result

    saved = result(run.root, "recovery_save", plan)
    restored = result(run.root, "recovery_restore", plan)
    if (
        not restored["exact_resident_restore"]
        or restored["restored_resident"] != saved["resident"]
        or restored["completed_gate_updates"] != 2
    ):
        raise ValueError("closed exact restore and continued update required before transient retirement")
    path = runtime.checked(saved["checkpoint"])
    manifest = read(path)
    if not path.resolve().is_relative_to(run.root.resolve()):
        raise ValueError("gate checkpoint escapes its experiment")
    marker = path.parent / "retired-after-feasibility.json"
    existing = read(marker) if marker.exists() else None
    if existing and (
        existing["checkpoint"] != saved["checkpoint"]
        or existing["restore_result"] != reference(run.root / "results-recovery_restore.json")
    ):
        raise ValueError("transient retirement lineage differs")
    for name, record in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("gate payload path escapes its folder")
        if existing and not (path.parent / name).exists():
            continue
        run.charge(steps=1)
        from ncm_lab.runtime.io import digest

        if digest(path.parent / name, run.meter.check) != record["sha256"]:
            raise ValueError("gate payload changed before retirement")
    if not existing:
        run.save(
            marker,
            dict(
                checkpoint=saved["checkpoint"],
                restore_result=reference(run.root / "results-recovery_restore.json"),
                policy="Retire only successful disposable feasibility payload after exact state equality and continuation; preserve failed attempts and all manifests/hashes",
                files=manifest["files"],
            ),
        )
    for name in manifest["files"]:
        (path.parent / name).unlink(missing_ok=True)
    return dict(retired=reference(marker), artifacts=[reference(marker)], optimizer_updates_this_job=0)
