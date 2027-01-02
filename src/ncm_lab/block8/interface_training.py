"""Matched copy fitting, guarded update gate and sharded continuation."""

from collections import Counter
from dataclasses import asdict
from contextlib import nullcontext
from functools import partial
import json
import random
import shutil
from types import SimpleNamespace

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.config import Training
from ncm_lab.block8.constraint_data import decode_support, view_key
from ncm_lab.block8.constraint_loss import MODES, criterion
from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.curriculum_training import model_fingerprint, prune_recoveries
from ncm_lab.block8.interface_recovery import layout_fingerprint, restore_selected, select_payload
from ncm_lab.block8.interface_supervision import causal_copy_loss, select_parameters
from ncm_lab.block8.goal_state_data import ARMS as GOAL_ARMS
from ncm_lab.block8.latent_weight_recovery import fingerprint_tree
from ncm_lab.block8.long8_training import verify_export
from ncm_lab.block8.maze_orientation_data import ARMS as ORIENTATION_ARMS
from ncm_lab.block8.opd_training import checkpoint_memory, physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.short_goal_training import causal_arm, selected_recovery_bytes
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference
from ncm_lab.runtime.memory_guard import available_memory
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, rng_state, save_checkpoint, tensor_bytes
from ncm_lab.training.optimizer import TiledAdamW


def admission(run, plan, arm, *, staging_copies=2):
    inventory = plan["inventory"]
    active = inventory["causal_parameters" if causal_arm(arm) else "joint_parameters"]
    memory = inventory["weights_bytes"] + 10*active + 2*inventory.get("fp32_selected_parameters", 0)
    recovery = selected_recovery_bytes(plan, arm) or inventory["weights_bytes"] + 8*active
    staging = staging_copies*recovery + 128*1024**2
    free_host = available_memory()
    free_disk = shutil.disk_usage(run.root).free
    details = dict(arm=arm, active_parameters=active, static_required_bytes=memory,
                   raw_recovery_bytes=recovery, staging_bytes=staging, host_available=free_host,
                   disk_available=free_disk, free_disk_reserve=plan["reserve_free_bytes"])
    run.save(run.path/"training-admission.json", details)
    if free_host < memory+12*1024**3 or free_disk < staging+plan["reserve_free_bytes"]:
        raise ValueError("static selected-state and atomic recovery resource admission failed")
    run.storage(staging)


def setup(run, plan, arm, *, staging_copies=2):
    if "short_goal" in plan:
        selected_recovery_bytes(plan, arm)
    admission(run, plan, arm, staging_copies=staging_copies)
    if "short_goal" in plan:
        from ncm_lab.block8.short_goal_io import read_index
        from ncm_lab.block8.interface_evaluation import EvaluationMeter

        corpus = read_index(plan["corpus"], budget=EvaluationMeter(run))
    else:
        metadata_cap = (16 if arm in GOAL_ARMS or "prefix_scan" in plan or "early_separation" in plan else 8) * 1024**2
        corpus = read(runtime.checked(plan["corpus"], maximum=metadata_cap))
    run.reserve("asset_read_bytes", 64*1024**3)
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    options = Training(**plan["optimization"])
    torch.manual_seed(plan["seed"])
    random.seed(plan["seed"])
    sampler = random.Random(plan["seed"])
    load_admission = None
    if "early_separation" in plan:
        from ncm_lab.block8.separation_storage import cold_load_admission

        load_admission = partial(cold_load_admission, run, plan)
    if "short_goal" in plan:
        from ncm_lab.block8.short_goal_storage import cold_load_admission

        load_admission = partial(cold_load_admission, run, plan)
    if "spatial_state" in plan:
        from .spatial_state_storage import cold_load_admission

        load_admission = partial(cold_load_admission, run, plan)
    load_options = {} if load_admission is None else dict(load_admission=load_admission)
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings,
                                   **load_options)
    if model_fingerprint(model, run.meter.check) != plan["expected_initial_fingerprint"]:
        raise ValueError("initial model bytes differ from the matched uniform export")
    if "learned_relations" in plan:
        from ncm_lab.block8.relation_training import parity_inputs, parity_observe, verify_parity

        rows = {row["id"]: row for row in corpus["records"]}
        gate = run.name in ("gate_exposure", "restore_exposure")
        before = parity_observe(run, model, parity_inputs(rows)) if gate else None
        model.enable_relations(plan["learned_relations"]["model"], tokenizer)
        added = {name: parameter for name, parameter in model.named_parameters() if name.startswith("relations.")}
        actual = fingerprint_tree(added, run.meter.check)
        if actual != plan["learned_relations"]["initialized_parameters"]:
            raise ValueError("the actual added FP32 tensor bytes differ from their sealed private initialization")
        initialization = dict(base_fingerprint=plan["expected_initial_fingerprint"],
                              added_parameters=actual, model_spec=plan["learned_relations"]["model"])
        if gate:
            initialization["parity"] = verify_parity(before, parity_observe(run, model, parity_inputs(rows)))
        run.save(run.path / "relation-initialization.json", initialization)
    if "prefix_scan" in plan:
        from ncm_lab.block8.prefix_training import initialize

        initialize(run, model, corpus, arm)
    if "early_separation" in plan:
        from ncm_lab.block8.separation_training import initialize

        initialize(run, model, arm)
        settings = dict(settings, architecture=model.architecture.to_dict())
    if "slot_queries" in plan:
        from .slot_query_training import initialize

        initialize(run, model, arm)
    elif "spatial_state" in plan:
        from .spatial_state_training import initialize

        initialize(run, model, arm, tokenizer)
    joint = (arm in (*MODES, *ORIENTATION_ARMS, *GOAL_ARMS) or "prefix_scan" in plan
             or "early_separation" in plan or ("short_goal" in plan and not causal_arm(arm)))
    objective_arm = arm
    if joint:
        objective_arm = "joint_copy"
    elif causal_arm(arm):
        objective_arm = "causal_copy"
    active = select_parameters(model, objective_arm)
    if "slot_queries" in plan:
        from .slot_query_training import select

        active = select(model, active, plan["inventory"])
    expected = plan["inventory"]["causal_names" if causal_arm(arm) else "joint_names"]
    if sorted(active) != expected:
        raise ValueError("actual optimizer parameter names differ from the sealed subset")
    optimizer_options = dict(observe_group_updates=True) if "short_goal" in plan else {}
    optimizer = TiledAdamW(active.items(), lr=options.learning_rate, new_lr=options.new_learning_rate,
        weight_decay=options.weight_decay, tile_elements=options.optimizer_tile_elements, seed=options.optimizer_seed,
        **optimizer_options)
    if "learned_relations" in plan:
        from ncm_lab.block8.relation_loss import LEARNING_RATE

        names = [name for name in active if name.startswith("relations.")]
        if len(names) != 5 or sum(active[name].numel() for name in names) != 4135:
            raise ValueError("the exact five FP32 operation tensors must enter the third optimizer group")
        optimizer.groups[1]["names"] = [name for name in optimizer.groups[1]["names"] if name not in names]
        optimizer.groups.append(dict(name="relations", names=names, lr=LEARNING_RATE))
    if "prefix_scan" in plan:
        names = [name for name in active if name.startswith("prefix_scan.")]
        if len(names) != 11 or sum(active[name].numel() for name in names) != 2165760:
            raise ValueError("all eleven added FP32 affine tensors must enter the third optimizer group")
        optimizer.groups[1]["names"] = [name for name in optimizer.groups[1]["names"] if name not in names]
        optimizer.groups.append(dict(name="prefix_scan", names=names, lr=3e-4))
    if "spatial_state" in plan:
        from .spatial_state_training import optimizer_group

        optimizer_group(model, optimizer)
    if "slot_queries" in plan:
        from .slot_query_training import optimizer_group

        optimizer_group(model, optimizer)
    schedule = Schedule(options.steps, options.warmup_steps, options.minimum_lr_ratio)
    peaks = [group["lr"] for group in optimizer.groups]
    state = dict(step=0, supervised_positions=0, terminal_anchors=0, views=dict(copy=0, short=0, long=0),
                 scheduler=schedule.state(peaks, 0))
    constraints = {}
    if arm in MODES:
        table = runtime.small_json(runtime.checked(plan["constraints"]["supports"]))
        if (options.head_chunk != 8 or table["census"] != plan["constraints"]["census"]
                or table["corpus"] != plan["corpus"] or table["draws"] != plan["draws"]):
            raise ValueError("constraint supports differ from the sealed joint fitting contract")
        constraints = {key: (value["family"], decode_support(value, table["alphabets"])) for key, value
                       in table["supports"].items()}
    context = SimpleNamespace(settings=settings, options=options, model=model, tokenizer=tokenizer,
                              optimizer=optimizer, sampler=sampler, schedule=schedule, peaks=peaks,
                              state=state, records={row["id"]: row for row in corpus["records"]},
                              corpus=corpus, arm=arm, constraints=constraints)
    if arm in GOAL_ARMS:
        from ncm_lab.block8.goal_state_training import configure_relations

        configure_relations(context, plan)
    if "learned_relations" in plan:
        from ncm_lab.block8.relation_loss import configure

        configure(context, plan)
    if "predictive_state" in plan:
        from .predictive_state_cache import TargetStore

        context.predictive_targets = TargetStore(run, plan)
    return context


def freeze_digest(context, check):
    frozen = {name: param for name, param in context.model.named_parameters() if not param.requires_grad}
    return canonical_hash(fingerprint_tree(frozen, check))


def update(run, context, batch, targets, *, gate=False, trace=None):
    if not any(key in run.plan for key in ("prefix_scan", "early_separation", "short_goal")):
        return _update(run, context, batch, targets, gate=gate, trace=trace)
    from ncm_lab.block8.prefix_training import backbone_observation

    geometry = nullcontext([])
    if gate and "early_separation" in run.plan:
        from ncm_lab.block8.separation_geometry import observed

        geometry = observed(context.model, run)
    native_work = nullcontext(None)
    if "short_goal" in run.plan:
        from ncm_lab.block8.short_goal_work import observed

        if "spatial_state" in run.plan:
            from .spatial_state_work import observed

        if "slot_queries" in run.plan:
            from .slot_query_work import observed

        native_work = observed(run, context)
        if gate and not causal_arm(context.arm):
            from ncm_lab.block8.separation_geometry import observed as geometry_observed

            geometry = geometry_observed(context.model, run)
    with backbone_observation(run, context) as execution, geometry as witnesses, native_work as work:
        result = _update(run, context, batch, targets, gate=gate, trace=trace)
    key = ("spatial_state_training" if "spatial_state" in run.plan else
           "short_goal_training" if "short_goal" in run.plan else
           "separation_training" if "early_separation" in run.plan else "prefix_training")
    result[key]["original_layer_execution"] = execution
    if work is not None:
        result[key]["native_work"] = dict(actual=dict(work["actual"]),
            views=[dict(batch=packet["batch"], prompt=packet["prompt"],
                        original_forward_layers=sum(packet["forward"]),
                        original_backward_replay_layers=sum(packet["backward"]),
                        hierarchy_updates=len(packet["refinements"])) for packet in work["packets"]])
        if gate:
            result[key]["native_work"]["packets"] = work["packets"]
            result[key]["geometry"] = witnesses
        if "spatial_state" in work:
            result[key]["spatial_state_work"] = work["spatial_state"]
        if "slot_queries" in work:
            from .slot_query_work import training_summary

            result[key]["slot_query_work"] = training_summary(work["slot_queries"])
    if gate and "early_separation" in run.plan:
        if len(witnesses) != 8:
            raise ValueError("each full-size proof view requires its actual geometry witness")
        result[key]["geometry"] = witnesses
    return result


def _update(run, context, batch, targets, *, gate=False, trace=None):
    model, optimizer, options = context.model, context.optimizer, context.options
    meter = context.arm+"_gate_updates" if context.arm in (*MODES, *ORIENTATION_ARMS, *GOAL_ARMS) else "gate_updates"
    run.reserve(meter if gate else context.arm+"_updates", 1)
    if "short_goal" in run.plan:
        context.short_goal_views = []
    if context.arm in GOAL_ARMS:
        context.goal_diagnostics.clear()
        if not gate:
            run.reserve("goal_fit_updates", 1)
    if "learned_relations" in run.plan:
        context.operation_support.clear()
    if "prefix_scan" in run.plan:
        from ncm_lab.block8.prefix_training import before_update

        before_update(context)
    if "early_separation" in run.plan:
        context.separation_views = []
        context.separation_work = Counter()
    state = context.state
    step = state["step"]+1
    positions = sum(draw["length"] for draw in batch)
    if len(batch) != 8 or not positions:
        raise ValueError("complete matched eight-view update required")
    optimizer.zero_grad()
    if "spatial_state" in run.plan:
        from .spatial_state_training import before_update

        before_update(context)
    if "slot_queries" in run.plan:
        from .slot_query_training import before_update

        before_update(context)
    model.train()
    metrics = Counter()
    for draw in batch:
        if any(key in run.plan for key in ("prefix_scan", "early_separation", "short_goal")):
            context.prefix_execution_phase = "forward"
        row = context.records[draw["id"]]
        if row["split"] not in ("train", "shared", "long_train"):
            raise ValueError("fitting requires a sealed training root")
        [(start, prefix, answer)] = parts(row, draw, 8)
        run.charge(source=len(prefix)+len(answer)-1, answer=len(answer), steps=1)
        if not causal_arm(context.arm):
            target = read(runtime.checked(targets["targets"][row["id"]]))
            fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
            if fine.requires_grad or fine.shape != (len(row["answer_ids"]), model.architecture.latent_width):
                raise ValueError("detached teacher/codec target does not align with the row")
            padded = torch.zeros((1, 8, fine.shape[-1]), device=context.settings["device"],
                                 dtype=next(model.parameters()).dtype)
            padded[0, :len(answer)] = fine[start:start+len(answer)].to(padded)
            run.charge(source=len(prefix)+8, answer=len(answer), canvas=8, steps=1)
            native_criterion = None
            if context.arm in MODES and (rule := context.constraints.get(view_key(draw))) is not None:
                family, support = rule
                run.reserve(context.arm+"_constraint_tuples", len(support["tuples"]))
                native_criterion = partial(criterion, support=support, mode=context.arm, family=family)
            criterion_context = nullcontext(native_criterion)
            if "prefix_scan" in run.plan:
                from ncm_lab.block8.prefix_training import observation

                criterion_context = observation(run, context, row, answer)
            if "early_separation" in run.plan:
                from ncm_lab.block8.separation_training import observation

                criterion_context = observation(run, context, row, answer)
            if "short_goal" in run.plan:
                from ncm_lab.block8.short_goal_training import observation

                criterion_context = observation(run, context, row, draw, answer)
            if "predictive_state" in run.plan:
                from .predictive_state_training import observation

                criterion_context = observation(run, context, row, draw, answer)
            if context.arm in GOAL_ARMS:
                from ncm_lab.block8.goal_state_training import state_criterion

                criterion_context = state_criterion(run, context, draw, answer)
            with criterion_context as native_criterion, physical_updates(model) as hierarchy:
                native_aux_criterion = None
                if "learned_relations" in run.plan:
                    from ncm_lab.block8.relation_loss import criterion as operation_criterion
                    from ncm_lab.block8.relation_work import reserve as reserve_relations

                    reserve_relations(run, prefix)
                    native_aux_criterion = operation_criterion(context, row["id"])
                loss, components, counts = example_loss(model, prefix, answer, padded, targets["scales"], options,
                                                        native_criterion=native_criterion,
                                                        native_aux_criterion=native_aux_criterion)
            if len(counts) != 16:
                raise ValueError("all sixteen cumulative latent losses must be active")
            if trace is not None:
                trace["hierarchy_updates"].append(len(hierarchy))
        else:
            observer = None
            if "short_goal" in run.plan:
                from ncm_lab.block8.short_goal_training import causal_observer

                observer = causal_observer(run, context, row, draw, answer)
            loss = causal_copy_loss(model, prefix, answer, options.head_chunk, observer=observer)
            components = dict(causal_ce=loss) if "short_goal" in run.plan else dict(ar_ce=loss)
        if not bool(loss.isfinite()):
            raise ValueError("finite selected copy objective required")
        run.charge(steps=1)
        weight = len(answer)/positions
        if any(key in run.plan for key in ("prefix_scan", "early_separation", "short_goal")):
            context.prefix_execution_phase = "backward"
        (loss*weight).backward()
        metrics["objective"] += float(loss.detach())*weight
        for key, value in components.items():
            metrics[key] += float(value.detach())*weight
        if trace is not None:
            trace["view_losses"].append(dict(loss=float(loss.detach()),
                                             **{key: float(value.detach()) for key, value in components.items()}))
        state["views"][draw["pool"]] += 1
        state["terminal_anchors"] += int(answer[-1] in run.plan["eos_ids"])
    if any(param.grad is None for param in optimizer.parameters.values()) or any(
        param.grad is not None for param in model.parameters() if not param.requires_grad
    ):
        raise ValueError("selected gradient participation differs from the matched protocol")
    report = optimizer.check_gradients()
    group_norms = None
    if any(key in run.plan for key in ("learned_relations", "prefix_scan", "early_separation", "short_goal")):
        from ncm_lab.training.precision import check_gradients

        group_norms = {group["name"]: check_gradients(
            [optimizer.parameters[name] for name in group["names"]], options.optimizer_tile_elements
        ).norm for group in optimizer.groups}
    if trace is not None:
        trace["gradients_before_clipping"] = gradient_fingerprint(run, optimizer)
    report.clip_(options.gradient_clip)
    if "prefix_scan" in run.plan:
        from ncm_lab.block8.prefix_training import gradient_trace

        branch_gradients = gradient_trace(context)
    if trace is not None:
        trace["gradients_after_clipping"] = gradient_fingerprint(run, optimizer)
    context.schedule.apply(optimizer, context.peaks, step)
    optimizer.step(report)
    if optimizer.state.keys() != optimizer.parameters.keys():
        raise ValueError("active subset optimizer moments are incomplete")
    optimizer.zero_grad()
    state.update(step=step, scheduler=context.schedule.state(context.peaks, step))
    state["supervised_positions"] += positions
    if "learned_relations" in run.plan:
        accumulated = Counter(state.get("operation_work", {}))
        accumulated.update(context.operation_support)
        state["operation_work"] = dict(accumulated)
    result = dict(step=step, text_ce=metrics.get("text_ce"), losses=dict(metrics), gradient_norm=report.norm,
                  scheduler=state["scheduler"], supervised_positions=state["supervised_positions"],
                  terminal_anchors=state["terminal_anchors"])
    if context.arm in GOAL_ARMS:
        result["goal_state_diagnostics"] = context.goal_diagnostics[:]
    if group_norms is not None:
        result.update(gradient_norm_by_group=group_norms,
                      gradient_clip_factor=min(1.0, options.gradient_clip / (report.norm + 1e-12)),
                      operation_support=dict(getattr(context, "operation_support", {})))
    if "prefix_scan" in run.plan:
        from ncm_lab.block8.prefix_training import after_update

        result["prefix_training"] = after_update(context, branch_gradients)
    if "early_separation" in run.plan:
        result["separation_training"] = dict(views=context.separation_views,
                                               work=dict(context.separation_work),
                                               parameter_update=dict(optimizer.last_update_summary))
    if "short_goal" in run.plan:
        result["short_goal_training"] = dict(views=context.short_goal_views,
            parameter_update=dict(optimizer.last_update_summary),
            objective="causal_ce" if causal_arm(context.arm) else "native_ce+0.1_codec+0.1_ar_anchor")
    if "spatial_state" in run.plan:
        from .spatial_state_training import after_update

        result["spatial_state_training"] = after_update(run, context, result.pop("short_goal_training"))
    if "slot_queries" in run.plan:
        from .slot_query_training import after_update

        result["spatial_state_training"] = after_update(run, context, result["spatial_state_training"])
    if "predictive_state" in run.plan:
        result["spatial_state_training"]["objective"] += "+predictive_state"
    return result


def gradient_fingerprint(run, optimizer):
    return canonical_hash(fingerprint_tree({k: p.grad for k, p in optimizer.parameters.items()}, run.meter.check))


def recovery_metadata(run, context, target_ref, *, gate=False):
    value = dict(schema="block8_copy_selective_recovery_v1", plan=run.plan_ref, arm=context.arm, gate=gate,
        training=run.plan["optimization"], source=run.plan["checkpoint"], corpus=run.plan["corpus"],
        draws=(run.plan["short_goal"]["draws"][context.arm] if "short_goal" in run.plan else run.plan["draws"]),
        targets=target_ref, active_names=list(context.optimizer.parameters))
    if "selected_recovery_bytes" in run.plan:
        value.update(schema="block8_base_bound_selected_recovery_v1", selected_state=dict(
            base_fingerprint=run.plan["expected_initial_fingerprint"],
            frozen_fingerprint=freeze_digest(context, run.meter.check),
            layout=layout_fingerprint(context.model)))
    if getattr(context.model, "answer_separation", None) is not None:
        value["answer_separation"] = context.model.answer_separation.specification()
    if getattr(context.model, "spatial_state", None) is not None:
        value["spatial_state"] = context.model.spatial_state.specification()
    if getattr(context.model, "slot_queries", None) is not None:
        value["slot_queries"] = context.model.slot_queries.specification()
    if "predictive_state" in run.plan:
        value["predictive_state"] = context.predictive_targets.identity
    return value


def save_recovery(run, context, metadata):
    from ncm_lab.embedded.early_separation import require_unintervened

    require_unintervened(context.model)
    module = getattr(context.model, "answer_separation", None)
    if metadata.get("answer_separation") != (None if module is None else module.specification()):
        raise ValueError("recovery metadata must bind the actual answer geometry")
    state_module = getattr(context.model, "spatial_state", None)
    if metadata.get("spatial_state") != (None if state_module is None else state_module.specification()):
        raise ValueError("recovery metadata must bind the actual frozen spatial coefficients and read")
    slot_module = getattr(context.model, "slot_queries", None)
    if metadata.get("slot_queries") != (None if slot_module is None else slot_module.specification()):
        raise ValueError("recovery metadata must bind the actual slot-query geometry")
    run.event("checkpoint_writing", step=context.state["step"], allocator=checkpoint_memory(context.model))
    selected_bytes = selected_recovery_bytes(run.plan, context.arm)
    recovery_bytes = selected_bytes or run.plan["inventory"]["raw_recovery_bytes"]
    run.reserve("asset_read_bytes", 2*(recovery_bytes+1024**3))
    identity = canonical_hash(metadata)
    value = recovery_payload(context.model, context.optimizer, identity, metadata, context.state, context.sampler)
    if selected_bytes is not None:
        value = select_payload(value, context.model, context.optimizer, resident_hashes(run, context, buffers=True))
        if not selected_bytes <= tensor_bytes(value) <= selected_bytes+128*1024**2:
            raise ValueError("base-bound recovery exceeds its exact selected-state inventory")
    if "predictive_state" in run.plan:
        run.storage(run.plan["predictive_state"]["storage"]["selected_hot_wire_bytes"])
    saved = save_checkpoint(run.path/"checkpoints", value, meter=run.meter, shard_bytes=context.options.shard_bytes)
    ref = reference(saved["manifest"])
    CheckpointReader(runtime.checked(ref), identity=identity, check=run.meter.check)
    run.event("recovery_checkpoint", step=context.state["step"], checkpoint=ref)
    return ref


def restore(run, context, metadata, ref):
    from ncm_lab.embedded.early_separation import require_unintervened

    require_unintervened(context.model)
    module = getattr(context.model, "answer_separation", None)
    if metadata.get("answer_separation") != (None if module is None else module.specification()):
        raise ValueError("recovery cannot cross versioned answer geometries")
    spatial = getattr(context.model, "spatial_state", None)
    if metadata.get("spatial_state") != (None if spatial is None else spatial.specification()):
        raise ValueError("recovery cannot cross frozen spatial coefficients or read contracts")
    slots = getattr(context.model, "slot_queries", None)
    if metadata.get("slot_queries") != (None if slots is None else slots.specification()):
        raise ValueError("recovery cannot cross slot-query placements")
    selected_bytes = selected_recovery_bytes(run.plan, context.arm)
    recovery_bytes = selected_bytes or run.plan["inventory"]["raw_recovery_bytes"]
    run.reserve("asset_read_bytes", 2*(recovery_bytes+1024**3))
    reader = CheckpointReader(runtime.checked(ref), identity=canonical_hash(metadata), check=run.meter.check)
    if reader.materialize(reader.field("metadata")) != metadata:
        raise ValueError("selective recovery scientific identity differs")
    if selected_bytes is None:
        reader.load_model(context.model)
    else:
        expected = metadata["selected_state"]
        if (expected["layout"] != layout_fingerprint(context.model)
                or expected["frozen_fingerprint"] != freeze_digest(context, run.meter.check)):
            raise ValueError("the selected recovery requires the exact frozen base and tensor layout")
        restore_selected(reader, context.model, context.optimizer)
    state = reader.materialize(reader.field("training"))
    if state["scheduler"] != context.schedule.state(context.peaks, state["step"]):
        raise ValueError("registered selective schedule changed at recovery")
    context.schedule.apply(context.optimizer, context.peaks, state["step"])
    reader.load_optimizer(context.optimizer)
    if context.optimizer.state.keys() != context.optimizer.parameters.keys():
        raise ValueError("restored optimizer state is incomplete for the selected subset")
    restore_rng(reader.materialize(reader.field("rng")), context.sampler)
    context.state = state
    if selected_bytes is not None and reader.materialize(reader.field("fingerprints")) != resident_hashes(
        run, context, buffers=True
    ):
        raise ValueError("restored full state differs from the saved model, buffers, optimizer or RNG")


def resident_hashes(run, context, *, buffers=False):
    check = run.meter.check
    state = dict(model=model_fingerprint(context.model, check),
                 optimizer=canonical_hash(fingerprint_tree(context.optimizer.state_dict(), check)),
                 rng=canonical_hash(fingerprint_tree(rng_state(context.sampler), check)),
                 training=canonical_hash(context.state))
    if buffers:
        state["buffers"] = canonical_hash(fingerprint_tree(dict(context.model.named_buffers()), check))
    return state


def gate_batch(context, draws, *, native_geometry=False):
    distinct = {(draw["id"], draw["start"]): draw for batch in draws for draw in batch}
    return sorted(distinct.values(), key=lambda draw: (
        -(len(context.records[draw["id"]]["prompt_ids"])+draw["start"]+(8 if native_geometry else draw["length"])),
        draw["id"], draw["start"]))[:8]


def recovery_gate(run, context, draws, targets, target_ref, predecessor=None):
    metadata = recovery_metadata(run, context, target_ref, gate=True)
    batch = gate_batch(context, draws)
    frozen = freeze_digest(context, run.meter.check)
    if predecessor is None:
        update(run, context, batch, targets, gate=True)
        before = resident_hashes(run, context)
        checkpoint = save_recovery(run, context, metadata)
    else:
        checkpoint = predecessor["checkpoint"]
        restore(run, context, metadata, checkpoint)
        before = resident_hashes(run, context)
        if predecessor["before"] != before:
            raise ValueError("restored selected recovery differs from the live step-one state")
    update(run, context, batch, targets, gate=True)
    after = resident_hashes(run, context)
    if freeze_digest(context, run.meter.check) != frozen:
        raise ValueError("frozen parameters changed during the gate")
    if predecessor is not None and predecessor["after"] != after:
        raise ValueError("fresh-process continuation differs from uninterrupted step two")
    return dict(checkpoint=checkpoint, before=before, after=after, optimizer_parameters=len(context.optimizer.state),
                gate_geometry=max(len(context.records[d["id"]]["prompt_ids"])+d["start"]+8 for d in batch),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                host_available=available_memory(), exact_continuation=predecessor is not None,
                artifacts=[checkpoint])


def ordinary_recovery_gate(run, context, draws, targets, target_ref, predecessor=None):
    longest = gate_batch(context, draws, native_geometry=True)
    mixed_index = run.plan.get("concentration", {}).get("mixed_index", 2)
    if context.arm in MODES:
        mixed = read(runtime.checked(run.plan["constraints"]["mixed_gate"]))
    elif context.arm in ORIENTATION_ARMS:
        mixed = run.plan["orientation"]["training"][context.arm]["mixed_gate"]
    elif context.arm in GOAL_ARMS:
        mixed = run.plan["goal_state"]["mixed_gate"]
    else:
        mixed = draws[mixed_index]
    if "learned_relations" in run.plan:
        mixed = run.plan["learned_relations"]["mixed_gate"]
        batches = (mixed, longest, mixed)
    else:
        batches = (longest, longest, mixed)
    if "prefix_scan" in run.plan:
        mixed = run.plan["prefix_scan"]["mixed_gate"]
        longest = run.plan["prefix_scan"]["stress_gate"]
        batches = (mixed, longest, mixed)
    if "early_separation" in run.plan:
        mixed = run.plan["early_separation"]["mixed_gate"]
        longest = run.plan["early_separation"]["stress_gate"]
        batches = (mixed, longest, mixed)
    if "short_goal" in run.plan:
        spec = run.plan["short_goal"]
        mixed, longest = spec["mixed_gate"], spec["stress_gate"]
        batches = (mixed, longest, spec["operation_gate"][context.arm])
    metadata = dict(recovery_metadata(run, context, target_ref, gate=True),
                    numerical_policy=run.plan["fitting_numerics"], batches=canonical_hash(batches))
    frozen = freeze_digest(context, run.meter.check)
    if not causal_arm(context.arm):
        run.reserve("asset_read_bytes", 32*1024**3)

    def resident():
        return resident_hashes(run, context, buffers=True)

    def continued(batch):
        trace = dict(batch=canonical_hash(batch), hierarchy_updates=[], view_losses=[])
        trace["metric"] = update(run, context, batch, targets, gate=True, trace=trace)
        expected = [32]*len(batch) if not causal_arm(context.arm) else []
        if trace["hierarchy_updates"] != expected or len(trace["view_losses"]) != len(batch):
            raise ValueError("recovery probe skipped a view or hierarchy update")
        return trace

    if predecessor is None:
        first = continued(batches[0])
        before = resident()
        checkpoint = save_recovery(run, context, metadata)
        after_save = resident()
        run.save(run.path/"step-one.json", dict(before=before, after_save=after_save, trace=first))
        if before != after_save:
            raise ValueError("checkpoint writing changed live fitting state")
    else:
        checkpoint = predecessor["checkpoint"]
        restore(run, context, metadata, checkpoint)
        before = resident()
        run.save(run.path/"step-one.json", dict(restored=before, expected=predecessor["before"]))
        if before != predecessor["before"]:
            raise ValueError("fresh-process step-one state differs from live state")
    evidence = []
    for step, batch in enumerate(batches[1:], 2):
        trace = continued(batch)
        entry = dict(step=step, trace=trace, after=resident())
        run.save(run.path/f"step-{step}.json", entry)
        if predecessor is not None and entry != predecessor["continuation"][step-2]:
            raise ValueError(f"fresh continuation differs from the owned warm step {step}")
        evidence.append(entry)
    if freeze_digest(context, run.meter.check) != frozen:
        raise ValueError("frozen parameters changed during the continuation gate")
    return dict(checkpoint=checkpoint, before=before, continuation=evidence,
                optimizer_parameters=len(context.optimizer.state),
                gate_geometry=max(len(context.records[d["id"]]["prompt_ids"])+d["start"]+8 for d in longest),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                host_available=available_memory(), exact_continuation=predecessor is not None,
                artifacts=[checkpoint])


def fit(run, context, draws, targets, target_ref):
    plan, arm = run.plan, context.arm
    sidecar = run.root/f"recovery-{arm}.json"
    metadata = recovery_metadata(run, context, target_ref)
    recovery = None
    frozen = freeze_digest(context, run.meter.check)
    if not causal_arm(arm):
        run.reserve("asset_read_bytes", 32*1024**3)
    if sidecar.exists():
        saved = read(sidecar)
        recovery = saved["checkpoint"]
        restore(run, context, metadata, recovery)
        if saved["step"] != context.state["step"] or freeze_digest(context, run.meter.check) != frozen:
            raise ValueError("selective recovery cursor or frozen weights differ")
    estimator = StepEstimate(context.options.steps, context.state["step"])
    for batch in draws[context.state["step"]:]:
        metric = update(run, context, batch, targets)
        step = metric["step"]
        metric["commit_tokens"] = 1 if "short_goal" in plan and causal_arm(arm) else 8
        metric["progress"] = estimator.advance(step)
        encoded = json.dumps(metric, allow_nan=False)+"\n"
        if "slot_queries" in plan:
            from .slot_query_training import METRIC_ROW_BYTES, METRIC_TRACE_BYTES

            row_limit, trace_limit = METRIC_ROW_BYTES, METRIC_TRACE_BYTES
            if "predictive_state" in plan:
                row_limit = plan["slot_queries"]["metric_row_bytes"]
                trace_limit = plan["slot_queries"]["metric_trace_bytes"]
            trace_path = run.path/"metrics.jsonl"
            size = trace_path.stat().st_size if trace_path.exists() else 0
            if len(encoded.encode()) > row_limit or size+len(encoded.encode()) > trace_limit:
                raise ValueError("the finite slot metric row or complete JSONL trace allowance is exhausted")
        run.charge_logical(32768)
        with (run.path/"metrics.jsonl").open("a") as stream:
            stream.write(encoded)
        print(format_step(arm, metric, context.options.steps), flush=True)
        run.event("optimizer_step", step=step, target=context.options.steps, commit_tokens=metric["commit_tokens"])
        if step == 10 or step % context.options.checkpoint_interval == 0 or step == context.options.steps:
            recovery = save_recovery(run, context, metadata)
            run.save(sidecar, dict(checkpoint=recovery, step=step), replace=True)
            prune_recoveries(run, run.name, current=recovery)
    measured = plan["orientation"]["training"][arm]["audit"] if arm in ORIENTATION_ARMS else plan["draw_audit"]
    if "short_goal" in plan:
        measured = plan["short_goal"]["draw_audit"][arm]
    if (context.state["step"] != context.options.steps or context.state["views"] != measured["views"]
            or context.state["supervised_positions"] != sum(measured["supervised_positions"].values())
            or context.state["terminal_anchors"] != sum(measured["eos_by_slot"].values())
            or freeze_digest(context, run.meter.check) != frozen):
        raise ValueError("completed fitted model differs from the registered paired exposure or frozen subset")
    if "learned_relations" in plan:
        expected_work = read(runtime.checked(plan["learned_relations"]["preparation"]))["witnesses"]["scheduled"]
        actual_work = context.state["operation_work"]
        if any(actual_work[key] != expected_work[key] for key in (
                "active_canvases", "rounds", "node_rounds", "arc_rounds", "slot_projections",
                "transition_entries", "address_steps")):
            raise ValueError("the completed operation work differs from the full matched source schedule")
    if recovery is None:
        raise ValueError("the fixed endpoint requires a verified recovery")
    configured = dict(context.settings, training=asdict(context.options), identity=plan["identity"],
                      implementation_sha256=implementation_hash())
    data = SimpleNamespace(sha256=plan["corpus"]["sha256"],
                           manifest=dict(template_sha256=context.corpus["template_sha256"]))
    run.reserve("asset_read_bytes", 2*(plan["inventory"]["weights_bytes"]+1024**3))
    if "selected_recovery_bytes" in plan and "spatial_state" not in plan:
        run.storage(plan["inventory"]["weights_bytes"]+128*1024**2)
    extra = dict(interface_plan=run.plan_ref, initial=plan["checkpoint"], training_arm=arm,
                 codec=plan["codec"], selection_rule="Fixed completed-update endpoint")
    serialization = None
    if "spatial_state" in plan:
        from .spatial_state_training import export_with_closed_shards

        exported, serialization = export_with_closed_shards(run, context, configured, data, extra)
    else:
        exported = _save_candidate(context.model, configured, data, run, EXPORT, context.state["step"], None, extra)
    verification = verify_export(run, exported)
    result = dict(export=exported, export_verification=verification,
                weights_sha256=model_fingerprint(context.model, run.meter.check),
                completed_steps=context.state["step"], selection="fixed endpoint",
                exposures=context.state, recovery=recovery, artifacts=[exported])
    if serialization is not None:
        result["closed_serialization"] = serialization
    return result
