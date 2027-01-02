"""Actual mixed updates and BF16 sharded recovery retain predictive sample cursors."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
import random
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_recovery import restore_selected, select_payload
from ncm_lab.block8.interface_supervision import select_parameters
from ncm_lab.block8.interface_training import recovery_metadata, resident_hashes, update
from ncm_lab.block8.predictive_state_plan import ARMS, SCHEMA, limits
from ncm_lab.block8.predictive_state_targets import normalize
from ncm_lab.block8.slot_query_training import optimizer_group, select, selected_names
from ncm_lab.block8.spatial_state_training import optimizer_group as spatial_group
from ncm_lab.embedded.slot_queries import specification
from ncm_lab.runtime.io import canonical_hash, reference, write_json
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW
from test_spatial_state_tensors import fixture_model


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit complete hierarchy and cold recovery gate")


@pytest.mark.parametrize("arm", ARMS)
def test_real_mixed_update_and_independent_selected_cold_continuation(block8_fixture, tmp_path, arm):
    torch.manual_seed(787)
    model, settings = fixture_model(block8_fixture["settings"])
    model.architecture = replace(model.architecture, activation_checkpointing=True)
    model.enable_slot_queries(specification("late", model.backbone.config.hidden_size))
    model.to(dtype=torch.bfloat16).train()
    initial = deepcopy(model.state_dict())
    rows, batch, target_refs, targets = {}, [], {}, {}
    categories = (("move_copy", "copy", 1), ("sort16", "copy", 3),
                  ("copy32", "long", 5), ("sum", "short", 8), *(("maze", "copy", 8),)*4)
    for index, (family, pool, length) in enumerate(categories):
        key = "predictive-software-"+str(index)
        row = dict(id=key, group_id="root-"+str(index), family=family, split="train",
                   prompt_ids=[1, 4, 7], answer_ids=[8]*(length-1)+[2])
        rows[key] = row
        draw = dict(id=key, record_sha256=canonical_hash(row), start=0, length=length, pool=pool)
        batch.append(draw)
        tensor = tmp_path/(str(index)+".pt")
        torch.save(dict(fine=torch.zeros(length, 384)), tensor)
        metadata = tmp_path/(str(index)+".json")
        write_json(metadata, dict(tensor=reference(tensor)))
        target_refs[key] = reference(metadata)
        raw = ((torch.arange(length*8).reshape(length, 8) % 13)-6).to(torch.bfloat16)
        mean, scale = torch.zeros(8), torch.ones(8)
        targets[key] = raw, normalize(raw, mean, scale).mean(0).expand(length, -1).clone()
    options = Training(steps=1280, head_chunk=8, warmup_steps=20)
    chosen_names = selected_names(model)
    parameters = dict(model.named_parameters())
    inventory = dict(joint_names=chosen_names, joint_parameters=sum(parameters[name].numel() for name in chosen_names),
        fp32_selected_parameters=sum(parameters[name].numel() for name in chosen_names if parameters[name].dtype == torch.float32))
    fake_ref = dict(schema="native_reference_v1", manifest="software-fixture", sha256="f"*64)
    plan = dict(schema=SCHEMA, optimization=asdict(options), inventory=inventory, eos_ids=[2], limits=limits(),
        checkpoint=fake_ref, corpus=fake_ref, expected_initial_fingerprint="a"*64,
        selected_recovery_bytes=inventory["joint_parameters"]*10,
        short_goal=dict(draws=dict.fromkeys(ARMS, fake_ref)), predictive_state=dict(coefficient=1.),
        spatial_state=dict(models=dict.fromkeys(ARMS, model.spatial_state.specification())),
        slot_queries=dict(models=dict.fromkeys(ARMS, model.slot_queries.specification())))
    charged = Counter()

    def reserve(key, count):
        assert key in plan["limits"]["extra"] and type(count) is int and count >= 0
        charged[key] += count

    run = SimpleNamespace(plan=plan, plan_ref=fake_ref, name="train_"+arm,
        reserve=reserve, charge=lambda **amounts: None, meter=SimpleNamespace(check=lambda: None))

    def context(current):
        selected = select(current, select_parameters(current, "joint_copy"), inventory)
        optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, observe_group_updates=True)
        spatial_group(current, optimizer)
        optimizer_group(current, optimizer)
        peaks = [group["lr"] for group in optimizer.groups]
        schedule = Schedule(1280, 20)
        return SimpleNamespace(model=current, optimizer=optimizer, options=options, settings=settings,
            records=rows, arm=arm, schedule=schedule, peaks=peaks, constraints={}, sampler=random.Random(29),
            state=dict(step=0, supervised_positions=0, terminal_anchors=0, views=dict(copy=0, short=0, long=0),
                       scheduler=schedule.state(peaks, 0)),
            predictive_targets=SimpleNamespace(mean=mean, scale=scale, identity=dict(fixture_cache="frozen"),
                lookup=lambda row, draw, answer: targets[row["id"]]))

    target_data = dict(targets=target_refs, scales={str(level): [1.]*384 for level in range(1, 32, 2)})
    warm = context(model)
    first = update(run, warm, batch, target_data)
    assert len(warm.state["predictive_gradient_samples"]) == 4
    assert charged["predictive_gradient_probes"] == 4
    observed = first["spatial_state_training"]
    assert observed["original_layer_execution"] == dict(forward=[16]*36, backward=[16]*36)
    assert observed["objective"].endswith("+predictive_state")
    assert sum("predictive_state" in view for view in observed["views"]) == 4
    assert len(json.dumps(first, allow_nan=False).encode())+1000 <= 32000
    metadata = recovery_metadata(run, warm, fake_ref)
    identity = canonical_hash(metadata)
    payload = select_payload(recovery_payload(model, warm.optimizer, identity, metadata, warm.state, warm.sampler),
                             model, warm.optimizer, resident_hashes(run, warm, buffers=True))
    saved = save_checkpoint(tmp_path/"selected-recovery", payload, shard_bytes=4*1024**2)
    reader = CheckpointReader(saved["manifest"], identity=identity)
    with pytest.raises(ValueError):
        CheckpointReader(saved["manifest"], identity=canonical_hash(dict(metadata, arm=next(value for value in ARMS if value != arm))))
    rng = reader.materialize(reader.field("rng"))
    restore_rng(rng, warm.sampler)
    expected = [update(run, warm, batch, target_data), update(run, warm, batch, target_data)]
    expected_state = resident_hashes(run, warm, buffers=True)
    other, _ = fixture_model(block8_fixture["settings"])
    other.architecture = replace(other.architecture, activation_checkpointing=True)
    other.enable_slot_queries(specification("late", other.backbone.config.hidden_size))
    other.to(dtype=torch.bfloat16).train()
    other.load_state_dict(initial)
    cold = context(other)
    restore_selected(reader, other, cold.optimizer)
    cold.state = reader.materialize(reader.field("training"))
    cold.schedule.apply(cold.optimizer, cold.peaks, cold.state["step"])
    reader.load_optimizer(cold.optimizer)
    restore_rng(rng, cold.sampler)
    assert len(cold.state["predictive_gradient_samples"]) == 4
    actual = [update(run, cold, batch, target_data), update(run, cold, batch, target_data)]
    assert canonical_hash(actual) == canonical_hash(expected)
    assert resident_hashes(run, cold, buffers=True) == expected_state
    assert charged["predictive_gradient_probes"] == 4
    assert all(torch.equal(left, right) for left, right in zip(model.parameters(), other.parameters(), strict=True))
    assert all(value.grad is None for value in model.parameters() if not value.requires_grad)
    assert all(raw.grad is None and means.grad is None for raw, means in targets.values())
