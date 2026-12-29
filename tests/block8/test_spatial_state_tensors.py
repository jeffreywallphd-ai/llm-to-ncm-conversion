"""Actual tiny-Qwen fixtures for the final native state projection and recovery."""

from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_supervision import select_parameters
from ncm_lab.block8.model import load_model
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss, load_export
from ncm_lab.config.architecture import BLOCK8_RESOLUTIONS
from ncm_lab.embedded.relation_input import PublicGraph
from ncm_lab.embedded.spatial_state import SpatialState
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW


pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Explicit actual tensor gate while the scientific GPU owner is idle")
COEFFICIENTS = (.5, .5, .5, -3.1234567, -4.2345678)


class Parser:
    def parse(self, ids):
        if ids[1] == 4:
            return PublicGraph("graph", ("v0", "v1", "v2"), ((0, 1, 4),), 0, (1, 2))
        return None


def fixture_model(settings, read="spatial", *, extension=True):
    settings = deepcopy(settings)
    settings["architecture"].update(latent_width=384, resolutions=list(BLOCK8_RESOLUTIONS))
    settings["training"]["shard_bytes"] = 4 * 1024**2
    model = load_model(settings)
    if extension:
        model.enable_spatial_state(SpatialState(COEFFICIENTS, read=read).specification())
        model.relation_parser = Parser()
    return model, settings


def loss(model, marker=4, length=3):
    target = torch.zeros(1, 8, 384, requires_grad=True)
    scales = {str(level): [1.] * 384 for level in range(1, 32, 2)}
    answer = [8] * (length - 1) + [2]
    value, metrics, counts = example_loss(model, [1, marker, 7], answer, target, scales, Training())
    assert len(counts) == 16 and target.grad is None
    return value, metrics


def optimizer_for(model):
    selected = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576)
    name = "spatial_state.projection"
    optimizer.groups[1]["names"].remove(name)
    optimizer.groups.append(dict(name="spatial_state", names=[name], lr=.003))
    return optimizer


@pytest.mark.parametrize("read", ["interpolation", "spatial"])
def test_actual_native_zero_parity_geometry_and_final_refinement(read, block8_fixture):
    model, _ = fixture_model(block8_fixture["settings"], read, extension=False)
    model.eval()
    ids = torch.tensor([[1, 4, 7], [1, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    with torch.no_grad():
        baseline = model(ids, mask, return_aux=True)
        model.enable_spatial_state(SpatialState(COEFFICIENTS, read=read).specification())
        model.relation_parser = Parser()
        before = torch.get_rng_state().clone()
        current = model(ids, mask, return_aux=True)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(baseline.answer_states, current.answer_states)
    assert baseline.trace == current.trace
    assert all(torch.equal(a, b) for a, b in zip(baseline.cumulative_codes, current.cumulative_codes, strict=True))
    assert current.spatial_states[0].spatial.shape == (8, 7)
    assert current.spatial_states[1].spatial.count_nonzero() == 0
    captured, deltas, geometry, layers = [], [], [], []
    module = model.spatial_state
    with torch.no_grad():
        i = torch.arange(384)[:, None]
        j = torch.arange(7)[None, :]
        module.projection.copy_(.01 * (((i + 3*j) % 7) - 3))
    model.diagnostic_observer = lambda level, slots, hidden, compact, residual, bridge, gate: captured.append(
        (level, residual.detach().clone(), bridge.detach().clone()))
    model.geometry_observer = lambda *values: geometry.append(values)
    hooks = [model.refinements[-1].network.register_forward_hook(
        lambda _module, _args, output: deltas.append(output.detach().clone()))]
    for index, layer in enumerate(model.backbone.model.layers):
        def observe(_module, args, kwargs, index=index):
            rows = [4]*12 + [5]*4 + [6]*4 + [7]*3 + [8]*13
            assert args[0].shape[1] == 3 + rows[index]
            assert kwargs["position_ids"].shape == (2, 3 + rows[index])
            attention = kwargs["attention_mask"]
            assert torch.isneginf(attention[:, :, :3, 3:]).all()
            assert torch.isneginf(attention[1, :, 3:, 2]).all()
            assert (attention[:, :, 3:, 3:] == 0).all()
            layers.append(index)
        hooks.append(layer.register_forward_pre_hook(observe, with_kwargs=True))
    try:
        with torch.no_grad(), physical_updates(model) as updates:
            result = model(ids, mask, return_aux=True)
        assert layers == list(range(36)) and len(updates) == 32 and len(result.cumulative_codes) == 16
        assert [item[0] for item in captured] == list(range(32))
        reads = torch.stack([getattr(prediction, read) for prediction in result.spatial_states])
        expected = reads @ module.projection.t()
        assert torch.equal(captured[-1][1], model.gates[-1] * deltas[-1] + expected)
        assert torch.equal(captured[-2][1], model.gates[-2] * deltas[-2])
        final = geometry[-1]
        assert final[0] == 31 and torch.equal(final[5], final[4] + captured[-1][1])
        assert torch.equal(final[3], final[2] + captured[-1][2])
    finally:
        for hook in hooks:
            hook.remove()
        model.diagnostic_observer = model.geometry_observer = None


def test_actual_shared_preclip_gradients_and_frozen_state(block8_fixture):
    baseline, _ = fixture_model(block8_fixture["settings"], extension=False)
    model = deepcopy(baseline)
    model.enable_spatial_state(SpatialState(COEFFICIENTS, read="spatial").specification())
    model.relation_parser = Parser()
    for current in (baseline, model):
        current.train()
        current.set_phase("full")
        value, _ = loss(current)
        value.backward()
    shared = dict(baseline.named_parameters())
    for name, value in model.named_parameters():
        if name in shared:
            assert value.grad is not None and torch.equal(value.grad, shared[name].grad)
    assert model.spatial_state.projection.grad.count_nonzero()
    assert model.spatial_state.transition.grad is None and model.spatial_state.address.grad is None
    assert all(any(parameter.grad.count_nonzero() for parameter in layer.parameters())
               for layer in model.backbone.model.layers)
    selected = select_parameters(model, "joint_copy")
    assert Counter(name.startswith("backbone.") for name in selected) == {True: 72, False: 180}
    assert model.spatial_state.transition.requires_grad is False and model.spatial_state.address.requires_grad is False
    model.zero_grad(set_to_none=True)
    value, _ = loss(model, marker=5)
    value.backward()
    assert model.spatial_state.projection.grad is not None and model.spatial_state.projection.grad.count_nonzero() == 0


def test_actual_bf16_exact_sharded_continuation_and_normal_export(block8_fixture, tmp_path):
    from ncm_lab.block8.runtime import Attempt

    model, settings = fixture_model(block8_fixture["settings"])
    model.to(dtype=torch.bfloat16).train()
    optimizer = optimizer_for(model)
    sampler = random.Random(10)

    def update(current, opt, marker):
        current.train()
        value, _ = loss(current, marker)
        value.backward()
        opt.step()
        opt.zero_grad()
        return float(value.detach())

    update(model, optimizer, 4)
    payload = recovery_payload(model, optimizer, "state-fixture", {}, dict(step=1), sampler)
    saved = save_checkpoint(tmp_path / "recovery", payload, shard_bytes=4*1024**2)
    reader = CheckpointReader(saved["manifest"], identity="state-fixture")
    other, _ = fixture_model(block8_fixture["settings"])
    other.to(dtype=torch.bfloat16).train()
    restored = optimizer_for(other)
    reader.load_model(other)
    reader.load_optimizer(restored)
    rng = reader.materialize(reader.field("rng"))
    for marker in (4, 5):
        restore_rng(rng, sampler)
        expected = update(model, optimizer, marker)
        restore_rng(rng, sampler)
        assert update(other, restored, marker) == expected
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters(), strict=True))
    assert len(optimizer.parameters) == len(optimizer.state) == 252
    assert optimizer.rounding_draws == restored.rounding_draws
    assert {parameter.dtype for parameter in model.spatial_state.parameters()} == {torch.float32}
    for name, state in optimizer.state.items():
        for key, value in state.items():
            actual = restored.state[name][key]
            assert torch.equal(value, actual) if isinstance(value, torch.Tensor) else value == actual
    settings["dtype"] = "bfloat16"
    settings["budget"].update(max_storage_bytes=512*1024**2, max_phase_storage_bytes=1024**3)
    settings["identity"] = canonical_hash({key: value for key, value in settings.items() if key != "identity"})
    run = Attempt(tmp_path / "export-owner", "generator", settings)
    data = SimpleNamespace(sha256="software-fixture", manifest=dict(
        template_sha256=canonical_hash(fixture_tokenizer().chat_template)))
    try:
        exported = _save_candidate(model, settings, data, run, EXPORT, 3, None, dict(fixture=True))
        loaded, tokenizer, manifest = load_export(exported["manifest"], "cpu")
        assert manifest["metadata"]["spatial_state"] == model.spatial_state.specification()
        assert loaded.relation_parser.tokenizer is tokenizer
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), loaded.parameters(), strict=True))
        assert loaded.spatial_state.transition.requires_grad is False and loaded.spatial_state.address.requires_grad is False
        model.eval()
        ids = torch.tensor([[1, 5, 7]])
        with torch.no_grad():
            assert torch.equal(model(ids, ids.bool()).answer_states, loaded(ids, ids.bool()).answer_states)
    finally:
        run.meter.close()


def test_actual_interface_update_uses_frozen_state_three_groups_and_all_losses(block8_fixture, tmp_path):
    from ncm_lab.block8.interface_training import update
    from ncm_lab.block8.spatial_state_training import optimizer_group
    from ncm_lab.block8.structured_eval.runtime import canonical, reference, write
    from ncm_lab.stage3.schedule import Schedule

    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = True
    model, _ = fixture_model(settings)
    model.to(dtype=torch.bfloat16).train()
    selected = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5,
                           tile_elements=1048576, observe_group_updates=True)
    optimizer_group(model, optimizer)
    options = Training(steps=3, accumulation=8, warmup_steps=1,
                       learning_rate=2e-6, new_learning_rate=2e-5)
    schedule = Schedule(3, 1, options.minimum_lr_ratio)
    peaks = [group["lr"] for group in optimizer.groups]
    state = dict(step=0, supervised_positions=0, terminal_anchors=0,
                 views=dict(copy=0, short=0, long=0), scheduler=schedule.state(peaks, 0))
    records, batch = {}, []
    for index in range(8):
        row = dict(id=f"fixture-{index}", group_id=f"group-{index}", split="train",
                   family="graph" if index % 2 == 0 else "instruction",
                   prompt_ids=[1, 4 if index % 2 == 0 else 5, 7], answer_ids=[8, 9, 2])
        records[row["id"]] = row
        batch.append(dict(id=row["id"], record_sha256=canonical(row), start=0, length=3, pool="copy"))
    tensor = tmp_path/"frozen-target.pt"
    torch.save(dict(fine=torch.zeros(3, 384)), tensor)
    target = write(tmp_path/"target.json", dict(tensor=reference(tensor)))
    targets = dict(targets=dict.fromkeys(records, target),
                   scales={str(level): [1.]*384 for level in range(1, 32, 2)})
    frozen = reference(tensor)
    used = Counter()
    plan = dict(short_goal={}, spatial_state=dict(models={"spatial": model.spatial_state.specification()}), eos_ids=[2])
    run = SimpleNamespace(plan=plan, reserve=lambda key, count: used.update({key: count}),
                          charge=lambda **amounts: used.update(amounts),
                          meter=SimpleNamespace(check=lambda: None))
    context = SimpleNamespace(model=model, arm="spatial", options=options, optimizer=optimizer,
                              state=state, records=records, settings=dict(device="cpu"),
                              schedule=schedule, peaks=peaks)
    metric = update(run, context, batch, targets, gate=True)
    detail = metric["spatial_state_training"]
    assert metric["step"] == 1 and context.state["supervised_positions"] == 24
    assert metric["losses"]["text_ce"] > 0 and metric["losses"]["latent_loss"] > 0
    assert metric["losses"]["ar_ce"] > 0 and len(detail["views"]) == 8
    assert detail["projection_parameter_change_norm"] > 0
    assert set(metric["gradient_norm_by_group"]) == {"pretrained", "new", "spatial_state"}
    assert detail["spatial_state_work"]["actual"]["processor_calls"] == 8
    assert detail["spatial_state_work"]["actual"]["projection_gradient_calls"] == 8
    assert len(detail["geometry"]) == 8
    assert model.spatial_state.transition.grad is None and model.spatial_state.address.grad is None
    assert len(optimizer.state) == 252 and reference(tensor) == frozen
    assert not hasattr(context, "prefix_execution_phase") and not hasattr(context, "spatial_projection_before")


def test_actual_zero_and_nonzero_calibration_normal_entry_with_both_reads(block8_fixture,tmp_path,monkeypatch):
    from ncm_lab.block8 import spatial_state_calibration
    from ncm_lab.block8.curriculum_training import model_fingerprint
    from ncm_lab.block8.spatial_state_training import optimizer_group
    from ncm_lab.block8.structured_eval.runtime import reference,write
    from test_spatial_state import maze

    settings = deepcopy(block8_fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = True
    model,_ = fixture_model(settings,read="interpolation")
    model.to(dtype=torch.bfloat16)
    class CalibrationParser(Parser):
        def parse(self,ids):
            return maze() if ids[1]==6 else super().parse(ids)
    model.relation_parser = CalibrationParser()
    selected = select_parameters(model,"joint_copy")
    optimizer = TiledAdamW(selected.items(),lr=2e-6,new_lr=2e-5,tile_elements=1048576)
    optimizer_group(model,optimizer)
    records,draws = {},[]
    for index in range(8):
        row = dict(id=f"calibration-{index}",group_id=f"family-{index}",family="maze" if index%3==0 else "graph",
            prompt_ids=[1,(6,4,5)[index%3],7],answer_ids=[8]*index+[2])
        records[row["id"]] = row
        draws.append(dict(id=row["id"],record_sha256=canonical_hash(row),start=0,length=index+1,pool="copy"))
    target_refs = {}
    for row in records.values():
        tensor = tmp_path/(row["id"]+".pt")
        torch.save(dict(fine=torch.zeros(len(row["answer_ids"]),384)),tensor)
        target_refs[row["id"]] = write(tmp_path/(row["id"]+".json"),dict(tensor=reference(tensor)))
    target_ref = write(tmp_path/"targets.json",dict(targets=target_refs,
        scales={str(level):[1.]*384 for level in range(1,32,2)}))
    module = model.spatial_state
    plan = dict(eos_ids=[2],inventory=dict(joint_names=sorted(selected)),
        spatial_state=dict(models={arm:dict(module.specification(),read=arm) for arm in ("interpolation","spatial")},
            targets=target_ref,calibration_batches=[draws]*4))
    with spatial_state_calibration.original_model(model):
        plan["expected_initial_fingerprint"] = model_fingerprint(model,lambda:None)
    context = SimpleNamespace(model=model,optimizer=optimizer,arm="interpolation",records=records,
        options=Training(),settings=dict(device="cpu"),sampler=random.Random(771))
    used = Counter()
    run = SimpleNamespace(plan=plan,path=tmp_path/"calibration",meter=SimpleNamespace(check=lambda:None),
        reserve=lambda key,count:used.update({key:count}),charge=lambda **work:used.update(work),
        save=lambda path,value:write(path,value))
    monkeypatch.setattr(spatial_state_calibration,"setup",lambda *_args,**_options:context)
    result = spatial_state_calibration.execute(run,plan)
    assert result["status"]=="passed" and result["optimizer_updates"]==0 and len(result["artifacts"])==16
    assert used["calibration_native_calls"]==160 and used["calibration_backward_calls"]==96
    assert module.read_kind=="interpolation" and module.projection.count_nonzero()==0
    assert module.observer is None and model.native_work_observer is None and model.geometry_observer is None
    assert not optimizer.state and optimizer.rounding_draws==0


def test_actual_full_native_export_appends_state_and_streams_verified_closed_shards(block8_fixture,tmp_path):
    from ncm_lab.block8.runtime import Attempt
    from ncm_lab.block8.structured_eval.runtime import checked
    from ncm_lab.training.closed_shards import ClosedShardReuse

    original,settings = fixture_model(block8_fixture["settings"],extension=False)
    original.to(dtype=torch.bfloat16).eval()
    settings["dtype"] = "bfloat16"
    settings["budget"].update(max_storage_bytes=512*1024**2,max_phase_storage_bytes=2*1024**3)
    settings["identity"] = canonical_hash({key:value for key,value in settings.items() if key!="identity"})
    data = SimpleNamespace(sha256="software-fixture",manifest=dict(template_sha256=canonical_hash(fixture_tokenizer().chat_template)))
    source_run = Attempt(tmp_path/"source-owner","generator",settings)
    candidate_run = Attempt(tmp_path/"candidate-owner","generator",settings)
    try:
        source = _save_candidate(original,settings,data,source_run,EXPORT,0,None,dict(fixture=True))
        source_weights = checked(source)["weights"]
        before = checked(source_weights)
        model,_ = fixture_model(block8_fixture["settings"])
        model.to(dtype=torch.bfloat16).eval()
        missing = model.load_state_dict(original.state_dict(),strict=False)
        assert set(missing.missing_keys)=={"spatial_state.transition","spatial_state.address","spatial_state.projection"}
        assert not missing.unexpected_keys
        with torch.no_grad():
            model.spatial_state.projection.fill_(.01)
        reads,entries,space = [],[],[]
        reuse = ClosedShardReuse(source_weights,max_new_bytes=16*1024**2,check=lambda:None,
            reserve_read=reads.append,reserve_entries=entries.append,reserve_space=space.append)
        endpoint = _save_candidate(model,settings,data,candidate_run,EXPORT,1,None,dict(fixture=True),closed_shards=reuse)
        proof = reuse.receipt()
        loaded,tokenizer,export = load_export(endpoint["manifest"],"cpu")
        assert proof["true_byte_equality_verified"] and proof["shared_bytes"]>0 and proof["new_bytes"]>0
        assert proof["new_bytes"]<=16*1024**2 and proof["temporary_peak_bytes"]<=4*1024**2+65536
        assert checked(source_weights)==before
        destination = Path(export["weights"]["manifest"]).parent
        for record in proof["records"]:
            if record["shared"]:
                assert (destination/record["name"]).samefile(record["source"])
        assert len(loaded.state_dict())==len(original.state_dict())+3
        assert all(torch.equal(value,loaded.state_dict()[name]) for name,value in model.state_dict().items())
        assert export["metadata"]["spatial_state"]==loaded.spatial_state.specification()
        assert loaded.relation_parser.tokenizer is tokenizer and sum(reads)>0 and sum(entries)>0 and space
    finally:
        source_run.meter.close()
        candidate_run.meter.close()
