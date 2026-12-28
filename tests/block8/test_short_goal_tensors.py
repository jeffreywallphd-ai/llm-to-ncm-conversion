from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
import random

import pytest
import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_supervision import causal_copy_loss, select_parameters
from ncm_lab.block8.model import load_model
from ncm_lab.block8.prefix_training import backbone_observation
from ncm_lab.block8.separation_geometry import observed as geometry_observed
from ncm_lab.block8.short_goal_training import causal_observer, observation
from ncm_lab.block8.short_goal_work import observed
from ncm_lab.block8.training import example_loss
from ncm_lab.block8.structured_eval.runtime import canonical, reference, write
from ncm_lab.training.optimizer import TiledAdamW


def model_for(fixture, replay, arm):
    settings = deepcopy(fixture["settings"])
    settings["architecture"]["activation_checkpointing"] = replay
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(710)
        model = load_model(settings).train()
    select_parameters(model, "causal_copy" if arm == "causal" else "joint_copy")
    return model


def context_for(model, arm):
    used = Counter()
    run = SimpleNamespace(plan=dict(eos_ids=[2]),
                          reserve=lambda key, value: used.update({key: value}))
    context = SimpleNamespace(model=model, arm=arm, options=Training(),
                              prefix_execution_phase="forward", short_goal_views=[])
    return run, context, used


def gradients(model):
    return {name: value.grad.detach().clone() for name, value in model.named_parameters() if value.requires_grad}


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("length", [2, 8])
def test_original_geometry_observation_preserves_partial_objective_and_gradients(block8_fixture, replay, length):
    model = model_for(block8_fixture, replay, "direct")
    target = torch.zeros(1, 8, model.architecture.latent_width, requires_grad=True)
    scales = {str(level): [1.] * model.architecture.latent_width for level in range(1, 32, 2)}
    answer = [8] * (length - 1) + [2]
    baseline, _, _ = example_loss(model, [1, 4, 7], answer, target, scales, Training())
    baseline.backward()
    before = gradients(model)
    model.zero_grad(set_to_none=True)
    run, context, used = context_for(model, "direct")
    row = dict(id="partial", group_id="paired", family="maze", answer_ids=answer)
    draw = dict(start=0)
    with geometry_observed(model, run) as geometry, observed(run, context, expected_views=1) as work:
        with observation(run, context, row, draw, answer) as criterion:
            value, _, levels = example_loss(model, [1, 4, 7], answer, target, scales, Training(),
                                            native_criterion=criterion)
        context.prefix_execution_phase = "backward"
        value.backward()
    assert torch.equal(baseline, value) and target.grad is None and len(levels) == 16
    after = gradients(model)
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert work["actual"]["answer_row_layers"] == 217
    assert work["actual"]["compact_cells"] == 184
    assert work["actual"]["hierarchy_updates"] == 32
    assert work["packets"][0]["forward"] == [1] * 36
    assert work["packets"][0]["backward"] == [int(replay)] * 36
    assert len(geometry) == 1 and geometry[0]["answer_row_layers"] == 217
    assert geometry[0]["compact_cells"] == 184
    assert used["native_backward_answer_row_layers"] == 217 * replay
    assert len(context.short_goal_views[0]["ce_by_slot"]) == length
    assert model.native_work_observer is None and model.geometry_observer is None


@pytest.mark.parametrize("replay", [False, True])
def test_causal_practice_uses_only_causal_traversals_and_preserves_gradients(block8_fixture, replay):
    model = model_for(block8_fixture, replay, "causal")
    answers = [[8] * (length - 1) + [2] for length in range(1, 9)]
    for answer in answers:
        (causal_copy_loss(model, [1, 4, 7], answer, 8) / 8).backward()
    before = gradients(model)
    model.zero_grad(set_to_none=True)
    run, context, used = context_for(model, "causal")
    del context.prefix_execution_phase
    with backbone_observation(run, context) as original, observed(run, context) as work:
        for answer in answers:
            context.prefix_execution_phase = "forward"
            row = dict(id="causal", group_id="paired", family="maze", answer_ids=answer)
            value = causal_copy_loss(model, [1, 4, 7], answer, 8,
                observer=causal_observer(run, context, row, dict(start=0), answer))
            context.prefix_execution_phase = "backward"
            (value / 8).backward()
    after = gradients(model)
    assert all(torch.equal(before[name], after[name]) for name in before)
    assert len(before) == 72 and not work["packets"] and not work["actual"]
    assert original == dict(forward=[8] * 36, backward=[8 * int(replay)] * 36)
    assert used["training_original_forward_layers"] == 288
    assert all(parameter.grad is None for name, parameter in model.named_parameters()
               if not name.startswith("backbone."))
    assert len(context.short_goal_views) == 8 and used["diagnostic_head_applications"] == 8


def test_native_work_observation_removes_every_hook_after_failure(block8_fixture):
    model = model_for(block8_fixture, False, "direct")
    run, context, _ = context_for(model, "direct")
    hooks = (dict(model._forward_pre_hooks), dict(model._forward_hooks))
    with pytest.raises(RuntimeError, match="injected"):
        with observed(run, context):
            raise RuntimeError("injected")
    assert (dict(model._forward_pre_hooks), dict(model._forward_hooks)) == hooks
    assert model.native_work_observer is None and model.geometry_observer is None


def test_inference_native_observation_has_no_auxiliary_or_backward_requirement(block8_fixture):
    model = model_for(block8_fixture, False, "direct").eval()
    run, context, _ = context_for(model, "direct")
    with torch.inference_mode(), observed(run, context, expected_views=1, backward=False) as work:
        output = model(torch.tensor([[1, 4]]), torch.tensor([[True, True]]))
    assert len(output.cumulative_codes) == 0 and work["packets"][0]["backward"] == [0] * 36


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_group_update_observation_preserves_optimizer_state_and_rounding(dtype):
    values = dict(pretrained=torch.nn.Parameter(torch.linspace(-1, 1, 9).to(dtype)),
                  new=torch.nn.Parameter(torch.linspace(0, 1, 7).to(dtype)))
    copies = {name: torch.nn.Parameter(value.detach().clone()) for name, value in values.items()}
    names = dict(pretrained="backbone.test", new="hierarchy.test")
    baseline = TiledAdamW([(names[key], value) for key, value in values.items()], tile_elements=4, seed=1729)
    observed_optimizer = TiledAdamW([(names[key], value) for key, value in copies.items()],
                                   tile_elements=4, seed=1729, observe_group_updates=True)
    for _ in range(3):
        for group in (values, copies):
            for value in group.values():
                value.grad = torch.linspace(.1, .8, value.numel()).to(value)
        baseline.step()
        observed_optimizer.step()
        assert all(torch.equal(values[key], copies[key]) for key in values)
        assert torch.equal(baseline.generator.get_state(), observed_optimizer.generator.get_state())
        assert baseline.rounding_draws == observed_optimizer.rounding_draws
        for name, state in baseline.state.items():
            assert state["step"] == observed_optimizer.state[name]["step"]
            assert all(torch.equal(state[field], observed_optimizer.state[name][field])
                       for field in ("exp_avg", "exp_avg_sq"))
        assert all(observed_optimizer.last_update_summary[key] == value
                   for key, value in baseline.last_update_summary.items())
        groups = observed_optimizer.last_update_summary["by_group"]
        assert sum(group["scalar_elements"] for group in groups.values()) == 16
        assert sum(group["stored_parameter_l2"]**2 for group in groups.values()) == pytest.approx(
            baseline.last_update_summary["stored_parameter_l2"]**2, abs=1e-15)


@pytest.mark.parametrize("causal", [False, True])
def test_actual_zero_update_calibration_path_and_partial_support(block8_fixture, tmp_path, causal):
    from ncm_lab.block8.short_goal_calibration import batch
    from ncm_lab.training.checkpoints import restore_rng, rng_state

    model = model_for(block8_fixture, True, "direct")
    joint = sorted(select_parameters(model, "joint_copy"))
    selected_causal = sorted(select_parameters(model, "causal_copy"))
    rows = [dict(id=str(index), group_id="paired-" + str(index // 2), family="maze", split="train",
                 prompt_ids=[1, 4, 7], answer_ids=[8] * (index + 1) + [2]) for index in range(8)]
    draws = [dict(id=row["id"], record_sha256=canonical(row), start=0, length=index + 1, pool="copy")
             for index, row in enumerate(rows)]
    targets = dict(targets={}, scales={str(level): [1.] * model.architecture.latent_width
                                     for level in range(1, 32, 2)})
    for row in rows:
        path = tmp_path / (row["id"] + ".pt")
        torch.save(dict(fine=torch.zeros(len(row["answer_ids"]), model.architecture.latent_width)), path)
        targets["targets"][row["id"]] = write(path.with_suffix(".json"), dict(tensor=reference(path)))
    if causal:
        class RejectTargets(dict):
            def __getitem__(self, _key):
                pytest.fail("independent causal calibration cannot read teacher targets")

        targets = RejectTargets()
    used = Counter()
    run = SimpleNamespace(plan=dict(eos_ids=[2], inventory=dict(joint_names=joint, causal_names=selected_causal)),
        reserve=lambda key, value: used.update({key: value}), meter=SimpleNamespace(check=lambda: None),
        charge=lambda **values: used.update({"charged_" + key: value for key, value in values.items()}))
    context = SimpleNamespace(model=model, records={row["id"]: row for row in rows}, options=Training(),
                              settings=dict(device="cpu"), sampler=random.Random(19))
    state = rng_state(context.sampler)
    before = batch(run, context, draws, targets, causal=causal, instrumented=False)
    restore_rng(state, context.sampler)
    after = batch(run, context, draws, targets, causal=causal, instrumented=True)
    assert all(before[key] == after[key] for key in before if key != "native_work")
    assert [view["length"] for view in after["views"]] == list(range(1, 9))
    assert used["calibration_native_calls"] == (0 if causal else 16)
    assert used["calibration_anchor_calls"] == 16 and used["calibration_backward_calls"] == 16
    assert used["diagnostic_head_applications"] == 16
