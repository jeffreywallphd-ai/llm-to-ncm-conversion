"""Tensor-level intervention and recovery fixtures; no model quality claims."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ncm_lab.block8.config import Architecture
from ncm_lab.block8.hierarchy_ablation import (
    ARMS, AblationPolicy, AblationRunner, ContributionMask, execute_ablation,
    paired_interval, parameter_versions, plan_ablation,
)
from ncm_lab.block8.inference_experiment import Policy, plan_experiment
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.embedded.model import EmbeddedGenerator
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import digest, read, reference, write_json
from ncm_lab.teacher.model import load_original


def tiny(f):
    return EmbeddedGenerator(load_original(f["settings"]["model"], frozen=False),
                             Architecture(**f["settings"]["architecture"])).eval()


def planned(f, folder):
    result = run_workflow(f["settings"], experiment_dir=folder / "prepared", execute=True,
                         prepare_only=True, data_manifest=f["data"], evaluation_manifest=f["evaluation"])
    state = read(result["experiment"])
    write_json(folder / "export.json", dict(software_fixture=True))
    state["selected"] = reference(folder / "export.json")
    write_json(result["experiment"], state)
    parent = plan_experiment(result["experiment"], folder / "diagnostic", Policy(
        examples=2, candidate_parents=4, max_new_tokens=16, probe_offsets=(0, 8),
    ))
    return plan_ablation(parent, folder / "ablation", AblationPolicy(
        examples=2, candidate_parents=4, max_new_tokens=16, probe_offsets=(0, 8), bootstrap_samples=100,
    ))


@pytest.mark.parametrize("arm", ARMS)
def test_physical_updates_geometry_branch_isolation_and_unchanged_weights(block8_fixture, arm):
    model = tiny(block8_fixture)
    originals, effective, operations = [], [], []
    handles = []
    for module in model.refinements:
        handles.append(module.register_forward_hook(lambda m, args, output: originals.append(output)))
        handles.append(module.network.register_forward_hook(lambda *args: operations.append("network")))
        handles.append(module.up.register_forward_hook(lambda *args: operations.append("up")))
    versions = parameter_versions(model)
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.inference_mode():
        ids = torch.tensor([[1, 4, 5]])
        with ContributionMask(model, arm) as mask:
            after_handles = [module.register_forward_hook(
                lambda m, args, output: effective.append((args, output))
            ) for module in model.refinements]
            output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
            for handle in after_handles:
                handle.remove()
        assert len(mask.trace) == 32 and len(output.cumulative_codes) == 16
        assert output.answer_states.shape == (1, 8, 8)
        assert [x["slots"] for x in mask.trace] == list(model.architecture.resolutions)
        assert operations.count("network") == operations.count("up") == 32
        for level, ((args, result), original) in enumerate(zip(effective, originals)):
            masked = arm.start <= level < arm.stop
            assert result[0] is (args[0] if masked and arm.suppress_bridge else original[0])
            assert result[1] is (args[1] if masked and arm.suppress_compact else original[1])
    assert parameter_versions(model) == versions
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in weights.items())
    for handle in handles:
        handle.remove()
    assert not any(module._forward_hooks for module in model.refinements)


def test_sham_exact_effect_detectable_and_hooks_removed_after_failure(block8_fixture):
    model = tiny(block8_fixture)
    ids = torch.tensor([[1, 4, 5]])
    with torch.inference_mode():
        normal = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        with ContributionMask(model, ARMS[0]):
            sham = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        assert torch.equal(sham, normal)
        with ContributionMask(model, ARMS[1]):
            ablated = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        assert not torch.equal(ablated, normal)
        # Compact-only suppression keeps every bridge live, allowing its effects
        # to propagate through later refinements instead of disconnecting them.
        with ContributionMask(model, ARMS[2]):
            compact_ablated = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        assert not torch.equal(compact_ablated, normal)
        with pytest.raises(RuntimeError, match="injected"):
            with ContributionMask(model, ARMS[2]):
                raise RuntimeError("injected")
        assert not any(m._forward_hooks for m in model.refinements)
        with torch.no_grad():
            model.gates.zero_()
        without_gates = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        with ContributionMask(model, ARMS[2]):
            null_intervention = model(ids, torch.ones_like(ids, dtype=torch.bool)).answer_states
        assert torch.equal(null_intervention, without_gates)
    with pytest.raises(ValueError, match="inference-only"):
        with ContributionMask(model, ARMS[0]):
            pass


def test_finite_policy_and_parent_bootstrap():
    assert paired_interval([0.0] * 4, 100, 7) == dict(mean=0, low=0, high=0, parents=4, resamples=100)
    assert paired_interval([1.0] * 4, 100, 7)["low"] == 1
    for kwargs in (dict(examples=0), dict(examples=True), dict(max_new_tokens=7),
                   dict(bootstrap_samples=0), dict(probe_offsets=(1,))):
        with pytest.raises(ValueError):
            AblationPolicy(**kwargs)


@pytest.mark.parametrize("position", range(8))
def test_ablation_rollouts_honor_genuine_eos_at_every_slot(block8_fixture, tmp_path, position):
    model = tiny(block8_fixture)

    class Head(torch.nn.Module):
        def forward(self, states):
            logits = states.new_zeros(*states.shape[:-1], 32)
            logits[..., 7] = 10
            logits[:, min(position, states.shape[1] - 1), 2] = 20
            return logits

    model.backbone.lm_head = Head()
    meter = Meter(Budget(phase_id="ablation-eos", max_steps=100), tmp_path, tmp_path / "ledgers")
    rows = []
    runner = AblationRunner(model, fixture_tokenizer(), meter, AblationPolicy(max_new_tokens=16), rows.append)
    runner.eos = [2]
    with torch.inference_mode():
        runner.run_case(block8_fixture["parents"][4], dict(parent=1))
    meter.close()
    completed = [r for r in rows if r["kind"] == "arm_completed"]
    assert len(completed) == 4
    assert all(r["token_ids"] == [7] * position + [2] and r["blocks"] == 1 for r in completed)
    assert all(r["executed_updates"] == 32 for r in completed)


def test_planning_execution_and_preserved_inputs(block8_fixture, tmp_path, monkeypatch):
    import ncm_lab.block8.hierarchy_ablation as ablation
    plan = planned(block8_fixture, tmp_path)
    value = read(plan)
    assert value["split"] == "dev" and not value["training"]
    assert len(value["anchor_parent_ids"]) == 2
    sealed = {checked(value[k]): digest(checked(value[k])) for k in ("experiment", "settings", "dataset", "checkpoint")}
    model = tiny(block8_fixture)
    monkeypatch.setattr(ablation, "load_export", lambda *a, **k: (
        model, fixture_tokenizer(), dict(metadata=dict(data_sha256=value["dataset"]["sha256"])),
    ))
    result = execute_ablation(plan)
    assert result["status"] == "completed", result
    report = read(checked(result["report"]))
    assert report["parameter_versions_unchanged"]
    assert report["summary"]["physical_updates_verified"]
    assert report["origin"] == "software_fixture"
    for arm in ARMS:
        summary = report["summary"]["arms"][arm.name]
        assert summary["generated_cases"] == 2
        assert summary["complete_blocks"] > 0
    assert report["summary"]["arms"]["intact"]["identical_to_intact"] == 2
    assert all(digest(p) == old for p, old in sealed.items())
    assert not (plan.parent / "writer.lock").exists()
    with pytest.raises(ValueError, match="immutable"):
        plan_ablation(checked(value["parent_plan"]), plan.parent,
                      replace(AblationPolicy(**value["policy"]), seed=3))


def test_failure_keeps_receipt_and_aggregate_retry_charges(block8_fixture, tmp_path, monkeypatch):
    import ncm_lab.block8.hierarchy_ablation as ablation
    plan = planned(block8_fixture, tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(ablation, "load_export", fail)
    first = execute_ablation(plan)
    previous = (Path(first["attempt"]) / "failure.json").read_bytes()
    execute_ablation(plan)
    execute_ablation(plan)
    assert (Path(first["attempt"]) / "failure.json").read_bytes() == previous
    assert len(list((plan.parent / "ledgers").glob("*.json"))) == 1
    with pytest.raises(BudgetStop, match="retry allowance"):
        execute_ablation(plan)
