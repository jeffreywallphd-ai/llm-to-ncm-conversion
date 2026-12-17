"""Software checks for measured diagnostics; fixture quality is not research evidence."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ncm_lab.block8.inference_experiment import (
    Diagnostics, Policy, cache_difference, compare_logits, execute, plan_experiment,
    repetition, score_logits, select_cases,
)
from ncm_lab.block8.model import prefill
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.embedded.model import EmbeddedGenerator
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import digest, read, reference, write_json
from ncm_lab.teacher.model import load_original


def fixture_plan(f, folder):
    prepared = run_workflow(
        f["settings"], experiment_dir=folder / "prepared", execute=True, prepare_only=True,
        data_manifest=f["data"], evaluation_manifest=f["evaluation"],
    )
    manifest = Path(prepared["experiment"])
    state = read(manifest)
    export = folder / "export.json"
    write_json(export, dict(software_fixture=True))
    state["selected"] = reference(export)
    write_json(manifest, state)
    plan = plan_experiment(manifest, folder / "diagnostic", Policy(
        examples=2, candidate_parents=4, max_new_tokens=16, probe_offsets=(0, 8),
    ))
    return plan, state


def test_scores_keep_true_lengths_eos_and_position_alignment():
    logits = torch.zeros(8, 32)
    for i, label in enumerate([7, 9, 2]):
        logits[i, label] = 10
    score = score_logits(logits, [7, 9, 2], [2])
    assert score["correct_by_position"] == [True] * 3
    assert len(score["ce_by_position"]) == 3
    assert len(score["eos_probability_by_position"]) == 8
    assert score["eos_probability_by_position"][2] > 0.99
    assert repetition([1, 1, 2, 2, 2])["longest_identical_run"] == 3
    assert repetition([])["dominant_token_fraction"] == 0
    changed = logits.clone()
    changed[0, 8] = 11
    comparison = compare_logits(changed, logits, Policy())
    assert comparison["argmax_disagreements"] == 1
    assert comparison["maximum_absolute_error"] == 11
    assert score_logits(logits, [], [2])["ce_by_position"] == []


@pytest.mark.parametrize("position", range(8))
def test_diagnostic_generation_commits_only_through_genuine_eos(block8_fixture, tmp_path, position):
    from ncm_lab.block8.config import Architecture
    f = block8_fixture
    model = EmbeddedGenerator(load_original(f["settings"]["model"], frozen=False),
                              Architecture(**f["settings"]["architecture"])).eval()

    class Head(torch.nn.Module):
        def forward(self, states):
            logits = states.new_zeros(*states.shape[:-1], 32)
            logits[..., 7] = 10
            logits[:, min(position, states.shape[1] - 1), 2] = 20
            return logits

    model.backbone.lm_head = Head()
    meter = Meter(Budget(phase_id="eos-test", max_steps=20), tmp_path, tmp_path / "ledgers")
    records = []
    runner = Diagnostics(model, fixture_tokenizer(), meter, Policy(max_new_tokens=16), records.append)
    runner.eos = [2]
    with torch.inference_mode():
        result = runner.case(f["parents"][4], dict(parent=1))
    meter.close()
    assert result["stop_reason"] == "eos"
    assert result["token_ids"] == [7] * position + [2]
    assert len([r for r in records if r["kind"] == "generation_block"]) == 1


def test_policy_is_finite_and_selection_reads_development_only(block8_fixture):
    from types import SimpleNamespace
    parents = {i: p for i, p in enumerate(block8_fixture["parents"]) if p.split == "dev"}
    data = SimpleNamespace(ids=dict(dev=list(parents)), parent=parents.__getitem__)
    policy = Policy(examples=3, candidate_parents=4)
    assert select_cases(data, policy) == select_cases(data, policy)
    assert all(parents[c["parent"]].split == "dev" for c in select_cases(data, policy))
    for kwargs in (dict(max_new_tokens=7), dict(examples=100), dict(probe_offsets=(1,))):
        with pytest.raises(ValueError):
            Policy(**kwargs)


def test_real_tiny_tensors_cache_and_all_updates_are_measured(block8_fixture, tmp_path):
    from ncm_lab.block8.config import Architecture
    f = block8_fixture
    model = EmbeddedGenerator(load_original(f["settings"]["model"], frozen=False),
                              Architecture(**f["settings"]["architecture"])).eval()
    meter = Meter(Budget(phase_id="diagnostic-software-test", max_steps=20), tmp_path, tmp_path / "ledgers")
    runner = Diagnostics(model, fixture_tokenizer(), meter, Policy(), lambda _: None)
    with torch.inference_mode():
        context = [1, 4, 5]
        cache = runner.cache(context)
        a, _ = runner.native(context, cache)
        b, h = runner.native(context, observe=True)
        assert len(h["updates"]) == 32
        assert [x["update"] for x in h["updates"]] == list(range(32))
        assert [x["slots"] for x in h["updates"]] == f["settings"]["architecture"]["resolutions"]
        assert compare_logits(a, b, Policy())["maximum_absolute_error"] < 0.00001
        cache = runner.cache([8] * 8, cache)
        rebuilt = prefill(model, runner.ids(context + [8] * 8))
        assert cache_difference(cache, rebuilt)["maximum_absolute_error"] < 0.00001
        assert cache.get_seq_length() == len(context) + 8
    meter.close()
    assert meter.used["steps"] == 4
    assert meter.used["canvas_positions"] == 16


def test_plan_execute_preserve_artifacts_and_log_all_controls(block8_fixture, tmp_path, monkeypatch):
    import ncm_lab.block8.inference_experiment as diagnostic
    from ncm_lab.block8.config import Architecture
    plan, state = fixture_plan(block8_fixture, tmp_path)
    f = block8_fixture
    metadata = read(checked(state["stages"]["prepare"]["receipt"]))["result"]["dataset"]
    model = EmbeddedGenerator(load_original(f["settings"]["model"], frozen=False),
                              Architecture(**f["settings"]["architecture"])).eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(diagnostic, "load_export", lambda *a, **k: (
        model, fixture_tokenizer(), dict(metadata=dict(data_sha256=metadata["sha256"])),
    ))
    sealed = {p: digest(p) for p in [checked(state["settings"]), checked(metadata), Path(state["selected"]["manifest"])]}
    result = execute(plan)
    assert result["status"] == "completed", result
    report = read(checked(result["report"]))
    assert report["origin"] == "software_fixture"
    summary = report["summary"]
    assert summary["completed_cases"] == 2
    assert summary["causal"]["original_causal"]["examples"] == 2
    assert summary["causal"]["adapted_causal"]["examples"] == 2
    assert summary["paired_prefix_comparisons"] >= 2
    assert all(digest(p) == sha for p, sha in sealed.items())
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
    assert not (plan.parent / "writer.lock").exists()
    assert read(plan)["split"] == "dev" and not read(plan)["training"]
    assert plan_experiment(Path(read(plan)["experiment"]["manifest"]), plan.parent,
                           Policy(**read(plan)["policy"])) == plan
    with pytest.raises(ValueError, match="immutable"):
        plan_experiment(Path(read(plan)["experiment"]["manifest"]), plan.parent,
                        replace(Policy(**read(plan)["policy"]), seed=123))


def test_failed_attempt_is_preserved_and_retry_has_same_aggregate_budget(block8_fixture, tmp_path, monkeypatch):
    import ncm_lab.block8.inference_experiment as diagnostic
    plan, _ = fixture_plan(block8_fixture, tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("injected load failure")

    monkeypatch.setattr(diagnostic, "load_export", fail)
    first = execute(plan)
    snapshot = (Path(first["attempt"]) / "failure.json").read_bytes()
    second = execute(plan)
    assert first["status"] == second["status"] == "failed"
    assert (Path(first["attempt"]) / "failure.json").read_bytes() == snapshot
    assert len(list((plan.parent / "ledgers").glob("*.json"))) == 1
    assert len(list((plan.parent / "attempts").iterdir())) == 2
    execute(plan)
    with pytest.raises(BudgetStop, match="retry allowance"):
        execute(plan)
    assert not (plan.parent / "writer.lock").exists()
