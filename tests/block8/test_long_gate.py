"""Software-only full8 long gate, including exact recovery and split isolation."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import os
import selectors
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from test_transfer import (
    inputs as _transfer_inputs,
    curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan,
)
from ncm_lab.block8 import long8 as study
from ncm_lab.block8 import long8_training as fitting
from ncm_lab.block8 import transfer
from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.probe_quality import isolated_function_check, sandbox_identity
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash, digest, read, write_json
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.training.checkpoints import CheckpointReader

transfer_inputs = _transfer_inputs
curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


def tiny_policy(**changes):
    values = dict(
        steps=3,
        train_per_family=1,
        dev_per_family=1,
        blocks_per_update=2,
        evaluation_interval=1,
        checkpoint_interval=1,
        minimum_gate=0,
        require_all_code=False,
        generation_cap=16,
        shard_bytes=4096,
    )
    return study.Policy(**(values | changes))


def test_full_size_training_admission_uses_retention_and_enforces_caps(tmp_path, monkeypatch):
    parameters = 8250600480
    inventory = dict(
        parameters=parameters,
        weights_bytes=2 * parameters,
        minimum_declared_memory_bytes=2 * parameters + 8000000000,
        memory_capacity=dict(effective_capacity_bytes=120000000000),
    )
    write_json(tmp_path / "admission.json", inventory)
    seen = []

    def base_admission(run, settings, *, training):
        seen.append(training)
        return deepcopy(inventory)

    monkeypatch.setattr(fitting, "admission", base_admission)
    free = [333000000000]
    monkeypatch.setattr(fitting.shutil, "disk_usage", lambda p: SimpleNamespace(free=free[0]))
    cap = [200000000000]

    def storage(additional):
        if additional > cap[0]:
            raise BudgetStop("finite retained storage exhausted")

    run = SimpleNamespace(path=tmp_path, save=lambda p, v: write_json(p, v), storage=storage)
    settings = dict(dtype="bfloat16", resources=dict(reserve_free_bytes=20000000000))
    plan = dict(
        reserve_free_bytes=50000000000,
        retention=dict(
            latest_full_recoveries_per_active_stage=1,
            retire_optimizer_after_successful_export=True,
            preserve_failed_attempts=True,
            scope="New experiment only; never earlier runs.",
        ),
    )
    value = fitting.training_admission(run, settings, plan)
    assert seen == [False]
    assert value["minimum_declared_memory_bytes"] == 107007205760
    assert value["full_recovery_bytes"] == 82506004800
    assert value["additional_staging_bytes"] == 181580319424
    assert value["staging_recoveries"] == 2 and value["staging_exports"] == 1
    assert value["reserve_free_bytes"] == 50000000000
    cap[0] = 180000000000
    with pytest.raises(BudgetStop, match="retained storage"):
        fitting.training_admission(run, settings, plan)
    cap[0] = 200000000000
    free[0] = value["additional_staging_bytes"] + 49999999999
    with pytest.raises(ValueError, match="free-disk reserve"):
        fitting.training_admission(run, settings, plan)
    free[0] = 333000000000
    inventory["memory_capacity"]["effective_capacity_bytes"] = 106000000000
    with pytest.raises(ValueError, match="training state"):
        fitting.training_admission(run, settings, plan)
    plan["retention"]["preserve_failed_attempts"] = False
    with pytest.raises(ValueError, match="checkpoint retention"):
        fitting.training_admission(run, settings, plan)


@pytest.fixture
def inputs(transfer_inputs, tmp_path):
    parent, _, f = transfer_inputs
    _, prior, _ = transfer.load_plan(parent)
    # Fabricated software-fixture completion metadata avoids rerunning the separate
    # 24-case/four-model transfer test for each training-unit test. No research use.
    fixture_result = dict(scope="software_fixture_completion_metadata_only", artifacts=[])
    write_json(
        parent / "results-compare.json",
        dict(plan_identity=prior["identity"], result=fixture_result, sha256=canonical_hash(fixture_result)),
    )
    write_json(
        parent / "status.json",
        dict(status="completed", completed=list(transfer.JOBS), scope="software_fixture"),
    )
    previous = study.parent_inputs(parent)[3]
    policy = tiny_policy()
    data = study.prepare_corpus(fixture_tokenizer(), 2, previous, policy, fixture=True)
    for row in data["records"]:
        row["prompt_ids"] = [1, 4]
        row["answer_ids"] = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 2]
    fixture = tmp_path / "long8-fixture.json"
    write_json(fixture, data)
    output = tmp_path / "long8"
    study.make_plan(parent, output, policy, fixture)
    return output, policy, f


def alternate(inputs, name, policy, corpus=None):
    root, _, _ = inputs
    _, plan, _ = study.load_plan(root)
    source = corpus or plan["corpus"]["manifest"]
    output = root.parent / name
    study.make_plan(Path(plan["inputs"]["parent"]["manifest"]).parent, output, policy, source)
    return output


def test_bounded_distinct_long_train_dev_and_authored_gold(inputs):
    root, _, _ = inputs
    _, plan, _ = study.load_plan(root)
    previous = study.parent_inputs(Path(plan["inputs"]["parent"]["manifest"]).parent)[3]
    data = study.prepare_corpus(fixture_tokenizer(), 2, previous, study.Policy(), fixture=True)
    assert data["counts"] == dict(train=16, dev=16, gate=16)
    assert not {r["group_id"] for r in data["records"]} & {r["group_id"] for r in previous}
    assert all(r["gate"] == (r["split"] == "train") for r in data["records"])
    identity = sandbox_identity()
    for row in data["records"]:
        if row["domain"] == "code":
            assert isolated_function_check(row["answer"], identity, "solve", row["tests"])["passed"]
    for changes in [
        dict(steps=801),
        dict(train_per_family=3),
        dict(max_attempts=3),
        dict(shard_bytes=1),
        dict(require_all_code=1),
    ]:
        with pytest.raises(ValueError):
            replace(study.Policy(), **changes)
    damaged = deepcopy(data)
    damaged["records"][0]["split"] = "dev"
    with pytest.raises(ValueError):
        study.validate_corpus(damaged, previous, study.Policy(), True)


def test_gate_requires_complete_code_EOS_and_ignores_dev_scores():
    policy = study.Policy()
    summary = dict(
        train=dict(complete_correct=15, code_cases=8, code_pass=8, code_complete_correct=7),
        dev=dict(complete_correct=16),
    )
    assert not fitting.gate_passes(summary, policy)
    summary["train"]["code_complete_correct"] = 8
    assert fitting.gate_passes(summary, policy)
    summary["dev"] = dict(complete_correct=0)
    assert fitting.gate_passes(summary, policy)
    summary["train"]["complete_correct"] = 14
    assert not fitting.gate_passes(summary, policy)


def test_full8_partial_EOS_targets_forward_API_and_all_gradients(inputs, monkeypatch):
    root, policy, f = inputs
    _, plan, _ = study.load_plan(root)
    assert study.execute_job(root, "targets") == 0
    labels = study.result(root, "targets", plan)
    assert labels["teacher_frozen"] and labels["codec_frozen"]
    row = next(r for r in fitting.corpus(plan)["records"] if r["split"] == "train")
    fine = torch.load(
        read(labels["targets"][row["id"]]["manifest"])["tensor"]["manifest"], weights_only=True
    )["fine"]
    model, _ = warm_model(
        dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), f["settings"]
    )
    model.train()
    original = model.forward
    seen = []

    def forward(ids, mask, **kwargs):
        assert kwargs == dict(return_aux=True)
        seen.append(ids.tolist()[0])
        return original(ids, mask, **kwargs)

    monkeypatch.setattr(model, "forward", forward)
    for start, length in [(0, 8), (8, 3)]:
        draw = dict(start=start, length=length, record_sha256=canonical_hash(row))
        _, context, answer = next(parts(row, draw, 8))
        values = torch.zeros(1, 8, fine.shape[-1])
        values[0, :length] = fine[start : start + length]
        with fitting.physical_updates(model) as observed:
            loss, _, counts = fitting.example_loss(
                model, context, answer, values, labels["scales"], policy.optimization()
            )
        model.zero_grad()
        loss.backward()
        assert len(observed) == 32 and len(counts) == 16
        assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.parameters())
    assert seen == [row["prompt_ids"], row["prompt_ids"] + row["answer_ids"][:8]]
    assert not fine.requires_grad and fine.grad is None


def test_successful_gate_exports_and_retires_only_new_recovery(inputs):
    root, _, _ = inputs
    _, plan, _ = study.load_plan(root)
    for job in study.JOBS:
        assert study.execute_job(root, job) == 0
    gate = study.result(root, "gate", plan)
    report = study.result(root, "report", plan)
    assert gate["gate_passed"] and gate["completed_steps"] == 1 and report["advance_to_broader_training"]
    assert (
        gate["export_integrity"]["all_weight_shard_hashes_verified"]
        and gate["export_integrity"]["tokenizer_hashes_verified"]
    )
    assert read(root / "recovery-gate.json")["retired_after_success"]
    for path in (root / "attempts/gate").glob("*/checkpoints/version-*/manifest.json"):
        assert (path.parent / "retired.json").exists() and not list(path.parent.glob("shard-*.pt"))
    hashes = {p: digest(p) for p in (root / "evaluations").rglob("*.json")}
    for job in study.JOBS:
        assert study.execute_job(root, job) == 0
    assert all(digest(p) == h for p, h in hashes.items())


def model_state(root):
    reader = CheckpointReader(read(root / "recovery-gate.json")["checkpoint"]["manifest"])
    return reader.materialize(reader.field("model")), reader.materialize(reader.field("training"))


def test_lost_update_replays_exactly_and_negative_gate_is_not_extended(inputs, monkeypatch):
    policy = tiny_policy(minimum_gate=1, require_all_code=True, evaluation_interval=3)
    root = alternate(inputs, "interrupted-long8", policy)
    assert study.execute_job(root, "targets") == 0
    original = study.previous_study.Run.event

    def interrupt(self, event, **fields):
        original(self, event, **fields)
        if self.name == "gate" and event == "optimizer_step" and fields["step"] == 2:
            raise RuntimeError("lost unsaved long8 update")

    monkeypatch.setattr(study.previous_study.Run, "event", interrupt)
    assert study.execute_job(root, "gate") == 2 and read(root / "recovery-gate.json")["step"] == 1
    failed = next((root / "attempts/gate").glob("*/receipt.json"))
    saved = read(root / "recovery-gate.json")["checkpoint"]
    monkeypatch.setattr(study.previous_study.Run, "event", original)
    assert study.execute_job(root, "gate") == 0 and study.execute_job(root, "report") == 0
    plan = study.load_plan(root)[1]
    assert not study.result(root, "report", plan)["advance_to_broader_training"]
    assert (
        not study.result(root, "gate", plan)["gate_passed"]
        and study.result(root, "gate", plan)["completed_steps"] == 3
    )
    assert read(failed)["status"] == "failed" and list(Path(saved["manifest"]).parent.glob("shard-*.pt"))
    clean = alternate(inputs, "clean-long8", policy)
    assert study.execute_job(clean, "targets") == study.execute_job(clean, "gate") == 0
    a, state_a = model_state(root)
    b, state_b = model_state(clean)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert all(
        state_a[k] == state_b[k]
        for k in [
            "step",
            "scheduler",
            "supervised_positions",
            "terminal_anchors",
            "consecutive",
            "gate_passed",
        ]
    )


def test_development_labels_and_prompts_do_not_change_training(inputs):
    policy = tiny_policy(minimum_gate=1, require_all_code=True, evaluation_interval=3, checkpoint_interval=3)
    first = alternate(inputs, "normal-dev", policy)
    data = read(study.load_plan(first)[1]["corpus"]["manifest"])
    for row in data["records"]:
        if row["split"] == "dev":
            row["prompt_ids"] = [1, 5]
            row["answer_ids"] = [20, 21, 2]
            row["answer"] = "different fixture dev answer"
    source = first.parent / "changed-dev.json"
    write_json(source, data)
    second = alternate(inputs, "changed-dev", policy, source)
    for root in [first, second]:
        assert study.execute_job(root, "targets") == study.execute_job(root, "gate") == 0
    a, _ = model_state(first)
    b, _ = model_state(second)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (
        study.result(first, "targets", study.load_plan(first)[1])["scales"]
        == study.result(second, "targets", study.load_plan(second)[1])["scales"]
    )


def test_parent_completion_source_and_writer_guards(inputs, monkeypatch):
    root, _, _ = inputs
    plan = study.load_plan(root)[1]
    executor = read(plan["initial_executor"]["manifest"])
    child = None
    try:
        with study.runtime.kernel_lock(root / "worker.lock"):
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    study.MODULE,
                    "--output",
                    str(root),
                    "--execute",
                    "--worker",
                    "targets",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH=executor["source_root"], NCM_REPO_ROOT=plan["asset_root"]),
            )
            waiting = b""
            deadline = time.monotonic() + 30
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                while b"waiting_for_panel_writer" not in waiting:
                    assert time.monotonic() < deadline and child.poll() is None
                    for _key, _event in selector.select(0.1):
                        waiting += os.read(child.stdout.fileno(), 65536)
                    assert len(waiting) < 65536
            assert not (root / "attempts/targets").exists()
        output, _ = child.communicate(timeout=60)
        assert child.returncode == 0 and len(output) < 65536
        assert (root / "results-targets.json").exists()
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=15)
            if child.stdout:
                child.stdout.close()
    original = study.implementation_hash
    monkeypatch.setattr(study, "implementation_hash", lambda: "changed source")
    with pytest.raises(ValueError, match="sealed"):
        study.execute_job(root, "targets")
    monkeypatch.setattr(study, "implementation_hash", original)
    parent = Path(plan["inputs"]["parent"]["manifest"]).parent
    write_json(parent / "status.json", dict(status="running"))
    with pytest.raises(ValueError, match="completed transfer"):
        study.make_plan(parent, root.parent / "blocked-parent")


def test_failed_monitor_prints_failure_even_if_previous_progress_was_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        study.previous_study,
        "monitor",
        lambda _: dict(status="failed", stage="gate", error="preserved failure"),
    )
    assert study.main(["--output", str(tmp_path), "--monitor"]) == 2
    assert '"status": "failed"' in capsys.readouterr().out
