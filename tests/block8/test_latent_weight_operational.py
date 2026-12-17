"""Declared inventory fixtures; no8B allocation or research quality claims."""

from copy import deepcopy
from dataclasses import replace
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_latent_weight_study import latent_basis as _latent_basis
from test_latent_weight_data import policy
from ncm_lab.block8 import latent_weight_recovery as recovery
from ncm_lab.block8 import latent_weight_study as study
from ncm_lab.block8 import runtime as native_runtime
from ncm_lab.block8 import coverage_scaling_admission as scaling
from ncm_lab.block8.coverage_study import retention_contract
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json

latent_basis = _latent_basis


def inventory_fixture(tmp_path, monkeypatch):
    payload = tmp_path / "attempts/recovery_save/owner/checkpoints/version"
    payload.mkdir(parents=True)
    (payload / "state.pt").write_bytes(b"unit")
    write_json(
        payload / "manifest.json",
        dict(files={"state.pt": dict(bytes=4, sha256=digest(payload / "state.pt"))}),
    )
    saved = dict(checkpoint=reference(payload / "manifest.json"))
    run = SimpleNamespace(
        root=tmp_path,
        path=tmp_path / "attempts/recovery_restore/owner",
        name="recovery_restore",
        saved={},
        reserved=[],
    )
    run.path.mkdir(parents=True)

    def save(path, value):
        run.saved[path.name] = value
        write_json(path, value)

    run.save, run.storage = save, run.reserved.append
    inventory = dict(
        parameters=8250600480,
        weights_bytes=16501200960,
        minimum_declared_memory_bytes=24501200960,
        memory_capacity=dict(effective_capacity_bytes=119750000000),
    )

    def declared(*args, **kwargs):
        assert kwargs == dict(training=False)
        write_json(run.path / "admission.json", inventory)
        return deepcopy(inventory)

    monkeypatch.setattr(native_runtime, "admission", declared)
    monkeypatch.setattr(scaling, "admission", declared)
    available = SimpleNamespace(free=130000000000)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: available)
    monkeypatch.setattr(study, "result", lambda *args: saved)
    write_json(tmp_path / "executor.json", dict(software_fixture=True))
    monkeypatch.setattr(study, "selected_executor", lambda *args: reference(tmp_path / "executor.json"))
    settings = dict(
        dtype="bfloat16", model=dict(fixture=False), resources=dict(reserve_free_bytes=30000000000)
    )
    plan = dict(
        staging_policy=scaling.STAGING, retention=retention_contract(), reserve_free_bytes=30000000000
    )
    return run, settings, plan, inventory, available, payload


def test_existing_restore_payload_needs_metadata_space_but_full_continuation_memory(tmp_path, monkeypatch):
    run, settings, plan, _, available, _ = inventory_fixture(tmp_path, monkeypatch)
    value = recovery.restore_admission(run, settings, plan)
    assert value["minimum_declared_memory_bytes"] == 107007205760
    assert value["available_disk_bytes"] == available.free == 130000000000
    assert value["retained_checkpoint_bytes"] == 4
    assert value["additional_disk_bytes"] == 64 * 1024**2
    assert value["reserve_free_bytes"] == 30000000000 and not value["blockers"]
    assert run.reserved == [64 * 1024**2]
    run.reserved.clear()
    # The quality/save contract still requires both atomic recoveries and does
    # not count the fixture's existing state or some other export as free space.
    with pytest.raises(ValueError, match="atomic recovery replacement"):
        scaling.training_admission(run, settings, plan)
    assert not run.reserved


@pytest.mark.parametrize("failure", ["memory", "disk", "wrong_job", "payload"])
def test_restore_only_profile_cannot_weaken_memory_floor_or_ownership(tmp_path, monkeypatch, failure):
    run, settings, plan, inventory, available, payload = inventory_fixture(tmp_path, monkeypatch)
    if failure == "memory":
        inventory["memory_capacity"]["effective_capacity_bytes"] = 107007205759
    elif failure == "disk":
        available.free = 30000000000 + 64 * 1024**2 - 1
    elif failure == "wrong_job":
        run.name = "expanded"
    else:
        (payload / "state.pt").write_bytes(b"broken")
    with pytest.raises(ValueError):
        recovery.restore_admission(run, settings, plan)
    assert not run.reserved


def variant(root, executor, label, filename, old=None, new=None):
    before = read(executor["manifest"])
    draft = root / "executors" / ("draft-" + label)
    shutil.copytree(before["source_root"], draft)
    target = draft / filename
    if old is None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new)
    else:
        text = target.read_text()
        assert text.count(old) == 1
        target.write_text(text.replace(old, new))
    files = {p.relative_to(draft).as_posix(): digest(p) for p in draft.rglob("*.py")}
    files.update({name: digest(draft / name) for name in ("LICENSE", "NOTICE") if (draft / name).exists()})
    source = canonical_hash(
        sorted(
            (n.removeprefix("ncm_lab/"), sha)
            for n, sha in files.items()
            if n.startswith("ncm_lab/") and n.endswith(".py")
        )
    )
    directory = draft.with_name(source)
    draft.rename(directory)
    before.update(source_root=str(directory), sha256=source, files=files)
    write_json(directory / "manifest.json", before)
    return reference(directory / "manifest.json")


def test_operational_executor_revision_preserves_science_and_is_idempotent(tmp_path, monkeypatch):
    after = study.runtime.snapshot(tmp_path)
    before = variant(
        tmp_path,
        after,
        "previous",
        "ncm_lab/block8/latent_weight_recovery.py",
        old='"""Two-process full optimizer save/restore gate; gate weights never seed quality arms."""',
        new='"""Two-process full optimizer save/restore gate; gate weights never seed quality arms."""\n# Prior operational revision.\n',
    )
    plan = dict(initial_executor=before, identity="software-only-scientific-contract", limits=study.limits())
    path = tmp_path / "plan.json"
    write_json(path, plan)
    original = path.read_bytes()
    monkeypatch.setattr(study, "load_plan", lambda _: (path, plan, policy()))
    assert study.selected_executor(tmp_path, plan) == before
    revision = study.update_executor(tmp_path, "Fixture operational bookkeeping correction")
    descriptor = read(revision["manifest"])
    assert descriptor["previous"] == before and descriptor["executor"] == after
    assert set(descriptor["changes"]) == {"ncm_lab/block8/latent_weight_recovery.py"}
    assert study.selected_executor(tmp_path, plan) == after
    count = len(list((tmp_path / "executor-revisions").glob("*.json")))
    study.update_executor(tmp_path, "Idempotent observation of the same source")
    assert len(list((tmp_path / "executor-revisions").glob("*.json"))) == count == 1
    assert path.read_bytes() == original


@pytest.mark.parametrize("change", ["learning_rate", "objective", "dispatch", "other_file", "new_file"])
def test_operational_ast_guard_rejects_scientific_and_unreviewed_edits(tmp_path, change):
    original = study.runtime.snapshot(tmp_path)
    cases = dict(
        learning_rate=("ncm_lab/block8/latent_weight_study.py", "learning_rate=2e-6", "learning_rate=3e-6"),
        objective=(
            "ncm_lab/block8/latent_weight_recovery.py",
            "loss * (len(answer) / positions)",
            "loss * (2 * len(answer) / positions)",
        ),
        dispatch=("ncm_lab/block8/latent_weight_study.py", "elif name in ARMS:", "elif False:"),
        other_file=(
            "ncm_lab/block8/coverage_training.py",
            '"""Full-backbone mixed Block8 fitting with exact sharded recovery."""',
            '"""Full-backbone mixed Block8 fitting with exact sharded recovery."""\n# Unreviewed edit.\n',
        ),
        new_file=("ncm_lab/block8/unreviewed.py", None, "# Unreviewed addition.\n"),
    )
    filename, old, new = cases[change]
    changed = variant(tmp_path, original, change, filename, old, new)
    with pytest.raises(ValueError, match="scientific|reviewed"):
        study._executor_changes(tmp_path, original, changed)


def test_real_length_draw_bank_plan_round_trips_below_reader_cap_without_training(latent_basis):
    basis, root, inputs = latent_basis
    expanded = dict(inputs, parent_draws=(inputs["parent_draws"] * 63)[:1000])
    path = basis.with_name("large-fixture-basis.json")
    expanded["fixture_basis_path"] = str(path)
    write_json(path, expanded)
    options = replace(policy(), steps=1000, evaluation_interval=250, checkpoint_interval=100)
    planned = study.make_plan(path, root, options, execute_preparation=True)
    _, plan, loaded = study.load_plan(root)
    assert loaded == options and len(plan["draws"]["replay"]) == 1000
    assert len(json.dumps(plan, indent=2).encode()) > 4 * 1024**2
    assert planned.stat().st_size <= 4 * 1024**2
    assert read(planned) == plan and not (root / "attempts").exists()
    before = planned.read_bytes()
    study.seal_plan(planned, plan)
    assert planned.read_bytes() == before
    with pytest.raises(BudgetStop, match="compact latent plan"):
        study.seal_plan(root / "too-large.json", dict(value="x" * (4 * 1024**2)))
    assert not (root / "too-large.json").exists()


def test_recovery_milestones_do_not_observe_or_change_tensors_or_rng():
    import random
    import torch

    observed = []
    run = SimpleNamespace(event=lambda event, **fields: observed.append((event, fields)))
    before_python = random.getstate()
    before_torch = torch.get_rng_state().clone()
    recovery._gate_phase(run, "optimizer_restore_started")
    assert random.getstate() == before_python
    assert torch.equal(torch.get_rng_state(), before_torch)
    assert observed == [("recovery_gate_phase", dict(phase="optimizer_restore_started"))]
    with pytest.raises(ValueError, match="unreviewed gate milestone"):
        recovery._gate_phase(run, "unregistered")


def test_recovery_signal_dumps_on_demand_and_restores_previous_handler():
    code = """
import os, random, signal, torch
from ncm_lab.block8.latent_weight_recovery import _gate_diagnostics
observed=[]
def prior(signum, frame): observed.append(signum)
signal.signal(signal.SIGUSR1, prior)
before_python=random.getstate()
before_torch=torch.get_rng_state().clone()
try:
    with _gate_diagnostics():
        os.kill(os.getpid(), signal.SIGUSR1)
        assert not observed
        assert random.getstate()==before_python
        assert torch.equal(torch.get_rng_state(),before_torch)
        raise ValueError('fixture deliberate unwind')
except ValueError:
    pass
os.kill(os.getpid(),signal.SIGUSR1)
assert observed==[signal.SIGUSR1]
assert random.getstate()==before_python
assert torch.equal(torch.get_rng_state(),before_torch)
print('signal restoration verified')
"""
    value = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert value.returncode == 0, value.stderr
    assert "signal restoration verified" in value.stdout
    assert "Current thread" in value.stderr and '<module>' in value.stderr
    assert len(value.stdout) + len(value.stderr) < 65536


@pytest.mark.parametrize("change", ["helper_rng", "helper_signal", "event_argument", "context_argument"])
def test_observational_source_guard_rejects_hidden_logic(tmp_path, change):
    original = study.runtime.snapshot(tmp_path)
    cases = dict(
        helper_rng=(
            'run.event("recovery_gate_phase", phase=phase)',
            'torch.manual_seed(7)\n    run.event("recovery_gate_phase", phase=phase)',
        ),
        helper_signal=("all_threads=True", "all_threads=False"),
        event_argument=(
            '_gate_phase(run, "optimizer_restore_started")',
            '_gate_phase(run, str(optimizer.step()))',
        ),
        context_argument=("with _gate_diagnostics():", "with _gate_diagnostics(model):"),
    )
    old, new = cases[change]
    changed = variant(tmp_path, original, change, "ncm_lab/block8/latent_weight_recovery.py", old, new)
    with pytest.raises(ValueError, match="scientific|reviewed"):
        study._executor_changes(tmp_path, original, changed)
