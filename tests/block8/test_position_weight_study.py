"""Actual tiny-model workflow and fresh-process objective-bound sharded recovery."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_latent_weight_data import policy
from test_latent_weight_study import latent_basis as _latent_basis
from ncm_lab.block8 import position_weight_study as study
from ncm_lab.block8.commitment_study import Run
from ncm_lab.runtime.io import canonical_hash, digest, read, write_json
from ncm_lab.training.checkpoints import CheckpointReader

latent_basis = _latent_basis


def test_full_slot_study_restores_objective_and_finishes_fixed_paired_panels(latent_basis, monkeypatch):
    basis, original_root, inputs = latent_basis
    root = original_root.parent / "position"
    # Keep the complete16-update fixture bank: the workflow intentionally
    # requires every fitting conversation and canonical position to be covered.
    options = replace(policy(), checkpoint_interval=1)
    assert study.make_plan(basis, root, options) is None
    assert not (root / "attempts").exists()
    path = study.make_plan(basis, root, options, execute_preparation=True)
    _, plan, loaded = study.load_plan(root)
    assert loaded == options and path == root / "plan.json"
    with pytest.raises(ValueError, match="retarget sealed structured"):
        study.make_plan(basis, root, options, acceptance={"different": "explicit selection"})
    assert plan["schema"] == study.SCHEMA
    assert plan["design"]["latent_weights"] == dict(replay=.1, expanded=.1)
    assert plan["design"]["native_slot_modes"] == dict(replay="uniform", expanded="linear_late")
    assert plan["draws"]["replay"] == plan["draws"]["expanded"]
    assert not set(plan["jobs"]) & {"recovery_save", "recovery_restore", "recovery_retire"}
    frozen = {k: digest(inputs[k]["manifest"]) for k in ("corpus", "target_source", "codec", "settings")}
    with pytest.raises(ValueError, match="earlier owned"):
        study.execute_job(root, "confirm_initial")
    for name in ("qa", "targets", "initial"):
        assert study.execute_job(root, name) == 0

    original_event = Run.event

    def interrupt_after_saved_checkpoint(run, event, **fields):
        value = original_event(run, event, **fields)
        if event == "recovery_checkpoint" and fields["step"] == 1:
            raise RuntimeError("injected software interruption after complete sharded checkpoint")
        return value

    for arm in study.ARMS:
        with monkeypatch.context() as patch:
            patch.setattr(Run, "event", interrupt_after_saved_checkpoint)
            assert study.execute_job(root, arm) == 2
        recovery = read(root / f"recovery-{arm}.json")
        assert recovery["step"] == 1
        reader = CheckpointReader(recovery["checkpoint"]["manifest"])
        metadata = reader.materialize(reader.field("metadata"))
        assert metadata["optimization"]["slot_weighting"] == plan["design"]["native_slot_modes"][arm]
        assert metadata["optimization"]["eos_ids"] == (2,)
        assert metadata["optimization"]["auxiliary_weight"] == .1
        # Each continuation starts a separate interpreter/model/optimizer, with
        # the same sealed source/runtime and restored private rounding state.
        env = dict(os.environ, PYTHONPATH=str(Path(study.__file__).resolve().parents[2]))
        process = subprocess.run(
            [sys.executable, "-m", study.MODULE, "--output", str(root), "--worker", arm, "--execute"],
            env=env, capture_output=True, text=True, timeout=120,
        )
        assert process.returncode == 0, process.stdout[-12000:] + process.stderr[-4000:]
        final = study.result(root, arm, plan)
        assert final["completed_steps"] == options.steps
        assert final["supervised_positions"] == plan["draw_audit"]["supervised_positions"]
        assert read(root / f"recovery-{arm}.json")["retired_after_success"]
        attempts = sorted((root / "attempts" / arm).glob("*/receipt.json"))
        assert sorted(read(p)["status"] for p in attempts) == ["completed", "failed"]
        assert Path(recovery["checkpoint"]["manifest"]).exists()

    for name in study.JOBS[study.JOBS.index("confirm_initial"):]:
        assert study.execute_job(root, name) == 0, name
    comparison = study.result(root, "compare", plan)
    assert "primary_low_minus_current" not in comparison
    assert comparison["primary_weighted_minus_uniform"]["n"] == 8
    assert comparison["optimizer_steps_each"] == options.steps and comparison["automatic_winner"] is None
    assert all(digest(inputs[k]["manifest"]) == value for k, value in frozen.items())
    summary = study.structured_followup(root, plan)
    assert summary["fixture"] and "no structured quality claim" in summary["scope"]
    assert canonical_hash({k: v for k, v in plan.items() if k != "identity"}) == plan["identity"]


def test_monitor_waits_for_structured_closure_after_core_completed(tmp_path, monkeypatch, capsys):
    write_json(tmp_path / "workflow-status.json", dict(status="running", stage="core"))
    write_json(tmp_path / "status.json", dict(status="completed", stage="compare"))
    transitions = []

    def next_stage(_):
        transitions.append(True)
        if len(transitions) == 1:
            write_json(tmp_path / "workflow-status.json", dict(status="running", stage="structured"))
            write_json(tmp_path / "structured/evaluation/status.json",
                       dict(status="running", profile="original-causal", completed=50, total=452))
        else:
            write_json(tmp_path / "workflow-status.json", dict(status="completed"))

    monkeypatch.setattr(study.time, "sleep", next_stage)
    assert study.monitor(tmp_path, max_polls=3)["status"] == "completed"
    assert len(transitions) == 2
    output = capsys.readouterr().out
    assert "original-causal" in output and '"completed": 50' in output


def test_rejecting_another_workflow_never_writes_its_status(tmp_path):
    write_json(tmp_path / "plan.json", dict(schema="other_workflow"))
    assert study.main(["--output", str(tmp_path), "--execute"]) == 2
    assert not (tmp_path / "workflow-status.json").exists()
