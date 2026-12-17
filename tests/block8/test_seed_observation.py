"""Small software-only tests for partial metrics and sealed-source dispatch."""

import json
from pathlib import Path

import pytest

from ncm_lab.block8 import coverage_seed_study as study
from ncm_lab.monitoring.step_progress import StepEstimate
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, reference, write_json


def test_monitor_reads_last_complete_metric_and_reports_seed_and_step(tmp_path, monkeypatch, capsys):
    child = tmp_path / "seed-20261207"
    write_json(child / "plan.json", dict(policy=dict(steps=100)))
    plan = dict(children=[reference(child / "plan.json")])
    write_json(tmp_path / "plan.json", plan)
    write_json(tmp_path / "status.json", dict(status="running", plan=reference(tmp_path / "plan.json"),
        stage=child.name, child=str(child)))
    write_json(child / "status.json", dict(status="running", stage="replay"))
    write_json(child / "progress-replay.json", dict(event="optimizer_step", step=51, attempt="software"))
    estimate = StepEstimate(100)
    for step in range(1, 51):
        progress = estimate.advance(step)
    metric = dict(step=50, losses=dict(text_ce=.5), gradient_norm=1., progress=progress)
    path = child / "attempts/replay/software/metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(metric) + '\n{"step":51')
    monkeypatch.setattr(study, "load_program", lambda _: (tmp_path / "plan.json", plan))
    monkeypatch.setattr(study.time, "sleep", lambda _: None)
    with pytest.raises(BudgetStop, match="poll allowance"):
        study.monitor(tmp_path, max_polls=1)
    output = capsys.readouterr().out
    assert "seed-20261207:replay step 50/100" in output and "estimate_step=50" in output
    assert "step 51/100" not in output
    for invalid in (0, True, 1001):
        with pytest.raises(ValueError, match="report interval"):
            study.monitor(tmp_path, max_polls=1, report_every=invalid)


def test_resume_dispatch_verifies_every_source_before_executing(tmp_path, monkeypatch):
    package = tmp_path / "source"
    source = package / "block8/coverage_seed_study.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Authored software fixture; never executed.\n")
    fingerprint = canonical_hash([("block8/coverage_seed_study.py", digest(source))])
    snapshot = tmp_path / "executors" / fingerprint
    destination = snapshot / "ncm_lab/block8/coverage_seed_study.py"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(source.read_bytes())
    write_json(snapshot / "manifest.json", dict(schema="block8_panel_executor_v1", sha256=fingerprint,
        source_root=str(snapshot), files={"ncm_lab/block8/coverage_seed_study.py": digest(destination)}))
    plan = dict(schema=study.SCHEMA, initial_executor=reference(snapshot / "manifest.json"))
    plan["identity"] = canonical_hash(plan)
    write_json(tmp_path / "plan.json", plan)
    monkeypatch.setattr(study, "implementation_hash", lambda: "f" * 64)
    calls = []

    class DispatchStopped(Exception):
        pass

    def dispatch(executable, args, env):
        calls.append((executable, args, env))
        raise DispatchStopped

    monkeypatch.setattr(study.os, "execve", dispatch)
    with pytest.raises(DispatchStopped):
        study.main(["--resume", str(tmp_path / "plan.json"), "--execute"])
    assert len(calls) == 1
    assert calls[0][1][1:4] == ["-u", "-m", study.MODULE]
    assert calls[0][2]["PYTHONPATH"] == str(snapshot)
    assert calls[0][2]["HF_HUB_OFFLINE"] == calls[0][2]["TRANSFORMERS_OFFLINE"] == "1"
    # Unlisted Python changes must be caught by the trusted dispatcher, before
    # entering any code from the frozen directory.
    (snapshot / "ncm_lab/unlisted.py").write_text("# Unlisted software fixture.\n")
    assert study.main(["--resume", str(tmp_path), "--execute"]) == 2
    assert len(calls) == 1
    assert Path(calls[0][1][-2]).resolve() == tmp_path
