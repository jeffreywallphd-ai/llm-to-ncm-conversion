"""Tiny software checks; research tasks and real launches are separate artifacts."""

from dataclasses import replace
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_opd import opd_plan as _old_fixture
from ncm_lab.block8 import curriculum as study
from ncm_lab.block8 import curriculum_training as training
from ncm_lab.block8.curriculum_data import build_corpus, committed_width, draw_plan, parts, task, validate_corpus, FAMILIES
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.probe_quality import sandbox_identity, isolated_function_check
from ncm_lab.block8.training import example_loss, load_export
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json
from ncm_lab.teacher.model import load_original, prediction_states

opd_plan = _old_fixture


def tiny_policy(**kw):
    values = dict(gate_steps=2, steps=3, gate_interval=1, validation_interval=1,
        checkpoint_interval=1, gate_checkpoint_interval=1, curriculum_first=1, curriculum_second=2,
        blocks_per_update=1, train_per_family=1, dev_per_family=1, intermediate_dev=1,
        generation_cap=8, minimum_gate=0, require_all_code=False, consecutive_gate=2,
        bootstrap_resamples=32, shard_bytes=4096)
    return study.Policy(**(values | kw))


@pytest.fixture
def inputs(opd_plan, tmp_path):
    path, _, f = opd_plan
    corpus = build_corpus(fixture_tokenizer(), 2, train_per_family=1, dev_per_family=1, fixture=True)
    for row in corpus["records"]:
        row["prompt_ids"], row["answer_ids"] = [1, 4], [8, 9, 2]
    source = tmp_path / "fixture-corpus.json"
    write_json(source, corpus)
    output = tmp_path / "curriculum"
    policy = tiny_policy()
    study.make_plan(path.parent, output, policy, source)
    return output, policy, f


def test_real_policy_and_algorithmic_data_are_bounded_and_disjoint():
    p = study.Policy()
    assert (p.gate_steps, p.steps, p.minimum_gate, p.require_all_code) == (400, 500, 15, True)
    for changes in [dict(gate_steps=401), dict(steps=501), dict(generation_cap=129), dict(max_attempts=3)]:
        with pytest.raises(ValueError):
            replace(p, **changes)
    corpus = build_corpus(fixture_tokenizer(), 2, fixture=True)
    validate_corpus(corpus)
    assert corpus["counts"] == dict(train=512, dev=128, gate=16)
    assert len({r["group_id"] for r in corpus["records"]}) == 640
    assert {r["family"] for r in corpus["records"] if r.get("gate")} == set(FAMILIES)
    assert [committed_width("curriculum", i) for i in (1, 200, 201, 350, 351, 500)] == [2, 2, 4, 4, 8, 8]


def test_matched_absolute_tokens_and_eos_across_partitions():
    corpus = build_corpus(fixture_tokenizer(), 2, train_per_family=1, dev_per_family=1, fixture=True)
    draws = draw_plan(corpus, 4, 42)
    by_id = {r["id"]: r for r in corpus["records"]}
    for batch in draws:
        for draw in batch:
            row = by_id[draw["id"]]
            expected = row["answer_ids"][draw["start"]:draw["start"] + draw["length"]]
            for width in (2, 4, 8):
                split = list(parts(row, draw, width))
                assert [t for _, _, answer in split for t in answer] == expected
                for start, context, answer in split:
                    assert context == row["prompt_ids"] + row["answer_ids"][:start]
                    assert 1 <= len(answer) <= width and 2 not in answer[:-1]


def test_context_bound_causal_teacher_states_and_all_backbone_gradients(inputs, monkeypatch):
    root, policy, f = inputs
    _, plan, _ = study.load_plan(root)
    assert study.execute_job(root, "targets") == 0
    labels = study.result(root, "targets", plan)
    model, _ = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), f["settings"])
    model.train()
    teacher = load_original(f["settings"]["model"], frozen=True)
    prompt, answer = [1, 4], [8, 9, 10, 11, 2]
    full = prediction_states(teacher, prompt, answer)
    for start in (0, 2, 4):
        local = prediction_states(teacher, prompt + answer[:start], answer[start:])
        assert torch.allclose(local, full[start:], atol=2e-5, rtol=2e-5)
    assert not any(p.requires_grad or p.grad is not None for p in teacher.parameters())
    row = training.corpus(plan)["records"][0]
    fine = torch.load(read(labels["targets"][row["id"]]["manifest"])["tensor"]["manifest"], weights_only=True)["fine"]
    captured = []
    original = model.forward

    def forward(ids, mask, **kwargs):
        assert set(kwargs) == {"return_aux"}
        captured.append(ids.tolist()[0])
        return original(ids, mask, **kwargs)

    monkeypatch.setattr(model, "forward", forward)
    for width in (2, 4, 8):
        model.zero_grad()
        truth = row["answer_ids"][:width]
        target = torch.zeros(1, 8, model.architecture.latent_width)
        target[0, :len(truth)] = fine[:len(truth)]
        with training.physical_updates(model) as seen:
            loss, _, counts = example_loss(model, row["prompt_ids"], truth, target, labels["scales"], policy.optimization(True))
        loss.backward()
        assert len(seen) == 32 and len(counts) == 16
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert captured == [row["prompt_ids"]] * 3
    assert fine.grad is None and not fine.requires_grad


def test_tiny_complete_pipeline_paired_updates_recovery_and_retention(inputs):
    root, policy, _ = inputs
    for job in study.JOBS:
        assert study.execute_job(root, job) == 0, (job, list((root / "attempts" / job).glob("*/receipt.json")))
    _, plan, _ = study.load_plan(root)
    gate = study.result(root, "gate", plan)
    assert gate["gate_passed"] and gate["completed_steps"] == 1  # Fixture-only zero threshold, not research evidence.
    report = study.result(root, "compare", plan)
    assert set(report["primary_curriculum_minus_direct"]) == {"2", "4", "8"}
    for arm in ("gate", "direct", "curriculum"):
        completed = study.result(root, arm, plan)
        sidecar = read(root / f"recovery-{arm}.json")
        assert sidecar["retired_after_success"]
        model, _, _ = load_export(completed["export"]["manifest"], "cpu")
        assert model.architecture.canvas == 8
        for manifest in (root / "attempts" / arm).glob("*/checkpoints/version-*/manifest.json"):
            assert (manifest.parent / "retired.json").exists()
            assert not list(manifest.parent.glob("shard-*.pt"))
    hashes = {p: digest(p) for p in (root / "evaluations").rglob("*.json")}
    for job in study.JOBS:
        assert study.execute_job(root, job) == 0
    assert all(digest(p) == sha for p, sha in hashes.items())


def test_gate_failure_prohibits_arm_and_preserves_recovery(inputs):
    root, _, _ = inputs
    # A separate sealed fixture experiment with the genuine threshold cannot fit in two updates.
    path, old, _ = study.load_plan(root)
    other = root.parent / "negative-gate"
    strict = replace(tiny_policy(), minimum_gate=15, require_all_code=True)
    study.make_plan(Path(old["inputs"]["parent"]["manifest"]).parent, other, strict, old["corpus"]["manifest"])
    assert study.execute_job(other, "targets") == study.execute_job(other, "gate") == 0
    _, plan, _ = study.load_plan(other)
    assert study.gate_hook(other, "gate", plan)["status"] == "gate_failed"
    with pytest.raises(ValueError, match="gate must pass"):
        study.execute_job(other, "direct")
    assert not (other / "attempts/direct").exists()
    assert list((other / "attempts/gate").glob("*/checkpoints/version-*/shard-*.pt"))
    supervised = study.runtime.supervise(other, loader=study.load_plan, jobs=study.JOBS,
        worker_module=study.MODULE, completion_hook=study.gate_hook)
    assert supervised["status"] == "gate_failed" and supervised["completed"] == ["targets", "gate"]
    assert not (other / "attempts/baseline").exists()


def test_lost_update_replays_exactly_across_curriculum_width_change(inputs, monkeypatch):
    root, policy, _ = inputs
    _, plan, _ = study.load_plan(root)
    original = study.Run.event

    def interrupt(self, kind, **fields):
        original(self, kind, **fields)
        if self.name == "curriculum" and kind == "optimizer_step" and fields["step"] == 2:
            raise RuntimeError("lost unsaved width-four update")

    for job in ("targets", "gate"):
        assert study.execute_job(root, job) == 0
    monkeypatch.setattr(study.Run, "event", interrupt)
    assert study.execute_job(root, "curriculum") == 2
    assert read(root / "recovery-curriculum.json")["step"] == 1
    failed = next((root / "attempts/curriculum").glob("*/receipt.json"))
    assert read(failed)["status"] == "failed"
    assert list(failed.parent.glob("checkpoints/version-*/shard-*.pt"))
    monkeypatch.setattr(study.Run, "event", original)
    assert study.execute_job(root, "curriculum") == 0
    clean = root.parent / "clean-curriculum"
    study.make_plan(Path(plan["inputs"]["parent"]["manifest"]).parent, clean, policy, plan["corpus"]["manifest"])
    for job in ("targets", "gate", "curriculum"):
        assert study.execute_job(clean, job) == 0
    recovered = study.result(root, "curriculum", plan)
    clean_result = study.result(clean, "curriculum", study.load_plan(clean)[1])
    a, _, _ = load_export(recovered["export"]["manifest"], "cpu")
    b, _, _ = load_export(clean_result["export"]["manifest"], "cpu")
    assert all(torch.equal(value, b.state_dict()[key]) for key, value in a.state_dict().items())
    assert recovered["supervised_positions"] == clean_result["supervised_positions"]
    assert list(failed.parent.glob("checkpoints/version-*/shard-*.pt"))  # Failed recovery remains intact.


def test_frozen_worker_checkpoint_resumes_after_operational_revision(inputs, monkeypatch):
    clean, policy, _ = inputs
    _, plan, _ = study.load_plan(clean)
    recovered = clean.parent / "older-executor"
    original_snapshot = study.runtime.snapshot

    def older_snapshot(output):
        ref = original_snapshot(output)
        manifest = read(ref["manifest"])
        folder = Path(manifest["source_root"])
        panel_path = folder / "ncm_lab/block8/panel_evaluation.py"
        lines = panel_path.read_text().splitlines(keepends=True)
        node = next(n for n in ast.parse("".join(lines)).body if isinstance(n, ast.FunctionDef) and n.name == "tree_bytes")
        old_body = ('def tree_bytes(folder):\n'
                    '    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.exists() else 0\n')
        panel_path.write_text("".join(lines[:node.lineno-1]) + old_body + "".join(lines[node.end_lineno:]))
        manifest["files"]["ncm_lab/block8/panel_evaluation.py"] = digest(panel_path)
        package = folder / "ncm_lab"
        sha = canonical_hash([(p.relative_to(package).as_posix(), digest(p)) for p in sorted(package.rglob("*.py"))])
        destination = folder.parent / sha
        folder.rename(destination)
        manifest.update(sha256=sha, source_root=str(destination))
        write_json(destination / "manifest.json", manifest)
        return reference(destination / "manifest.json")

    with monkeypatch.context() as patch:
        patch.setattr(study.runtime, "snapshot", older_snapshot)
        study.make_plan(Path(plan["inputs"]["parent"]["manifest"]).parent, recovered, policy, plan["corpus"]["manifest"])
    legacy = study.load_plan(recovered)[1]
    executor = read(legacy["initial_executor"]["manifest"])
    # Trusted fixed fixture code; the trained model's candidate text is never run on the host.
    worker = '''import sys, torch
torch.set_num_threads(1)
from ncm_lab.block8 import curriculum as study
root=sys.argv[1]
for job in ("targets", "gate"):
 assert study.execute_job(root,job)==0
original=study.Run.event
def interrupt(self,kind,**fields):
 original(self,kind,**fields)
 if self.name=="curriculum" and kind=="optimizer_step" and fields["step"]==2:
  raise RuntimeError("injected interrupted old-executor update")
study.Run.event=interrupt
sys.exit(study.execute_job(root,"curriculum"))
'''
    child = subprocess.run([sys.executable, "-c", worker, str(recovered)],
        env=dict(os.environ, PYTHONPATH=executor["source_root"], NCM_REPO_ROOT=legacy["asset_root"],
                 CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    assert child.returncode == 2, child.stdout.decode(errors="replace")[-4000:]
    assert read(recovered / "recovery-curriculum.json")["step"] == 1
    immutable = {p: digest(p) for p in (recovered / "plan.json", recovered / "resolved_config.json",
        recovered / "results-targets.json", recovered / "recovery-curriculum.json",
        *list((recovered / "attempts/curriculum").glob("*/receipt.json")))}
    study.update_executor(recovered, "Fix storage observation only; resume exact optimizer/RNG checkpoint")
    assert all(digest(p) == sha for p, sha in immutable.items())
    assert study.execute_job(recovered, "curriculum") == 0
    for job in ("targets", "gate", "curriculum"):
        assert study.execute_job(clean, job) == 0
    a = study.result(recovered, "curriculum", legacy)
    b = study.result(clean, "curriculum", plan)
    model_a, _, _ = load_export(a["export"]["manifest"], "cpu")
    model_b, _, _ = load_export(b["export"]["manifest"], "cpu")
    assert all(torch.equal(v, model_b.state_dict()[name]) for name, v in model_a.state_dict().items())
    assert len(list((recovered / "attempts/curriculum").glob("*/receipt.json"))) == 2


def test_generic_isolated_solver_uses_gold_inputs():
    row = task("code_affine", 0)
    assert isolated_function_check(row["answer"], sandbox_identity(), "solve", row["tests"])["passed"]


def test_immutable_task_data_and_model_free_planning(inputs, monkeypatch):
    root, policy, _ = inputs
    _, plan, _ = study.load_plan(root)
    q = Path(plan["corpus"]["manifest"])
    value = read(q)
    value["records"][0]["answer_ids"][0] += 1
    write_json(q, value)
    with pytest.raises(ValueError, match="changed"):
        study.load_plan(root)


def test_monitor_reports_changed_steps_and_remains_read_only(tmp_path, monkeypatch, capsys):
    import time
    write_json(tmp_path / "status.json", dict(status="running", stage="gate"))
    write_json(tmp_path / "progress-gate.json", dict(event="optimizer_step", attempt="one", target=400))
    folder = tmp_path / "attempts/gate/one"
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text(json.dumps(dict(step=10, losses=dict(text_ce=.2),
        progress=dict(average_seconds_per_step=1, remaining_seconds=390, estimate_step=10))) + "\n")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    sleeps = 0

    def stop(_):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        study.monitor(tmp_path)
    assert capsys.readouterr().out.count("gate step 10/400") == 1
    assert before == {p: p.read_bytes() for p in before}
