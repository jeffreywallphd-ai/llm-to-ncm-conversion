"""Bounded software tests for hierarchy memorization and refreshed on-policy targets."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import os
import threading

import pytest
import torch
from torch.nn import functional as F

from ncm_lab.block8.opd import OPDPolicy, make_plan, load_plan, execute_job, jobs, follow
from ncm_lab.block8.opd_data import make_views, rollout_blocks, open_data, target_tensors, final_rollout_block
from ncm_lab.block8.opd_training import full_kl, distribution_loss
from ncm_lab.block8.pilot import PilotPolicy, plan_pilot, execute_stage
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.training import load_export
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.runtime.io import read, write_json, digest
from ncm_lab.training.checkpoints import CheckpointReader


def test_resumed_controller_viewer_survives_previous_failure(tmp_path, monkeypatch, capsys):
    import ncm_lab.block8.opd as opd

    finished = threading.Event()
    statuses = iter(("running", "completed"))
    sleeps = []
    write_json(tmp_path / "status.json", dict(status="failed", stage="overfit"))

    def next_state(seconds):
        sleeps.append(seconds)
        status = next(statuses)
        write_json(tmp_path / "status.json", dict(status=status, stage="overfit"))
        if status == "completed":
            finished.set()

    monkeypatch.setattr(opd.time, "sleep", next_state)
    follow(tmp_path, finished)
    assert sleeps == [2, 2]
    assert '"status": "completed"' in capsys.readouterr().out
    write_json(tmp_path / "status.json", dict(status="failed", stage="overfit"))
    follow(tmp_path)
    assert sleeps == [2, 2]  # Standalone viewers still stop on an existing terminal state.
    assert '"status": "failed"' in capsys.readouterr().out


@pytest.fixture
def opd_plan(block8_fixture, tmp_path, monkeypatch):
    import ncm_lab.block8.pilot_data as prepared

    f = block8_fixture
    parent = run_workflow(
        f["settings"],
        execute=True,
        experiment_dir=tmp_path / "parent",
        data_manifest=f["data"],
        evaluation_manifest=f["evaluation"],
    )
    assert parent["status"] == "completed", parent
    old_policy = PilotPolicy(
        training_examples=4,
        domain_counts={"instruction": 4},
        scan_limit=4,
        candidate_limit=4,
        teacher_batch_size=2,
        teacher_new_tokens=24,
        dev_examples=2,
        short_eval_tokens=8,
        full_eval_tokens=16,
        steps=2,
        accumulation=1,
        validation_interval=1,
        checkpoint_interval=1,
        warmup_steps=1,
        shard_bytes=8192,
    )
    pool = plan_pilot(parent["experiment"], tmp_path / "pool", old_policy)
    monkeypatch.setattr(
        prepared, "generate_batch", lambda m, t, parents, p, eos: [[8, 10, 2] for _ in parents]
    )
    assert execute_stage(pool.parent, "prepare") == execute_stage(pool.parent, "baseline") == 0
    policy = OPDPolicy(
        steps=2,
        accumulation=4,
        refresh_steps=1,
        overfit_views=2,
        overfit_steps=2,
        overfit_accumulation=1,
        overfit_eval_interval=1,
        overfit_warmup_steps=1,
        warmup_steps=1,
        validation_interval=1,
        short_eval_tokens=8,
        full_eval_tokens=16,
        dev_examples=2,
        rollout_blocks=(1, 1, 1),
        curriculum_first=1,
        curriculum_second=1,
        shard_bytes=8192,
        gate_token_accuracy=0,
        gate_exact_accuracy=0,
        gate_slot_accuracy=0,
        gate_eos_accuracy=0,
        gate_max_ce=100,
        gate_consecutive=2,
        learning_rate=0.001,
        new_learning_rate=0.002,
    )
    path = make_plan(pool, tmp_path / "opd", policy)
    return path, policy, f


def test_exact_full_vocabulary_kl_matches_independent_value_and_gradient():
    torch.manual_seed(3)
    head = torch.nn.Linear(5, 11, bias=False)
    states = torch.randn(3, 5, requires_grad=True)
    target = torch.randn(3, 11).log_softmax(-1)
    actual = full_kl(head, states, target, 1)
    expected = (target.exp() * (target - F.linear(states, head.weight).log_softmax(-1))).sum() / 3
    a = torch.autograd.grad(actual, (states, head.weight), retain_graph=True)
    b = torch.autograd.grad(expected, (states, head.weight))
    assert torch.allclose(actual, expected, atol=1e-6)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    with pytest.raises(ValueError, match="detached"):
        full_kl(head, states, target.requires_grad_())
    with pytest.raises(ValueError, match="position"):
        full_kl(head, states, target[:1].detach())


def test_policy_enforces_finite_stages_curriculum_and_boundaries():
    for kw in (
        {"steps": 501},
        {"refresh_steps": 0},
        {"refresh_steps": 3},
        {"accumulation": 3},
        {"overfit_views": 3},
        {"rollout_blocks": (1, 4, 2)},
        {"learning_rate": float("nan")},
        {"gate_token_accuracy": 1.1},
        {"gate_max_ce": 0},
    ):
        with pytest.raises(ValueError):
            OPDPolicy(**kw)
    p = OPDPolicy()
    assert [rollout_blocks(p, k) for k in (1, 100, 101, 250, 251, 500)] == [1, 1, 2, 2, 4, 4]
    assert len(jobs(p)) == 123


def test_sealed_matched_draws_include_exact_terminal_anchors(opd_plan):
    path, policy, f = opd_plan
    plan = load_plan(path.parent)[1]
    original = digest(path)
    base, targets, data = open_data(plan, f["settings"])
    try:
        views, draws = make_views(data, policy)
        assert views == plan["overfit_views"] and draws == plan["draws"]
        assert len({data.parent(v["parent"]).group_id for v in views}) == policy.overfit_views
        for step in range(1, policy.steps + 1):
            rows = [x for x in draws if x["step"] == step]
            assert [x["role"] for x in rows] == ["terminal_anchor", "reference_anchor", "distill", "distill"]
            terminal = rows[0]
            p = data.parent(terminal["parent"])
            assert data.view(terminal["parent"], terminal["start"])[1][-1] in plan["eos_ids"]
            assert terminal["start"] == (len(p.answer_ids) - 1) // 8 * 8
    finally:
        targets.close()
        base.close()
    plan["policy"]["steps"] = 1
    write_json(path, plan)
    assert digest(path) != original
    with pytest.raises(ValueError, match="plan changed"):
        load_plan(path.parent)


def test_distribution_loss_has_all_updates_full_backbone_gradients_and_prompt_only_api(opd_plan, monkeypatch):
    from ncm_lab.block8.pilot import warm_model

    path, policy, f = opd_plan
    plan = read(path)
    model, _ = warm_model(plan, f["settings"])
    model.train()
    context = [1, 4, 7]
    tokens = [8, 9, 2]
    values = dict(
        log_probs=torch.randn(3, 32).log_softmax(-1), fine=torch.randn(3, model.architecture.latent_width)
    )
    scales = read(checked(plan["prepared"]))["scales"]
    seen = []
    original = model.forward

    def spy(ids, mask, **kwargs):
        assert ids.tolist() == [context] and set(kwargs) == {"return_aux"}
        result = original(ids, mask, **kwargs)
        seen.append(result)
        return result

    monkeypatch.setattr(model, "forward", spy)
    loss, _, counts, diagnostics = distribution_loss(
        model, context, tokens, values, scales, policy.optimization()
    )
    loss.backward()
    assert len(counts) == 16 and len(seen[0].trace) == model.architecture.blocks
    assert diagnostics["physical_updates"] == 32
    assert seen[0].answer_states.shape[1] == 8
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.backbone.parameters())
    assert model.gates.grad is not None and bool(model.gates.grad.abs().sum() > 0)
    assert not values["log_probs"].requires_grad and not values["fine"].requires_grad


def finish(root, plan, skip=()):
    for job in plan["jobs"]:
        if job["name"] in skip:
            continue
        assert execute_job(root, job["name"]) == 0, job
        if job["kind"] == "train" and job["end"] == plan["policy"]["steps"]:
            write_json(root / f"results-{job['arm']}.json", read(root / f"results-{job['name']}.json"))


def test_overfit_both_arms_and_sharded_nonpeak_chunk_recovery(opd_plan, monkeypatch):
    import ncm_lab.block8.opd_training as training

    path, policy, f = opd_plan
    root = path.parent
    plan = read(path)
    for job in plan["jobs"]:
        if job["name"] == "offline-train-000002":
            break
        assert execute_job(root, job["name"]) == 0
    first_measure = read(root / "overfit/step-000000.json")
    assert first_measure["scope"].startswith("held-in")
    assert all(c["updates"] == 32 for c in first_measure["cases"])
    assert read(root / "results-overfit.json")["gate_passed"]
    event = training.__dict__[
        "overfit_measure"
    ]  # Retain an unrelated reference to verify no target-model replacement.
    assert callable(event)
    from ncm_lab.block8.opd import OPDRun

    old_event = OPDRun.event
    injected = False

    def stop(self, kind, **fields):
        nonlocal injected
        old_event(self, kind, **fields)
        if self.stage == "offline-train-000002" and kind == "recovery_checkpoint" and not injected:
            injected = True
            raise RuntimeError("injected post-checkpoint interruption")

    monkeypatch.setattr(OPDRun, "event", stop)
    assert execute_job(root, "offline-train-000002") == 2
    recovery = read(root / "recovery-offline.json")["checkpoint"]
    reader = CheckpointReader(checked(recovery))
    assert reader.materialize(reader.field("training"))["step"] == 2
    failed = next((root / "attempts/offline-train-000002").glob("*/receipt.json"))
    failure = failed.read_bytes()
    monkeypatch.setattr(OPDRun, "event", old_event)
    assert execute_job(root, "offline-train-000002") == 0
    assert failed.read_bytes() == failure
    write_json(root / "results-offline.json", read(root / "results-offline-train-000002.json"))
    # Execute all remaining stages, including a genuine snapshotted subprocess collector.
    executor = read(checked(plan["initial_executor"]))
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "ncm_lab.block8.opd",
            "--output",
            str(root),
            "--worker",
            "onpolicy-collect-000001",
        ],
        env=dict(os.environ, PYTHONPATH=executor["source_root"], NCM_REPO_ROOT=plan["asset_root"]),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    skip = [j["name"] for j in plan["jobs"] if j["arm"] in ("overfit", "setup", "offline")]
    finish(root, plan, skip)
    a, b = (read(root / f"results-{arm}.json") for arm in ("offline", "onpolicy"))
    assert a["completed_steps"] == b["completed_steps"] == policy.steps
    assert a["terminal_anchors"] == b["terminal_anchors"] == policy.steps * policy.accumulation // 4
    assert a["anchor_positions"] == b["anchor_positions"]
    assert a["full_backbone_trainable"] and b["full_backbone_trainable"]
    assert not a["teacher_or_codec_loaded_during_training"]
    comparison = read(checked(read(root / "results-compare.json")["comparison"]))
    assert set(comparison["summaries"]) == {"baseline", "offline", "onpolicy"}
    for arm in ("offline", "onpolicy"):
        result = read(root / f"results-{arm}.json")
        model, _, meta = load_export(checked(result["final_export"]), "cpu")
        assert meta["metadata"]["cumulative_completed_steps"] == plan["base_completed_steps"] + policy.steps
        assert len(model.architecture.resolutions) == 32
    q = read(root / "cache/onpolicy/chunk-000002/trajectories.json")
    assert q["source_step"] == 1 and q["maximum_policy_lag"] == 1
    assert all(read(checked(ref))["source_step"] == 1 for ref in q["queries"])
    before = {p: p.read_bytes() for p in (root / "ledgers").glob("*.json")}
    assert execute_job(root, "onpolicy-train-000002") == 0
    assert before == {p: p.read_bytes() for p in before}


def test_overfit_gate_failed_stops_before_any_arm(opd_plan, monkeypatch):
    import ncm_lab.block8.opd as workflow

    path, _, _ = opd_plan
    root = path.parent
    assert execute_job(root, "overfit") == 0
    # A separate sealed failed measurement/result fixture models the supervisor decision.
    ref = workflow.published_result(root, "overfit")
    assert ref
    calls = []
    original = workflow.published_result

    def published(directory, name):
        if name == "overfit":
            return ref
        calls.append(name)
        raise AssertionError("arms must not be touched")

    monkeypatch.setattr(workflow, "published_result", published)
    original_read = workflow.read

    def gate_fail(p):
        value = original_read(p)
        if Path(p) == root / "results-overfit.json":
            value = dict(value, gate_passed=False)
        return value

    monkeypatch.setattr(workflow, "read", gate_fail)
    # This read-only injected supervisor view never rewrites the successful artifact.
    result = workflow.supervise(root)
    assert result["status"] == "gate_failed" and calls == []
    monkeypatch.setattr(workflow, "published_result", original)


def test_target_bundle_detects_precision_and_hash_corruption(opd_plan):
    path, _, _ = opd_plan
    root = path.parent
    assert execute_job(root, "overfit") == 0
    assert execute_job(root, "offline-collect-000001") == 0
    assert execute_job(root, "offline-label-000001") == 0
    manifest = read(root / "cache/offline/chunk-000001/labels.json")
    target = read(checked(manifest["labels"][0]["label"]))
    assert target["teacher_frozen"] and target["codec_frozen"] and target["length"] == 8
    values = target_tensors(target, "cpu")
    assert values["log_probs"].shape == (8, 32)
    assert torch.allclose(values["log_probs"].exp().sum(-1), torch.ones(8), atol=1e-5)
    # Independent teacher forward verifies the actual P-1+j states, not just shapes.
    from ncm_lab.teacher.model import load_original
    from ncm_lab.block8.training import load_codec

    plan = read(path)
    settings = read(checked(plan["parent_settings"]))
    query = read(checked(manifest["labels"][0]["query"]))
    teacher = load_original(settings["model"], "cpu", torch.float32, frozen=True)
    ids = torch.tensor([query["context"] + query["tokens"][:-1]])
    with torch.no_grad():
        states = teacher.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        states = states[len(query["context"]) - 1 : len(query["context"]) - 1 + len(query["tokens"])]
        expected = teacher.lm_head(states).float().log_softmax(-1)
    assert torch.equal(values["log_probs"], expected)
    base, store, data = open_data(plan, settings)
    try:
        codec, _ = load_codec(checked(plan["codec"]), settings, base, "cpu")
        with torch.no_grad():
            expected_fine = codec.fine_codes(states.float())
        assert torch.equal(values["fine"], expected_fine)
    finally:
        store.close()
        base.close()
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not any(p.requires_grad for p in codec.parameters())
    p = checked(target["tensors"])
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        target_tensors(target, "cpu")


def test_monitor_only_prints_new_steps_and_does_not_modify_artifacts(tmp_path, monkeypatch, capsys):
    import ncm_lab.block8.opd as workflow

    write_json(tmp_path / "status.json", dict(status="running", stage="overfit", stages={}))
    write_json(tmp_path / "plan.json", dict(policy=dict(overfit_steps=400, steps=500)))
    write_json(tmp_path / "progress-overfit.json", dict(attempt="one", event="optimizer_step"))
    p = tmp_path / "attempts/overfit/one"
    p.mkdir(parents=True)
    (p / "metrics.jsonl").write_text(
        json.dumps(
            dict(
                step=10,
                losses=dict(text_ce=0.2),
                progress=dict(average_seconds_per_step=1, remaining_seconds=390, estimate_step=10),
            )
        )
        + "\n"
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    count = 0

    def stop(_):
        nonlocal count
        count += 1
        if count == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(workflow.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        follow(tmp_path)
    assert capsys.readouterr().out.count("overfit step 10/400") == 1
    assert before == {p: p.read_bytes() for p in before}


def test_actual_eos_truncation_preserves_alignment_without_fake_padding():
    context = [1, 4, 7]
    a, b = final_rollout_block(context, dict(token_ids=list(range(8, 16)) + [19, 2]))
    assert a == context + list(range(8, 16)) and b == [19, 2]
    assert len(a) - 1 == len(context) + 8 - 1  # Teacher's first prediction state for this final block.
    with pytest.raises(ValueError):
        final_rollout_block(context, dict(token_ids=[]))


def test_nonpeak_recovery_replays_lost_updates_exactly(opd_plan, monkeypatch):
    from ncm_lab.block8.opd import OPDRun

    path, p, _ = opd_plan
    policy = replace(
        p, steps=4, refresh_steps=2, validation_interval=2, curriculum_first=2, curriculum_second=2
    )
    root = make_plan(read(path)["pool_plan"]["manifest"], path.parent.parent / "replayed", policy).parent
    plan = read(root / "plan.json")
    for name in [
        "overfit",
        "baseline",
        "offline-collect-000002",
        "offline-label-000002",
        "offline-train-000002",
        "offline-collect-000004",
        "offline-label-000004",
    ]:
        assert execute_job(root, name) == 0
    original = OPDRun.event
    failed = False

    def interrupt(self, kind, **fields):
        nonlocal failed
        original(self, kind, **fields)
        if (
            self.stage == "offline-train-000004"
            and kind == "optimizer_step"
            and fields["step"] == 3
            and not failed
        ):
            failed = True
            raise RuntimeError("lost unsaved optimizer update")

    monkeypatch.setattr(OPDRun, "event", interrupt)
    assert execute_job(root, "offline-train-000004") == 2
    assert read(root / "recovery-offline.json")["step"] == 2
    monkeypatch.setattr(OPDRun, "event", original)
    assert execute_job(root, "offline-train-000004") == 0
    recovered = read(root / "results-offline-train-000004.json")["final_export"]
    clean = make_plan(plan["pool_plan"]["manifest"], root.parent / "clean", policy).parent
    for job in read(clean / "plan.json")["jobs"]:
        if job["arm"] == "onpolicy" or job["kind"] == "compare":
            break
        assert execute_job(clean, job["name"]) == 0
    a, _, _ = load_export(checked(recovered), "cpu")
    b, _, _ = load_export(checked(read(clean / "results-offline-train-000004.json")["final_export"]), "cpu")
    assert all(torch.equal(value, b.state_dict()[key]) for key, value in a.state_dict().items())


def test_worker_cannot_bypass_a_missing_or_failed_overfit_gate(opd_plan, monkeypatch):
    path, policy, _ = opd_plan
    with pytest.raises(ValueError, match="overfit gate"):
        execute_job(path.parent, "offline-collect-000001")
    strict = replace(
        policy,
        gate_token_accuracy=1.0,
        gate_exact_accuracy=1.0,
        gate_slot_accuracy=1.0,
        gate_eos_accuracy=1.0,
        gate_max_ce=0.000001,
    )
    root = make_plan(read(path)["pool_plan"]["manifest"], path.parent.parent / "strict-gate", strict).parent
    assert execute_job(root, "overfit") == 0
    assert not read(root / "results-overfit.json")["gate_passed"]
    with pytest.raises(ValueError, match="overfit gate"):
        execute_job(root, "offline-collect-000001")
    assert not (root / "attempts/offline-collect-000001").exists()


def test_checkpoint_memory_boundary_releases_only_unused_cuda_cache(monkeypatch):
    from types import SimpleNamespace
    from ncm_lab.block8.opd_training import checkpoint_memory

    model = torch.nn.Linear(2, 2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert checkpoint_memory(model) == dict(device="cpu", cache_released=False)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    calls = []
    released = False

    class CUDAParameters:
        def parameters(self):
            yield SimpleNamespace(device=torch.device("cuda:0"))

    def synchronize(device):
        calls.append("sync")

    def empty():
        nonlocal released
        calls.append("empty")
        released = True

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 80)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 84 if released else 112)
    result = checkpoint_memory(CUDAParameters())
    assert calls == ["sync", "empty"]
    assert result["before"] == dict(allocated=80, reserved=112)
    assert result["after"] == dict(allocated=80, reserved=84)
