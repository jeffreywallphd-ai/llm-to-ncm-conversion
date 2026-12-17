"""Software-only seed/data separation, finite orchestration and exact recovery."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from test_coverage import (
    inputs as _coverage_inputs,
    long_inputs as _long_inputs,
    transfer_inputs as _transfer_inputs,
    curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan,
    assert_tree_equal,
)
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import coverage_seed_study as study
from ncm_lab.block8 import coverage_training as fitting
from ncm_lab.block8.coverage_data import audit_draws
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json
from ncm_lab.training.checkpoints import CheckpointReader

coverage_inputs = _coverage_inputs
long_inputs = _long_inputs
transfer_inputs = _transfer_inputs
curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


@pytest.fixture
def parent(coverage_inputs):
    root, fixture = coverage_inputs
    for job in coverage.JOBS:
        assert coverage.execute_job(root, job) == 0
    write_json(root / "status.json", dict(status="completed", completed=list(coverage.JOBS)))
    return root, fixture


def positions(draws):
    return Counter((d["id"], p) for batch in draws for d in batch
                   for p in range(d["start"], d["start"] + d["length"]))


def before(root, job):
    for name in coverage.JOBS[:coverage.JOBS.index(job)]:
        assert coverage.execute_job(root, name, loader=study.load_child) == 0


def cpu_supervise(root, *, loader, jobs, worker_module):
    assert loader is study.load_child and worker_module == study.MODULE
    state = dict(status="running", completed=[], plan=reference(root / "plan.json"))
    for job in jobs:
        state["stage"] = job
        write_json(root / "status.json", state)
        assert coverage.execute_job(root, job, loader=loader) == 0
        state["completed"].append(job)
    state["status"] = "completed"
    write_json(root / "status.json", state)
    return state


def test_fixed_bank_order_data_seed_and_semantic_tamper_guards(parent, tmp_path):
    root, _ = parent
    output = tmp_path / "seed-study"
    study.make_plan(root, output)
    _, program = study.load_program(output)
    original = coverage.load_plan(root)[1]
    for ref, (seed, rounding) in zip(program["children"], study.SEEDS, strict=True):
        child_root = Path(ref["manifest"]).parent
        _, child, policy = study.load_child(child_root)
        assert child["corpus"] == original["corpus"] and child["checkpoint"] == original["checkpoint"]
        assert policy.data_seed == original["policy"]["seed"] and policy.seed == seed
        assert policy.optimization().optimizer_seed == rounding != 1729
        assert policy.bootstrap_seed == original["policy"]["seed"]
        permutation = child["replication"]["permutation"]
        assert sorted(permutation) == list(range(policy.steps))
        for arm in coverage.ARMS:
            assert child["draws"][arm] == [original["draws"][arm][i] for i in permutation]
            assert positions(child["draws"][arm]) == positions(original["draws"][arm])
        assert child["draw_audit"] == original["draw_audit"]
        saved_resolved = read(child_root / "resolved_config.json")
        for change in (dict(data_seed=seed), dict(rounding_seed=1729), dict(seed=20269999)):
            damaged = deepcopy(child)
            damaged["policy"].update(change)
            resolved = dict(schema=study.CHILD + "_resolved", **{k: v for k, v in damaged.items()
                if k not in ("schema", "identity", "resolved_config")})
            write_json(child_root / "resolved_config.json", resolved)
            damaged["resolved_config"] = reference(child_root / "resolved_config.json")
            damaged["identity"] = canonical_hash({k: v for k, v in damaged.items() if k != "identity"})
            write_json(child_root / "plan.json", damaged)
            with pytest.raises(ValueError, match="seed|policy"):
                study.load_child(child_root)
        write_json(child_root / "resolved_config.json", saved_resolved)
        write_json(child_root / "plan.json", child)
    assert study.make_plan(root, output) == output / "plan.json"
    # Real-size update-bank permutation is exact even though these tensors/gold
    # are fixture-only and cannot support research conclusions.
    original_policy = replace(coverage.Policy(**original["policy"]), steps=1000)
    bank = deepcopy(original)
    bank["draws"] = {arm: [deepcopy(original["draws"][arm][i % 3]) for i in range(1000)] for arm in coverage.ARMS}
    data = read(original["corpus"]["manifest"])
    bank["draw_audit"] = audit_draws(data, bank["draws"], original_policy)
    orders = []
    for seed, rounding in study.SEEDS:
        draws, audit, order = study.shuffled_draws(bank, study.seed_policy(original_policy, seed, rounding))
        orders.append(order)
        assert sorted(order) == list(range(1000)) and audit == bank["draw_audit"]
        assert all(positions(draws[arm]) == positions(bank["draws"][arm]) for arm in coverage.ARMS)
    assert orders[0] != orders[1]


def test_all_four_arms_keep_hierarchy_targets_gradients_rng_and_fixed_exports(parent, tmp_path, monkeypatch):
    root, _ = parent
    output = tmp_path / "complete-seeds"
    study.make_plan(root, output)
    metadata = []
    save = fitting.save_checkpoint
    step = fitting.TiledAdamW.step
    seen_seeds = Counter()

    def capture(path, payload, **kwargs):
        saved = save(path, payload, **kwargs)
        reader = CheckpointReader(saved["manifest"])
        meta = reader.materialize(reader.field("metadata"))
        opt = reader.materialize(reader.field("optimizer"))
        assert opt["precision"]["seed"] == meta["optimization"]["optimizer_seed"] in (1730, 1731)
        assert "rounding_rng" in opt
        metadata.append(meta)
        return saved

    def finite_full_step(optimizer, gradient):
        assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in optimizer.parameters.values())
        seen_seeds[optimizer.seed] += 1
        return step(optimizer, gradient)

    monkeypatch.setattr(fitting, "save_checkpoint", capture)
    monkeypatch.setattr(fitting.TiledAdamW, "step", finite_full_step)
    outcome = study.execute(output, supervisor=cpu_supervise)
    assert outcome["status"] == "completed"
    _, program = study.load_program(output)
    original = coverage.load_plan(root)[1]
    expected_steps = original["policy"]["steps"]
    assert seen_seeds == {1730: 2 * expected_steps, 1731: 2 * expected_steps}
    assert metadata
    for child_ref in program["children"]:
        folder = Path(child_ref["manifest"]).parent
        _, child, policy = study.load_child(folder)
        targets = coverage.result(folder, "targets", child)
        assert targets["teacher_frozen"] and targets["codec_frozen"]
        for arm in coverage.ARMS:
            result = coverage.result(folder, arm, child)
            assert result["completed_steps"] == expected_steps
            export = read(result["export"]["manifest"])
            assert export["metadata"]["selection_loss"] is None
            metrics = [json.loads(line) for path in (folder / "attempts" / arm).glob("*/metrics.jsonl")
                       for line in path.read_text().splitlines()]
            assert len(metrics) == expected_steps
            assert all(len(row["gate_gradients"]) == 32 and row["native_views"] == 8 for row in metrics)
            endpoint = read(result["evaluations"][-1]["manifest"])
            assert set(endpoint["summaries"]["dev"]) == {"1", "8"}
            assert read(folder / f"recovery-{arm}.json")["retired_after_success"]
            assert policy.optimization().optimizer_seed == child["policy"]["rounding_seed"]
    summary = read(output / "results.json")["result"]
    assert len(summary["effects"]) == 3 and summary["seed_confidence_interval"] is None
    assert summary["pooled_conversation_sample"] is False and summary["automatic_winner"] is None
    assert len(read(output / "controller-invocations.json")["invocations"]) == 2
    before_hashes = {p: digest(p) for p in (output / "results.json", output / "controller-invocations.json")}
    assert study.execute(output, supervisor=cpu_supervise)["status"] == "completed"
    assert all(digest(p) == value for p, value in before_hashes.items())
    assert study.monitor(output, max_polls=1)["status"] == "completed"


def test_unsaved_seed_update_restores_full_state_and_preserves_failure(parent, tmp_path, monkeypatch):
    root, _ = parent
    interrupted_program, clean_program = tmp_path / "interrupted", tmp_path / "clean"
    for program in (interrupted_program, clean_program):
        study.make_plan(root, program)
    interrupted = interrupted_program / "seed-20261207"
    clean = clean_program / "seed-20261207"
    before(interrupted, "replay")
    event = coverage.curriculum.Run.event

    def fail(self, name, **values):
        event(self, name, **values)
        if self.name == "replay" and name == "optimizer_step" and values["step"] == 2:
            raise RuntimeError("injected unsaved replication update")

    monkeypatch.setattr(coverage.curriculum.Run, "event", fail)
    assert coverage.execute_job(interrupted, "replay", loader=study.load_child) == 2
    backup = read(interrupted / "recovery-replay.json")
    assert backup["step"] == 1
    failed = next((interrupted / "attempts/replay").glob("*/receipt.json"))
    monkeypatch.setattr(coverage.curriculum.Run, "event", event)
    snapshots = []
    save = fitting.save_checkpoint

    def capture(path, payload, **kwargs):
        saved = save(path, payload, **kwargs)
        reader = CheckpointReader(saved["manifest"])
        if reader.materialize(reader.field("training"))["step"] == 3:
            snapshots.append({key: reader.materialize(reader.field(key)) for key in ("model", "optimizer", "rng", "training")})
        return saved

    monkeypatch.setattr(fitting, "save_checkpoint", capture)
    assert coverage.execute_job(interrupted, "replay", loader=study.load_child) == 0
    before(clean, "replay")
    assert coverage.execute_job(clean, "replay", loader=study.load_child) == 0
    assert len(snapshots) == 2
    for key in ("model", "optimizer", "rng"):
        assert_tree_equal(snapshots[0][key], snapshots[1][key])
    assert snapshots[0]["optimizer"]["precision"]["seed"] == 1730
    for key in ("step", "scheduler", "supervised_positions", "terminal_anchors", "short_positions", "long_positions"):
        assert snapshots[0]["training"][key] == snapshots[1]["training"][key]
    assert read(failed)["status"] == "failed"
    assert list(Path(backup["checkpoint"]["manifest"]).parent.glob("shard-*.pt"))


def test_outer_invocation_write_caps_and_source_tampering_precede_model_work(parent, tmp_path, monkeypatch):
    root, _ = parent
    output = tmp_path / "outer-caps"
    study.make_plan(root, output)
    _, plan = study.load_program(output)
    write_json(output / "controller-invocations.json", dict(plan=reference(output / "plan.json"),
        invocations=[dict(status="interrupted") for _ in range(study.MAX_CONTROLLERS)]))
    called = []
    with pytest.raises(BudgetStop, match="invocation"):
        study.execute(output, supervisor=lambda *a, **k: called.append(True))
    assert not called
    executor = read(plan["initial_executor"]["manifest"])
    source = Path(executor["source_root"]) / "ncm_lab/block8/coverage_seed_study.py"
    original = source.read_bytes()
    source.write_bytes(original + b"\n# injected source damage\n")
    with pytest.raises(ValueError, match="sealed source"):
        study.execute(output, supervisor=lambda *a, **k: called.append(True))
    source.write_bytes(original)
    real_writer = study.writer

    def tiny_writer(root, kind, attempt):
        if kind == "metadata":
            return study.runtime.KernelWrites(dict(ledger=str(Path(root) / "tiny-writes.json"),
                max_run_bytes=8, max_phase_bytes=8), attempt)
        return real_writer(root, kind, attempt)

    monkeypatch.setattr(study, "writer", tiny_writer)
    target = tmp_path / "not-written.json"
    with pytest.raises(BudgetStop, match="write allowance"):
        study.save_metadata(tmp_path, target, dict(status="running"), "finite")
    assert not target.exists()
