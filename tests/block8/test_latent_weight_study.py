"""Actual tiny Qwen tensors exercise the entire new workflow; no quality claims."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from test_coverage_scaling_data import prepared
from test_latent_weight_data import policy
from ncm_lab.block8 import latent_weight_study as study
from ncm_lab.block8 import latent_weight_recovery as gate
from ncm_lab.block8 import coverage_training as fitting
from ncm_lab.block8 import coverage_scaling_data
from ncm_lab.block8.coverage_evaluation import confirmation_guard
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.training import load_export
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.training.optimizer import TiledAdamW
from ncm_lab.training.checkpoints import (
    CheckpointReader,
    recovery_payload,
    restore_rng,
    save_checkpoint,
)


@pytest.fixture
def latent_basis(block8_fixture, tmp_path):
    f = block8_fixture
    parent = run_workflow(
        f["settings"],
        execute=True,
        experiment_dir=tmp_path / "base",
        data_manifest=f["data"],
        evaluation_manifest=f["evaluation"],
    )
    assert parent["status"] == "completed", parent
    state = read(parent["experiment"])
    prep = read(state["stages"]["prepare"]["receipt"]["manifest"])["result"]
    model, _, _ = load_export(parent["selected"]["manifest"], "cpu")
    fingerprint = model_fingerprint(model)
    corpus, _, _, _, parent_policy = prepared()
    # Include a middle block in every oracle case, independently of training.
    for row in corpus["records"]:
        if row["split"] == "dev":
            row["answer_ids"] = [8] * 18 + [2]
    path = tmp_path / "basis-corpus.json"
    write_json(path, corpus)
    targets = {}
    for row in corpus["records"]:
        folder = tmp_path / "fine" / row["id"]
        folder.mkdir(parents=True)
        tensor = folder / "fine.pt"
        torch.save(dict(fine=torch.zeros(len(row["answer_ids"]), 8)), tensor)
        write_json(folder / "target.json", dict(tensor=reference(tensor), positions=len(row["answer_ids"])))
        targets[row["id"]] = reference(folder / "target.json")
    labels = dict(
        targets=targets,
        scales={str(i): [1.0] * 8 for i in range(1, 32, 2)},
        teacher_frozen=True,
        codec_frozen=True,
        scope="Synthetic software fixture targets only",
    )
    target_path = tmp_path / "basis-targets.json"
    write_json(target_path, dict(result=labels, sha256=canonical_hash(labels)))
    basis_path = tmp_path / "fixture-basis.json"
    value = dict(
        schema="block8_latent_weight_fixture_basis_v1",
        fixture=True,
        fixture_basis_path=str(basis_path),
        parent=reference(parent["experiment"]),
        settings=state["settings"],
        checkpoint=parent["selected"],
        expected_initial_fingerprint=fingerprint,
        original_dataset=prep["dataset"],
        corpus=reference(path),
        target_source=reference(target_path),
        teacher=state["stages"]["teacher"]["receipt"],
        codec=parent["codec"],
        eos_ids=[2],
        asset_root=str(tmp_path),
        previous_corpora=[reference(path)],
        long_ids=corpus["arm_record_ids"]["expanded"],
        parent_draws=coverage_scaling_data.paired_draws(corpus, parent_policy)["expanded"],
    )
    write_json(basis_path, value)
    return basis_path, tmp_path / "latent", value


def test_complete_pilot_two_process_restore_full_gradients_and_all_block_oracle(latent_basis, monkeypatch):
    basis, root, inputs = latent_basis
    options = policy()
    assert study.make_plan(basis, root, options) is None
    assert not (root / "preparation/corpus.json").exists()
    assert not (root / "attempts").exists()
    path = study.make_plan(basis, root, options, execute_preparation=True)
    _, plan, loaded = study.load_plan(root)
    assert loaded == options and path == root / "plan.json"
    assert plan["draws"]["replay"] == plan["draws"]["expanded"]
    assert study.make_plan(basis, root, options) == path
    with pytest.raises(ValueError, match="earlier owned"):
        study.execute_job(root, "confirm_initial")
    with pytest.raises(ValueError, match="both fixed"):
        confirmation_guard(root, plan, options)
    for name in ("qa", "targets"):
        assert study.execute_job(root, name) == 0
    frozen = {
        Path(inputs[k]["manifest"]): digest(inputs[k]["manifest"])
        for k in ("corpus", "target_source", "codec", "settings")
    }

    # Distinct Python processes, not two calls on the same resident objects.
    for name in ("recovery_save", "recovery_restore"):
        env = dict(os.environ, PYTHONPATH=str(Path(study.__file__).resolve().parents[2]))
        child = subprocess.run(
            [sys.executable, "-m", study.MODULE, "--output", str(root), "--worker", name, "--execute"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert child.returncode == 0, child.stdout[-12000:] + child.stderr[-4000:]
    saved = study.result(root, "recovery_save", plan)
    restored = study.result(root, "recovery_restore", plan)
    assert restored["exact_resident_restore"]
    assert saved["resident"] == restored["restored_resident"]
    assert restored["continued_resident"]["step"] == 2
    assert (
        restored["continued_resident"]["moment_elements"] == 2 * restored["continued_resident"]["parameters"]
    )
    assert restored["continued_resident"]["hashes"]["model"] != saved["resident"]["hashes"]["model"]
    manifest = Path(saved["checkpoint"]["manifest"])
    assert list(manifest.parent.glob("shard-*.pt"))
    assert study.execute_job(root, "recovery_retire") == 0
    assert manifest.exists() and not list(manifest.parent.glob("shard-*.pt"))
    assert study.execute_job(root, "initial") == 0

    seen = []
    original_loss = fitting.example_loss
    original_step = TiledAdamW.step

    def loss(model, context, answer, fine, scales, training):
        forward = model.forward

        def prompt_only(ids, mask, **kwargs):
            assert ids.tolist() == [context] and bool(mask.all())
            assert kwargs == dict(return_aux=True)
            return forward(ids, mask, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(model, "forward", prompt_only)
            value = original_loss(model, context, answer, fine, scales, training)
        assert fine.shape == (1, 8, 8) and not fine.requires_grad
        assert len(value[2]) == 16
        seen.append((training.auxiliary_weight, len(answer)))
        return value

    def step(optimizer, gradients):
        assert all(
            p.grad is not None and bool(p.grad.isfinite().all()) for p in optimizer.parameters.values()
        )
        return original_step(optimizer, gradients)

    with monkeypatch.context() as patch:
        patch.setattr(fitting, "example_loss", loss)
        patch.setattr(TiledAdamW, "step", step)
        for arm in study.ARMS:
            assert study.execute_job(root, arm) == 0
    assert len(seen) == options.steps * 8 * 2
    assert {weight for weight, _ in seen} == {0.1, 0.01}
    assert {length for _, length in seen} == {2, 3, 8}
    for name in study.JOBS[study.JOBS.index("confirm_initial") :]:
        assert study.execute_job(root, name) == 0, name
    comparison = study.result(root, "compare", plan)
    assert comparison["automatic_winner"] is None
    assert comparison["optimizer_steps_each"] == 16
    assert comparison["primary_low_minus_current"]["n"] == 8
    assert comparison["paired_exposure"] == plan["draw_audit"]
    assert comparison["retention_composition"] == dict(total=16, fresh=15, reused_code_add=1)
    assert plan["design"]["paired_contrasts"] == 16
    assert all(
        comparison["fresh_short_changes_from_common_initial"][a][mode]["n"] == 15
        for a in study.ARMS
        for mode in ("native", "causal")
    )
    for arm in study.ARMS:
        final = study.result(root, arm, plan)
        assert final["initialization"] == inputs["checkpoint"]
        assert final["supervised_positions"] == plan["draw_audit"]["supervised_positions"]
        metrics = [
            json.loads(line)
            for p in (root / "attempts" / arm).glob("*/metrics.jsonl")
            for line in p.read_text().splitlines()
        ]
        assert len(metrics) == 16
        assert all(
            len(m["gate_gradients"]) == 32 and all(math.isfinite(v) for v in m["gate_gradients"])
            for m in metrics
        )
    for label in ("initial", *study.ARMS):
        oracle = read(study.result(root, "oracle_" + label, plan)["oracle"]["manifest"])
        assert len(oracle["cases"]) == 8
        for ref in oracle["cases"]:
            value = read(ref["manifest"])["row"]
            assert [v["start"] for v in value["views"]] == [0, 8, 16]
            assert [v["middle"] for v in value["views"]] == [False, True, False]
            assert [v["true_length"] for v in value["views"]] == [8, 8, 3]
            assert value["views"][-1]["slots"][-1]["is_eos"]
    assert all(digest(p) == sha for p, sha in frozen.items())
    before = {p: digest(p) for p in root.glob("results-*.json")}
    for name in study.JOBS:
        assert study.execute_job(root, name) == 0
    assert all(digest(p) == sha for p, sha in before.items())


def test_fingerprint_hashes_every_tensor_dtype_rng_and_moment_byte():
    base = {
        "moment": torch.arange(17, dtype=torch.float32),
        "rng": torch.arange(9, dtype=torch.uint8),
        "nested": (None, 2, True),
        "bf16": torch.ones(3, dtype=torch.bfloat16),
    }
    original = canonical_hash(gate.fingerprint_tree(base))
    for key in ("moment", "rng", "bf16"):
        altered = deepcopy(base)
        altered[key][-1] += 1
        assert canonical_hash(gate.fingerprint_tree(altered)) != original
    assert canonical_hash(gate.fingerprint_tree(dict(reversed(list(base.items()))))) == original


def test_bf16_resident_restore_includes_fp32_moments_and_advanced_private_rng(tmp_path):
    model = torch.nn.Linear(17, 7, dtype=torch.bfloat16)
    optimizer = TiledAdamW(model.named_parameters(), lr=0.001, tile_elements=19)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step(optimizer.check_gradients())
    optimizer.zero_grad()
    assert optimizer.rounding_draws > 0
    assert all(s["exp_avg"].dtype == s["exp_avg_sq"].dtype == torch.float32 for s in optimizer.state.values())
    sampler = random.Random(3)
    sampler.random()
    state = dict(step=1, scheduler=None)
    before = gate.resident(model, optimizer, state, sampler)
    saved = save_checkpoint(
        tmp_path / "state",
        recovery_payload(model, optimizer, "fixture", {}, state, sampler),
        shard_bytes=1024,
    )
    restored_model = torch.nn.Linear(17, 7, dtype=torch.bfloat16)
    restored_optimizer = TiledAdamW(restored_model.named_parameters(), lr=0.001, tile_elements=19)
    reader = CheckpointReader(saved["manifest"], identity="fixture")
    reader.load_model(restored_model)
    reader.load_optimizer(restored_optimizer)
    restored_sampler = random.Random(99)
    restore_rng(reader.materialize(reader.field("rng")), restored_sampler)
    restored_state = reader.materialize(reader.field("training"))
    assert gate.resident(restored_model, restored_optimizer, restored_state, restored_sampler) == before
    shard = Path(saved["manifest"]).parent / next(iter(reader.manifest["files"]))
    data = shard.read_bytes()
    shard.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="corrupt/missing"):
        CheckpointReader(saved["manifest"], identity="fixture")


def test_transient_retirement_preserves_corruption_and_recovers_partial_unlink(tmp_path, monkeypatch):
    folder = tmp_path / "payload"
    folder.mkdir()
    for name in ("first.pt", "second.pt"):
        (folder / name).write_bytes(b"exact fixture recovery bytes")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in folder.iterdir()}
    write_json(folder / "manifest.json", dict(files=files))
    checkpoint = reference(folder / "manifest.json")
    write_json(tmp_path / "results-recovery_restore.json", dict(software_fixture=True))
    saved = dict(checkpoint=checkpoint, resident=dict(exact="state"))
    restored = dict(
        exact_resident_restore=True, restored_resident=saved["resident"], completed_gate_updates=2
    )
    monkeypatch.setattr(
        study, "result", lambda root, name, plan: saved if name == "recovery_save" else restored
    )
    run = SimpleNamespace(
        root=tmp_path, charge=lambda **kw: None, meter=SimpleNamespace(check=lambda: None), save=write_json
    )
    (folder / "first.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed before retirement"):
        gate.retire(run, {})
    assert not (folder / "retired-after-feasibility.json").exists()
    assert (folder / "second.pt").exists()
    (folder / "first.pt").write_bytes(b"exact fixture recovery bytes")
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == folder / "second.pt":
            raise OSError("injected interrupted retirement")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with pytest.raises(OSError, match="interrupted retirement"):
            gate.retire(run, {})
    assert not (folder / "first.pt").exists() and (folder / "second.pt").exists()
    assert (folder / "retired-after-feasibility.json").exists()
    assert gate.retire(run, {})["optimizer_updates_this_job"] == 0
    assert not list(folder.glob("*.pt")) and reference(folder / "manifest.json") == checkpoint


def test_publication_requires_its_owned_closed_receipt(tmp_path):
    plan = dict(identity="sealed fixture")
    write_json(tmp_path / "plan.json", plan)
    value = dict(attempt="owner", artifacts=[])
    path = tmp_path / "results-qa.json"
    write_json(path, dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value)))
    receipt = tmp_path / "attempts/qa/owner/receipt.json"
    assert study.result(tmp_path, "qa", plan) is None
    write_json(receipt, dict(status="failed"))
    assert study.result(tmp_path, "qa", plan) is None
    write_json(
        receipt,
        dict(
            status="completed",
            result=reference(tmp_path / "plan.json"),
            plan=reference(tmp_path / "plan.json"),
        ),
    )
    with pytest.raises(ValueError, match="ownership changed"):
        study.result(tmp_path, "qa", plan)
    write_json(
        receipt, dict(status="completed", result=reference(path), plan=reference(tmp_path / "plan.json"))
    )
    assert study.result(tmp_path, "qa", plan) == value


def test_failed_author_carry_is_charged_once_cannot_fork_or_buy_more_retries(latent_basis, monkeypatch):
    basis, root, _ = latent_basis
    options = policy()
    failed = root.parent / "failed-author"

    def interrupt(*args, **kwargs):
        raise RuntimeError("injected software-only authoring failure")

    with monkeypatch.context() as patch:
        patch.setattr(study, "prepare", interrupt)
        with pytest.raises(ValueError, match="preserved latent-weight preparation failure"):
            study.make_plan(basis, failed, options, execute_preparation=True)
    old_receipt = next((failed / "preparation/attempts/author").glob("*/receipt.json"))
    assert read(old_receipt)["status"] == "failed"
    for writer in study.runtime.writers(
        failed, "planning", dict(limits=study.limits()), "preserve-failed-source"
    ):
        study.runtime.logical_write(writer, 32 * 1024**2)
    snapshot = study.runtime.snapshot(failed)
    write_json(failed / "validation/failed-preparation-source.json", dict(source=snapshot))
    old_hashes = {
        p: digest(p)
        for p in (
            old_receipt,
            failed / "preparation/preparation-inputs.json",
            failed / "preparation/ledgers/all-writes.json",
            failed / "ledgers/all-writes.json",
            failed / "metadata-read-reservations.json",
        )
    }
    assert study.make_plan(basis, root, options, prior=failed) is None
    spec = read(root / "preparation/preparation-inputs.json")
    carry = spec["prior_preparation"]
    assert carry["attempts"] == 1 and carry["receipt"] == reference(old_receipt)
    assert spec["limits"]["aggregate_storage"] + carry["retained_bytes"] == 128 * 1024**2
    reads = read(root / "metadata-read-reservations.json")
    assert (
        sum(v for k, v in reads["attempts"].items() if k.startswith("prior-"))
        == read(failed / "metadata-read-reservations.json")["total"]
    )
    assert study.make_plan(basis, root, options, prior=failed, execute_preparation=True)
    _, plan, _ = study.load_plan(root)
    assert plan["prior_preparation"] == carry
    assert (
        plan["limits"]["aggregate_storage"] + carry["retained_bytes"] == study.limits()["aggregate_storage"]
    )
    value = study.prepared(root / "preparation", spec)
    claim = read(value["prior_successor_claim"]["manifest"])
    assert claim["successor"] == str(root.resolve())
    receipt = read(root / "preparation/attempts/author" / value["attempt"] / "receipt.json")
    assert receipt["charged_work"][0]["steps"] > carry["work"]["steps"]
    inventory = read(root / "preparation/ledgers/inventory-reads.json")
    assert inventory["attempts"]["prior-failed-author-and-diagnosis"] == carry["inventory_bytes"]
    before = read(root / "ledgers/all-writes.json")["written_bytes"]
    study.carry_main(root, carry)
    assert read(root / "ledgers/all-writes.json")["written_bytes"] == before
    with monkeypatch.context() as patch:
        patch.setattr(study, "prepared", lambda *args: None)
        with pytest.raises(BudgetStop, match="finite authoring retries"):
            study.prepare_inputs(basis, root, options, True, failed)
    with pytest.raises(ValueError, match="preserved latent-weight preparation failure"):
        study.make_plan(basis, root.parent / "forked-retry", options, prior=failed, execute_preparation=True)
    assert all(digest(p) == sha for p, sha in old_hashes.items())
    ledger = failed / "preparation/ledgers/all-writes.json"
    original = ledger.read_bytes()
    changed = read(ledger)
    changed["written_bytes"] += 1
    write_json(ledger, changed)
    try:
        with pytest.raises(ValueError, match="immutable preparation"):
            study.prepare_inputs(basis, root, options, False, failed)
    finally:
        ledger.write_bytes(original)
