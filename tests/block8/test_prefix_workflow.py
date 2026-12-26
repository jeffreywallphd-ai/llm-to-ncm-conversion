"""Budget, resume, target ownership and analysis fixtures for the new workflow."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8 import prefix_study
from ncm_lab.block8.prefix_plan import ARMS, JOBS, PASS_COUNTS, SCOPES, WRITES, limits, preparation_receipts
from ncm_lab.block8.prefix_preparation import CAPS as PREPARATION_CAPS
from ncm_lab.block8.prefix_diagnostics import condition_record
from ncm_lab.block8.prefix_statistics import source_exchange
from ncm_lab.block8.prefix_storage import admission
from ncm_lab.block8.prefix_training import backbone_observation, verify_target_tensor
from ncm_lab.block8.prefix_work import UNITS, observed
from ncm_lab.block8.structured_eval.runtime import canonical, reference, write
from ncm_lab.embedded.prefix_scan import PrefixScan, specification
from ncm_lab.runtime.budget import BudgetStop


@pytest.mark.parametrize("arm", ARMS)
def test_normal_setup_accepts_large_prefix_corpus_before_model_loading(tmp_path, monkeypatch, arm):
    from ncm_lab.block8 import interface_training

    corpus = tmp_path / "corpus.json"
    corpus_ref = write(corpus, dict(records=[], payload="x" * (9 * 1024**2)))
    settings = write(tmp_path / "settings.json", {})
    plan = dict(prefix_scan={}, corpus=corpus_ref, inputs=dict(settings=settings), optimization={},
                seed=1, checkpoint=settings, original_dataset=settings)
    entered = []

    def model_entry(*_args):
        entered.append(True)
        raise RuntimeError("verified corpus reached model entry")

    monkeypatch.setattr(interface_training, "admission", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(interface_training, "warm_model", model_entry)
    monkeypatch.setattr(interface_training.torch, "manual_seed", lambda *_args: None)
    monkeypatch.setattr(interface_training.random, "seed", lambda *_args: None)
    run = SimpleNamespace(reserve=lambda *_args: None)
    with pytest.raises(RuntimeError, match="verified corpus"):
        interface_training.setup(run, plan, arm)
    assert entered == [True]
    legacy = {key: value for key, value in plan.items() if key != "prefix_scan"}
    with pytest.raises(ValueError, match="over-budget"):
        interface_training.setup(run, legacy, "joint_copy")
    oversized = tmp_path / "oversized.json"
    with oversized.open("wb") as stream:
        stream.truncate(16 * 1024**2 + 1)
    with pytest.raises(ValueError, match="over-budget"):
        interface_training.setup(run, dict(plan, corpus=dict(corpus_ref, manifest=str(oversized))), arm)
    with corpus.open("r+b") as stream:
        stream.seek(64)
        stream.write(b"y")
    with pytest.raises(ValueError, match="changed"):
        interface_training.setup(run, plan, arm)
    assert entered == [True]


def test_reader_recovery_allows_only_the_declared_operational_change(tmp_path, monkeypatch):
    names = ("ncm_lab/block8/interface_training.py", "ncm_lab/block8/prefix_study.py")
    old = ('def setup(arm, plan):\n    metadata_cap = (16 if arm in GOAL_ARMS else 8) * 1024**2\n    return 8\n',
           'def worker(root, plan):\n    return plan["initial_executor"]\n')
    new = (old[0].replace("arm in GOAL_ARMS", 'arm in GOAL_ARMS or "prefix_scan" in plan'),
           'import ast\ndef selected_executor(root, plan):\n    return plan["initial_executor"]\n'
           'def worker(root, plan):\n    return selected_executor(root, plan)\n')
    manifests = []
    for label, sources in (("before", old), ("after", new)):
        directory = tmp_path / label
        files = {}
        for name, source in zip(names, sources, strict=True):
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)
            files[name] = sha256(source.encode()).hexdigest()
        manifests.append(dict(source_root=str(directory), files=files))
    monkeypatch.setattr(prefix_study, "verified_executor", lambda _root, ref: manifests[ref])
    assert set(prefix_study._executor_changes(tmp_path, 0, 1)) == set(names)
    changed = tmp_path / "after" / names[0]
    for damaged in (new[0].replace("else 8", "else 32"), new[0].replace("return 8", "return 16")):
        changed.write_text(damaged)
        with pytest.raises(ValueError, match="bounded admission|optimization"):
            prefix_study._executor_changes(tmp_path, 0, 1)
    changed.write_text(new[0])
    for name in names:
        assert isinstance(prefix_study._operational_view(tmp_path / "after" / name, name), str)


def test_reader_recovery_requires_owned_zero_update_failure_and_completed_targets(tmp_path, monkeypatch):
    plan = dict(identity="a" * 64, initial_executor={"original": True})
    plan_ref = write(tmp_path / "plan.json", plan)
    assert prefix_study.selected_executor(tmp_path, plan) == plan["initial_executor"]
    target_ref = write(tmp_path / "results-targets.json", {"fixture": True})
    attempt = "20261226T030000Z-1234abcd"
    failed_path = tmp_path / "attempts/gate_local" / attempt / "receipt.json"
    failure = dict(status="failed", name="gate_local", plan=plan_ref, attempt=attempt,
                   charged_work=[dict(steps=0)],
                   result=dict(error="ValueError: changed or over-budget panel dependency"))
    failed_ref = write(failed_path, failure)
    executor = {"replacement": True}
    descriptor = dict(schema=prefix_study.SCHEMA + "_corpus_reader_recovery_v1", plan=plan_ref,
                      scientific_identity=plan["identity"], targets=target_ref, failed_gate=failed_ref,
                      executor=executor, changes={"fixture": True}, reason="bounded reader repair")
    descriptor_path = tmp_path / "corpus-reader-recovery.json"

    def publish(value):
        ref = write(descriptor_path, value, immutable=False)
        write(tmp_path / "executor-current.json", ref, immutable=False)

    monkeypatch.setattr(prefix_study, "publication", lambda *_args: {"completed": True})
    monkeypatch.setattr(prefix_study, "_executor_changes", lambda *_args: descriptor["changes"])
    publish(descriptor)
    assert prefix_study.selected_executor(tmp_path, plan) == executor
    for field, value in (("schema", "changed"), ("scientific_identity", "changed"), ("reason", " ")):
        publish(dict(descriptor, **{field: value}))
        with pytest.raises(ValueError, match="zero-update"):
            prefix_study.selected_executor(tmp_path, plan)
    bad_failure = write(failed_path, dict(failure, charged_work=[dict(steps=1)]), immutable=False)
    publish(dict(descriptor, failed_gate=bad_failure))
    with pytest.raises(ValueError, match="zero-update"):
        prefix_study.selected_executor(tmp_path, plan)


def test_complete_fixed_jobs_budgets_and_route_matching():
    assert sum(PASS_COUNTS.values()) == 8316
    assert JOBS.index("share_local") < JOBS.index("gate_prefix")
    assert all(JOBS.index("retire_train_" + arm) < JOBS.index("eval_" + arm + "_legacy") for arm in ARMS)
    assert set(SCOPES) == set(JOBS) and len(set(JOBS)) == len(JOBS)
    caps = limits()
    assert caps["aggregate_calls"] == 600000 and caps["aggregate_storage"] == 36000000000
    assert caps["aggregate_writes"] == 480 * 1024**3
    assert caps["extra"]["evaluation_calls"]["aggregate"] == 420000
    assert caps["extra"]["local_updates"]["aggregate"] == caps["extra"]["prefix_updates"]["aggregate"] == 960
    assert caps["extra"]["prefix_canvases"]["aggregate"] == 102000
    assert caps["extra"]["local_evaluation_prefix_canvases"]["aggregate"] == 40000
    assert sum(WRITES.values()) == caps["aggregate_writes"]
    a, b = specification("local"), specification("prefix")
    assert {key for key in a if a[key] != b[key]} == {"route"}


@pytest.mark.parametrize("completed", [0, 1, 8, len(JOBS)])
def test_resume_dispatches_only_the_verified_remaining_stage_suffix(monkeypatch, completed):
    calls = []

    def publication(root, job, plan, budget):
        calls.append(job)
        return {"closed": True} if JOBS.index(job) < completed else None

    monkeypatch.setattr(prefix_study, "publication", publication)
    assert prefix_study.remaining_jobs(Path("unused"), {}, None) == JOBS[completed:]
    assert calls == list(JOBS)


def test_resume_rejects_out_of_order_success(monkeypatch):
    monkeypatch.setattr(prefix_study, "publication", lambda _root, job, _plan, _budget:
                        {"closed": True} if job == JOBS[1] else None)
    with pytest.raises(ValueError, match="out-of-order"):
        prefix_study.remaining_jobs(Path("unused"), {}, None)


def test_preparation_retry_uses_the_successful_second_receipt_without_resetting_charges(tmp_path):
    data = write(tmp_path / "prepared.json", dict(fixture=True))
    first = dict(status="failed", prior_attempts=0, prior_used={key: 0 for key in PREPARATION_CAPS},
                 used={key: 1 for key in PREPARATION_CAPS})
    second = dict(status="completed", prior_attempts=1, prior_used=first["used"],
                  used={key: 2 for key in PREPARATION_CAPS}, result=data)
    write(tmp_path / "ledgers/sequence_preparation/attempt-01.json", first)
    successful = write(tmp_path / "ledgers/sequence_preparation/attempt-02.json", second)
    result = preparation_receipts(tmp_path, data)
    assert result["successful"] == successful and len(result["attempts"]) == 2
    assert result["total_used"] == {key: 3 for key in PREPARATION_CAPS}


@pytest.mark.parametrize("corruption", ["body", "contract", "wrapper"])
def test_diagnostic_resume_checks_the_full_committed_body(tmp_path, corruption):
    body = dict(contract="frozen", record_id="software-fixture", predictions=list(range(8)))
    wrapper = dict(contract="frozen", body=body, sha256=canonical(body))
    if corruption == "body":
        body["predictions"][0] = 99
    elif corruption == "contract":
        wrapper["contract"] = "other"
    else:
        wrapper.pop("sha256")
    ref = write(tmp_path / "condition.json", wrapper)
    with pytest.raises(ValueError, match="diagnostic"):
        condition_record(ref, contract="frozen")


def test_actual_stage_ledger_charges_native_anchor_backward_and_each_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(prefix_study, "disk_admission", lambda *_args: {})
    plan = dict(identity="software-fixture", limits=limits(), write_scopes=SCOPES, scope_write_limits=WRITES)
    write(tmp_path / "plan.json", plan)
    run = prefix_study.PrefixRun(tmp_path, "train_local", plan)
    try:
        run.start()
        run.charge(source=50, answer=3, canvas=8, steps=1)
        run.charge(source=44, answer=3, steps=1)
        run.charge(steps=1)
        for key, count in dict(fit_native_calls=1, fit_anchor_calls=1, fit_backward_calls=1,
                               fit_source_positions=94, fit_canvas_positions=8,
                               local_charged_steps=3, charged_answer_canvas=14).items():
            value = json.loads((tmp_path / "ledgers" / (key + ".json")).read_text())
            assert value["total"] == count
    finally:
        for meter in run.meters:
            meter.close()


def test_prefix_forward_reserves_work_before_allocation_and_restores_observer():
    module = PrefixScan(16, specification("prefix"))
    used = Counter()
    run = SimpleNamespace(reserve=lambda key, count: used.update({key: count}))
    model = SimpleNamespace(prefix_scan=module)
    with observed(model, run) as actual:
        module(torch.zeros(2, 8, 16)).sum().backward()
    assert actual == {key: 2 * unit for key, unit in UNITS.items()}
    assert used["prefix_backward_matmul_terms"] == 6 * UNITS["matmul_terms"]
    assert module._work.get() is None
    try:
        with observed(model, run):
            raise RuntimeError("injected")
    except RuntimeError:
        pass
    assert module._work.get() is None


@pytest.mark.parametrize("replay", [False, True])
def test_original_layer_observation_counts_bounds_and_exception_cleanup(replay):
    layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(36)])
    context = SimpleNamespace(model=SimpleNamespace(backbone=SimpleNamespace(model=SimpleNamespace(layers=layers)),
                                                   architecture=SimpleNamespace(activation_checkpointing=replay)))
    reserved = Counter()
    run = SimpleNamespace(reserve=lambda key, count: reserved.update({key: count}))
    with backbone_observation(run, context) as counts:
        for phase, count in (("forward", 16), ("backward", 16 if replay else 0)):
            context.prefix_execution_phase = phase
            for _ in range(count):
                for layer in layers:
                    layer(torch.zeros(1))
    assert counts == dict(forward=[16] * 36, backward=[16 if replay else 0] * 36)
    assert reserved["training_original_backward_replay_layers"] == 576 * replay
    assert not hasattr(context, "prefix_execution_phase")
    with pytest.raises(ValueError, match="exceeded"):
        with backbone_observation(run, context):
            for _ in range(17):
                layers[0](torch.zeros(1))
    assert not hasattr(context, "prefix_execution_phase")
    assert all(not layer._forward_pre_hooks for layer in layers)


@pytest.mark.parametrize("dtype,requires_grad,owner,valid", [
    (torch.float32, False, True, True), (torch.float64, False, True, False),
    (torch.float32, True, True, False), (torch.float32, False, False, False),
])
def test_frozen_target_owner_dtype_and_actual_tensor_shape(tmp_path, dtype, requires_grad, owner, valid):
    row = dict(id="fixture", answer_ids=[1, 2])
    plan = dict(codec={"fixture": "codec"}, teacher={"fixture": "teacher"})
    source = dict(schema="fixture_source")
    tensor = tmp_path / "fine.pt"
    torch.save(dict(fine=torch.zeros(2, 384, dtype=dtype, requires_grad=requires_grad)), tensor)
    target = dict(tensor=reference(tensor), positions=2, teacher_frozen=True, codec_frozen=True,
                  contract=canonical([source, row, plan["codec"], plan["teacher"]]) if owner else "wrong")
    ref = write(tmp_path / "target.json", target)
    if valid:
        assert verify_target_tensor(ref, row, plan, source).shape == (2, 384)
    else:
        with pytest.raises(ValueError, match="invalid frozen tensor"):
            verify_target_tensor(ref, row, plan, source)


@pytest.mark.parametrize("free,additional,allowed", [
    (100000000000, 24700000000, True), (80000000000, 24700000000, False),
    (31000000000, 2000000000, False), (64000000000, 1, False),
])
def test_incremental_envelope_and_free_floor_admit_atomic_peak(tmp_path, monkeypatch, free, additional, allowed):
    plan = dict(fixture=True)
    plan_ref = write(tmp_path / "plan.json", plan)
    write(tmp_path / "storage-baseline.json", dict(plan=plan_ref, free_floor=30000000000, free_bytes=100000000000))
    monkeypatch.setattr("ncm_lab.block8.prefix_storage.shutil.disk_usage", lambda _path: SimpleNamespace(free=free))
    if allowed:
        assert admission(tmp_path, plan, additional)["admitted_additional"] == additional
    else:
        with pytest.raises(BudgetStop, match="envelope|reserve"):
            admission(tmp_path, plan, additional)


def test_source_exchange_uses_signed_whole_family_effects_and_unchanged_receivers():
    families, cases, records = [], [], []
    for bank in ("sort", "move"):
        for edit in ("changed", "stable"):
            for index in range(32):
                root = f"{bank}-{edit}-{index}"
                ids = [root + "-a", root + "-b"]
                family = dict(id=root, bank=bank, edit=edit, members=ids)
                families.append(family)
                truths = [[1, 2, 3, 4, 5, 6, 7, 8, 99],
                          [1, 2, 3, 4, 5, 6, 20, 21 if edit == "changed" else 8, 99]]
                for member, key in enumerate(ids):
                    truth, donor = truths[member], truths[1 - member]
                    cases.append(dict(id=key, role="heldout_sequence", row=dict(answer_ids=truth)))
                    for condition in ("intact", "sham", "sibling", "magnitude", "local"):
                        logits = [0.] * 32
                        if condition == "sibling" and edit == "changed":
                            logits[donor[7]], logits[truth[7]] = 1., -1.
                        predictions = truth[:8].copy()
                        if condition == "local":
                            predictions[7] = 0
                        records.append(dict(record_id=key, condition=condition, predictions=predictions,
                                            alphabet=list(range(32)), slot_eight_alphabet_logits=logits))
    budget = SimpleNamespace(charge=lambda **_work: None)
    result = source_exchange(records, dict(cases=cases, families=families), budget)
    assert result["signed"]["positive"] == 64 and result["signed"]["mean"] == 2.
    assert result["unchanged_eighth_losses"] == 0
    assert result["intact_minus_local"]["net"] == 128
    assert result["intervention_gate"]
