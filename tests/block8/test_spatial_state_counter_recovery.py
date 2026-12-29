from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.commitment_study import Run
from ncm_lab.block8.spatial_state_counter_recovery import CAPS, SCHEMA, activate_audit, activate_study, amended_plan, load_overlay, migrate_ledgers, storage_admission
from ncm_lab.block8.spatial_state_plan import limits
from ncm_lab.block8.structured_eval.runtime import Phase, canonical, checked, read, reference, write
from ncm_lab.runtime.budget import BudgetStop


def fixture_registration(root):
    plan = dict(identity="software_fixture", limits=limits(), reserve_free_bytes=30000000000)
    old = {name: dict(per_attempt=400000000, aggregate=1600000000 if name == "state_observation_elements" else 800000000)
           for name in CAPS}
    plan["limits"]["extra"].update(old)
    plan_ref = write(root / "plan.json", plan)
    changes, migration = {}, {}
    for name, caps in CAPS.items():
        before = dict(caps=old[name], attempts=dict(failed=399970688), total=399970688)
        changes[name] = dict(previous=old[name], current=caps)
        migration[name] = dict(before=write(root / "observation-recovery" / (name + "-before.json"), before),
            after=write(root / "observation-recovery" / (name + "-after.json"), dict(before, caps=caps)))
        write(root / "ledgers" / (name + ".json"), before)
    overlay = dict(schema=SCHEMA, plan=plan_ref, model_source_sha256="a" * 64,
                   changes=changes, ledger_migration=migration, fixture_only=True)
    return plan, write(root / "observation-recovery/overlay.json", overlay)


def test_full_geometry_observation_caps_cover_fits_and_complete_inference():
    residual = torch.empty(1, 8, 384, device="cpu")
    bridge = torch.empty(1, 8, 4096, device="cpu")
    projection = torch.empty(384, 7, device="cpu")
    canvas = 4 * residual.numel() + bridge.numel()
    step = 8 * canvas + 3 * projection.numel()
    assert canvas == 45056 and step == 368512
    assert step * 1280 == 471695360 > 400000000
    budget = limits()["extra"]
    assert step * 1280 < budget["state_observation_elements"]["per_attempt"]
    assert (budget["evaluation_native_leases"]["per_attempt"] * canvas
            + 1280 * 3 * projection.numel() < budget["state_observation_elements"]["per_attempt"])
    maximum_updates = sum(budget[arm + "_updates"]["aggregate"] for arm in ("interpolation", "spatial"))
    assert (budget["state_projection_calls"]["aggregate"] * canvas
            + maximum_updates * 3 * projection.numel() < budget["state_observation_elements"]["aggregate"])
    for arm in ("interpolation", "spatial"):
        assert (budget[arm + "_state_projection_calls"]["aggregate"] * canvas
                + budget[arm + "_updates"]["aggregate"] * 3 * projection.numel()
                < budget[arm + "_state_observation_elements"]["aggregate"])


def test_counter_view_changes_only_the_registered_three_declarations(tmp_path):
    plan, ref = fixture_registration(tmp_path)
    original = deepcopy(plan)
    overlay = load_overlay(ref, reference(tmp_path / "plan.json"), "a" * 64)
    current = amended_plan(plan, overlay)
    assert plan == original
    current["limits"]["extra"].update({key: original["limits"]["extra"][key] for key in CAPS})
    assert current == original
    with pytest.raises(ValueError, match="original plan"):
        load_overlay(ref, reference(tmp_path / "plan.json"), "b" * 64)
    changed = deepcopy(overlay)
    changed["changes"]["state_observation_elements"]["current"]["aggregate"] += 1
    with pytest.raises(ValueError, match="finite ceiling"):
        amended_plan(plan, changed)


def test_migration_keeps_charges_and_real_counter_reservation_enforces_new_caps(tmp_path):
    plan, ref = fixture_registration(tmp_path)
    caps = dict(read_bytes=16 * 1024**2, write_bytes=8 * 1024**2,
                retained_bytes=8 * 1024**2, files=4096)
    policy = dict(attempts=1, per_attempt=caps, aggregate=caps, wall_seconds=60, stall_seconds=60)
    with Phase(tmp_path, "fixture_migration", canonical(ref), policy).open() as budget:
        first = migrate_ledgers(tmp_path, ref, budget)
        assert migrate_ledgers(tmp_path, ref, budget) == first
    current = amended_plan(plan, checked(ref))
    run = SimpleNamespace(plan=current, root=tmp_path, id="resumed", shared_sizes={},
        meter=SimpleNamespace(check=lambda: None), charge_logical=lambda size: None)
    for name in CAPS:
        Run.reserve(run, name, 45056)
        ledger = read(tmp_path / "ledgers" / (name + ".json"))
        assert ledger["attempts"]["failed"] == 399970688
        assert ledger["attempts"]["resumed"] == 45056
        assert ledger["total"] == 400015744
        with pytest.raises(BudgetStop, match="allowance exhausted"):
            Run.reserve(run, name, CAPS[name]["per_attempt"])


def test_migration_rejects_work_changed_after_the_closed_snapshot(tmp_path):
    _, ref = fixture_registration(tmp_path)
    name = next(iter(CAPS))
    path = tmp_path / "ledgers" / (name + ".json")
    value = read(path)
    value["attempts"]["failed"] += 1
    value["total"] += 1
    write(path, value, immutable=False)
    caps = dict(read_bytes=16 * 1024**2, write_bytes=8 * 1024**2,
                retained_bytes=8 * 1024**2, files=4096)
    policy = dict(attempts=1, per_attempt=caps, aggregate=caps, wall_seconds=60, stall_seconds=60)
    with Phase(tmp_path, "fixture_changed", canonical(ref), policy).open() as budget:
        with pytest.raises(ValueError, match="closed-owner snapshot"):
            migrate_ledgers(tmp_path, ref, budget)


def test_attempt_and_audit_adapters_bind_the_same_original_plan(tmp_path):
    plan, ref = fixture_registration(tmp_path)
    class Original:
        def __init__(self, output, name, value):
            self.plan = value
    study = SimpleNamespace(SpatialStateRun=Original)
    activate_study(study, ref, "a" * 64)
    run = study.SpatialStateRun(tmp_path, "train_interpolation", plan)
    assert run.plan == amended_plan(plan, checked(ref))
    with pytest.raises(ValueError, match="another experiment"):
        study.SpatialStateRun(tmp_path / "other", "train_interpolation", plan)
    for name, record in checked(ref)["ledger_migration"].items():
        write(tmp_path / "ledgers" / (name + ".json"), checked(record["after"]), immutable=False)
    captured = []
    def counters(output, budget, value, attempts, **kwargs):
        captured.append(value)
        return "verified"
    audit = SimpleNamespace(previous=SimpleNamespace(counters=counters))
    activate_audit(audit, ref, "a" * 64)
    assert audit.previous.counters(tmp_path, None, plan, {}) == "verified"
    assert captured == [run.plan]


def fixture_storage(root, overlay):
    original = write(root / "storage-baseline.json", dict(plan=overlay["plan"], free_floor=30000000000,
        incremental_limit=22000000000, outside_allowance=1000000000, free_bytes=52000000000))
    failed = write(root / "failed-checkpoint.json", dict(fixture_only=True))
    baseline = write(root / "observation-recovery/storage-baseline.json", dict(plan=overlay["plan"],
        original_baseline=original, preserved_failed_checkpoint=failed, preserved_failure_upper_bytes=9300000000,
        free_floor=20000000000, incremental_limit=22000000000, outside_allowance=1000000000,
        free_bytes=44000000000))
    overlay["storage"] = dict(baseline=baseline, original_baseline=original, failed_checkpoint=failed)
    return overlay


def test_recovery_storage_accounts_for_preserved_state_and_atomic_checkpoint_peak(tmp_path, monkeypatch):
    _, ref = fixture_registration(tmp_path)
    overlay = fixture_storage(tmp_path, checked(ref))
    monkeypatch.setattr("ncm_lab.block8.spatial_state_counter_recovery.shutil.disk_usage",
                        lambda _: SimpleNamespace(free=42000000000))
    actual = storage_admission(tmp_path, overlay, 17300000000)
    assert actual["incremental_occupied_bytes"] == 2000000000
    assert actual["preserved_failure_upper_bytes"] == 9300000000
    assert actual["free_bytes"] - actual["admitted_additional"] >= 20000000000


@pytest.mark.parametrize("free", [19000000000, 21000000000])
def test_recovery_storage_keeps_both_finite_disk_stops(tmp_path, monkeypatch, free):
    _, ref = fixture_registration(tmp_path)
    overlay = fixture_storage(tmp_path, checked(ref))
    monkeypatch.setattr("ncm_lab.block8.spatial_state_counter_recovery.shutil.disk_usage",
                        lambda _: SimpleNamespace(free=free))
    with pytest.raises(BudgetStop, match="recovery disk allowance"):
        storage_admission(tmp_path, overlay)


def test_operational_storage_activation_uses_its_registered_training_reserve(tmp_path, monkeypatch):
    from ncm_lab.block8 import interface_training, spatial_state_storage

    plan, ref = fixture_registration(tmp_path)
    overlay = fixture_storage(tmp_path, checked(ref))
    ref = write(tmp_path / "observation-recovery/storage-overlay.json", overlay)
    calls = []
    def admission(run, value, arm, *, staging_copies=2):
        calls.append((value, arm, staging_copies))
        return "admitted"
    monkeypatch.setattr(interface_training, "admission", admission)
    monkeypatch.setattr(spatial_state_storage, "admission", spatial_state_storage.admission)
    monkeypatch.setattr("ncm_lab.block8.spatial_state_counter_recovery.shutil.disk_usage",
                        lambda _: SimpleNamespace(free=42000000000))
    class Original:
        def __init__(self, output, name, value):
            self.plan = value
    study = SimpleNamespace(SpatialStateRun=Original)
    activate_study(study, ref, "a" * 64)
    assert study.admission(tmp_path, plan)["incremental_occupied_bytes"] == 2000000000
    assert interface_training.admission(SimpleNamespace(root=tmp_path), plan, "spatial") == "admitted"
    assert calls[0][0]["reserve_free_bytes"] == 20000000000
    assert plan["reserve_free_bytes"] == 30000000000
