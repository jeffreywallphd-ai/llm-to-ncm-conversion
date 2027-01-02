"""Software-only qualification of the explicit calibration instrumentation retry."""

from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from ncm_lab.block8 import predictive_state_calibration_recovery as recovery
from ncm_lab.block8.structured_eval.runtime import reference, write


@pytest.fixture
def binding_fixture(tmp_path, monkeypatch):
    root = tmp_path / "study"
    source_root = Path(recovery.__file__).resolve().parents[2]
    files = {name: reference(source_root / name)["sha256"] for name in recovery.ALLOWED_CHANGES}
    files["LICENSE"] = "d" * 64
    successor = dict(source_root=str(source_root), files=files, sha256="b" * 64)
    base_files = {name: "c" * 64 for name in files if name != recovery.ADAPTER}
    base_files["LICENSE"] = files["LICENSE"]
    base = dict(successor, sha256="a" * 64, files=base_files)
    executors = [write(root / "base.json", base), write(root / "instrumentation.json", successor)]
    plan = write(root / "plan.json", dict(schema="block8_predictive_state_study_v1", initial_executor=executors[0]))
    failure = write(root / "failed.json", dict(status="failed", name="calibrate", plan=plan,
        attempt="failed-calibration", result=dict(error=recovery.ERROR, traceback="placement_proof")))
    prerequisites = {name: write(root / ("results-" + name + ".json"), dict(software_fixture=True, name=name))
                     for name in ("teacher_cache", "teacher_witness")}
    binding = dict(schema=recovery.SCHEMA, status="qualified_for_single_stage_retry", stage="calibrate",
        run_root=str(root), plan=plan, optimizer_updates_in_failed_attempt=0,
        base_executor=executors[0], instrumentation_executor=executors[1],
        base_software_acceptance=write(root / "base-acceptance.json", dict(software_fixture=True)),
        instrumentation_software_acceptance=write(root / "instrumentation-acceptance.json", dict(software_fixture=True)),
        adapter_source=reference(source_root / recovery.ADAPTER), diagnostic_source=reference(source_root / recovery.DIAGNOSTIC),
        failed_attempt=failure, cached_prerequisites=prerequisites)
    monkeypatch.setattr(recovery, "verified_executor", lambda _root, ref: base if ref == executors[0] else successor)
    monkeypatch.setattr(recovery, "implementation_hash", lambda: base["sha256"])
    validations = []
    monkeypatch.setattr(recovery, "validate", lambda gate, source: validations.append((gate, source)))
    return root, binding, SimpleNamespace(charge=lambda **_amounts: None), validations


def test_binding_keeps_original_plan_and_both_qualified_sources(binding_fixture):
    root, binding, budget, validations = binding_fixture
    assert recovery.recovery_binding(root, write(root / "binding.json", binding), budget) == binding
    assert len(validations) == 2
    assert recovery.ADAPTER.removeprefix("ncm_lab/") not in validations[0][1]
    assert recovery.ADAPTER.removeprefix("ncm_lab/") in validations[1][1]
    assert all("LICENSE" not in source for _gate, source in validations)


@pytest.mark.parametrize("change", ["schema", "status", "stage", "run_root", "plan", "optimizer_updates_in_failed_attempt",
                                    "base_executor", "adapter_source", "diagnostic_source", "cached_prerequisites"])
def test_binding_rejects_changed_retry_owners_and_scope(binding_fixture, change):
    root, binding, budget, _ = binding_fixture
    changed = deepcopy(binding)
    changed[change] = {} if isinstance(changed[change], dict) else "different"
    with pytest.raises((ValueError, KeyError)):
        recovery.recovery_binding(root, write(root / "changed.json", changed), budget)


def test_binding_rejects_a_different_running_numerical_package(binding_fixture, monkeypatch):
    root, binding, budget, _ = binding_fixture
    monkeypatch.setattr(recovery, "implementation_hash", lambda: "b" * 64)
    with pytest.raises(ValueError, match="original sealed numerical package"):
        recovery.recovery_binding(root, write(root / "binding.json", binding), budget)


@pytest.mark.parametrize("field,value", [("status", "completed"), ("name", "train_trajctx"),
                                         ("result", dict(error="different", traceback="placement_proof"))])
def test_retry_requires_the_exact_preserved_failure(binding_fixture, field, value):
    root, binding, budget, _ = binding_fixture
    from ncm_lab.block8.structured_eval.runtime import checked
    failure = dict(checked(binding["failed_attempt"]), **{field: value})
    binding["failed_attempt"] = write(root / "other-failure.json", failure)
    with pytest.raises(ValueError, match="preserved placement instrumentation failure"):
        recovery.recovery_binding(root, write(root / "binding.json", binding), budget)


def test_retry_rejects_a_failed_owner_that_changed_optimizer_state(binding_fixture):
    root, binding, budget, _ = binding_fixture
    write(root / "ledgers/predictive_calibration_updates.json", dict(attempts={"failed-calibration": 1}, total=1))
    with pytest.raises(ValueError, match="optimizer update"):
        recovery.recovery_binding(root, write(root / "binding.json", binding), budget)


@pytest.mark.parametrize("name", ["teacher_cache", "teacher_witness"])
def test_completed_teacher_owners_cannot_be_replaced(binding_fixture, name):
    root, binding, budget, _ = binding_fixture
    binding["cached_prerequisites"][name] = write(root / (name + "-replacement.json"), dict(software_fixture=True))
    with pytest.raises(ValueError, match="retain their original owners"):
        recovery.recovery_binding(root, write(root / "binding.json", binding), budget)


@pytest.mark.parametrize("change", ["extra", "missing", "numerical"])
def test_source_delta_allows_only_the_complete_three_file_repair(change):
    base = dict(files={recovery.DIAGNOSTIC: "old", "ncm_lab/block8/runtime.py": "old", "model.py": "same"})
    successor = dict(files={recovery.DIAGNOSTIC: "new", "ncm_lab/block8/runtime.py": "new",
                            recovery.ADAPTER: "new", "model.py": "same"})
    assert recovery.source_delta(base, successor) == sorted(recovery.ALLOWED_CHANGES)
    if change == "extra":
        successor["files"]["other.py"] = "new"
    elif change == "missing":
        successor["files"][recovery.DIAGNOSTIC] = "old"
    else:
        successor["files"]["model.py"] = "changed"
    with pytest.raises(ValueError, match="exact qualified instrumentation-only"):
        recovery.source_delta(base, successor)


@pytest.mark.parametrize("fail", [False, True])
def test_instrumentation_is_scoped_stamped_and_restored(binding_fixture, monkeypatch, fail):
    from ncm_lab.block8 import predictive_state_calibration as calibration
    from ncm_lab.block8.predictive_state_study import PredictiveStateRun

    root, binding, _budget, _ = binding_fixture
    calls = []
    monkeypatch.setattr(PredictiveStateRun, "start", lambda run: calls.append(run.name))
    previous_start, previous_placement = PredictiveStateRun.start, calibration.placement_proof
    run = SimpleNamespace(name="calibrate", path=root, save=lambda path, value: calls.append((path, value)))
    ref = write(root / "binding.json", binding)
    with pytest.raises(RuntimeError) if fail else nullcontext():
        with recovery.placement_instrumentation(ref, binding):
            assert calibration.placement_proof is not previous_placement
            PredictiveStateRun.start(run)
            assert calls == ["calibrate", (root / "execution-adapter.json", ref)]
            run.name = "train_trajctx"
            with pytest.raises(ValueError, match="restricted to calibration"):
                PredictiveStateRun.start(run)
            if fail:
                raise RuntimeError("software fixture failure")
    assert PredictiveStateRun.start is previous_start
    assert calibration.placement_proof is previous_placement


def test_preview_has_no_model_work(tmp_path, capsys):
    assert recovery.main(["--output", str(tmp_path)]) == 0
    assert '"model_work": false' in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
