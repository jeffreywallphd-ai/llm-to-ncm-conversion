"""Read-only completed-retirement and JSON wire-semantic regression fixtures."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from ncm_lab.block8.interface_retention import verify_retirement
from ncm_lab.block8.prefix_comparison import sidecar
from ncm_lab.block8.structured_eval.runtime import reference, write


def fixture(root, kind, arm):
    stage = kind+"_"+arm
    attempt = root/"attempts"/stage/"fixture-owner"
    folder = attempt/"checkpoints"/("version-"+"0"*32)
    plan_value = dict(fixture=True)
    if arm in ("trajavg", "trajctx"):
        plan_value.update(schema="block8_predictive_state_study_v1", predictive_state={},
            slot_queries=dict(models={name: dict(mode="late") for name in ("trajavg", "trajctx")}))
    plan = write(root/"plan.json", plan_value)
    checkpoint = write(folder/"manifest.json", dict(schema="native_recovery_v1",
        files={"shard-000000.pt": dict(bytes=3, sha256="0"*64)}))
    source = dict(attempt=attempt.name, **{("checkpoint" if kind == "gate" else "recovery"): checkpoint})
    if kind == "train":
        source.update(export=dict(fixture=True), export_verification=dict(verified=True), weights_sha256="f"*64)
    publication = write(root/("results-"+stage+".json"), dict(result=source))
    owner = write(attempt/"receipt.json", dict(status="completed", plan=plan, result=publication))
    witness = (write(root/("results-restore_"+arm+".json"), dict(exact_continuation=True)) if kind == "gate" else
               dict(export=source["export"], verification=source["export_verification"]))
    stages = {stage:source}
    if kind=="train" and arm in ("interpolation", "spatial", "slotlate", "slotearly", "trajavg", "trajctx"):
        reloaded = dict(normal_loader_verified=True,export=source["export"],weights_sha256=source["weights_sha256"])
        stages["reload_"+arm] = reloaded
        witness["normal_reload"] = write(root/("results-reload_"+arm+".json"),dict(result=reloaded))
    intent = dict(checkpoint=checkpoint, publication=publication, owner=owner, witness=witness,
                  verified_files=1, verified_bytes=3)
    write(folder/"retirement-verified.json", intent)
    completed = dict(intent, status="completed")
    retired = write(folder/"retirement-completed.json", completed)
    stages["retire_"+stage] = dict(retirement=retired)
    return folder, stages, completed


@pytest.mark.parametrize("kind", ["gate", "train"])
@pytest.mark.parametrize("arm", ["direct", "short_goal", "causal", "interpolation", "spatial", "slotlate", "slotearly", "trajavg", "trajctx"])
def test_completed_retirement_checks_original_filename_and_exact_proof(tmp_path, kind, arm):
    folder, stages, completed = fixture(tmp_path, kind, arm)
    before = {str(path): path.read_bytes() for path in tmp_path.rglob("*.json")}
    budget = SimpleNamespace(charge=lambda **work: None)
    verify_retirement(tmp_path, budget, stages, kind, arm)
    assert before == {str(path): path.read_bytes() for path in tmp_path.rglob("*.json")}
    original = deepcopy(stages)
    for key, value in (("status", "pending"), ("verified_bytes", 4), ("verified_files", 2),
                       ("witness", {}), ("checkpoint", {}), ("publication", {}), ("owner", {})):
        changed = dict(completed, **{key: value})
        ref = write(folder/"retirement-completed.json", changed, immutable=False)
        stages["retire_"+kind+"_"+arm]["retirement"] = ref
        with pytest.raises(ValueError, match="proof"):
            verify_retirement(tmp_path, budget, stages, kind, arm)
    write(folder/"retirement-completed.json", completed, immutable=False)
    stages = original
    for name in ("shard-000000.pt", "unexpected.pt"):
        path = folder/name
        path.write_bytes(b"x")
        with pytest.raises(ValueError, match="payload remains"):
            verify_retirement(tmp_path, budget, stages, kind, arm)
        path.unlink()
    verify_retirement(tmp_path, budget, stages, kind, arm)


@pytest.mark.parametrize("arm", ["interpolation", "spatial", "slotlate", "slotearly", "trajavg", "trajctx"])
def test_completed_training_retirement_requires_its_normal_reload(tmp_path, arm):
    _, stages, _ = fixture(tmp_path, "train", arm)
    budget = SimpleNamespace(charge=lambda **work: None)
    key = "reload_"+arm
    reloaded = stages.pop(key)
    with pytest.raises(ValueError, match="normal loader"):
        verify_retirement(tmp_path, budget, stages, "train", arm)
    for changed in (dict(reloaded, normal_loader_verified=False),
                    dict(reloaded, export=dict(different=True)),
                    dict(reloaded, weights_sha256="e"*64)):
        stages[key] = changed
        with pytest.raises(ValueError, match="normal loader"):
            verify_retirement(tmp_path, budget, stages, "train", arm)
    stages[key] = reloaded
    verify_retirement(tmp_path, budget, stages, "train", arm)


@pytest.mark.parametrize(("kind", "arm"), [("other", "slotearly"), ("train", "unregistered")])
def test_completed_retirement_rejects_unregistered_owners(tmp_path, kind, arm):
    with pytest.raises(ValueError, match="registered completed"):
        verify_retirement(tmp_path, SimpleNamespace(), {}, kind, arm)


def test_json_sidecar_recount_compares_wire_values_and_rejects_changed_counts(tmp_path):
    budget = SimpleNamespace(charge=lambda **work: None)
    budget.budget = budget
    run = SimpleNamespace(root=tmp_path, save=lambda path, value: write(path, value))
    value = dict(late_slot_language=(1, 2), nested=dict(ratio=(0, 0)))
    saved = sidecar(run, budget, "fixture", value)
    assert sidecar(run, budget, "fixture", value) == saved
    assert reference(saved["manifest"]) == saved
    with pytest.raises(ValueError, match="recount"):
        sidecar(run, budget, "fixture", dict(value, late_slot_language=(2, 2)))
    with pytest.raises(ValueError):
        sidecar(run, budget, "nonfinite", dict(value=float("nan")))
