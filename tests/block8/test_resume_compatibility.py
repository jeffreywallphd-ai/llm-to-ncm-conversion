from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from ncm_lab.block8 import runtime
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, write_json


PREDICTIVE_MODULES = ["predictive_state_analysis.py", "predictive_state_audit.py",
    "predictive_state_cache.py", "predictive_state_calibration.py", "predictive_state_comparison.py",
    "predictive_state_cpu.py", "predictive_state_data.py", "predictive_state_decisions.py",
    "predictive_state_diagnostics.py", "predictive_state_plan.py", "predictive_state_preparation.py",
    "predictive_state_qualification.py", "predictive_state_statistics.py", "predictive_state_storage.py",
    "predictive_state_study.py", "predictive_state_targets.py", "predictive_state_teacher.py",
    "predictive_state_training.py", "predictive_state_calibration_recovery.py"]


@pytest.mark.parametrize("producer", [runtime.PREDECESSOR_IMPLEMENTATION,
                                     runtime.DIAGNOSTIC_PARENT_IMPLEMENTATION,
                                     runtime.ABLATION_PARENT_IMPLEMENTATION,
                                     runtime.PILOT_PARENT_IMPLEMENTATION])
def test_resume_accepts_original_block8_config_and_records_current_executor(block8_fixture, producer):
    f = block8_fixture
    settings = deepcopy(f["settings"])
    settings.pop("identity")
    settings["implementation_sha256"] = producer
    settings["identity"] = canonical_hash(settings)
    prepared = run_workflow(
        settings, execute=True, prepare_only=True, experiment_dir=f["folder"] / "original settings",
        data_manifest=f["data"], evaluation_manifest=f["evaluation"],
    )
    assert prepared["status"] == "completed", prepared
    state = read(prepared["experiment"])
    before = digest(runtime.checked(state["settings"]))

    resumed = run_workflow(resume=prepared["experiment"], execute=True)
    assert resumed["status"] == "completed", resumed
    state = read(prepared["experiment"])
    receipt = read(runtime.checked(state["stages"]["generator"]["receipt"]))
    assert receipt["implementation_sha256"] == implementation_hash()
    assert receipt["producer_implementation_sha256"] == producer
    assert digest(runtime.checked(state["settings"])) == before
    resolved = read(runtime.checked(state["stages"]["generator"]["receipt"]).parent / "resolved_config.json")
    assert resolved["executor_sha256"] == implementation_hash()
    assert resolved["training"] == settings["training"]


@pytest.mark.parametrize("changed_name", ["workflow.py", "training.py"])
def test_compatibility_rejects_unknown_producer_and_unrelated_code_changes(block8_fixture, monkeypatch, changed_name):
    settings = deepcopy(block8_fixture["settings"])
    settings["implementation_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="implementation changed"):
        runtime.compatible_implementation(settings)
    settings["implementation_sha256"] = runtime.PREDECESSOR_IMPLEMENTATION
    original = runtime.digest
    monkeypatch.setattr(runtime, "digest", lambda path: "f" * 64 if path.name == changed_name else original(path))
    with pytest.raises(ValueError, match="implementation changed"):
        runtime.compatible_implementation(settings)


def test_resume_still_rejects_edited_sealed_configuration(block8_fixture):
    f = block8_fixture
    result = run_workflow(
        f["settings"], execute=True, prepare_only=True, experiment_dir=f["folder"] / "tampered",
        data_manifest=f["data"], evaluation_manifest=f["evaluation"],
    )
    state = read(result["experiment"])
    path = runtime.checked(state["settings"])
    settings = read(path)
    settings["training"]["steps"] += 1
    write_json(path, settings)
    with pytest.raises(ValueError, match="changed block8 dependency receipt"):
        runtime.verify_settings(state)


def test_compatibility_rejects_an_unregistered_successor(block8_fixture, monkeypatch):
    settings = deepcopy(block8_fixture["settings"])
    settings["implementation_sha256"] = runtime.PREDECESSOR_IMPLEMENTATION
    original = runtime.read

    def stale_transition(path):
        value = original(path)
        if path.name == "block8_resume_paths_v1.json":
            value["successor_implementation_sha256"] = "f" * 64
        return value

    monkeypatch.setattr(runtime, "read", stale_transition)
    with pytest.raises(ValueError, match="registered resume compatibility"):
        runtime.compatible_implementation(settings)


@pytest.mark.parametrize("module",["transfer.py","transfer_data.py","transfer_evaluation.py",
                                 "coverage_data.py","coverage_study.py","coverage_evaluation.py","coverage_training.py",
                                 "coverage_seed_study.py", "commitment_data.py", "commitment_preparation.py",
                                 "commitment_inference.py", "commitment_study.py", "commitment_evaluation.py",
                                 "commitment_statistics.py", "commitment_numerics.py",
                                 "coverage_scaling_data.py", "coverage_scaling_policy.py",
                                 "coverage_scaling_admission.py", "coverage_scaling_inference.py",
                                 "coverage_scaling_study.py", "coverage_scaling_evaluation.py",
                                 "objective_diagnostic.py", "objective_gradients.py",
                                 "latent_weight_data.py", "latent_weight_recovery.py",
                                 "latent_weight_evaluation.py", "latent_weight_study.py",
                                 "position_objective.py", "position_weight_study.py",
                                 "structured_eval/__init__.py", "structured_eval/acceptance.py",
                                 "structured_eval/acquisition.py", "structured_eval/cli.py",
                                 "structured_eval/data.py", "structured_eval/defaults.py",
                                 "structured_eval/execution.py", "structured_eval/fixtures.py",
                                 "structured_eval/planning.py", "structured_eval/preparation.py",
                                 "structured_eval/profiles.py", "structured_eval/runtime.py",
                                 "structured_eval/scoring.py", "structured_eval/serialization_data.py",
                                 "structured_eval/serialization_execution.py", "structured_eval/serialization_plan.py",
                                 "structured_eval/serialization_results.py",
                                 "interface_data.py", "interface_evaluation.py", "interface_plan.py",
                                 "interface_study.py", "interface_supervision.py", "interface_training.py",
                                 "maze_orientation_data.py", "maze_orientation_evaluation.py",
                                 "maze_orientation_plan.py", "maze_orientation_training.py",
                                 "goal_state_data.py", "goal_state_targets.py", "goal_state_loss.py",
                                 "goal_state_plan.py", "goal_state_training.py", "goal_state_evaluation.py",
                                 "goal_state_statistics.py", "goal_state_probe_data.py", "goal_state_diagnostics.py",
                                 "prefix_data.py", "prefix_preparation.py", "prefix_plan.py", "prefix_work.py",
                                 "prefix_training.py", "prefix_storage.py", "prefix_study.py", "prefix_evaluation.py",
                                 "prefix_diagnostics.py", "prefix_scoring.py", "prefix_statistics.py", "prefix_comparison.py",
                                 "short_goal_analysis.py", "short_goal_audit.py", "short_goal_audit_statistics.py",
                                 "short_goal_bootstrap.py", "short_goal_calibration.py", "short_goal_comparison.py",
                                 "short_goal_data.py", "short_goal_decisions.py", "short_goal_evaluation.py",
                                 "short_goal_graph.py", "short_goal_io.py", "short_goal_plan.py", "short_goal_preparation.py",
                                 "short_goal_qualification.py", "short_goal_replay.py", "short_goal_schedule.py",
                                 "short_goal_statistics.py", "short_goal_storage.py", "short_goal_study.py",
                                 "short_goal_targets.py", "short_goal_training.py", "short_goal_work.py",
                                 "spatial_state_analysis.py", "spatial_state_audit.py",
                                 "spatial_state_calibration.py", "spatial_state_comparison.py",
                                 "spatial_state_decisions.py", "spatial_state_diagnostics.py",
                                 "spatial_state_evaluation.py", "spatial_state_fit.py",
                                 "spatial_state_plan.py", "spatial_state_preparation.py",
                                 "spatial_state_qualification.py", "spatial_state_reference.py",
                                 "spatial_state_roster.py", "spatial_state_storage.py",
                                 "spatial_state_study.py", "spatial_state_training.py", "spatial_state_work.py",
                                 "slot_query_plan.py", "slot_query_qualification.py", "slot_query_work.py",
                                 "slot_query_preparation.py", "slot_query_evaluation.py", "slot_query_statistics.py",
                                 "slot_query_decisions.py", "slot_query_training.py", "slot_query_study.py",
                                 "slot_query_calibration.py", "slot_query_diagnostics.py", "slot_query_data.py",
                                 "slot_query_audit.py", "slot_query_comparison.py", "../embedded/slot_queries.py"]+PREDICTIVE_MODULES)
def test_separate_diagnostic_edits_still_require_registered_source(tmp_path,monkeypatch,module):
    package = Path(runtime.__file__).resolve().parents[1]
    copied = tmp_path/"src/ncm_lab"
    shutil.copytree(package,copied,ignore=shutil.ignore_patterns("__pycache__"))
    config = tmp_path/"configs/recovery/block8_resume_paths_v1.json"
    config.parent.mkdir(parents=True)
    shutil.copyfile(package.parents[1]/"configs/recovery/block8_resume_paths_v1.json",config)
    monkeypatch.setattr(runtime,"__file__",str(copied/"block8/runtime.py"))

    def copied_hash():
        return canonical_hash([(p.relative_to(copied).as_posix(),digest(p)) for p in sorted(copied.rglob("*.py"))])

    monkeypatch.setattr(runtime,"implementation_hash",copied_hash)
    settings = dict(implementation_sha256=runtime.PREDECESSOR_IMPLEMENTATION)
    assert runtime.compatible_implementation(settings) == copied_hash()
    path = copied/"block8"/module
    path.write_text(path.read_text()+"\n# Unregistered diagnostic edit.\n")
    with pytest.raises(ValueError,match="registered resume compatibility"):
        runtime.compatible_implementation(settings)
