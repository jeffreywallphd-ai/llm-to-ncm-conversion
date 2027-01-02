"""Finite attempts, immutable settings, persistent phase and write ledgers."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
import uuid
from ncm_lab.runtime.budget import Budget, Meter, BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference, root, write_json
from ncm_lab.stage1.io import WriteMeter

PREDECESSOR_IMPLEMENTATION = "63e53b8db3387868b828fba6ff72ce715939cb97cb4c5566827e4e0d5af36ef3"
PREDECESSOR_FILES = {
    "block8/runtime.py": "aab1e759c127534c71708330256fd7c3dc6b36a9a95bb96c29b3626630322c16",
    "block8/targets.py": "f9509a9fecc367c5d82950102e62b9cb191dcbad90512f4b7d6be55ec8ba8be9",
    "teacher/model.py": "5119fc2108d609bb2f7bf7976cb31cb48cb45cbd2809017265533030a13e04e9",
}
DIAGNOSTIC_PARENT_IMPLEMENTATION = "32632b1fabb2cfaf5d9951b46d5f6c2176bcf8c53490e7b4b805aefb251f97c7"
DIAGNOSTIC_PARENT_RUNTIME = "009e9bdcfd36fc07b9aa5edba63506481ab452a6cb5b3afe944435269e0f2a4b"
ABLATION_PARENT_IMPLEMENTATION = "dd336c17990c1c5febabac8be5c27eebc13c776bb18fc5a2dab3b446db14e923"
ABLATION_PARENT_RUNTIME = "8fa948fda43a118432bbace0de894d62bcebaba52f324095ac01a871f702cb39"
PILOT_PARENT_IMPLEMENTATION = "900a3f922503df100d51c467b81f6f8d54b17f830b9c621012334674d1e16ddc"
PILOT_PARENT_RUNTIME = "16ad30c5564e4440a091b8edbf2203f72dc9c5de28f625be252d37877a31b168"
PILOT_ADDITIONS = {"block8/pilot.py", "block8/pilot_data.py", "block8/pilot_eval.py", "block8/opd.py", "block8/opd_data.py", "block8/opd_training.py", "block8/panel_evaluation.py", "block8/panel_statistics.py", "block8/commitment.py", "block8/mechanism.py", "block8/mechanism_math.py", "block8/commitment_probe.py", "block8/probe_quality.py", "block8/curriculum.py", "block8/curriculum_data.py", "block8/curriculum_training.py", "block8/transfer.py", "block8/transfer_data.py", "block8/transfer_evaluation.py", "block8/long8.py", "block8/long8_training.py", "block8/coverage_data.py", "block8/coverage_study.py", "block8/coverage_evaluation.py", "block8/coverage_training.py", "block8/coverage_seed_study.py"}
PILOT_ADDITIONS |= {"block8/commitment_data.py", "block8/commitment_preparation.py", "block8/commitment_inference.py"}
PILOT_ADDITIONS |= {"block8/commitment_statistics.py", "block8/commitment_evaluation.py", "block8/commitment_study.py"}
PILOT_ADDITIONS |= {"block8/commitment_numerics.py"}
PILOT_ADDITIONS |= {"block8/coverage_scaling_data.py", "block8/coverage_scaling_policy.py"}
PILOT_ADDITIONS |= {"block8/coverage_scaling_admission.py", "block8/coverage_scaling_inference.py",
                    "block8/coverage_scaling_study.py", "block8/coverage_scaling_evaluation.py"}
PILOT_ADDITIONS |= {"block8/objective_diagnostic.py", "block8/objective_gradients.py"}
PILOT_ADDITIONS |= {"block8/latent_weight_data.py", "block8/latent_weight_recovery.py",
                    "block8/latent_weight_evaluation.py", "block8/latent_weight_study.py"}
PILOT_ADDITIONS |= {"block8/position_objective.py", "block8/position_weight_study.py",
                    "block8/structured_eval/__init__.py", "block8/structured_eval/acceptance.py",
                    "block8/structured_eval/acquisition.py", "block8/structured_eval/cli.py",
                    "block8/structured_eval/data.py", "block8/structured_eval/defaults.py",
                    "block8/structured_eval/execution.py", "block8/structured_eval/fixtures.py",
                    "block8/structured_eval/planning.py", "block8/structured_eval/preparation.py",
                    "block8/structured_eval/profiles.py", "block8/structured_eval/runtime.py",
                    "block8/structured_eval/scoring.py"}
PILOT_ADDITIONS |= {"runtime/memory_guard.py"}
PILOT_ADDITIONS |= {"block8/structured_eval/serialization_data.py",
                    "block8/structured_eval/serialization_execution.py",
                    "block8/structured_eval/serialization_plan.py",
                    "block8/structured_eval/serialization_results.py"}
PILOT_ADDITIONS |= {"block8/interface_data.py", "block8/interface_evaluation.py", "block8/interface_plan.py",
                    "block8/interface_study.py", "block8/interface_supervision.py", "block8/interface_training.py"}
PILOT_ADDITIONS |= {"block8/interface_retention.py", "block8/ordinary_evaluation.py",
                    "block8/ordinary_plan.py", "block8/ordinary_supervision.py"}
PILOT_ADDITIONS |= {"block8/concentration_data.py", "block8/concentration_evaluation.py",
                    "block8/concentration_plan.py", "block8/interface_recovery.py"}
PILOT_ADDITIONS |= {"block8/constraint_data.py", "block8/constraint_evaluation.py",
                    "block8/constraint_loss.py", "block8/constraint_plan.py"}
PILOT_ADDITIONS |= {"block8/maze_orientation_data.py", "block8/maze_orientation_evaluation.py",
                    "block8/maze_orientation_plan.py", "block8/maze_orientation_training.py"}
PILOT_ADDITIONS |= {"block8/goal_state_data.py", "block8/goal_state_targets.py", "block8/goal_state_loss.py",
                    "block8/goal_state_plan.py", "block8/goal_state_training.py", "block8/goal_state_evaluation.py",
                    "block8/goal_state_statistics.py", "block8/goal_state_probe_data.py", "block8/goal_state_diagnostics.py"}
PILOT_ADDITIONS |= {"block8/spatial_input_serialization.py", "block8/spatial_input_data.py",
                    "block8/spatial_input_switches.py", "block8/spatial_input_plan.py",
                    "block8/spatial_input_training.py", "block8/spatial_input_evaluation.py",
                    "block8/spatial_input_statistics.py", "block8/spatial_input_gates.py",
                    "block8/spatial_input_comparison.py", "block8/spatial_input_study.py"}
PILOT_ADDITIONS |= {"embedded/relation_input.py", "embedded/relations.py", "block8/relation_data.py",
                    "block8/relation_loss.py", "block8/relation_work.py", "block8/relation_preparation.py",
                    "block8/relation_plan.py", "block8/relation_training.py", "block8/relation_evaluation.py",
                    "block8/relation_diagnostics.py", "block8/relation_comparison.py", "block8/relation_study.py"}
PILOT_ADDITIONS |= {"embedded/prefix_scan.py", "block8/prefix_data.py", "block8/prefix_preparation.py",
                    "block8/prefix_plan.py", "block8/prefix_work.py", "block8/prefix_training.py",
                    "block8/prefix_storage.py", "block8/prefix_study.py", "block8/prefix_evaluation.py",
                    "block8/prefix_diagnostics.py", "block8/prefix_scoring.py", "block8/prefix_statistics.py",
                    "block8/prefix_comparison.py"}
PILOT_ADDITIONS |= {"embedded/early_separation.py", "block8/separation_calibration.py",
                    "block8/separation_comparison.py", "block8/separation_diagnostics.py",
                    "block8/separation_evaluation.py", "block8/separation_geometry.py",
                    "block8/separation_plan.py", "block8/separation_statistics.py",
                    "block8/separation_storage.py", "block8/separation_study.py",
                    "block8/separation_training.py", "block8/separation_work.py"}
PILOT_ADDITIONS |= {"block8/short_goal_analysis.py", "block8/short_goal_audit.py",
                    "block8/short_goal_audit_statistics.py", "block8/short_goal_bootstrap.py",
                    "block8/short_goal_calibration.py", "block8/short_goal_comparison.py",
                    "block8/short_goal_data.py", "block8/short_goal_decisions.py",
                    "block8/short_goal_evaluation.py", "block8/short_goal_graph.py",
                    "block8/short_goal_io.py", "block8/short_goal_plan.py",
                    "block8/short_goal_preparation.py", "block8/short_goal_qualification.py",
                    "block8/short_goal_replay.py", "block8/short_goal_schedule.py",
                    "block8/short_goal_statistics.py", "block8/short_goal_storage.py",
                    "block8/short_goal_study.py", "block8/short_goal_targets.py",
                    "block8/short_goal_training.py", "block8/short_goal_work.py"}
PILOT_ADDITIONS |= {"embedded/spatial_state.py", "training/closed_shards.py",
                    "block8/spatial_state_counter_recovery.py",
                    "block8/spatial_state_analysis.py", "block8/spatial_state_audit.py",
                    "block8/spatial_state_calibration.py", "block8/spatial_state_comparison.py",
                    "block8/spatial_state_decisions.py", "block8/spatial_state_diagnostics.py",
                    "block8/spatial_state_evaluation.py", "block8/spatial_state_fit.py",
                    "block8/spatial_state_plan.py", "block8/spatial_state_preparation.py",
                    "block8/spatial_state_qualification.py", "block8/spatial_state_reference.py",
                    "block8/spatial_state_roster.py", "block8/spatial_state_storage.py",
                    "block8/spatial_state_study.py", "block8/spatial_state_training.py",
                    "block8/spatial_state_work.py"}
PILOT_ADDITIONS |= {"embedded/slot_queries.py", "block8/slot_query_plan.py",
                    "block8/slot_query_qualification.py", "block8/slot_query_work.py",
                    "block8/slot_query_preparation.py", "block8/slot_query_evaluation.py",
                    "block8/slot_query_statistics.py", "block8/slot_query_decisions.py",
                    "block8/slot_query_training.py", "block8/slot_query_study.py",
                    "block8/slot_query_calibration.py", "block8/slot_query_diagnostics.py",
                    "block8/slot_query_data.py", "block8/slot_query_audit.py", "block8/slot_query_comparison.py"}
PILOT_ADDITIONS |= {"block8/predictive_state_analysis.py", "block8/predictive_state_audit.py",
                    "block8/predictive_state_cache.py", "block8/predictive_state_calibration.py",
                    "block8/predictive_state_comparison.py", "block8/predictive_state_cpu.py",
                    "block8/predictive_state_data.py", "block8/predictive_state_decisions.py",
                    "block8/predictive_state_diagnostics.py", "block8/predictive_state_plan.py",
                    "block8/predictive_state_preparation.py", "block8/predictive_state_qualification.py",
                    "block8/predictive_state_statistics.py", "block8/predictive_state_storage.py",
                    "block8/predictive_state_study.py", "block8/predictive_state_targets.py",
                    "block8/predictive_state_teacher.py", "block8/predictive_state_training.py"}
PILOT_ADDITIONS |= {"block8/predictive_state_calibration_recovery.py"}
RELATION_PREDECESSOR_FILES = {
    "config/architecture.py": "a9ed4ecf9ed267507f5b93bfbcbc465284f4273d48e2f97b7193d2c0cc4db4e6",
    "embedded/model.py": "c7b34452b888cac35556fd68d912e6ec6889aa720814db2c2db8acae8dcc4274",
    "inference/export.py": "ff1565ff232ad5195b703de89415dfb9ac9c349eb3063427265229bb31747d66",
    "teacher/model.py": "37b6abdfd3cc1b81115ba094375fc11b3ac4682a8dfcc126852bfb03f7d17759",
    "training/optimizer.py": "54105d1696b722b65a4ed5f120216d32736418f218ccd6274d4016ba4998ff03",
    "training/checkpoints.py": "5682fd320e4b8e2be346d76c1162fdf1f6899bde4e9464a14ba571b1ecf8a8fb",
}
ORIGINAL_BLOCK8_TRAINING = "a750417c64e3ea89fd44aa7d710fbf1a19a3a69c66dd9e68a515d0a8af0d86fe"
CONSTRAINT_BLOCK8_TRAINING = "e9981828fc9a22874f7c59ff5ddf32c89baded17a5d4e19250a692aaa6c2818a"


def checked(ref):
    path = Path(ref["manifest"])
    if ref.get("schema") != "native_reference_v1" or digest(path) != ref["sha256"]:
        raise ValueError("changed block8 dependency receipt")
    return path


def experiment_directory(path=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    return Path(path or root() / "runs/hierarchical_block8" / stamp).resolve()


class Attempt:
    def __init__(self, experiment, action, settings, *, stop_requested=None, executor_sha256=None):
        self.experiment, self.action, self.settings = Path(experiment), action, settings
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:10]
        self.path = self.experiment / "attempts" / action / self.id
        self.path.mkdir(parents=True)
        budget = {
            **settings["stage_budgets"].get(action, settings["budget"]),
            "phase_id": "block8-" + settings["identity"][:24] + "-" + action,
        }
        self.value = {**settings, "stage": "block8_" + action, "budget": budget}
        if executor_sha256 is None and implementation_hash() != settings["implementation_sha256"]:
            executor_sha256 = compatible_implementation(settings)
        if executor_sha256 is not None:
            self.value["executor_sha256"] = executor_sha256
        write_json(self.path / "resolved_config.json", self.value, exclusive=True)
        self.meter = Meter(Budget(**budget), self.path, self.experiment / "ledgers")
        if stop_requested is not None:
            check = self.meter.check

            def check_with_watchdog():
                if stop_requested():
                    seconds = settings["resources"]["max_stall_seconds"]
                    raise BudgetStop(f"Block8 watchdog detected no progress for {seconds} seconds")
                check()

            self.meter.check = check_with_watchdog
        disk_check = self.meter.check_disk

        def check_disk(additional=0):
            disk_check(additional)
            if shutil.disk_usage(self.path).free < settings["resources"]["reserve_free_bytes"] + additional:
                raise BudgetStop("block8 free-disk reserve exhausted")

        self.meter.check_disk = check_disk
        self.meter.write_meter = WriteMeter(
            dict(
                ledger=str(self.experiment / "ledgers" / (action + "-writes.json")),
                max_run_bytes=settings["resources"]["max_write_bytes"],
                max_phase_bytes=settings["resources"]["max_phase_write_bytes"],
            ),
            self.id,
        )
        self.started = time.perf_counter()

    def publish(self, path):
        pass  # The controller seals handoffs only after a completed attempt.

    def close(self, status, result):
        self.meter.close()
        value = dict(
            schema="block8_attempt_v1",
            action=self.action,
            status=status,
            result=result,
            elapsed_seconds=time.perf_counter() - self.started,
            charged_work=self.meter.used,
            wall_policy=self.meter.wall_report(),
            implementation_sha256=self.value.get("executor_sha256", self.settings["implementation_sha256"]),
            resolved_config_sha256=digest(self.path / "resolved_config.json"),
            origin="software_fixture" if self.settings["model"].get("fixture") else "real_model",
            research_claims=[],
        )
        if "executor_sha256" in self.value:
            value["producer_implementation_sha256"] = self.settings["implementation_sha256"]
        write_json(self.path / "receipt.json", value, exclusive=True)
        return reference(self.path / "receipt.json")


def charge_write(run, size):
    if hasattr(run, "charge_logical"):
        return run.charge_logical(size)
    # Conservative logical SQLite/page/journal charges survive failures and pruning.
    path = run.path / "logical-write-charge"
    writer = run.meter.write_meter
    with writer.transaction() as state:
        own = state["attempts"].get(run.id, 0)
        active = sum(v["bytes"] for v in state["reservations"].values())
        if (
            own + size > writer.settings["max_run_bytes"]
            or state["written_bytes"] + active + size > writer.settings["max_phase_bytes"]
        ):
            raise BudgetStop("block8 cumulative logical writes exhausted")
        state["attempts"][run.id] = own + size
        state["written_bytes"] += size
        state["logical_scope"] = (
            "conservative source/index logical bytes plus page allowance; not physical device wear"
        )
        state["last_logical_path"] = str(path)


def admission(run, settings, *, training, kind="generator", data=None):
    """Inventory the actual hierarchy/codec/frozen models; never sum Spark pools."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from ncm_lab.embedded.model import EmbeddedGenerator
    from ncm_lab.codec.model import ContinuousCodec
    from ncm_lab.block8.config import Architecture
    from ncm_lab.runtime.doctor import doctor, memory_capacity

    checked(settings["model_asset_policy"])
    config = (
        settings["model"]["config"]
        if settings["model"].get("fixture")
        else dict(
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            tie_word_embeddings=False,
        )
    )
    with torch.device("meta"):
        backbone = Qwen3ForCausalLM(Qwen3Config(**config))
        original = sum(p.numel() for p in backbone.parameters())
        head = backbone.lm_head.weight.numel()
        codec = ContinuousCodec(backbone.config.hidden_size, Architecture(**settings["architecture"]))
        codec_params = sum(p.numel() for p in codec.parameters())
        generator = EmbeddedGenerator(backbone, Architecture(**settings["architecture"]))
        generator_params = sum(p.numel() for p in generator.parameters())
    item = 2 if settings["dtype"] == "bfloat16" else 4
    teacher_item = 2 if settings["features"]["teacher_dtype"] == "bfloat16" else 4
    if kind == "codec":
        params, weights = codec_params, codec_params * 4 + head * 4
        trained = codec_params if training else 0
        parameter_item = 4
        checkpoint_weights = codec_params * 4
    elif kind in {"teacher", "targets"}:
        params, weights = original, original * teacher_item + (codec_params * 4 if kind == "targets" else 0)
        trained = 0
        parameter_item = teacher_item
        checkpoint_weights = weights
    else:
        params, weights = generator_params, generator_params * item
        trained = generator_params if training else 0
        parameter_item = item
        checkpoint_weights = weights
    minimum = weights + trained * (parameter_item + 8) + settings["resources"]["activation_reserve_bytes"]
    recovery = trained * (parameter_item + 8) if trained else checkpoint_weights
    disk = 3 * recovery + 3 * checkpoint_weights if training else checkpoint_weights
    if kind == "teacher":
        positions = (
            settings["features"]["target_train_positions"]
            + settings["data"]["max_answer_tokens"]
            - 1
            + settings["features"]["max_dev_parents"] * settings["data"]["max_answer_tokens"]
        )
        disk = positions * backbone.config.hidden_size * teacher_item + settings["data"]["max_parents"] * 8192
    if kind == "targets" and data is not None:
        positions = sum(data.manifest["unique_answer_positions"].get(k, 0) for k in ("train", "dev"))
        disk = (
            positions * settings["architecture"]["latent_width"] * 4 + settings["data"]["max_parents"] * 8192
        )
    info = doctor(settings["hardware_profile"])
    assessment = memory_capacity(info, settings["device"], settings["hardware_profile"])
    blockers = []
    if settings["device"] == "cuda" and not info["cuda_detected"]:
        blockers.append("CUDA unavailable")
    if assessment["effective_capacity_bytes"] is None or minimum > assessment["effective_capacity_bytes"]:
        blockers.append(
            "declared weights/gradients/FP32 moments and activation reserve exceed known capacity"
        )
    if disk > run.meter.budget.max_storage_bytes:
        blockers.append("stage cache/checkpoint staging exceeds retained storage allowance")
    if shutil.disk_usage(run.path).free < disk + settings["resources"]["reserve_free_bytes"]:
        blockers.append("insufficient cache/checkpoint staging and free-disk reserve")
    value = dict(
        schema="hierarchical_block8_admission_v1",
        kind=kind,
        parameters=params,
        parameter_inventory=dict(
            original=original, generator=generator_params, codec=codec_params, frozen_head=head
        ),
        weights_bytes=weights,
        minimum_declared_memory_bytes=minimum,
        checkpoint_or_cache_staging_bytes=disk,
        memory_capacity=assessment,
        blockers=blockers,
        scope="meta inventory and declared reserves; actual full-8B activation/kernel/recovery peaks unmeasured",
    )
    write_json(run.path / "admission.json", value, exclusive=True)
    if blockers:
        raise ValueError("hierarchical block8 admission blocked: " + "; ".join(blockers))
    return value


def plan(settings):
    return dict(
        status="planned",
        schema="hierarchical_block8_plan_v1",
        configuration_identity=settings["identity"],
        architecture=settings["architecture"],
        data=settings["data"],
        training=settings["training"],
        decoding=settings["decoding"],
        resources=settings["resources"],
        budget=settings["budget"],
        stage_budgets=settings["stage_budgets"],
        source_work_budget=settings["source_work_budget"],
        preparation_work_budget=settings["preparation_work_budget"],
        source=settings["source"],
        model=settings["model"],
        stages=[
            "source (unless explicit sealed data supplied)",
            "prepare",
            "teacher",
            "codec",
            "targets",
            "generator",
            "evaluate",
        ],
        codec=settings["codec"],
        features=settings["features"],
        block_contract=settings["block_contract"],
        research_work_started=False,
        downloads_started=False,
        model_allocated=False,
        target_policy="released references; teacher-generated targets require an explicit sealed input artifact",
        limitations=[
            "prototype training horizon is not a validated adaptation recipe",
            "8B Spark feasibility, quality and speed require separate measurements",
        ],
    )


def seal_settings(folder, settings):
    write_json(Path(folder) / "resolved_config.json", settings, exclusive=True)
    return dict(
        schema="hierarchical_block8_experiment_v1",
        settings=reference(Path(folder) / "resolved_config.json"),
        configuration_identity=settings["identity"],
        status="created",
        stages={},
        attempts={},
        recoveries={"codec": None, "generator": None},
    )


def read_settings(state):
    if state.get("schema") != "hierarchical_block8_experiment_v1":
        raise ValueError("custom baseline experiments cannot resume as hierarchical block8")
    settings = read(checked(state["settings"]))
    identity = settings.pop("identity")
    if canonical_hash(settings) != identity or identity != state["configuration_identity"]:
        raise ValueError("block8 resolved configuration identity changed")
    settings["identity"] = identity
    return settings


def compatible_implementation(settings):
    current = implementation_hash()
    if current == settings["implementation_sha256"]:
        return current
    package = Path(__file__).resolve().parents[1]
    producer = settings["implementation_sha256"]
    if producer == PREDECESSOR_IMPLEMENTATION:
        replacements = PREDECESSOR_FILES
        omitted = {"block8/cache_recovery.py", "block8/inference_experiment.py", "block8/hierarchy_ablation.py"}
    elif producer == DIAGNOSTIC_PARENT_IMPLEMENTATION:
        replacements = {"block8/runtime.py": DIAGNOSTIC_PARENT_RUNTIME}
        omitted = {"block8/inference_experiment.py", "block8/hierarchy_ablation.py"}
    elif producer == ABLATION_PARENT_IMPLEMENTATION:
        replacements = {"block8/runtime.py": ABLATION_PARENT_RUNTIME}
        omitted = {"block8/hierarchy_ablation.py"}
    elif producer == PILOT_PARENT_IMPLEMENTATION:
        replacements = {"block8/runtime.py": PILOT_PARENT_RUNTIME}
        omitted = set()
    else:
        raise ValueError("block8 implementation changed; preserve this experiment and start a fresh one")
    omitted |= PILOT_ADDITIONS
    if digest(package / "block8/training.py") != CONSTRAINT_BLOCK8_TRAINING:
        raise ValueError("block8 implementation changed beyond the approved training adaptation")
    replacements = dict(RELATION_PREDECESSOR_FILES, **replacements,
                        **{"block8/training.py": ORIGINAL_BLOCK8_TRAINING})
    predecessor = canonical_hash([
        (name, replacements[name] if name in replacements else digest(path))
        for path in sorted(package.rglob("*.py"))
        if (name := path.relative_to(package).as_posix()) not in omitted
    ])
    if predecessor != producer:
        raise ValueError("block8 implementation changed; preserve this experiment and start a fresh one")
    transition = read(package.parents[1] / "configs/recovery/block8_resume_paths_v1.json")
    if transition != dict(
        schema="block8_resume_implementation_transition_v1",
        predecessor_implementation_sha256=PREDECESSOR_IMPLEMENTATION,
        successor_implementation_sha256=current,
    ):
        raise ValueError("block8 implementation changed beyond the registered resume compatibility update")
    return current


def verify_settings(state):
    settings = read_settings(state)
    compatible_implementation(settings)
    return settings
