"""Register a zero-parameter, matched earlier-position-separation experiment."""

from copy import deepcopy
from pathlib import Path

from ncm_lab.embedded.early_separation import specification
from . import panel_evaluation as panels
from .concentration_plan import owned
from .interface_plan import GIB, MIB, fitting_numerics, parameter_inventory
from .prefix_plan import limits as prefix_limits, scope_caps
from .separation_training import ARMS, MODES
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import Phase, canonical, checked, raw, reference, write
from ncm_lab.runtime.budget import BudgetStop


SCHEMA = "block8_early_separation_study_v1"
PASS_COUNTS = {f"eval_{arm}_{panel}": count for arm in ARMS for panel, count in (
    ("legacy", 1260), ("added", 1266), ("graphs", 192), ("sequences", 864))}
JOBS = ("targets", "calibrate", "gate_tied", "restore_tied", "retire_gate_tied",
        "gate_early", "restore_early", "retire_gate_early", "train_tied", "retire_train_tied", "share_tied",
        "train_early", "retire_train_early", *PASS_COUNTS, "diagnostics_tied", "diagnostics_early", "compare")
SCOPES = {job: next((arm for arm in ARMS if job.endswith("_" + arm) or job.startswith("eval_" + arm + "_")),
                   "comparison" if job == "compare" else "shared") for job in JOBS}
WRITES = dict(tied=208 * GIB, early=208 * GIB, shared=63 * GIB, comparison=GIB)
INTAKE = dict(per_invocation=512 * MIB, aggregate=40 * GIB, max_invocations=80, ledger_bytes=131072)
CPU_CAPS = dict(read_bytes=4 * GIB, write_bytes=256 * MIB, retained_bytes=128 * MIB,
                files=65536, tokenizer_positions=20_000_000, check_operations=200_000_000)


def arm_caps():
    values = scope_caps("local")
    for key in list(values):
        if "prefix" in key:
            del values[key]
    values.update(diagnostic_calls=(7680, 15360), diagnostic_source_positions=(1_000_000, 2_000_000),
                  diagnostic_answer_positions=(61440, 122880), diagnostic_canvas_positions=(61440, 122880),
                  fitting_model_loads=(1, 6), gate_model_loads=(1, 4), fit_model_loads=(1, 2),
                  separation_canvases=(40000, 65000), sandbox_calls=(96, 128))
    return values


PER_MODEL = {arm: arm_caps() for arm in ARMS}


def limits():
    value = deepcopy(prefix_limits())
    extra = value["extra"]
    for key in list(extra):
        if key.startswith(("prefix_", "local_", "control_", "original_")) or key in (
                "teacher_calls", "target_model_loads", "teacher_source_positions"):
            del extra[key]
    replacements = dict(
        metadata_reads=(8 * GIB, 320 * GIB), metadata_files=(96000, 3_000_000),
        evaluation_passes=(1266, 7800), evaluation_model_loads=(1, 16),
        evaluation_calls=(90000, 370000), evaluation_source_positions=(65000000, 140000000),
        diagnostic_calls=(7680, 30720), diagnostic_source_positions=(1_000_000, 4_000_000),
        diagnostic_answer_positions=(61440, 245760), diagnostic_canvas_positions=(61440, 245760),
        diagnostic_model_loads=(1, 4), fitting_model_loads=(1, 12), total_model_loads=(1, 40),
        calibration_model_loads=(1, 2), calibration_native_calls=(128, 256),
        calibration_anchor_calls=(32, 64), calibration_backward_calls=(32, 64),
        calibration_source_positions=(400000, 800000),
        tied_updates=(768, 960), early_updates=(768, 960),
        cache_admission_calls=(1, 40), cache_advised_bytes=(64 * GIB, 2560 * GIB),
        cache_advised_files=(2048, 81920), gate_model_loads=(1, 8), fit_model_loads=(1, 4),
        sandbox_calls=(96, 256), diagnostic_head_applications=(6144, 15616),
        export_shards=(1024, 4096),
        geometry_canvases=(128, 512), geometry_original_layers=(36 * 128, 36 * 512),
        geometry_refinements=(32 * 128, 32 * 512),
        geometry_mask_cells=(128 * (36 * 4096**2 + 464 * 4096 + 1592),
                             512 * (36 * 4096**2 + 464 * 4096 + 1592)),
        training_original_forward_layers=(2 * 36 * 6144, 2 * 36 * (15360 + 192 + 64)),
        training_original_backward_replay_layers=(2 * 36 * 6144, 2 * 36 * (15360 + 192 + 64)))
    replacements.update(separation_canvases=(40000, 130256),
                        separation_original_layers=(36 * 40000, 36 * 130256),
                        separation_answer_row_layers=(232 * 40000, 232 * 130256),
                        separation_compact_cells=(184 * 40000, 184 * 130256),
                        separation_hierarchy_updates=(32 * 40000, 32 * 130256),
                        separation_backward_answer_row_layers=(232 * 6144, 232 * (15360 + 256)),
                        separation_dense_attention_cells=(40000 * (36 * 4096**2 + 464 * 4096 + 1592),
                                                          130256 * (36 * 4096**2 + 464 * 4096 + 1592)))
    for arm, caps in PER_MODEL.items():
        replacements.update({arm + "_" + key: pair for key, pair in caps.items()})
    extra.update({key: dict(per_attempt=pair[0], aggregate=pair[1]) for key, pair in replacements.items()})
    value.update(per_attempt_calls=100000, aggregate_calls=600000,
                 per_attempt_storage=34_000_000_000, per_model_storage=34_000_000_000,
                 aggregate_storage=34_000_000_000, aggregate_writes=480 * GIB)
    return value


def authoring_allowance(output):
    carried = [reference(path) for path in sorted((Path(output) / "ledgers/target_intake").glob("attempt-*.json"))]
    used = {key: 0 for key in CPU_CAPS}
    for ref in carried:
        record = checked(ref)
        if record["status"] not in ("completed", "failed") or set(record["used"]) != set(used):
            raise ValueError("the complete closed model-free intake charges are required")
        for key, value in record["used"].items():
            if type(value) is not int or not 0 <= value <= CPU_CAPS[key]:
                raise ValueError("an inherited model-free intake charge is invalid")
            used[key] += value
    if len(carried) >= 2:
        raise BudgetStop("the enclosing two-attempt authoring and intake allowance is exhausted")
    return carried, dict(attempts=2 - len(carried), per_attempt=CPU_CAPS,
                         aggregate={key: 2 * cap - used[key] for key, cap in CPU_CAPS.items()},
                         wall_seconds=3600, stall_seconds=14400)


def prepare(parent_ref, output):
    output = Path(output).resolve()
    decision, proposal = reference(output / "accepted-decision.md"), reference(output / "accepted-proposal.md")
    carried, policy = authoring_allowance(output)
    identity = canonical([SCHEMA, parent_ref, decision, proposal, carried])
    with Phase(output, "resolve", identity, policy).open() as budget:
        parent = bounded_input(parent_ref, budget)
        folder = Path(parent_ref["manifest"]).parent
        audit_ref = reference(folder / "evaluation-audit.json", budget)
        audit = checked(audit_ref, budget)
        if (parent["schema"] != "block8_prefix_scan_study_v1" or audit["status"] != "passed"
                or audit["plan"] != parent_ref):
            raise ValueError("the fully closed and raw-audited prefix study is required")
        for ref in (decision, proposal):
            raw(ref["manifest"], limit=128 * 1024, budget=budget)
        fit = {arm: owned(parent_ref, parent, "train_" + arm,
                         reference(folder / f"results-train_{arm}.json", budget), budget)
               for arm in ("local", "prefix")}
        parent_targets = reference(folder / "results-targets.json", budget)
        owned(parent_ref, parent, "targets", parent_targets, budget)
        base = bounded_input(parent["prefix_scan"]["parent"], budget)
        inventory = parameter_inventory(parent["checkpoint"], budget)
        if (inventory != base["inventory"] or len(inventory["joint_names"]) != 251
                or parent["draw_audit"]["schedule_sha256"] != "c78c37579ef1c31ab32568d8a175f84576e27a54ba34a8de14bcf55eee8e3927"):
            raise ValueError("the exact original P weights, optimizer subset and R5 draw schedule are required")
        reservation = parent["prefix_scan"]["per_panel_reservations"]
        leases = {key: 2 * sum(row[key] for row in reservation.values())
                  for key in ("passes", "calls", "source", "answer", "canvas")}
        if leases["passes"] != 7164:
            raise ValueError("the full two-arm ordinary panel lease matrix is required")
        omitted = {"identity", "inputs_identity", "decision", "proposal", "prefix_scan", "module_seed", "initial_executor",
                   "source_only_preparation_rebind", "recovery_proof", "carried_target_cache"}
        plan = {key: value for key, value in parent.items() if key not in omitted}
        budget.charge(read_bytes=16 * MIB, write_bytes=16 * MIB, retained_bytes=9 * MIB, files=1536)
        executor = panels.snapshot(output)
        spec = dict(parent=parent_ref, parent_audit=audit_ref, parent_targets=parent_targets,
                    model_free_intake_receipts=carried,
                    models={arm: specification(MODES[arm]) for arm in ARMS},
                    rosters=parent["prefix_scan"]["rosters"],
                    diagnostic_alphabet=parent["prefix_scan"]["diagnostic_alphabet"],
                    mixed_gate=parent["prefix_scan"]["mixed_gate"], stress_gate=parent["prefix_scan"]["stress_gate"],
                    reservations=leases, per_panel_reservations=reservation,
                    expected_fresh_passes=7164, reused_current_passes=11940,
                    diagnostic_canvases=15360, original_qwen_reused=1194, original_qwen_fresh=0,
                    closed_cache_exports=[parent["checkpoint"], fit["local"]["export"], fit["prefix"]["export"]],
                    inference_extension="early_answer_pair_geometry_v1", bootstrap_seed=20261227,
                    bootstrap_draws=5000, calibration_views=16, new_parameters=0)
        plan.update(schema=SCHEMA, inputs_identity=identity, decision=decision, proposal=proposal,
                    early_separation=spec, inventory=inventory, initial_executor=executor,
                    selected_recovery_bytes=8_148_398_400, limits=limits(), fitting_numerics=fitting_numerics(),
                    admission_free_bytes=65_500_000_000, reserve_free_bytes=30_000_000_000,
                    write_scopes=SCOPES, scope_write_limits=WRITES, metadata_admission=INTAKE,
                    metadata_recovery_reserve=8, remaining_worker_attempts=3)
        plan["identity"] = canonical(plan)
        result = write(output / "plan.json", plan, budget=budget)
        budget.record.update(result=result, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
