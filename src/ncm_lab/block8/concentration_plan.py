"""Register the fixed-budget Block8 concentration contrast against ordinary supervision."""

from pathlib import Path
import re

from . import panel_evaluation as panels
from .concentration_data import concentrate
from .interface_plan import GIB, MIB, RETENTION_RESERVE, fitting_numerics
from .ordinary_evaluation import EVALUATIONS
from .ordinary_plan import SCHEMA as ORDINARY_SCHEMA
from .structured_eval.runtime import Phase, canonical, checked, raw, read, reference, write


SCHEMA = "block8_concentrated_fit_v1"
ADMISSION_FREE_BYTES = 64_000_000_000


def limits():
    return dict(per_attempt_calls=65_000, per_model_calls=95_000, aggregate_calls=125_000,
                per_attempt_source_positions=50_000_000, per_model_source_positions=85_000_000,
                aggregate_source_positions=120_000_000,
                per_attempt_answer_canvas=230_000, per_model_answer_canvas=380_000,
                aggregate_answer_canvas=650_000,
                per_attempt_storage=34_000_000_000, per_model_storage=34_000_000_000,
                aggregate_storage=34_000_000_000, per_attempt_writes=90*GIB,
                per_model_writes=120*GIB, aggregate_writes=150*GIB, max_worker_log_bytes=16*MIB,
                extra=dict(asset_read_bytes=dict(per_attempt=420*GIB, aggregate=2*1024*GIB),
                           joint_copy_updates=dict(per_attempt=1250, aggregate=1250),
                           gate_updates=dict(per_attempt=3, aggregate=8),
                           metadata_reads=dict(per_attempt=4*GIB, aggregate=24*GIB),
                           metadata_files=dict(per_attempt=24_000, aggregate=150_000),
                           sandbox_calls=dict(per_attempt=96, aggregate=160),
                           bootstrap_draws=dict(per_attempt=4_000_000, aggregate=4_000_000),
                           evaluation_model_loads=dict(per_attempt=1, aggregate=2),
                           evaluation_passes=dict(per_attempt=648, aggregate=800)))


def owned(parent_ref, parent, name, ref, budget=None):
    root = Path(parent_ref["manifest"]).parent
    if Path(ref["manifest"]) != root/f"results-{name}.json":
        raise ValueError("ordinary control publication is outside the sealed parent")
    source = checked(ref, budget)
    result = source["result"]
    if (source["plan_identity"] != parent["identity"] or canonical(result) != source["sha256"]
            or not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", result["attempt"])):
        raise ValueError("ordinary control publication identity differs")
    owner = read(root/"attempts"/name/result["attempt"]/"receipt.json", budget)
    if owner["plan"] != parent_ref or owner["result"] != ref or owner["status"] != "completed":
        raise ValueError("concentration requires an owned completed ordinary control: " + name)
    return result


def prepare(parent_ref, decision, output):
    output = Path(output).resolve()
    executor = panels.snapshot(output)
    root = Path(parent_ref["manifest"]).parent
    audit_ref = reference(root/"evaluation-audit.json")
    identity = canonical([SCHEMA, parent_ref, audit_ref, decision, executor])
    path = output/"plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != identity:
            raise ValueError("immutable concentration inputs changed")
        return reference(path)
    caps = dict(read_bytes=128*MIB, write_bytes=32*MIB, retained_bytes=32*MIB, files=4096)
    stage = Phase(output, "prepare", identity, dict(attempts=1, per_attempt=caps, aggregate=caps,
                  wall_seconds=1800, stall_seconds=14400))
    with stage.open() as budget:
        decision_path = Path(decision["manifest"])
        if decision_path.parent != output or reference(decision_path, budget) != decision:
            raise ValueError("the accepted concentration decision snapshot is required")
        raw(decision_path, limit=64*1024, budget=budget)
        parent, recount = checked(parent_ref, budget), checked(audit_ref, budget)
        if (parent["schema"] != ORDINARY_SCHEMA or parent["origin"] != "real_model"
                or parent["optimization"]["steps"] != 1000 or parent["fitting_numerics"] != fitting_numerics()
                or recount["status"] != "passed" or recount["plan"] != parent_ref
                or (recount["measured_new_passes"], recount["exact_reused_passes"]) != (1608, 1848)):
            raise ValueError("the independently audited ordinary study and exact numerical policy are required")
        refs = {name: reference(root/f"results-{name}.json", budget)
                for name in ("targets", "train_causal_copy", "train_joint_copy", *EVALUATIONS, "compare")}
        for name, ref in refs.items():
            owned(parent_ref, parent, name, ref, budget)
        report = checked(recount["report"], budget)
        if (recount["report"] != reference(root/"report.json", budget)
                or report["primary_joint_native"]["solve"] or report["primary_joint_native"]["heldin_solve"]):
            raise ValueError("the sealed parent outcome must support the concentration diagnostic")
        records = checked(parent["corpus"], budget)["records"]
        roster = checked(parent["evaluation_roster"], budget)["cases"]
        draws, exposure, focal = concentrate(records, checked(parent["draws"], budget), roster,
                                              parent["eos_ids"], parent["seed"], parent["draw_audit"])
        if (focal["initial_focal_positions"], focal["final_focal_positions"], focal["final_focal_eos"]) != (1005, 7520, 80):
            raise ValueError("registered focal label and EOS measurements differ")
        core = {key: parent[key] for key in (
            "checkpoint", "inputs", "expected_initial_fingerprint", "original_dataset", "teacher", "codec",
            "baseline", "baseline_plan", "inventory", "optimization", "asset_root", "fitting_numerics",
            "tokenizer", "eos_ids", "sandbox", "inference_policy", "max_context_tokens", "language_context_tokens",
            "seed", "origin", "clock_policy", "corpus", "evaluation_roster", "ordinary_supervision")}
        core.update(schema=SCHEMA, inputs_identity=identity, decision=decision, initial_executor=executor,
                    draws=write(output/"draws.json", draws, budget=budget), draw_audit=exposure,
                    concentration=dict(parent=parent_ref, audit=audit_ref, report=recount["report"],
                                       publications=refs, focal=write(output/"concentrated-exposure.json", focal,
                                                                      budget=budget),
                                       new_passes=648, reused_passes=3456, mixed_index=focal["mixed_draw_index"]),
                    selected_recovery_bytes=10*parent["inventory"]["joint_parameters"],
                    limits=limits(), admission_free_bytes=ADMISSION_FREE_BYTES,
                    reserve_free_bytes=RETENTION_RESERVE, remaining_worker_attempts=2,
                    retention=dict(latest_recoveries_per_active_stage=1, preserve_failed_attempts=True,
                                   retire_after_owned_verification=True))
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
