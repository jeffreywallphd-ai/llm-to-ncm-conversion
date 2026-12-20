"""Seal the Block8 ordinary-solution experiment and its exact reuse contract."""

from pathlib import Path

from . import panel_evaluation as panels
from .interface_plan import ARM_UPDATES, GIB, MIB, RETENTION_RESERVE, fitting_numerics
from .ordinary_supervision import matched_data, source_inputs
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, canonical, checked, raw, read, reference, write


SCHEMA = "block8_ordinary_supervision_v1"
ADMISSION_FREE_BYTES = 98_000_000_000


def limits():
    return dict(per_attempt_calls=65_000, per_model_calls=105_000, aggregate_calls=300_000,
                per_attempt_source_positions=235_000_000, per_model_source_positions=400_000_000,
                aggregate_source_positions=1_200_000_000,
                per_attempt_answer_canvas=230_000, per_model_answer_canvas=380_000,
                aggregate_answer_canvas=750_000,
                per_attempt_storage=60_000_000_000, per_model_storage=60_000_000_000,
                aggregate_storage=68_000_000_000, per_attempt_writes=185*GIB,
                per_model_writes=220*GIB, aggregate_writes=420*GIB,
                max_worker_log_bytes=16*MIB,
                extra=dict(asset_read_bytes=dict(per_attempt=420*GIB, aggregate=4*1024*GIB),
                           causal_copy_updates=dict(per_attempt=ARM_UPDATES, aggregate=ARM_UPDATES),
                           joint_copy_updates=dict(per_attempt=ARM_UPDATES, aggregate=ARM_UPDATES),
                           gate_updates=dict(per_attempt=3, aggregate=18),
                           metadata_reads=dict(per_attempt=4*GIB, aggregate=20*GIB),
                           metadata_files=dict(per_attempt=24_000, aggregate=120_000),
                           sandbox_calls=dict(per_attempt=96, aggregate=400),
                           bootstrap_draws=dict(per_attempt=4_000_000, aggregate=4_000_000),
                           evaluation_model_loads=dict(per_attempt=1, aggregate=7),
                           evaluation_passes=dict(per_attempt=648, aggregate=1800)))


def copy_publications(root, parent, audit, budget):
    from .interface_study import published

    report = published(root, "compare", parent)
    anchor = reference(root/"report.json", budget)
    if (audit["status"] != "passed" or audit["report"] != anchor
            or audit["measured_new_passes"] != 1176 or report is None or report["report"] != anchor):
        raise ValueError("ordinary preparation requires the completed independently audited copy study")
    results = {}
    for name in ("train_causal_copy", "train_joint_copy", "eval_causal_copy", "eval_joint_copy", "eval_original_fit"):
        output = published(root, name, parent)
        if output is None:
            raise ValueError("matched copy publication lacks its completed owner: " + name)
        results[name] = reference(root/f"results-{name}.json", budget)
    return results


def prepare(parent_ref, decision, output):
    output = Path(output).resolve()
    source = panels.snapshot(output)
    root = Path(parent_ref["manifest"]).parent
    audit_ref = reference(root/"evaluation-audit.json")
    identity = canonical([SCHEMA, parent_ref, audit_ref, decision, source])
    path = output/"plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != identity:
            raise ValueError("immutable ordinary-supervision inputs changed")
        return reference(path)
    caps = dict(read_bytes=256*MIB, write_bytes=96*MIB, retained_bytes=64*MIB,
                files=8192, tokenizer_positions=2_000_000, solver_nodes=500_000)
    phase = Phase(output, "prepare", identity, dict(attempts=1, per_attempt=caps,
                  aggregate=caps, wall_seconds=1800, stall_seconds=14400))
    with phase.open() as budget:
        decision_path = Path(decision["manifest"])
        if decision_path.parent != output or reference(decision_path, budget) != decision:
            raise ValueError("the frozen ordinary-supervision decision is required")
        raw(decision_path, limit=64*1024, budget=budget)
        parent = checked(parent_ref, budget)
        if (parent["schema"] != "block8_copy_supervision_v1"
                or parent["origin"] != "real_model" or parent["fitting_numerics"] != fitting_numerics()
                or parent["optimization"]["steps"] != 1000):
            raise ValueError("the matched real copy study and deterministic CUDA policy are required")
        audit = checked(audit_ref, budget)
        outputs = copy_publications(root, parent, audit, budget)
        settings, records = source_inputs(parent, budget)
        tokenizer = RealTokenizer(checked(settings, budget))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("ordinary and copy contracts require the identical tokenizer")
        corpus, draws, roster, exposure, admission = matched_data(
            parent, checked(parent["corpus"], budget), checked(parent["draws"], budget),
            checked(parent["evaluation_roster"], budget), records, tokenizer, budget)
        core = {key: parent[key] for key in (
            "checkpoint", "inputs", "expected_initial_fingerprint", "original_dataset", "teacher", "codec",
            "baseline", "baseline_plan", "inventory", "optimization", "asset_root", "fitting_numerics",
            "tokenizer", "eos_ids", "sandbox", "inference_policy", "max_context_tokens", "language_context_tokens",
            "seed", "origin", "clock_policy")}
        core.update(schema=SCHEMA, inputs_identity=identity, decision=decision, initial_executor=source,
                    corpus=write(output/"corpus.json", corpus, budget=budget),
                    draws=write(output/"draws.json", draws, budget=budget),
                    evaluation_roster=write(output/"evaluation-roster.json", roster, budget=budget),
                    admission=write(output/"ordinary-admission.json", admission, budget=budget),
                    ordinary_supervision=dict(copy_plan=parent_ref, copy_audit=audit_ref, copy_results=outputs,
                                              new_passes=1608, reused_passes=1848), draw_audit=exposure,
                    limits=limits(), admission_free_bytes=ADMISSION_FREE_BYTES,
                    reserve_free_bytes=RETENTION_RESERVE, remaining_worker_attempts=2,
                    retention=dict(latest_full_recoveries_per_active_stage=1, preserve_failed_attempts=True,
                                   retire_after_owned_verification=True))
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
