"""Seal the matched maze orientation workflow and its finite admission policy."""

from pathlib import Path

from . import panel_evaluation as panels
from .concentration_plan import owned
from .constraint_plan import SCHEMA as PREVIOUS_SCHEMA, sources
from .interface_plan import GIB, MIB, RETENTION_RESERVE, fitting_numerics
from .maze_orientation_data import ARMS, orientations, panel, training_schedules
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, raw, read, reference, write


SCHEMA = "block8_maze_orientation_v1"
CONTROL_EVALUATIONS = ("eval_concentration_maze", "eval_original_maze")
JOBS = ("targets", *(f"{job}_{arm}" for arm in ARMS for job in
                    ("gate", "restore", "retire_gate", "train", "retire_train", "eval")),
        *CONTROL_EVALUATIONS, "compare")
PASS_COUNTS = dict(eval_balanced=828, eval_crossed=828, eval_concentration_maze=180, eval_original_maze=60)
ASSIGNMENT_PATH = Path(__file__).resolve().parents[3]/"configs/block8/maze_orientation_assignment_v1.json"
PER_ARM = dict(asset_read_bytes=(420*GIB, 2048*GIB), metadata_reads=(4*GIB, 24*GIB),
               metadata_files=(24_000, 150_000), evaluation_passes=(828, 1000),
               evaluation_model_loads=(1, 2), sandbox_calls=(96, 160))


def limits():
    counters = dict(asset_read_bytes=(420*GIB, 4608*GIB), metadata_reads=(4*GIB, 64*GIB),
                    metadata_files=(24_000, 400_000), teacher_calls=(256, 512),
                    sandbox_calls=(96, 320), evaluation_passes=(828, 2360),
                    evaluation_model_loads=(1, 8), bootstrap_draws=(8_000_000, 8_000_000),
                    control_evaluation_passes=(240, 360), control_evaluation_model_loads=(1, 4))
    for arm in ARMS:
        counters.update({arm+"_updates": (1250, 1250), arm+"_gate_updates": (3, 8)})
        counters.update({arm+"_"+key: cap for key, cap in PER_ARM.items()})
    return dict(per_attempt_calls=65_000, per_model_calls=125_000, aggregate_calls=280_000,
                per_attempt_source_positions=50_000_000, per_model_source_positions=120_000_000,
                aggregate_source_positions=260_000_000, per_attempt_answer_canvas=230_000,
                per_model_answer_canvas=650_000, aggregate_answer_canvas=1_500_000,
                per_attempt_storage=34_000_000_000, per_model_storage=34_000_000_000,
                aggregate_storage=56_000_000_000, per_attempt_writes=90*GIB, per_model_writes=150*GIB,
                aggregate_writes=320*GIB, max_worker_log_bytes=16*MIB,
                extra={key: dict(per_attempt=attempt, aggregate=total) for key, (attempt, total) in counters.items()})


def mixed_views(corpus, schedules, eos):
    rows = {row["id"]: row for row in corpus["records"]}
    pairs = [(a, b) for left, right in zip(*schedules.values(), strict=True)
             for a, b in zip(left, right, strict=True) if a != b]
    starting = {east: next(pair for pair in pairs if orientations(rows[pair[0]["id"]])[2] == east)
                for east in (0, 1)}
    mixed = {}
    for index, (arm, draws) in enumerate(schedules.items()):
        bank = [draw for batch in draws for draw in batch]
        transformed = next(draw for draw in bank if draw["id"].endswith("-transpose") and draw["start"] > 0)
        partial = next(draw for draw in bank if draw["pool"] == "copy" and draw["length"] < 8
                       and rows[draw["id"]]["answer_ids"][draw["start"]+draw["length"]-1] in eos
                       and rows[draw["id"]]["family"] != "maze")
        rehearsal = [next(draw for draw in bank if draw["pool"] == name) for name in ("short", "long")]
        batch = [starting[0][index], starting[1][index], transformed, partial, *rehearsal]
        for draw in bank:
            if len(batch) == 8:
                break
            if draw not in batch:
                batch.append(draw)
        if len(batch) != 8 or len({(view["id"], view["start"]) for view in batch}) != 8:
            raise ValueError("mixed orientation continuation requires eight distinct views")
        mixed[arm] = batch
    return mixed


def closed_inputs(parent_ref, audit_ref, budget):
    parent, audit = checked(parent_ref, budget), checked(audit_ref, budget)
    report = checked(audit["report"], budget)
    if (parent["schema"] != PREVIOUS_SCHEMA or parent["origin"] != "real_model"
            or parent["optimization"]["steps"] != 1000 or parent["fitting_numerics"] != fitting_numerics()
            or audit["status"] != "passed" or audit["plan"] != parent_ref
            or (audit["new_passes"], audit["reused_passes"]) != (1296, 4104)
            or report["primary_maze_progress"] or report["complete_solve_gate"]):
        raise ValueError("the orientation study requires the closed audited legality comparison")
    parent_dir = Path(parent_ref["manifest"]).parent
    targets_ref = reference(parent_dir/"results-targets.json", budget)
    owned(parent_ref, parent, "targets", targets_ref, budget)
    return parent, targets_ref


def prepare(parent_ref, decision, output, *, carry=()):
    output = Path(output).resolve()
    previous = Path(parent_ref["manifest"]).parent
    audit_ref = reference(previous/"evaluation-audit.json")
    witness_ref = reference(ASSIGNMENT_PATH)
    executor = panels.snapshot(output)
    admission = canonical([SCHEMA, parent_ref, audit_ref, decision, witness_ref, executor, carry])
    path = output/"plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != admission:
            raise ValueError("immutable maze orientation inputs changed")
        return reference(path)
    caps = dict(read_bytes=GIB, write_bytes=128*MIB, retained_bytes=96*MIB, files=24_000,
                solver_nodes=50_000_000, candidates=20_000, tokenizer_positions=5_000_000)
    if len(carry) > 2:
        raise ValueError("finite orientation preparation allowance exhausted")
    for index, receipt in enumerate(carry):
        prior = Path(receipt["manifest"])
        evidence = checked(receipt)
        if (prior.parents[3] != output.parent or prior.parents[2] == output
                or prior.name != f"attempt-{index+1:02d}.json" or prior.parent.name != "prepare"
                or evidence["status"] != "failed" or evidence["prior_attempts"] != index
                or evidence.get("carry_receipts", []) != list(carry[:index])
                or (prior.parents[2]/"plan.json").exists()):
            raise ValueError("orientation retry requires the complete preserved preparation attempt chain")
    stage = Phase(output, "prepare", admission, dict(attempts=max(2, len(carry)+1), per_attempt=caps,
                  aggregate={name: 2*value for name, value in caps.items()}, wall_seconds=1800, stall_seconds=14400),
                  carry_receipts=carry)
    with stage.open() as budget:
        decision_path = Path(decision["manifest"])
        if decision_path.parent != output or reference(decision_path, budget) != decision:
            raise ValueError("an owned Experimental Decision Record is required")
        raw(decision_path, limit=64*1024, budget=budget)
        parent, target_ref = closed_inputs(parent_ref, audit_ref, budget)
        settings, training_sources, heldout = sources(parent, budget)
        tokenizer = RealTokenizer(checked(settings, budget))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("preparation requires the pinned actual tokenizer")
        corpus = checked(parent["corpus"], budget)
        legacy = checked(parent["evaluation_roster"], budget)["cases"]
        meter = WorkLease(budget)
        all_rows, overlay, schedules, audits, resolved, proof = training_schedules(
            corpus, checked(parent["draws"], budget), legacy, checked(witness_ref, budget), tokenizer, meter)
        seen_prompts = {canonical(variant["prompt_ids"]) for case in legacy
                        if case["role"] not in ("fit", "fit_solve") for variant in case["variants"].values()}
        seen_prompts.update(canonical(row["prompt_ids"]) for row in corpus["records"])
        if any(canonical(row["prompt_ids"]) in seen_prompts for row in overlay):
            raise ValueError("transposed training rows collide with original or held-out prompts")
        new_panel = panel(all_rows, legacy, [*training_sources.values(), *heldout], tokenizer, meter)
        mixed = mixed_views(all_rows, schedules, tokenizer.eos_ids)
        budget.record["actual_cpu_work"] = dict(meter.actual, tokenizer_positions=budget.used["tokenizer_positions"])
        training = {arm: dict(draws=write(output/f"draws-{arm}.json", schedule, budget=budget),
                              audit=audits[arm], mixed_gate=mixed[arm]) for arm, schedule in schedules.items()}
        overlay_ref = write(output/"overlay.json", dict(corpus, records=overlay), budget=budget)
        orientation = dict(parent=parent_ref, audit=audit_ref, original_target_corpus=parent["corpus"],
                           original_targets=target_ref, overlay=overlay_ref, training=training,
                           witness=witness_ref, assignment=write(output/"assignment.json", resolved, budget=budget),
                           exposure=proof, panel=write(output/"intervention-panel.json", new_panel, budget=budget),
                           new_passes=1896, exact_reused_passes=4104)
        core = {key: value for key, value in parent.items()
                if key not in ("identity", "constraints", "validation_source_repair")}
        core.update(schema=SCHEMA, inputs_identity=admission, decision=decision, initial_executor=executor,
                    corpus=write(output/"corpus.json", all_rows, budget=budget), orientation=orientation,
                    draws=training[ARMS[0]]["draws"], draw_audit=audits[ARMS[0]],
                    limits=limits(), admission_free_bytes=86_000_000_000, reserve_free_bytes=RETENTION_RESERVE)
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
