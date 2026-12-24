"""Seal the single-fit spatial-input crossover and its finite budgets."""

from pathlib import Path

from . import panel_evaluation as panels
from .concentration_plan import owned
from .constraint_data import view_key
from .goal_state_plan import PASS_COUNTS as PARENT_PASSES
from .goal_state_plan import SCHEMA as PARENT_SCHEMA
from .interface_plan import GIB, MIB, fitting_numerics
from .maze_orientation_data import draw_for
from .spatial_input_data import (
    SCHEMA, fit_cases, original_case, rebind_states, table_case, transform_training, verify_evaluation_tables,
)
from .spatial_input_switches import build_switches
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, raw, read, reference, source_identity, write


JOBS = ("targets", "gate_exposure", "restore_exposure", "retire_gate_exposure",
        "train_exposure", "retire_train_exposure", "eval_candidate_legacy",
        "eval_candidate_added", "eval_exposure_added", "eval_original_added", "compare")
PASS_COUNTS = dict(eval_candidate_legacy=1260, eval_candidate_added=1266,
                   eval_exposure_added=1266, eval_original_added=422)
MODEL_SCOPES = {name: "candidate" for name in JOBS[:8]}
MODEL_SCOPES.update(eval_exposure_added="exposure_control", eval_original_added="original", compare="comparison")
PER_MODEL = {
    "candidate": dict(asset_read_bytes=(512 * GIB, 3072 * GIB), metadata_reads=(8 * GIB, 64 * GIB),
                      metadata_files=(64000, 400000), evaluation_passes=(1266, 2792),
                      evaluation_model_loads=(1, 4), evaluation_calls=(90000, 145000),
                      evaluation_source_positions=(65000000, 90000000)),
    "exposure_control": dict(asset_read_bytes=(512 * GIB, 1024 * GIB), metadata_reads=(8 * GIB, 16 * GIB),
                             metadata_files=(64000, 128000), evaluation_passes=(1266, 1532),
                             evaluation_model_loads=(1, 2), evaluation_calls=(75000, 75000),
                             evaluation_source_positions=(50000000, 50000000)),
    "original": dict(asset_read_bytes=(512 * GIB, 1024 * GIB), metadata_reads=(8 * GIB, 16 * GIB),
                     metadata_files=(64000, 128000), evaluation_passes=(1266, 688),
                     evaluation_model_loads=(1, 2), evaluation_calls=(65000, 65000),
                     evaluation_source_positions=(40000000, 40000000)),
}
CPU_CAPS = dict(read_bytes=GIB, write_bytes=128 * MIB, retained_bytes=128 * MIB, files=32768,
                solver_nodes=50000000, candidates=25000, tokenizer_positions=5000000)
ANALYSIS_CAPS = dict(read_bytes=2 * GIB, write_bytes=128 * MIB, retained_bytes=64 * MIB,
                     files=65536, solver_nodes=10000000, bootstrap_draws=80000000)
RESERVE = 30000000000
INITIAL_FREE = 75339934592
REBIND_FIELDS = {"identity", "inputs_identity", "decision", "initial_executor", "source_only_preparation_rebind"}
REBIND_SOURCE = {"block8/spatial_input_statistics.py", "block8/spatial_input_comparison.py",
                 "block8/spatial_input_plan.py", "block8/spatial_input_study.py"}


def limits():
    # Four GiB and 49,152 files are reserved independently by controller/worker intake.
    counters = dict(asset_read_bytes=(512 * GIB, 6144 * GIB), metadata_reads=(8 * GIB, 124 * GIB),
                    metadata_files=(64000, 800848), teacher_calls=(544, 1088),
                    evaluation_passes=(1266, 4480), evaluation_model_loads=(1, 8),
                    evaluation_calls=(90000, 250000), evaluation_source_positions=(65000000, 140000000),
                    sandbox_calls=(96, 192), trusted_fixture_calls=(4, 8),
                    bootstrap_draws=(80000000, 160000000), solver_nodes=(10000000, 20000000),
                    diagnostic_head_applications=(16000, 20000), goal_fit_updates=(1500, 1750),
                    exposure_updates=(1500, 1750), exposure_gate_updates=(3, 8),
                    fit_native_calls=(12000, 14000), fit_anchor_calls=(12000, 14000),
                    fit_backward_calls=(12000, 14000), fit_canvas_positions=(96000, 112000),
                    fit_source_positions=(40000000, 50000000), teacher_source_positions=(300000, 600000))
    for model, values in PER_MODEL.items():
        counters.update({model + "_" + key: value for key, value in values.items()})
    return dict(per_attempt_calls=90000, per_model_calls=210000, aggregate_calls=320000,
                per_attempt_source_positions=65000000, per_model_source_positions=155000000,
                aggregate_source_positions=220000000, per_attempt_answer_canvas=400000,
                per_model_answer_canvas=1100000, aggregate_answer_canvas=1600000,
                per_attempt_storage=34000000000, per_model_storage=35000000000,
                aggregate_storage=36000000000, per_attempt_writes=112 * GIB,
                per_model_writes=176 * GIB, aggregate_writes=256 * GIB, max_worker_log_bytes=16 * MIB,
                extra={key: dict(per_attempt=attempt, aggregate=total)
                       for key, (attempt, total) in counters.items()})


def bounded_input(ref, budget=None):
    if Path(ref["manifest"]).stat().st_size > 16 * MIB:
        raise ValueError("spatial-input metadata exceeds its finite sixteen-MiB allowance")
    return checked(ref, budget)


def prompt_identity(case):
    variants = case["variants"]
    if len(variants) != 1 or not set(variants) <= {"legacy", "tracking"}:
        raise ValueError("each unchanged or added case must retain its one registered input encoding")
    return canonical(next(iter(variants.values()))["prompt_ids"])


def verify_rebind(plan, budget=None):
    proof = bounded_input(plan["source_only_preparation_rebind"], budget)
    before = bounded_input(proof["previous_plan"], budget)
    if (proof["status"] != "passed" or proof["model_calls"] or proof["source"] != plan["initial_executor"]
            or proof["previous_source"] != before["initial_executor"]
            or set(proof["source_delta"]) != REBIND_SOURCE
            or {key: value for key, value in plan.items() if key not in REBIND_FIELDS}
            != {key: value for key, value in before.items() if key not in REBIND_FIELDS}):
        raise ValueError("the bounded source rebind changed the prepared scientific contract")
    prepared = bounded_input(proof["completed_preparation"], budget)
    if (prepared["status"] != "completed" or prepared["prior_attempts"] != 1
            or prepared["identity"] != before["inputs_identity"]
            or proof["prior_preparation_used"] != {key: prepared["used"][key] + prepared["prior_used"][key]
                                                 for key in CPU_CAPS}):
        raise ValueError("the source rebind lost the complete preceding preparation usage")
    return proof


def rebind_prepared(previous_ref, decision, evidence, output):
    """Reuse completed model-free data preparation for a narrowly bound report repair."""
    output = Path(output).resolve()
    previous_root = Path(previous_ref["manifest"]).parent
    previous = bounded_input(previous_ref)
    if (previous["schema"] != SCHEMA or "source_only_preparation_rebind" in previous
            or (previous_root / "attempts").exists()
            or Path(decision["manifest"]).parent != output):
        raise ValueError("one owned report repair of an unexecuted prepared study is required")
    old_source = bounded_input(previous["initial_executor"])
    before = {key.removeprefix("ncm_lab/"): value for key, value in old_source["files"].items()
              if key.startswith("ncm_lab/") and key.endswith(".py")}
    after = source_identity()
    delta = {key: dict(before=before.get(key), after=after.get(key)) for key in before.keys() | after.keys()
             if before.get(key) != after.get(key)}
    if set(delta) != REBIND_SOURCE or any(value["before"] is None or value["after"] is None for value in delta.values()):
        raise ValueError("source outside the registered report and preparation routing repair changed")
    prepared_ref = reference(previous_root / "ledgers/prepare/attempt-02.json")
    prepared = bounded_input(prepared_ref)
    used = {key: prepared["used"][key] + prepared["prior_used"][key] for key in CPU_CAPS}
    desired = dict(read_bytes=128 * MIB, write_bytes=32 * MIB, retained_bytes=16 * MIB, files=8192,
                   solver_nodes=1, candidates=1, tokenizer_positions=1)
    caps = {key: min(desired[key], 2 * CPU_CAPS[key] - used[key]) for key in CPU_CAPS}
    executor = panels.snapshot(output)
    identity = canonical([SCHEMA, "source_rebind", previous_ref, decision, evidence, executor, used])
    path = output / "plan.json"
    if path.exists():
        result = bounded_input(reference(path))
        if result["inputs_identity"] != identity:
            raise ValueError("immutable source-only preparation rebind inputs changed")
        verify_rebind(result)
        return reference(path)
    limits = dict(attempts=1, per_attempt=caps, aggregate=caps, wall_seconds=180, stall_seconds=14400)
    with Phase(output, "source_rebind", identity, limits).open() as budget:
        if (prepared["status"] != "completed" or prepared["prior_attempts"] != 1
                or prepared["identity"] != previous["inputs_identity"]
                or len(prepared.get("carry_receipts", [])) != 1
                or bounded_input(prepared["carry_receipts"][0], budget)["used"] != prepared["prior_used"]):
            raise ValueError("the two original preparation attempts must remain closed")
        incident = bounded_input(evidence, budget)
        if incident["model_calls"] or incident["status"] != "validated_repair_required":
            raise ValueError("model-free prospective repair evidence is required")
        raw(decision["manifest"], limit=64 * 1024, budget=budget)
        source_bytes = sum((Path(old_source["source_root"]) / key).stat().st_size for key in old_source["files"])
        budget.charge(read_bytes=source_bytes, write_bytes=source_bytes, retained_bytes=source_bytes,
                      files=len(old_source["files"]))
        ledger = previous_root / "metadata-read-reservations.json"
        with panels.kernel_lock(ledger.with_suffix(".lock")):
            intake_ref = reference(ledger, budget)
            intake = bounded_input(intake_ref, budget)
            write(output / ledger.name, intake, budget=budget)
        proof = write(output / "source-rebind.json", dict(status="passed", model_calls=0,
                      previous_plan=previous_ref, previous_source=previous["initial_executor"], source=executor,
                      source_delta=delta, evidence=evidence, completed_preparation=prepared_ref,
                      prior_preparation_used=used, metadata_intake_from=intake_ref,
                      carried_metadata_read_reservations=intake["total"], scientific_contract_unchanged=True), budget=budget)
        plan = dict(previous, decision=decision, initial_executor=executor, inputs_identity=identity,
                    source_only_preparation_rebind=proof)
        plan["identity"] = canonical({key: value for key, value in plan.items() if key != "identity"})
        verify_rebind(plan, budget)
        result = write(path, plan, budget=budget)
        budget.record.update(result=result, model_calls=0, prior_preparation_used=used)
        budget.durable()
    return result


def preparation_parent(parent_ref, budget):
    parent = bounded_input(parent_ref, budget)
    root = Path(parent_ref["manifest"]).parent
    audit_ref = reference(root / "evaluation-audit.json", budget)
    audit = bounded_input(audit_ref, budget)
    report = bounded_input(audit["report"], budget)
    if (parent["schema"] != PARENT_SCHEMA or parent["origin"] != "real_model"
            or parent["optimization"]["steps"] != 1500 or parent["fitting_numerics"] != fitting_numerics()
            or audit["status"] != "passed" or audit["plan"] != parent_ref
            or (audit["new_passes"], audit["reused_passes"]) != (3096, 6000)
            or checked(audit["guard"], budget)["status"] != "completed"
            or report["joint_execution_candidate"] or report["recipe_component_candidate"]):
        raise ValueError("the closed audited goal-state comparison is required")
    publications = {job: reference(root / f"results-{job}.json", budget)
                    for job in ("targets", "train_exposure", *PARENT_PASSES, "compare")}
    for job, ref in publications.items():
        owned(parent_ref, parent, job, ref, budget)
    fitted = checked(publications["train_exposure"], budget)["result"]
    if (fitted["completed_steps"] != 1500 or fitted["weights_sha256"]
            != "956ca08d3fcf5ca9fd656e21b062a2ad2444e84f35d6b2b311b2c29e14cfcb8d"
            or fitted["exposures"]["supervised_positions"] != 79669
            or fitted["exposures"]["terminal_anchors"] != 3889):
        raise ValueError("the exact matched Exposure endpoint must remain available")
    return parent, audit_ref, publications


def blocked_roots(parent, corpus, cases, budget):
    assay = bounded_input(parent["baseline_plan"], budget)
    previous = bounded_input(assay["predecessor"], budget)
    original = bounded_input(previous["input_plan"], budget)
    source = bounded_input(original["dataset"], budget)["records"]
    roots = {row["root_id"] for row in source if row["suite"] == "maze"}
    roots.update(row["group_id"] for row in corpus["records"] if row["family"] == "maze")
    roots.update(case["root_id"] for case in cases if case["suite"] == "maze")
    return roots


def prepare(parent_ref, decision, output, *, carry=()):
    output = Path(output).resolve()
    executor = panels.snapshot(output)
    admission = canonical([SCHEMA, parent_ref, decision, executor, list(carry)])
    path = output / "plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != admission:
            raise ValueError("immutable spatial-input preparation inputs changed")
        return reference(path)
    if len(carry) > 1:
        raise ValueError("the two-attempt preparation allowance is exhausted")
    for ref in carry:
        prior = Path(ref["manifest"])
        if (prior.parents[3] != output.parent or prior.parents[2] == output
                or prior.name != "attempt-01.json" or checked(ref)["status"] != "failed"
                or (prior.parents[2] / "plan.json").exists()):
            raise ValueError("a diagnosed preparation retry must retain its failed sibling")
    phase = Phase(output, "prepare", admission, dict(attempts=2, per_attempt=CPU_CAPS,
                  aggregate={key: 2 * value for key, value in CPU_CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400), carry_receipts=carry)
    with phase.open() as budget:
        if Path(decision["manifest"]).parent != output or reference(decision["manifest"], budget) != decision:
            raise ValueError("an owned immutable accepted EDR is required")
        raw(decision["manifest"], limit=64 * 1024, budget=budget)
        parent, audit_ref, publications = preparation_parent(parent_ref, budget)
        tokenizer = RealTokenizer(dict(asset_root=parent["asset_root"], settings=parent["inputs"]["settings"]))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the real pinned tokenizer is required")
        old = bounded_input(parent["corpus"], budget)
        old_draws = bounded_input(parent["draws"], budget)
        panel = bounded_input(parent["goal_state"]["panel"], budget)
        earlier = bounded_input(parent["goal_state"]["parent"], budget)
        legacy = bounded_input(parent["evaluation_roster"], budget)["cases"]
        orientation = bounded_input(earlier["orientation"]["panel"], budget)["cases"]
        cases = [*legacy, *orientation, *panel["cases"]]
        if len(cases) != 420:
            raise ValueError("the complete original 420-case roster is required")
        work = WorkLease(budget)
        corpus, overlay, draws, audit = transform_training(old, old_draws, tokenizer, work)
        fit, selected_pairs = fit_cases(panel, old["records"], tokenizer, work)
        tables = [table_case(case, tokenizer, work) for case in cases
                  if case["suite"] == "maze" and case["role"] in ("solve", "fit_solve")]
        verify_evaluation_tables(tables)
        switches = build_switches(panel, blocked_roots(parent, old, cases, budget), tokenizer, work)
        added = [*(original_case(case) for case in fit),
                 *(entry["raster"] for entry in switches["records"]), *tables,
                 *(table_case(case, tokenizer, work) for case in fit),
                 *(entry["table"] for entry in switches["records"])]
        all_cases = [*cases, *added]
        if (len(added), len(all_cases), len({case["id"] for case in all_cases}),
                len({prompt_identity(case) for case in all_cases})) != (422, 842, 842, 842):
            raise ValueError("the complete representation-qualified crossover roster differs")
        trained = {canonical(row["prompt_ids"]) for row in overlay["records"]}
        overlap = [case for case in tables if canonical(case["variants"]["legacy"]["prompt_ids"]) in trained]
        if len(overlap) != 24 or any(case["role"] != "fit_solve" for case in overlap):
            raise ValueError("table evaluation overlap is restricted to the 24 declared exposed questions")
        corpus_ref = write(output / "corpus.json", corpus, budget=budget)
        draws_ref = write(output / "draws.json", draws, budget=budget)
        rows = {row["id"]: row for row in corpus["records"]}
        states = rebind_states(bounded_input(parent["goal_state"]["states"], budget), old_draws, draws,
                               corpus["records"], corpus_ref, draws_ref)
        mixed = [draw_for(draw, rows[draw["id"]]) for draw in parent["goal_state"]["mixed_gate"]]
        largest = max((draw for batch in draws for draw in batch if rows[draw["id"]]["family"] == "maze"),
                      key=lambda draw: (len(rows[draw["id"]]["prompt_ids"]), draw["id"], draw["start"]))
        mixed[-1] = largest
        if len({view_key(draw) for draw in mixed}) != 8:
            raise ValueError("the maximum-table mixed gate must have eight distinct views")
        state_contract = dict(parent["goal_state"],
                              states=write(output / "verified-states.json", states, budget=budget),
                              mixed_gate=mixed, relation_coefficients=dict(exposure=0.0))
        training_ids = {row["id"] for row in overlay["records"]}
        alignment = [key for key in checked(publications["targets"], budget)["result"]["independent_prefix_alignment"]]
        if len(alignment) != 8 or not set(alignment) <= training_ids:
            raise ValueError("all eight original alignment IDs must receive changed prompt targets")
        spatial = dict(parent=parent_ref, audit=audit_ref, publications=publications,
                       original_corpus=parent["corpus"], original_draws=parent["draws"],
                       overlay=write(output / "overlay.json", overlay, budget=budget),
                       core=write(output / "core-roster.json", dict(cases=cases), budget=budget),
                       added=write(output / "added-roster.json", dict(cases=added), budget=budget),
                       switches=write(output / "wall-switches.json", switches, budget=budget),
                       fit_pairs=write(output / "fit-pairs.json", dict(pairs=selected_pairs, cases=fit), budget=budget),
                       alignment=alignment, expected_new_passes=4214, exact_core_reuses=1680,
                       exact_context_reuses=9096, prompt_source_positions=10667285)
        fitted = checked(publications["train_exposure"], budget)["result"]
        spatial["exposure_metrics"] = reference(Path(parent_ref["manifest"]).parent / "attempts" /
                                                 "train_exposure" / fitted["attempt"] / "metrics.jsonl", budget)
        excluded = {"identity", "goal_state", "source_only_preparation_rebind", "prepared_target_cache",
                    "orientation", "constraints", "concentration", "recovery_proof", "carried_target_cache"}
        core = {key: value for key, value in parent.items() if key not in excluded}
        core.update(schema=SCHEMA, inputs_identity=admission, decision=decision, initial_executor=executor,
                    corpus=corpus_ref, draws=draws_ref, draw_audit=audit, goal_state=state_contract,
                    spatial_input=spatial, limits=limits(), reserve_free_bytes=RESERVE,
                    admission_free_bytes=INITIAL_FREE, write_scopes=MODEL_SCOPES,
                    scope_write_limits=dict(candidate=176 * GIB, exposure_control=16 * GIB,
                                            original=16 * GIB, comparison=128 * MIB))
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record.update(result=result, actual_cpu_work=work.actual,
                             tokenizer_positions=budget.used["tokenizer_positions"])
        budget.durable()
    return result
