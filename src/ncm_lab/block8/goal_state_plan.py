"""Seal dense goal-conditioned fitting and verified hierarchy supervision."""

from pathlib import Path

from . import panel_evaluation as panels
from .concentration_plan import owned
from .constraint_data import view_key
from .constraint_plan import sources
from .goal_state_data import ARMS, WITNESS, dense_schedule, goal_bank
from .goal_state_loss import basis_identity, readout_basis
from .goal_state_probe_data import build_probe_panel
from .goal_state_targets import build_states
from .interface_plan import GIB, MIB, RETENTION_RESERVE, fitting_numerics
from .maze_orientation_plan import SCHEMA as PREVIOUS_SCHEMA
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, raw, read, reference, write


SCHEMA = "block8_goal_state_v1"
CONTROL_EVALUATIONS = ("eval_crossed_goals", "eval_original_goals")
JOBS = ("targets", *(f"{job}_{arm}" for arm in ARMS for job in
                    ("gate", "restore", "retire_gate", "train", "retire_train", "eval", "probe")),
        *CONTROL_EVALUATIONS, "compare")
PASS_COUNTS = dict(eval_exposure=1260, eval_state_supervised=1260,
                   eval_crossed_goals=432, eval_original_goals=144)
PER_ARM = dict(asset_read_bytes=(512 * GIB, 2304 * GIB), metadata_reads=(6 * GIB, 36 * GIB),
               metadata_files=(48000, 250000), evaluation_passes=(1260, 1400),
               diagnostic_calls=(1024, 1152), evaluation_model_loads=(1, 4), sandbox_calls=(96, 160))


def limits():
    counters = dict(asset_read_bytes=(512 * GIB, 6144 * GIB), metadata_reads=(6 * GIB, 100 * GIB),
                    metadata_files=(48000, 650000), teacher_calls=(512, 1024),
                    evaluation_passes=(1260, 3360), diagnostic_calls=(1024, 2304),
                    evaluation_model_loads=(1, 12), sandbox_calls=(96, 320),
                    bootstrap_draws=(40_000_000, 80_000_000), ridge_fits=(48, 96),
                    diagnostic_head_applications=(16000, 32000), goal_fit_updates=(1500, 3250),
                    control_evaluation_passes=(432, 640), control_evaluation_model_loads=(1, 4))
    for arm in ARMS:
        counters.update({arm + "_updates": (1500, 1750), arm + "_gate_updates": (3, 8)})
        counters.update({arm + "_" + key: value for key, value in PER_ARM.items()})
    return dict(per_attempt_calls=90000, per_model_calls=185000, aggregate_calls=440000,
                per_attempt_source_positions=65_000_000, per_model_source_positions=150_000_000,
                aggregate_source_positions=360_000_000, per_attempt_answer_canvas=300000,
                per_model_answer_canvas=750000, aggregate_answer_canvas=1_800_000,
                per_attempt_storage=34_000_000_000, per_model_storage=34_000_000_000,
                aggregate_storage=54_000_000_000, per_attempt_writes=112 * GIB,
                per_model_writes=176 * GIB, aggregate_writes=400 * GIB, max_worker_log_bytes=16 * MIB,
                extra={key: dict(per_attempt=attempt, aggregate=total)
                       for key, (attempt, total) in counters.items()})


def mixed_gate(corpus, draws, panel, states, eos):
    rows = {row["id"]: row for row in corpus["records"]}
    bank = {view_key(draw): draw for batch in draws for draw in batch}
    pair = next(pair for pair in panel["pairs"] if pair["split"] == "train" and pair["detour"])
    chosen = [next(draw for draw in bank.values() if draw["id"] == key and draw["start"] == 0)
              for key in pair["members"]]
    chosen.append(next(draw for draw in bank.values() if rows[draw["id"]]["family"] == "maze"
                       and draw["start"] > 0 and any(value["fields"][0]["value"] in (0, 3)
                       for value in states["targets"][view_key(draw)]["late"])))
    chosen.append(next(draw for draw in bank.values() if draw["length"] < 8
                       and rows[draw["id"]]["answer_ids"][draw["start"] + draw["length"] - 1] in eos
                       and draw not in chosen and draw["pool"] == "copy"))
    chosen.append(next(draw for draw in bank.values() if rows[draw["id"]]["family"] == "sudoku"
                       and states["targets"][view_key(draw)]["eligible"]))
    chosen.extend(next(draw for draw in bank.values() if draw["pool"] == pool) for pool in ("long", "short"))
    chosen.append(next(draw for draw in bank.values() if draw["pool"] == "copy" and draw not in chosen))
    if len(chosen) != 8 or len({view_key(draw) for draw in chosen}) != 8:
        raise ValueError("the mixed state-supervision gate requires eight distinct registered views")
    return chosen


def preparation_inputs(parent_ref, budget):
    previous = Path(parent_ref["manifest"]).parent
    audit_ref = reference(previous / "evaluation-audit.json", budget)
    parent, audit = checked(parent_ref, budget), checked(audit_ref, budget)
    report = checked(audit["report"], budget)
    if (parent["schema"] != PREVIOUS_SCHEMA or parent["origin"] != "real_model"
            or parent["optimization"]["steps"] != 1000 or parent["fitting_numerics"] != fitting_numerics()
            or audit["status"] != "passed" or audit["plan"] != parent_ref
            or (audit["new_passes"], audit["reused_passes"]) != (1896, 4104)
            or any(report[key] for key in ("paired_response_gate", "transfer_gate", "complete_solve_gate"))
            or checked(audit["guard"])["status"] != "completed"):
        raise ValueError("a closed audited orientation comparison is required")
    publications = {stage: reference(previous / f"results-{stage}.json", budget)
                    for stage in ("targets", "train_crossed", "eval_crossed", "compare")}
    for stage, ref in publications.items():
        owned(parent_ref, parent, stage, ref, budget)
    return parent, audit_ref, publications


def prepare(parent_ref, decision, output, *, carry=()):
    output = Path(output).resolve()
    executor = panels.snapshot(output)
    admission = canonical([SCHEMA, parent_ref, decision, executor, list(carry), WITNESS])
    path = output / "plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != admission:
            raise ValueError("immutable goal-state preparation inputs changed")
        return reference(path)
    caps = dict(read_bytes=GIB, write_bytes=128 * MIB, retained_bytes=128 * MIB, files=32768,
                solver_nodes=250_000_000, candidates=10000, tokenizer_positions=5_000_000)
    if len(carry) > 1:
        raise ValueError("the two-attempt goal-state preparation allowance is exhausted")
    for ref in carry:
        prior = Path(ref["manifest"])
        if (prior.parents[3] != output.parent or prior.parents[2] == output
                or prior.name != "attempt-01.json" or checked(ref)["status"] != "failed"
                or (prior.parents[2] / "plan.json").exists()):
            raise ValueError("goal-state retry requires its preserved failed sibling")
    stage = Phase(output, "prepare", admission, dict(attempts=2, per_attempt=caps,
                  aggregate={key: 2 * value for key, value in caps.items()}, wall_seconds=3600,
                  stall_seconds=14400), carry_receipts=carry)
    with stage.open() as budget:
        if Path(decision["manifest"]).parent != output or reference(decision["manifest"], budget) != decision:
            raise ValueError("an owned immutable Experimental Decision Record is required")
        raw(decision["manifest"], limit=64 * 1024, budget=budget)
        parent, audit_ref, publications = preparation_inputs(parent_ref, budget)
        settings, train_sources, heldouts = sources(parent, budget)
        tokenizer = RealTokenizer(checked(settings, budget))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the actual pinned tokenizer is required")
        corpus = checked(parent["corpus"], budget)
        legacy = checked(parent["evaluation_roster"], budget)["cases"]
        old_panel = checked(parent["orientation"]["panel"], budget)["cases"]
        assay = checked(parent["baseline_plan"], budget)
        earlier = checked(assay["predecessor"], budget)
        original = checked(earlier["input_plan"], budget)
        all_original = checked(original["dataset"], budget)["records"]
        blocked = {row["root_id"] for row in all_original if row["suite"] == "maze"}
        blocked.update(row["group_id"] for row in corpus["records"] if row["family"] == "maze")
        blocked.update(case["root_id"] for case in [*legacy, *old_panel] if case["suite"] == "maze")
        prompts = {canonical(variant["prompt_ids"]) for case in [*legacy, *old_panel]
                   for variant in case["variants"].values()}
        prompts.update(canonical(row["prompt_ids"]) for row in corpus["records"])
        if (len(blocked), len(prompts)) != (192, 1551):
            raise ValueError("the independent witness exclusion inventory differs")
        work = WorkLease(budget)
        pairs, certificate = goal_bank(blocked, prompts, tokenizer, work)
        prior_draws = parent["orientation"]["training"]["crossed"]["draws"]
        records, overlay, draws, audit, panel = dense_schedule(
            corpus, checked(prior_draws, budget), pairs, tokenizer, work)
        states = build_states(records, draws, tokenizer, work)
        mixed = mixed_gate(records, draws, panel, states, tokenizer.eos_ids)
        probes = build_probe_panel(records, panel, checked(parent["orientation"]["panel"], budget),
                                   legacy, tokenizer, work)
        basis = readout_basis()
        corpus_ref = write(output / "corpus.json", records, budget=budget)
        draws_ref = write(output / "draws.json", draws, budget=budget)
        values = dict(parent=parent_ref, audit=audit_ref, publications=publications,
                      prior_draws=prior_draws, overlay=write(output / "overlay.json", dict(corpus, records=overlay), budget=budget),
                      original_target_corpus=parent["corpus"], original_targets=publications["targets"],
                      panel=write(output / "goal-panel.json", panel, budget=budget),
                      probes=write(output / "probe-panel.json", probes, budget=budget),
                      selection=write(output / "selection.json", certificate, budget=budget),
                      states=write(output / "verified-states.json", dict(states, corpus=corpus_ref, draws=draws_ref), budget=budget),
                      basis=dict(sha256=basis_identity(basis), rows=48, width=384, formula="dct_nonconstant_orthonormal_v1"),
                      mixed_gate=mixed, new_passes=3096, exact_reused_passes=6000,
                      relation_coefficients=dict(exposure=0.0, state_supervised=0.05))
        optimization = dict(parent["optimization"], steps=1500)
        core = {key: value for key, value in parent.items()
                if key not in ("identity", "orientation", "constraints", "concentration", "source_only_preparation_rebind")}
        core.update(schema=SCHEMA, inputs_identity=admission, decision=decision, initial_executor=executor,
                    corpus=corpus_ref, draws=draws_ref, draw_audit=audit, goal_state=values,
                    optimization=optimization, limits=limits(), admission_free_bytes=84_000_000_000,
                    reserve_free_bytes=RETENTION_RESERVE)
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record.update(result=result, actual_cpu_work=work.actual,
                             tokenizer_positions=budget.used["tokenizer_positions"])
        budget.durable()
    return result
