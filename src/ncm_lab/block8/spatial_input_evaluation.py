"""Owned crossover outcomes and explicit projections onto semantic cohorts."""

from collections import defaultdict
from types import SimpleNamespace

from .concentration_plan import owned
from .goal_state_evaluation import evaluation_inputs as parent_inputs
from .goal_state_evaluation import historical_context
from .goal_state_data import ARMS as PARENT_ARMS
from .goal_state_plan import PASS_COUNTS as PARENT_PASSES
from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix
from .spatial_input_plan import PASS_COUNTS, bounded_input
from .structured_eval.runtime import checked
from .structured_eval.serialization_execution import run_profiles


def evaluation_inputs(plan, job, fitted, budget):
    contract = plan["spatial_input"]
    assay = bounded_input(plan["baseline_plan"], budget)
    base = assay["profiles"][:2]
    if [profile["mode"] for profile in base] != ["native", "causal"]:
        raise ValueError("the registered native and same-weight causal policies are required")
    if job.startswith("eval_candidate_"):
        if fitted is None or fitted["training_arm"] != "exposure" or fitted["completed_steps"] != 1500:
            raise ValueError("the single fixed zero-state candidate endpoint is required")
        profiles = adapted(base, "spatial_input", fitted)
        roster = contract["core" if job == "eval_candidate_legacy" else "added"]
    elif job == "eval_exposure_added":
        parent = bounded_input(contract["parent"], budget)
        fitted = owned(contract["parent"], parent, "train_exposure",
                       contract["publications"]["train_exposure"], budget)
        profiles, roster = adapted(base, "exposure", fitted), contract["added"]
    elif job == "eval_original_added":
        original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
        if original["id"] != "original-causal" or original["mode"] != "causal":
            raise ValueError("the pinned original Qwen causal profile is required")
        profiles, roster = [original], contract["added"]
    else:
        raise ValueError("a registered crossover evaluation job is required")
    return profiles, bounded_input(roster, budget)["cases"]


def evaluate(run, plan, job, fitted):
    budget = EvaluationMeter(run)
    profiles, cases = evaluation_inputs(plan, job, fitted, budget)
    count = len(matrix(profiles, cases))
    if count != PASS_COUNTS[job]:
        raise ValueError("the complete fresh crossover matrix differs from its declared scope")
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=count))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases),
                                run.root / "evaluations" / job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in profiles],
                raw_passes=len(values), artifacts=refs)


def prior_context(plan, budget):
    contract = plan["spatial_input"]
    parent_ref = contract["parent"]
    parent = bounded_input(parent_ref, budget)
    audit = bounded_input(contract["audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != parent_ref
            or any(plan[key] != parent[key] for key in
                   (*CONTRACT, "checkpoint", "expected_initial_fingerprint", "inventory", "optimization",
                    "fitting_numerics", "eos_ids", "teacher", "codec", "baseline", "baseline_plan",
                    "original_dataset", "asset_root", "inputs", "seed"))):
        raise ValueError("control reuse requires exact checkpoint, training and inference contracts")
    earlier, registered, legacy, cases, edits, tracking, walls = historical_context(parent, budget)
    panel = bounded_input(parent["goal_state"]["panel"], budget)
    goals = {case["id"]: case for case in panel["cases"]}
    all_cases = {**cases, **goals}
    if len(all_cases) != 420:
        raise ValueError("the complete parent question roster must remain disjoint")
    rows = defaultdict(list)
    for source in (tracking, walls):
        for name, values in source.items():
            rows[name].extend(values)
    fits = {}
    for arm in PARENT_ARMS:
        training_ref = audit["stages"][arm]["endpoint"]["training"]
        fits[arm] = owned(parent_ref, parent, "train_" + arm, training_ref, budget)
    for job in PARENT_PASSES:
        value = owned(parent_ref, parent, job, contract["publications"][job], budget)
        profiles, roster, _ = parent_inputs(parent, job, fits.get(job.removeprefix("eval_")), budget)
        parsed = collect(parent_ref, value["cases"], profiles, roster, budget)
        if len(parsed) != PARENT_PASSES[job]:
            raise ValueError("a reused parent evaluation is incomplete")
        for body in parsed.values():
            rows[body["profile"]].append(body)
    if sum(map(len, rows.values())) != 9096:
        raise ValueError("the complete audited 9096-pass historical context is required")
    return SimpleNamespace(parent=parent, parent_ref=parent_ref, report=checked(audit["report"], budget),
                           legacy=legacy, cases=all_cases, panel=panel, edits=edits, rows=rows)


def assemble(run, plan, fitted, measurements, budget):
    context = prior_context(plan, budget)
    core = bounded_input(plan["spatial_input"]["core"], budget)["cases"]
    added = bounded_input(plan["spatial_input"]["added"], budget)["cases"]
    if {case["id"]: case for case in core} != context.cases:
        raise ValueError("the unchanged core roster differs from the audited parent")
    all_cases = {case["id"]: case for case in [*core, *added]}
    if len(all_cases) != 842 or set(context.cases) & {case["id"] for case in added}:
        raise ValueError("the distinct raster and table case namespace is incomplete")
    fresh, calls = 0, 0
    for job in PASS_COUNTS:
        result = measurements[job]
        profiles, roster = evaluation_inputs(plan, job, fitted if job.startswith("eval_candidate_") else None, budget)
        values = collect(run.plan_ref, result["cases"], profiles, roster, budget)
        if len(values) != PASS_COUNTS[job] or result["raw_passes"] != len(values):
            raise ValueError("all fresh crossover outcomes must complete before comparison")
        for body in values.values():
            context.rows[body["profile"]].append(body)
            calls += body["work"]["backbone_calls"]
        fresh += len(values)
    if fresh != 4214:
        raise ValueError("the required 4214 fresh passes are incomplete")
    for name in ("spatial_input-native", "spatial_input-causal", "exposure-native", "exposure-causal", "original-causal"):
        values = context.rows[name]
        keys = {(row["record_id"], row["kind"], row["encoding"]) for row in values}
        wanted = 1684 if name.endswith("-native") else 842
        if len(values) != wanted or len(keys) != wanted:
            raise ValueError("every measured model must cover the complete distinct crossover roster")
    context.core, context.added, context.all_cases = core, added, all_cases
    context.fresh_passes, context.realized_model_calls = fresh, calls
    return context


def cohort(context, profile, semantic_ids, representation):
    """Project immutable outcomes onto one requested input for each semantic case."""
    requested = list(semantic_ids)
    if representation not in ("raster", "table") or len(requested) != len(set(requested)):
        raise ValueError("a unique semantic cohort and registered representation are required")
    aliases = {}
    for case in context.all_cases.values():
        details = case.get("spatial_input", dict(representation="raster", semantic_id=case["id"]))
        key = details["representation"], details["semantic_id"]
        if key in aliases:
            raise ValueError("representation-qualified case IDs must form a bijection")
        aliases[key] = case
    selected = {}
    for key in requested:
        actual = aliases.get((representation, key))
        if actual is None:
            actual = aliases.get(("raster", key))
            if (actual is None or representation == "table" and actual["suite"] == "maze"
                    and actual["role"] in ("solve", "fit_solve")):
                raise ValueError("the complete requested semantic cohort is missing")
        selected[actual["id"]] = key, actual
    rows, cases = [], {}
    for body in context.rows[profile]:
        if body["record_id"] not in selected:
            continue
        semantic, case = selected[body["record_id"]]
        rows.append(dict(body, record_id=semantic, measurement_record_id=body["record_id"],
                         input_representation=representation))
        cases[semantic] = dict(case, id=semantic)
    expected = len(requested) * (2 if profile.endswith("-native") else 1)
    if len(rows) != expected or set(cases) != set(requested):
        raise ValueError("semantic projection must retain every free and applicable replay result")
    return rows, cases
