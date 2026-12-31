"""Measure ordinary supervision against matched copy, uniform and pinned Qwen controls."""

from collections import defaultdict

from .interface_evaluation import EvaluationMeter, contrast, scores
from .structured_eval.runtime import canonical, checked
from .structured_eval.serialization_data import SUITES
from .structured_eval.serialization_execution import run_profiles
from .structured_eval.serialization_results import oracle_summary, structured_summary


CONTRACT = ("tokenizer", "inference_policy", "max_context_tokens", "language_context_tokens", "sandbox")
EVALUATIONS = ("eval_ordinary_causal", "eval_ordinary_joint", "eval_copy_causal", "eval_copy_joint",
               "eval_uniform", "eval_original_ordinary")


def owned_copy(plan, job, budget=None):
    sources = plan["ordinary_supervision"]
    value = checked(sources["copy_results"][job], budget)
    parent = checked(sources["copy_plan"], budget)
    if value["plan_identity"] != parent["identity"] or value["sha256"] != canonical(value["result"]):
        raise ValueError("the sealed copy-stage publication differs")
    return value["result"]


def adapted(base, arm, fitted):
    return [dict(profile, id=f"{arm}-{profile['mode']}", export=fitted["export"],
                 fingerprint=fitted["weights_sha256"]) for profile in base]


def jobs(plan, training, budget=None):
    assay = checked(plan["baseline_plan"], budget)
    baseline = assay["profiles"][:2]
    original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
    if [profile["mode"] for profile in baseline] != ["native", "causal"] or original["mode"] != "causal":
        raise ValueError("matched uniform decoding and pinned Qwen profiles required")
    return dict(eval_ordinary_causal=(adapted(baseline, "causal_ordinary", training["causal_copy"]), None),
                eval_ordinary_joint=(adapted(baseline, "joint_ordinary", training["joint_copy"]), None),
                eval_copy_causal=(adapted(baseline, "causal_copy", owned_copy(plan, "train_causal_copy", budget)),
                                  {"fit_solve"}),
                eval_copy_joint=(adapted(baseline, "joint_copy", owned_copy(plan, "train_joint_copy", budget)),
                                 {"fit_solve"}),
                eval_uniform=(baseline, {"fit", "fit_solve"}),
                eval_original_ordinary=([original], {"fit_solve"}))


def selected(cases, roles):
    return cases if roles is None else [case for case in cases if case["role"] in roles]


def matrix(profiles, cases):
    result = {}
    for profile in profiles:
        kinds = ("free", "gold_prefix") if profile["mode"] == "native" else ("free",)
        for case in cases:
            for encoding in case["variants"]:
                for kind in kinds:
                    key = (profile["id"], case["id"], encoding, kind)
                    if key in result:
                        raise ValueError("duplicate ordinary evaluation case binding")
                    result[key] = (profile, case)
    return result


def evaluate(run, plan, job, training):
    budget = EvaluationMeter(run)
    roster = checked(plan["evaluation_roster"], budget)
    profiles, roles = jobs(plan, training, budget)[job]
    cases = selected(roster["cases"], roles)
    num = len(matrix(profiles, cases))
    expected = dict(zip(EVALUATIONS, (648, 648, 72, 72, 144, 24), strict=True))
    if num != expected[job]:
        raise ValueError("fresh evaluation subset differs from the fixed study budget")
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=num))
    values, refs = run_profiles(run.plan_ref, configured, dict(roster, cases=cases),
                                run.root/"evaluations"/job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in profiles], raw_passes=len(values), artifacts=refs)


def collect(plan_ref, refs, profiles, cases, budget, *, legacy_only=False):
    expected = matrix(profiles, cases)
    if legacy_only:
        expected = {key: pair for key, pair in expected.items() if key[2] != "compact"}
    found = {}
    for ref in refs:
        value = checked(ref, budget)
        body = value["body"]
        key = tuple(body[field] for field in ("profile", "record_id", "encoding", "kind"))
        if legacy_only and key[2] == "compact":
            continue
        if key in found or key not in expected:
            raise ValueError("unexpected, repeated or mismatched ordinary evaluation case")
        profile, case = expected[key]
        case_key = canonical([case["id"], case["root_id"], body["encoding"], body["kind"]])
        if (value["contract"] != canonical([plan_ref, profile["id"], case_key, canonical(case)])
                or value["sha256"] != canonical(body) or body["weights_sha256"] != profile["fingerprint"]
                or any(body[k] != case[k] for k in ("root_id", "suite", "difficulty", "role"))):
            raise ValueError("evaluation contract, endpoint fingerprint or case identity differs")
        if any(key in profile for key in ("answer_separation", "spatial_state", "slot_queries")) and (
                body.get("inference_extension") != profile["inference_extension"]):
            raise ValueError("the answer-geometry inference identity changed")
        found[key] = body
    if found.keys() != expected.keys():
        raise ValueError("the bound evaluation roster is incomplete")
    return found


def prior_outcomes(plan, new_cases, job_profiles, budget):
    copy = plan["ordinary_supervision"]["copy_plan"]
    copy_plan = checked(copy, budget)
    previous = checked(plan["baseline_plan"], budget)
    assay = checked(plan["baseline"], budget)
    if (any(plan[key] != other[key] for key in CONTRACT for other in (copy_plan, previous))
            or assay["plan"] != plan["baseline_plan"] or copy_plan["baseline"] != plan["baseline"]):
        raise ValueError("reused controls require the exact scorer, inference and tokenizer contract")
    copy_cases = checked(copy_plan["evaluation_roster"], budget)["cases"]
    assay_cases = checked(previous["roster"], budget)["cases"]
    if (selected(new_cases, {"fit_solve"}) != new_cases[len(copy_cases):]
            or new_cases[:len(copy_cases)] != copy_cases
            or copy_cases[:len(assay_cases)] != [dict(case, variants={
                k: v for k, v in case["variants"].items() if k != "compact"}) for case in assay_cases]):
        raise ValueError("evaluation reuse requires identical case prompts, semantics and horizons")
    outcomes = collect(plan["baseline_plan"], assay["cases"], previous["profiles"], assay_cases,
                       budget, legacy_only=True)
    for label in ("causal", "joint"):
        prior = owned_copy(plan, f"eval_{label}_copy", budget)
        outcomes.update(collect(copy, prior["cases"], job_profiles[f"eval_copy_{label}"][0], copy_cases, budget))
    original = owned_copy(plan, "eval_original_fit", budget)
    outcomes.update(collect(copy, original["cases"], job_profiles["eval_original_ordinary"][0],
                            selected(copy_cases, {"fit"}), budget))
    return outcomes


def solve_effect(pairs):
    counts = {suite: pairs[suite]["solve"]["complete"] for suite in SUITES}
    nets = {suite: row["gains"]-row["losses"] for suite, row in counts.items()}
    macro = sum(row["difference"] for row in counts.values())/len(SUITES)
    passes = macro >= .125 and nets["graph"] >= 0 and sum(nets[s] for s in SUITES if s != "graph") >= 2
    return dict(macro_solve_change=macro, net_solved_roots=nets,
                solve_gate=passes and sum(value > 0 for value in nets.values()) >= 2)


def panel_details(rows, roster):
    categories = {case["id"]: case["difficulty"] for case in roster
                  if case["suite"] == "conceptarc" and case["role"] == "solve"}
    arc = {}
    for name, groups in (("dimension_preserving", {"Center", "CompleteShape"}),
                         ("dimension_changing", {"Count", "ExtractObjects"})):
        chosen = [row for row in rows if row["kind"] == "free" and categories.get(row["record_id"]) in groups]
        arc[name], _ = structured_summary(chosen)
        if arc[name]["roots"] != 2:
            raise ValueError("the frozen ConceptARC category roster differs")
    oracle = {}
    for role in ("copy", "solve", "fit", "fit_solve"):
        subsets = {suite: [row for row in rows if (row["kind"], row["suite"], row["role"])
                           == ("gold_prefix", suite, role)] for suite in SUITES}
        for suite, values in subsets.items():
            if values:
                oracle.setdefault(role, {})[suite] = oracle_summary(values)
    return dict(conceptarc_dimensions=arc, oracle_by_role=oracle)


def compare(run, plan, training, measurements):
    budget = EvaluationMeter(run)
    roster = checked(plan["evaluation_roster"], budget)["cases"]
    job_profiles = jobs(plan, training, budget)
    old = prior_outcomes(plan, roster, job_profiles, budget)
    new = {}
    for job, result in measurements.items():
        profiles, roles = job_profiles[job]
        values = collect(run.plan_ref, result["cases"], profiles, selected(roster, roles), budget)
        if values.keys() & (old.keys() | new.keys()):
            raise ValueError("fresh and reused evaluation passes overlap")
        new.update(values)
    registered = plan["ordinary_supervision"]
    if (len(new), len(old)) != (registered["new_passes"], registered["reused_passes"]):
        raise ValueError("ordinary evaluation new and reused pass counts differ")
    grouped = defaultdict(list)
    for body in (*old.values(), *new.values()):
        grouped[body["profile"]].append(body)
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in roster}
    result, outcomes = {}, {}
    for name, rows in grouped.items():
        if len(rows) != (216 if name.endswith("-causal") else 432):
            raise ValueError("every profile must have its complete bound roster")
        result[name], outcomes[name] = scores(rows)
        result[name].update(panel_details(rows, roster), weights_sha256=rows[0]["weights_sha256"],
                            new_passes=sum(key[0] == name for key in new),
                            reused_passes=sum(key[0] == name for key in old))
    for label in ("causal", "joint"):
        for mode in ("native", "causal"):
            name = f"{label}_ordinary-{mode}"
            row = result[name]
            for key, control in (("against_copy", f"{label}_copy-{mode}"),
                                 ("against_uniform", f"uniform_content_ce-{mode}")):
                details = contrast(row, outcomes[name], result[control], outcomes[control], roots, budget, plan["seed"])
                row[key] = dict(details, **solve_effect(details["paired_roots"]))
            row["heldin_solve_gate"] = all(row["structured"][suite]["fit_solve"]["root_counts"]["complete"]
                                           >= (4 if suite == "graph" else 3) for suite in SUITES)
    joint = result["joint_ordinary-native"]
    causal = result["causal_ordinary-causal"]
    return dict(profiles=result, new_passes=len(new), reused_passes=len(old),
                exact_reuse=dict(copy_plan=registered["copy_plan"], copy_audit=registered["copy_audit"],
                                 uniform_and_original_legacy=plan["baseline"]),
                optimizer_endpoint=plan["optimization"]["steps"], initial_checkpoint=plan["checkpoint"],
                native_minus_causal_solve_change=joint["against_copy"]["macro_solve_change"]
                - causal["against_copy"]["macro_solve_change"],
                primary_joint_native=dict(solve=joint["against_copy"]["solve_gate"],
                    copy_exactness=joint["against_copy"]["copy_gate"],
                    ordinary_admission_floor=joint["against_copy"]["admission_floor"],
                    retention=all(joint[key]["retention_gate"] for key in ("against_copy", "against_uniform")),
                    heldin_solve=joint["heldin_solve_gate"]),
                scope="One seed with repeated development roots and separate held-in panels",
                arc_scope="Dimension category coincides with ordinary training concept exposure")
