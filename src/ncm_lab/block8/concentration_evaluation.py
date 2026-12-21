"""Measure concentrated fit on the identical audited ordinary-study roster."""

from collections import defaultdict

from .concentration_data import FOCAL_SUITES
from .concentration_plan import owned
from .interface_evaluation import EvaluationMeter, contrast, scores
from .ordinary_evaluation import CONTRACT, EVALUATIONS, adapted, collect, jobs, matrix, panel_details, prior_outcomes
from .ordinary_evaluation import selected, solve_effect
from .structured_eval.execution import paired
from .structured_eval.runtime import checked
from .structured_eval.serialization_execution import run_profiles


def profiles(plan, fitted, budget):
    baseline = checked(plan["baseline_plan"], budget)["profiles"][:2]
    if [profile["mode"] for profile in baseline] != ["native", "causal"]:
        raise ValueError("expected matched native and causal decoding profiles")
    return adapted(baseline, "joint_concentrated", fitted)


def evaluate(run, plan, fitted):
    budget = EvaluationMeter(run)
    roster = checked(plan["evaluation_roster"], budget)
    selected_profiles = profiles(plan, fitted, budget)
    num = len(matrix(selected_profiles, roster["cases"]))
    if num != plan["concentration"]["new_passes"]:
        raise ValueError("concentrated evaluation geometry differs from the sealed roster")
    configured = dict(plan, fixture=False, profiles=selected_profiles, upper_bound=dict(cases=num))
    values, refs = run_profiles(run.plan_ref, configured, roster, run.root/"evaluations"/"eval_concentrated", budget)
    return dict(cases=refs, arms=[profile["id"] for profile in selected_profiles],
                raw_passes=len(values), artifacts=refs)


def controls(plan, roster, budget):
    locked = plan["concentration"]
    parent_ref = locked["parent"]
    parent = checked(parent_ref, budget)
    if any(plan[key] != parent[key] for key in (*CONTRACT, "evaluation_roster", "baseline_plan", "baseline")):
        raise ValueError("the concentrated fit must reuse the exact ordinary evaluation contract")
    refs = locked["publications"]
    fits = {arm: owned(parent_ref, parent, "train_"+arm, refs["train_"+arm], budget)
            for arm in ("causal_copy", "joint_copy")}
    configured = jobs(parent, fits, budget)
    values = prior_outcomes(parent, roster, configured, budget)
    for name in EVALUATIONS:
        measurement = owned(parent_ref, parent, name, refs[name], budget)
        selected_profiles, roles = configured[name]
        new = collect(parent_ref, measurement["cases"], selected_profiles, selected(roster, roles), budget)
        if new.keys() & values.keys():
            raise ValueError("ordinary control contains a repeated evaluation pass")
        values.update(new)
    if len(values) != locked["reused_passes"]:
        raise ValueError("the complete audited ordinary matrix is required")
    report = checked(locked["report"], budget)
    by_profile = defaultdict(list)
    for case in values.values():
        by_profile[case["profile"]].append(case)
    return report, by_profile


def fit_paired(outcome, anchor, roots, seed, budget):
    result = {}
    for suite in sorted(FOCAL_SUITES):
        a = outcome[suite]["fit_solve"]["complete"]
        b = anchor[suite]["fit_solve"]["complete"]
        result[suite] = paired(a, b, {key: roots[key] for key in a}, 1000, seed, budget)
    return result


def compare(run, plan, fitted, evaluation):
    budget = EvaluationMeter(run)
    roster = checked(plan["evaluation_roster"], budget)["cases"]
    old, groups = controls(plan, roster, budget)
    report, outcomes = {}, {}
    for name, rows in groups.items():
        observed, outcomes[name] = scores(rows)
        if any(observed[k] != old["profiles"][name][k] for k in ("structured", "language", "oracle")):
            raise ValueError("recounted scores differ from the audited ordinary control")
        report[name] = dict(old["profiles"][name], new_passes=0, reused_passes=len(rows))
    new_profiles = profiles(plan, fitted, budget)
    new = collect(run.plan_ref, evaluation["cases"], new_profiles, roster, budget)
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in roster}
    native, causal = [profile["id"] for profile in new_profiles]
    for name in (native, causal):
        rows = [value for key, value in new.items() if key[0] == name]
        mode = name.rsplit("-", 1)[1]
        row, outcome = scores(rows)
        row.update(panel_details(rows, roster), weights_sha256=fitted["weights_sha256"],
                   new_passes=len(rows), reused_passes=0)
        for key, base in (("against_ordinary", "joint_ordinary-"+mode),
                          ("against_uniform", "uniform_content_ce-"+mode)):
            evidence = contrast(row, outcome, report[base], outcomes[base], roots, budget, plan["seed"])
            row[key] = dict(evidence, **solve_effect(evidence["paired_roots"]))
        row["training_root_comparison"] = fit_paired(outcome, outcomes["joint_ordinary-"+mode],
                                                     roots, plan["seed"], budget)
        row["concentrated_fit_gate"] = all(row["structured"][suite]["fit_solve"]["root_counts"]["complete"] >= 3
                                           for suite in FOCAL_SUITES)
        row["retention_gate"] = all(row[key]["retention_gate"] for key in ("against_ordinary", "against_uniform"))
        report[name] = row
    return dict(profiles=report, new_passes=len(new), reused_passes=sum(map(len, groups.values())),
                primary_native_fit=report[native]["concentrated_fit_gate"],
                causal_fit=report[causal]["concentrated_fit_gate"],
                native_transfer=report[native]["against_ordinary"]["solve_gate"],
                retention={name: report[name]["retention_gate"] for name in (native, causal)},
                scope="Fixed-budget concentration on exposed roots and repeated development transfer",
                exact_reuse=dict(ordinary=plan["concentration"]["report"], audit=plan["concentration"]["audit"]),
                exposure=plan["concentration"]["focal"], optimizer_endpoint=fitted["completed_steps"])
