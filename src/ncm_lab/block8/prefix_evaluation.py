"""Explicit route profiles, fresh sequences and exact closed-control assembly."""

from pathlib import Path
from types import SimpleNamespace

from .concentration_plan import owned
from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix
from .prefix_plan import ARMS, PASS_COUNTS
from .relation_evaluation import assemble as relation_assemble
from .relation_plan import PASS_COUNTS as RELATION_PASSES
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import reference
from .structured_eval.serialization_execution import run_profiles


def profiles(plan, arm, fitted, budget):
    if (arm not in ARMS or fitted["training_arm"] != arm or fitted["completed_steps"] != 768
            or fitted["selection"] != "fixed endpoint"):
        raise ValueError("the separately owned fixed 768-update route endpoint is required")
    base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
    spec = plan["prefix_scan"]
    return [dict(profile, prefix_scan=spec["models"][arm], inference_extension=spec["inference_extension"])
            for profile in adapted(base, arm, fitted)]


def evaluation_inputs(root, plan, job, budget):
    from .prefix_study import publication

    spec = plan["prefix_scan"]
    _, arm, panel = job.split("_", 2)
    if arm in ARMS:
        selected = profiles(plan, arm, publication(root, "train_" + arm, plan, budget), budget)
    elif arm == "control":
        parent = bounded_input(spec["parent"], budget)
        folder = Path(spec["parent"]["manifest"]).parent
        fitted = owned(spec["parent"], parent, "train_exposure",
                       reference(folder / "results-train_exposure.json", budget), budget)
        base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
        selected = adapted(base, "spatial_input", fitted)
    elif arm == "original":
        assay = bounded_input(plan["baseline_plan"], budget)
        original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
        selected = [original]
    else:
        raise ValueError("a registered sequence-study profile is required")
    cases = bounded_input(spec["rosters"][panel], budget)["cases"]
    if len(matrix(selected, cases)) != PASS_COUNTS[job]:
        raise ValueError("the full fixed profile and case matrix is required")
    return selected, cases


def evaluate(run, plan, job):
    budget = EvaluationMeter(run)
    selected, cases = evaluation_inputs(run.root, plan, job, budget)
    configured = dict(plan, fixture=False, profiles=selected, upper_bound=dict(cases=PASS_COUNTS[job]))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases), run.root / "evaluations" / job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in selected], raw_passes=len(values), artifacts=refs)


def assemble(run, plan, budget):
    from .prefix_study import publication

    spec = plan["prefix_scan"]
    old_ref = spec["relation_parent"]
    old = bounded_input(old_ref, budget)
    audit = bounded_input(spec["relation_audit"], budget)
    parent = bounded_input(spec["parent"], budget)
    if (audit["status"] != "passed" or audit["plan"] != old_ref
            or old["learned_relations"]["parent"] != spec["parent"]
            or any(plan[key] != old[key] for key in (*CONTRACT, "teacher", "codec", "baseline", "baseline_plan"))
            or any(spec["rosters"][name] != old["spatial_input"][key]
                   for name, key in (("legacy", "core"), ("added", "added")))
            or spec["rosters"]["graphs"] != old["learned_relations"]["directed_switches"]):
        raise ValueError("exact old-case reuse requires the identical checkpoint, data and inference owners")
    folder = Path(old_ref["manifest"]).parent
    old_fit = owned(old_ref, old, "train_exposure", reference(folder / "results-train_exposure.json", budget), budget)
    measurements = {job: owned(old_ref, old, job, reference(folder / f"results-{job}.json", budget), budget)
                    for job in RELATION_PASSES}
    context = relation_assemble(SimpleNamespace(plan_ref=old_ref), old, old_fit, measurements, budget)
    if sum(map(len, context.rows.values())) != 16284:
        raise ValueError("the full audited predecessor context is required")
    fresh = calls = 0
    for job, expected in PASS_COUNTS.items():
        result = publication(run.root, job, plan, budget)
        selected, cases = evaluation_inputs(run.root, plan, job, budget)
        values = collect(run.plan_ref, result["cases"], selected, cases, budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("all registered fresh case contracts must complete before analysis")
        for value in values.values():
            context.rows[value["profile"]].append(value)
            calls += value["work"]["backbone_calls"]
        fresh += expected
    if fresh != 8316 or sum(map(len, context.rows.values())) != 24600:
        raise ValueError("the complete fresh and reused owner graph is required")
    sequences = bounded_input(spec["rosters"]["sequences"], budget)
    context.all_cases.update({case["id"]: case for case in sequences["cases"]})
    context.sequences = sequences
    context.prefix_parent = parent
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.prior_relation_audit = spec["relation_audit"]
    return context
