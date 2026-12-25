"""Explicit new-operation profiles and exact predecessor outcome reuse."""

from pathlib import Path
from types import SimpleNamespace

from .concentration_plan import owned
from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix
from .relation_plan import PASS_COUNTS
from .spatial_input_evaluation import assemble as parent_assemble
from .spatial_input_plan import PASS_COUNTS as PARENT_PASSES
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import reference
from .structured_eval.serialization_execution import run_profiles


def candidate_profiles(plan, fitted, budget):
    if fitted["training_arm"] != "exposure" or fitted["completed_steps"] != 1500:
        raise ValueError("the single registered learned-operation endpoint is required")
    base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
    spec = plan["learned_relations"]
    return [dict(profile, relation_module=spec["model"], inference_extension=spec["inference_extension"])
            for profile in adapted(base, "learned_relations", fitted)]


def evaluation_inputs(plan, job, fitted, budget):
    spec = plan["learned_relations"]
    if job.startswith("eval_candidate_"):
        profiles = candidate_profiles(plan, fitted, budget)
        if job.endswith("graphs"):
            roster = spec["directed_switches"]
        else:
            roster = plan["spatial_input"]["core" if job.endswith("legacy") else "added"]
    elif job == "eval_control_graphs":
        parent = bounded_input(spec["parent"], budget)
        parent_root = Path(spec["parent"]["manifest"]).parent
        control = owned(spec["parent"], parent, "train_exposure",
                        reference(parent_root / "results-train_exposure.json", budget), budget)
        base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
        profiles, roster = adapted(base, "spatial_input", control), spec["directed_switches"]
    elif job == "eval_original_graphs":
        assay = bounded_input(plan["baseline_plan"], budget)
        original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
        profiles, roster = [original], spec["directed_switches"]
    else:
        raise ValueError("a registered learned-relation evaluation job is required")
    return profiles, bounded_input(roster, budget)["cases"]


def evaluate(run, plan, job, fitted):
    budget = EvaluationMeter(run)
    profiles, cases = evaluation_inputs(plan, job, fitted, budget)
    count = len(matrix(profiles, cases))
    if count != PASS_COUNTS[job]:
        raise ValueError("the complete required learned-relation outcome matrix differs")
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=count))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases),
                                run.root / "evaluations" / job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in profiles],
                raw_passes=len(values), artifacts=refs)


def assemble(run, plan, fitted, measurements, budget):
    spec = plan["learned_relations"]
    parent_ref = spec["parent"]
    parent = bounded_input(parent_ref, budget)
    audit = bounded_input(spec["parent_audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != parent_ref
            or any(plan[key] != parent[key] for key in (*CONTRACT, "corpus", "draws", "teacher", "codec",
                                                      "checkpoint", "optimization", "baseline", "baseline_plan"))):
        raise ValueError("carried controls require identical data, checkpoints and original inference contracts")
    folder = Path(parent_ref["manifest"]).parent
    parent_fit = owned(parent_ref, parent, "train_exposure", reference(folder / "results-train_exposure.json", budget), budget)
    previous = {job: owned(parent_ref, parent, job, reference(folder / f"results-{job}.json", budget), budget)
                for job in PARENT_PASSES}
    context = parent_assemble(SimpleNamespace(plan_ref=parent_ref), parent, parent_fit, previous, budget)
    # Parent collection validates each result against its owning plan reference.
    if sum(map(len, context.rows.values())) != 13310:
        raise ValueError("the complete 13310-pass historical context is required")
    fresh, calls = 0, 0
    for job, expected in PASS_COUNTS.items():
        result = measurements[job]
        profiles, cases = evaluation_inputs(plan, job, fitted if job.startswith("eval_candidate_") else None, budget)
        values = collect(run.plan_ref, result["cases"], profiles, cases, budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("every registered fresh outcome is required before comparison")
        for value in values.values():
            context.rows[value["profile"]].append(value)
            calls += value["work"]["backbone_calls"]
        fresh += expected
    if fresh != 2974:
        raise ValueError("all 2974 fresh outcomes must complete")
    graphs = bounded_input(spec["directed_switches"], budget)
    context.all_cases.update({case["id"]: case for case in graphs["cases"]})
    context.graph_panel = graphs
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.matched_report = bounded_input(audit["report"], budget)
    context.matched_report_ref = audit["report"]
    return context
