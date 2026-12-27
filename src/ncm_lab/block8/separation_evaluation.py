"""Complete four-suite and language panels with identical-contract Qwen reuse."""

from pathlib import Path
from types import SimpleNamespace

from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import adapted, collect, matrix
from .prefix_evaluation import assemble as prefix_assemble
from .separation_plan import ARMS, PASS_COUNTS
from .spatial_input_plan import bounded_input
from .structured_eval.serialization_execution import run_profiles


def profiles(plan, arm, fitted, budget):
    if (arm not in ARMS or fitted["training_arm"] != arm or fitted["completed_steps"] != 768
            or fitted["selection"] != "fixed endpoint"):
        raise ValueError("the separately owned fixed 768-step answer-geometry endpoint is required")
    base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
    spec = plan["early_separation"]
    result = adapted(base, arm, fitted)
    return [dict(profile, architecture=dict(profile["architecture"], answer_separation=spec["models"][arm]["mode"]),
                 answer_separation=spec["models"][arm], inference_extension=spec["inference_extension"])
            for profile in result]


def evaluation_inputs(root, plan, job, budget):
    from .separation_study import publication

    _, arm, panel = job.split("_", 2)
    selected = profiles(plan, arm, publication(root, "train_" + arm, plan, budget), budget)
    cases = bounded_input(plan["early_separation"]["rosters"][panel], budget)["cases"]
    if len(matrix(selected, cases)) != PASS_COUNTS[job]:
        raise ValueError("the complete registered profile and case matrix is required")
    return selected, cases


def evaluate(run, plan, job):
    budget = EvaluationMeter(run)
    selected, cases = evaluation_inputs(run.root, plan, job, budget)
    configured = dict(plan, fixture=False, profiles=selected, upper_bound=dict(cases=PASS_COUNTS[job]))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases), run.root / "evaluations" / job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in selected], raw_passes=len(values), artifacts=refs)


def assemble(run, plan, budget):
    from .separation_study import publication

    spec = plan["early_separation"]
    parent = bounded_input(spec["parent"], budget)
    folder = Path(spec["parent"]["manifest"]).parent
    audit = bounded_input(spec["parent_audit"], budget)
    if audit["status"] != "passed" or audit["plan"] != spec["parent"]:
        raise ValueError("identical-checkpoint baseline reuse requires the closed raw parent audit")
    context = prefix_assemble(SimpleNamespace(root=folder, plan_ref=spec["parent"]), parent, budget)
    if sum(map(len, context.rows.values())) != 24600:
        raise ValueError("the complete independently audited parent owner graph is required")
    fresh = calls = 0
    for job, expected in PASS_COUNTS.items():
        result = publication(run.root, job, plan, budget)
        selected, cases = evaluation_inputs(run.root, plan, job, budget)
        values = collect(run.plan_ref, result["cases"], selected, cases, budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("all fresh model, task, language and retention contracts must complete")
        for value in values.values():
            context.rows[value["profile"]].append(value)
            calls += value["work"]["backbone_calls"]
        fresh += expected
    if fresh != 7164 or sum(map(len, context.rows.values())) != 31764:
        raise ValueError("the complete fresh and reused outcome graph differs from registration")
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.reused_current_passes = 11940
    context.current_qwen_passes = 1194
    context.reuse_contract = dict(parent=spec["parent"], audit=spec["parent_audit"],
                                 checkpoints_unchanged=True, data_unchanged=True, inference_unchanged=True,
                                 tracking=True, independent_confirmation=False)
    return context
