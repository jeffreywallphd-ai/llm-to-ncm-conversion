"""Complete fitted panels, fresh P/Qwen planning cases and qualified old reuse."""

from pathlib import Path
from types import SimpleNamespace

from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix
from .separation_evaluation import assemble as predecessor_assemble
from .short_goal_plan import ARMS, PASS_COUNTS
from .spatial_input_plan import bounded_input
from .structured_eval.serialization_execution import run_profiles


def profiles(plan, arm, fitted, budget):
    if (arm not in ARMS or fitted["training_arm"] != arm or fitted["completed_steps"] != 1280
            or fitted["selection"] != "fixed endpoint"):
        raise ValueError("the separately owned fixed 1280-update endpoint is required")
    base = bounded_input(plan["baseline_plan"], budget)["profiles"][:2]
    if [profile["mode"] for profile in base] != ["native", "causal"]:
        raise ValueError("both original-geometry decoding modes are required")
    if any(profile["architecture"].get("answer_separation") is not None for profile in base):
        raise ValueError("the original folded hierarchy is required")
    return adapted(base, arm, fitted)


def evaluation_inputs(root, plan, job, budget):
    from .short_goal_study import publication

    if job not in PASS_COUNTS:
        raise ValueError("an exactly registered evaluation panel is required")
    arm, panel = job.removeprefix("eval_").rsplit("_", 1)
    if arm in ARMS:
        selected = profiles(plan, arm, publication(root, "train_" + arm, plan, budget), budget)
    else:
        base = bounded_input(plan["baseline_plan"], budget)["profiles"]
        if arm == "control":
            selected = adapted(base[:2], "spatial_input", dict(export=plan["checkpoint"],
                weights_sha256=plan["expected_initial_fingerprint"]))
        elif arm == "original":
            original, = [profile for profile in base if profile["kind"] == "original"]
            selected = [original]
        else:
            raise ValueError("a registered fitted, P or pinned-Qwen profile is required")
    cases = bounded_input(plan["short_goal"]["rosters"][panel], budget)["cases"]
    if len(matrix(selected, cases)) != PASS_COUNTS[job]:
        raise ValueError("the complete frozen profile and question matrix is required")
    return selected, cases


def evaluate(run, plan, job):
    budget = EvaluationMeter(run)
    selected, cases = evaluation_inputs(run.root, plan, job, budget)
    configured = dict(plan, fixture=False, profiles=selected, upper_bound=dict(cases=PASS_COUNTS[job]))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases),
                                run.root / "evaluations" / job, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in selected], raw_passes=len(values), artifacts=refs)


def assemble(run, plan, budget):
    from .short_goal_study import publication

    spec = plan["short_goal"]
    previous = bounded_input(spec["predecessor"], budget)
    audit = bounded_input(spec["predecessor_audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or any(plan[key] != previous[key] for key in (*CONTRACT, "teacher", "codec", "baseline", "baseline_plan"))
            or any(spec["rosters"][name] != ref for name, ref in previous["early_separation"]["rosters"].items())):
        raise ValueError("old outcomes require the identical checkpoint, data and actual inference contract")
    folder = Path(spec["predecessor"]["manifest"]).parent
    context = predecessor_assemble(SimpleNamespace(root=folder, plan_ref=spec["predecessor"]), previous, budget)
    if sum(map(len, context.rows.values())) != 31764:
        raise ValueError("the complete audited predecessor owner graph is required")
    fresh = calls = 0
    for job, expected in PASS_COUNTS.items():
        result = publication(run.root, job, plan, budget)
        selected, cases = evaluation_inputs(run.root, plan, job, budget)
        values = collect(run.plan_ref, result["cases"], selected, cases, budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("every fitted and unchanged control contract must complete before comparison")
        for value in values.values():
            context.rows.setdefault(value["profile"], []).append(value)
            calls += value["work"]["backbone_calls"]
        fresh += expected
    if fresh != 16570 or sum(map(len, context.rows.values())) != 48334:
        raise ValueError("the fresh, current-reused and distinct historical outcome census differs")
    operation = bounded_input(spec["rosters"]["operation"], budget)
    context.operation = operation
    context.all_cases.update({case["id"]: case for case in operation["cases"]})
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.reused_current_passes, context.historical_context_reuses = 19104, 12660
    context.current_qwen_passes = 1194
    context.new_qwen_passes = 448
    context.reuse_contract = dict(predecessor=spec["predecessor"], audit=spec["predecessor_audit"],
        checkpoints_unchanged=True, data_unchanged=True, inference_unchanged=True,
        tracking=True, independent_confirmation=False, architecture_attribution=False)
    return context
