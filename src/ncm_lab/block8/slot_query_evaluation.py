"""Combine unchanged audited controls with separately owned new endpoints."""

from pathlib import Path
from types import SimpleNamespace

from .ordinary_evaluation import CONTRACT, collect
from .prefix_study import publication
from .slot_query_plan import EVALUATIONS
from .spatial_input_plan import bounded_input
from .spatial_state_evaluation import assemble as previous_assemble, evaluation_inputs


def assemble(run, plan, budget):
    spec = plan["spatial_state"]
    previous = bounded_input(spec["predecessor"], budget)
    audit = bounded_input(spec["predecessor_audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or any(plan[key] != previous[key] for key in (*CONTRACT, "teacher", "codec", "baseline", "baseline_plan"))
            or spec["rosters"] != previous["spatial_state"]["rosters"]):
        raise ValueError("reused results require the exact audited checkpoint, cases and inference contract")
    root = Path(spec["predecessor"]["manifest"]).parent
    context = previous_assemble(SimpleNamespace(root=root, plan_ref=spec["predecessor"]), previous, budget)
    if sum(map(len, context.rows.values())) != 58186:
        raise ValueError("the complete closed ordinary predecessor owner graph is required")
    fresh = calls = 0
    for job, expected in EVALUATIONS.items():
        result = publication(run.root, job, plan, budget)
        profiles, cases = evaluation_inputs(run.root, plan, job, budget)
        values = collect(run.plan_ref, result["cases"], profiles, cases, budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("both new endpoints must complete every unchanged ordinary panel")
        for body in values.values():
            context.rows.setdefault(body["profile"], []).append(body)
            calls += body["work"]["backbone_calls"]
        fresh += expected
    if fresh != 9852 or sum(map(len, context.rows.values())) != 68038:
        raise ValueError("the new, exactly reused and historical ordinary owner census differs")
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.reused_current_passes, context.historical_context_reuses = 45526, 12660
    context.current_qwen_passes, context.new_qwen_passes = 1642, 0
    context.reuse_contract = dict(predecessor=spec["predecessor"], audit=spec["predecessor_audit"],
        checkpoints_unchanged=True, data_unchanged=True, inference_unchanged=True,
        tracking=True, independent_confirmation=False, architecture_attribution=False)
    return context
