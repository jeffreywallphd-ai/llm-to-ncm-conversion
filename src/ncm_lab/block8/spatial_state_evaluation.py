"""Complete ordinary panels, exact fixed-endpoint reload and audited prior reuse."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

from .curriculum_training import model_fingerprint
from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix
from .prefix_study import publication
from .short_goal_evaluation import assemble as previous_assemble
from .spatial_input_plan import bounded_input
from .spatial_state_plan import ARMS, EVALUATIONS
from .spatial_state_storage import cold_load_admission
from .structured_eval.serialization_execution import run_profiles


def profiles(plan, arm, fitted, budget):
    arms = tuple(plan["slot_queries"]["models"]) if "slot_queries" in plan else ARMS
    if "predictive_state" in plan:
        from .slot_query_training import registered_arms

        arms = registered_arms(plan)
    if (arm not in arms or fitted["training_arm"] != arm or fitted["completed_steps"] != 1280
            or fitted["selection"] != "fixed endpoint"):
        raise ValueError("the separately owned fixed spatial-state endpoint is required")
    base = bounded_input(plan["baseline_plan"],budget)["profiles"][:2]
    if ([value["mode"] for value in base] != ["native","causal"]
            or any(value["architecture"].get("answer_separation") is not None for value in base)):
        raise ValueError("the original Block8 native and same-weight causal geometry is required")
    selected = [dict(value,spatial_state=plan["spatial_state"]["models"][arm],inference_extension=dict(
                spatial_state=plan["spatial_state"]["models"][arm],native_cache=False,
                native_only=True,precision="FP32 state and projection, BF16 original backbone"))
            for value in adapted(base,arm,fitted)]
    if "slot_queries" in plan:
        spec = plan["slot_queries"]["models"][arm]
        selected = [dict(value, slot_queries=spec,
                         inference_extension=dict(value["inference_extension"], slot_queries=spec,
                             physical_answer_row_layers=288, compact_cells=184)) for value in selected]
    return selected


def evaluation_inputs(root, plan, job, budget):
    evaluations = EVALUATIONS
    if "slot_queries" in plan:
        from .slot_query_plan import EVALUATIONS as evaluations
    if "predictive_state" in plan:
        from .predictive_state_plan import EVALUATIONS as evaluations
        from .slot_query_training import registered_arms

        registered_arms(plan)
    if job not in evaluations:
        raise ValueError("an exactly registered ordinary evaluation bank is required")
    arm,panel = job.removeprefix("eval_").rsplit("_",1)
    fitted = publication(root,"train_"+arm,plan,budget)
    reloaded = publication(root,"reload_"+arm,plan,budget)
    if reloaded is None or not reloaded["normal_loader_verified"] or reloaded["export"] != fitted["export"]:
        raise ValueError("the endpoint requires its completed independent normal reload")
    selected = profiles(plan,arm,fitted,budget)
    cases = bounded_input(plan["spatial_state"]["rosters"][panel],budget)["cases"]
    if len(matrix(selected,cases)) != evaluations[job]:
        raise ValueError("the complete unchanged ordinary inference matrix is required")
    return selected,cases


def evaluate(run, plan, job):
    budget = EvaluationMeter(run)
    selected,cases = evaluation_inputs(run.root,plan,job,budget)
    configured = dict(plan,fixture=False,profiles=selected,upper_bound=dict(cases=len(matrix(selected,cases))))
    values,refs = run_profiles(run.plan_ref,configured,dict(cases=cases),run.root/"evaluations"/job,budget)
    return dict(cases=refs,arms=[profile["id"] for profile in selected],raw_passes=len(values),artifacts=refs)


def reload_export(run, plan, fitted):
    import torch

    from .training import load_export

    arm = fitted["training_arm"]
    arms = tuple(plan["slot_queries"]["models"]) if "slot_queries" in plan else ARMS
    if "predictive_state" in plan:
        from .slot_query_training import registered_arms

        arms = registered_arms(plan)
    if arm not in arms or fitted["completed_steps"] != 1280 or fitted["selection"] != "fixed endpoint":
        raise ValueError("normal reload requires the complete fixed owned endpoint")
    run.reserve("export_model_loads",1)
    run.reserve("asset_read_bytes",4*(plan["inventory"]["weights_bytes"]+1024**3))
    model,tokenizer,manifest = load_export(fitted["export"]["manifest"],"cuda",check=run.meter.check,
                                         load_admission=partial(cold_load_admission,run,plan))
    model.requires_grad_(False).eval()
    actual = model_fingerprint(model,run.meter.check)
    total, tensors = (8250619557, 582) if "slot_queries" in plan else (8250603173, 581)
    if "slot_queries" in plan and (model.slot_queries is None
            or model.slot_queries.specification() != plan["slot_queries"]["models"][arm]
            or model.slot_queries.offsets.dtype != torch.float32):
        raise ValueError("the independent normal reload changed the registered child placement")
    if (actual != fitted["weights_sha256"] or model.spatial_state.specification() != plan["spatial_state"]["models"][arm]
            or sum(value.numel() for value in model.parameters()) != total
            or len(list(model.parameters())) != tensors
            or any(value.dtype != torch.float32 for value in model.spatial_state.parameters())
            or model.relation_parser.tokenizer is not tokenizer or manifest["teacher_codec_or_verifier_required"]):
        raise ValueError("the independent full model, coefficients, parser or frozen deployment state differs")
    result = dict(normal_loader_verified=True,export=fitted["export"],weights_sha256=actual,
        model_parameters=total,parameter_tensors=tensors,spatial_state=model.spatial_state.specification(),
        teacher_codec_or_verifier_required=False,all_deployed_parameters_frozen=True)
    if "slot_queries" in plan:
        result["slot_queries"] = model.slot_queries.specification()
    del model
    torch.cuda.empty_cache()
    return dict(result,artifacts=[])


def assemble(run, plan, budget):
    spec = plan["spatial_state"]
    previous = bounded_input(spec["predecessor"],budget)
    audit = bounded_input(spec["predecessor_audit"],budget)
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or any(plan[key] != previous[key] for key in (*CONTRACT,"teacher","codec","baseline","baseline_plan"))
            or spec["rosters"] != previous["short_goal"]["rosters"]):
        raise ValueError("prior outcomes require identical checkpoints, data and actual decoding contracts")
    root = Path(spec["predecessor"]["manifest"]).parent
    context = previous_assemble(SimpleNamespace(root=root,plan_ref=spec["predecessor"]),previous,budget)
    if sum(map(len,context.rows.values())) != 48334:
        raise ValueError("the complete independently audited predecessor owner graph is required")
    fresh = calls = 0
    for job,expected in EVALUATIONS.items():
        result = publication(run.root,job,plan,budget)
        selected,cases = evaluation_inputs(run.root,plan,job,budget)
        values = collect(run.plan_ref,result["cases"],selected,cases,budget)
        if len(values) != expected or result["raw_passes"] != expected:
            raise ValueError("every fitted endpoint must complete every ordinary panel")
        for value in values.values():
            context.rows.setdefault(value["profile"],[]).append(value)
            calls += value["work"]["backbone_calls"]
        fresh += expected
    if fresh != 9852 or sum(map(len,context.rows.values())) != 58186:
        raise ValueError("the fresh, identically reused and historical ordinary outcome census differs")
    context.fresh_passes,context.realized_model_calls = fresh,calls
    context.reused_current_passes,context.historical_context_reuses = 35674,12660
    context.current_qwen_passes,context.new_qwen_passes = 1642,0
    context.reuse_contract = dict(predecessor=spec["predecessor"],audit=spec["predecessor_audit"],
        checkpoints_unchanged=True,data_unchanged=True,inference_unchanged=True,
        tracking=True,independent_confirmation=False,architecture_attribution=False)
    return context
