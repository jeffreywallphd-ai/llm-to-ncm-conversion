"""Frozen slot-placement witnesses and complete held-out child interventions."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .commitment_inference import backbone_calls, require_frozen
from .curriculum_data import parts
from .interface_evaluation import EvaluationMeter
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .ordinary_evaluation import collect
from .prefix_diagnostics import condition_record
from .prefix_scoring import score
from .prefix_study import publication
from .separation_diagnostics import tensor_hash
from .slot_query_plan import CHILDREN
from .slot_query_work import observed
from .spatial_input_plan import bounded_input
from .spatial_state_evaluation import evaluation_inputs, profiles
from .structured_eval.execution import validate_generation
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, reference


@contextmanager
def witnesses(model, run, prompt):
    """Capture hashes and norms at the registered physical stages."""
    measured, hooks = {}, []
    previous = model.geometry_observer

    def capture(stage, value):
        run.reserve("state_observation_elements", value.numel())
        run.reserve("state_trace_values", 16)
        packet = dict(tensor=tensor_hash(value), pair_difference_norms=None)
        if value.shape[1] == 8:
            packet["pair_difference_norms"] = (value[:, ::2].float()-value[:, 1::2].float()).norm(dim=-1).cpu().tolist()
        measured[stage] = packet

    def entry(_layer, args, _kwargs):
        capture("entry", args[0][:, prompt:])

    def layer(index):
        def after(_layer, _args, output):
            capture("layer"+str(index+1), output[:, prompt:])
        return after

    def geometry(level, before, coarse, after, compact_before, compact_after, bridge):
        if level == 29:
            capture("before_update30", before)
            capture("after_update30", after)
        if previous is not None:
            previous(level, before, coarse, after, compact_before, compact_after, bridge)

    model.geometry_observer = geometry
    hooks.append(model.backbone.model.layers[0].register_forward_pre_hook(entry, with_kwargs=True))
    hooks.extend(model.backbone.model.layers[index].register_forward_hook(layer(index)) for index in (7, 11))
    try:
        yield measured
        if set(measured) != {"entry", "layer8", "layer12", "before_update30", "after_update30"}:
            raise ValueError("the slot diagnostic omitted a registered actual stage witness")
    finally:
        for hook in hooks:
            hook.remove()
        model.geometry_observer = previous


def placement_proof(run, context, draws):
    model, module = context.model, context.model.slot_queries
    model.eval().requires_grad_(False)
    initial = module.offsets.detach().clone()
    if initial.count_nonzero() or len(draws) != 8:
        raise ValueError("placement qualification starts from the exact zero offsets and eight fixed views")
    results = []
    width = module.specification()["hidden_width"]
    row = torch.arange(4, device=module.offsets.device)[:, None]
    column = torch.arange(width, device=module.offsets.device)[None]
    perturbation = .01*((row+column) % 7-3)
    missing = object()
    previous_phase = getattr(context, "prefix_execution_phase", missing)
    context.prefix_execution_phase = "forward"
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for draw in draws:
                record = context.records[draw["id"]]
                [(_, prefix, _answer)] = parts(record, draw, 8)
                ids = torch.tensor([prefix], device=next(model.parameters()).device)
                paths = []
                for offsets in (initial, perturbation):
                    module.offsets.copy_(offsets)
                    run.reserve("calibration_native_calls", 1)
                    run.charge(source=len(prefix)+8, canvas=8, steps=1)
                    stamp = parameter_stamp(model)
                    with witnesses(model, run, len(prefix)) as stages, observed(
                            run, context, expected_views=1, backward=False) as work:
                        model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
                    if parameter_stamp(model) != stamp:
                        raise ValueError("a placement-only forward changed model values")
                    paths.append(dict(stages=stages, native_work=dict(work["actual"])))
                zero, changed = paths
                common = ("entry", "layer8", "layer12", "before_update30")
                if module.specification()["mode"] == "late":
                    if any(zero["stages"][name] != changed["stages"][name] for name in common):
                        raise ValueError("the late offset reached a stage before its registered port")
                elif any(zero["stages"][name]["tensor"] == changed["stages"][name]["tensor"] for name in ("entry", "layer8", "layer12")):
                    raise ValueError("the early offset failed to reach its registered original layers")
                if zero["stages"]["after_update30"]["tensor"] == changed["stages"]["after_update30"]["tensor"]:
                    raise ValueError("the nonzero offset failed to reach the post-update-thirty state")
                results.append(dict(id=record["id"], zero=zero, nonzero=changed))
    finally:
        with torch.no_grad():
            module.offsets.copy_(initial)
        if previous_phase is missing:
            del context.prefix_execution_phase
        else:
            context.prefix_execution_phase = previous_phase
    return dict(status="passed", mode=module.specification()["mode"], views=results,
                perturbation="0.01*((row+column)%7-3)", optimizer_updates=0, quality_claim=False)


def forced_canvas(backend, run, case, start, condition, alphabet):
    reference_ids = case["row"]["answer_ids"]
    prefix = case["variants"]["legacy"]["prompt_ids"]+reference_ids[:start]
    if len(prefix)+8 > 129:
        raise ValueError("the forced sequence exceeds its sealed source-position bound")
    backend.budget.charge(model_calls=1, source_positions=len(prefix)+8, answer_positions=8, canvas_positions=8)
    model, stamp = backend.model, parameter_stamp(backend.model)
    context = SimpleNamespace(model=model, arm=backend.profile["id"], prefix_execution_phase="forward")
    ids = torch.tensor([prefix], device=next(model.parameters()).device)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), model.slot_queries.diagnostic(condition):
        require_frozen(model)
        with witnesses(model, run, len(prefix)) as stages, observed(
                run, context, expected_views=1, backward=False) as work, physical_updates(model) as updates, backbone_calls(model) as calls:
            output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
            run.reserve("diagnostic_head_applications", 1)
            run.reserve("state_trace_values", 8*len(alphabet)+8)
            logits = model.backbone.lm_head(output.answer_states)[0]
            alphabet_logits = logits[:, alphabet].float().cpu().tolist()
            logits[:, backend.blocked] = -torch.inf
            predictions = logits.argmax(-1).cpu().tolist()
        if len(updates) != 32 or len(output.cumulative_codes) != 16 or calls["calls"] != 1:
            raise ValueError("the forced diagnostic omitted its actual native work")
    if model.slot_queries.diagnostic_active or parameter_stamp(model) != stamp:
        raise ValueError("the forced diagnostic changed frozen weights or leaked an intervention")
    return dict(start=start, valid_positions=len(reference_ids[start:start+8]),
        reference_ids=reference_ids[start:start+8], predictions=predictions,
        alphabet=alphabet, alphabet_logits=alphabet_logits, witnesses=stages,
        native_work=dict(work["actual"]), spatial_state_work=work["spatial_state"],
        slot_query_work=work["slot_queries"], actual_trace=output.trace,
        backbone_calls=1, hierarchy_updates=32, source_positions=calls["first_layer_query_positions"])


def execute(run, plan, job):
    children = CHILDREN
    if "predictive_state" in plan:
        from .predictive_state_plan import CHILDREN as children
        from .slot_query_training import registered_arms

        registered_arms(plan)
    if job not in children:
        raise ValueError("one complete registered child intervention is required")
    arm, condition = job.removeprefix("children_").rsplit("_", 1)
    budget = EvaluationMeter(run)
    fitted = publication(run.root, "train_"+arm, plan, budget)
    profile = profiles(plan, arm, fitted, budget)[0]
    roster = bounded_input(plan["spatial_state"]["rosters"]["sequences"], budget)
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    if len(cases) != 256 or any((len(case["row"]["answer_ids"])+7)//8 != 6 for case in cases):
        raise ValueError("every held-out sequence sibling and six actual reference canvases are required")
    ordinary_job = "eval_"+arm+"_sequences"
    selected, all_cases = evaluation_inputs(run.root, plan, ordinary_job, budget)
    ordinary = collect(run.plan_ref, publication(run.root, ordinary_job, plan, budget)["cases"], selected, all_cases, budget)
    replay = {body["record_id"]: body for body in ordinary.values()
              if body["profile"] == profile["id"] and body["kind"] == "gold_prefix"}
    free = {body["record_id"]: body for body in ordinary.values()
            if body["profile"] == profile["id"] and body["kind"] == "free"}
    alphabet = plan["slot_queries"]["diagnostic_alphabet"]
    requests = [(case, None if condition == "freezero" else 8*view)
                for case in cases for view in range(1 if condition == "freezero" else 6)]
    jobs = []
    for case, start in requests:
        contract = canonical([run.plan_ref, profile, case, start, condition, "block8_slot_queries_v1"])
        path = run.root/"diagnostics"/job/(contract+".json")
        saved = condition_record(reference(path, budget), budget, contract=contract) if path.exists() else None
        jobs.append((case, start, contract, path, saved))
    backend, refs = None, []
    try:
        if any(saved is None for *_, saved in jobs):
            budget.charge(model_loads=1)
            backend = RealBackend(profile, plan, budget)
        for case, start, contract, path, saved in jobs:
            if saved is None:
                budget.charge(cases=1)
                if condition == "freezero":
                    prompt = case["variants"]["legacy"]["prompt_ids"]
                    if len(prompt)+case["cap"] > 145:
                        raise ValueError("the free child diagnostic exceeds its sealed context bound")
                    with torch.inference_mode(), backend.model.slot_queries.diagnostic("zero"):
                        generation = backend.generate(prompt, case["cap"])
                    eos = validate_generation(generation, profile, plan, case["cap"], False)
                    text = backend.decode(generation["token_ids"])
                    measured = dict(generation=generation, text=text,
                        score=score(case["row"], text, generation["token_ids"], eos, plan["eos_ids"]),
                        backbone_calls=generation["backbone_calls"], hierarchy_updates=generation["hierarchy_updates"],
                        source_positions=generation["actual_first_layer_query_positions"])
                else:
                    measured = forced_canvas(backend, run, case, start, condition, alphabet)
                    if condition in ("intact", "sham"):
                        expected = replay[case["id"]]["views"][start//8]
                        if expected["start"] != start or expected["predictions"] != measured["predictions"]:
                            raise ValueError("the intact or sham canvas changed ordinary same-history predictions")
                        tokens = free[case["id"]]["generation"]["token_ids"]
                        labels = case["row"]["answer_ids"]
                        if tokens[:start] == labels[:start] and len(tokens) >= start:
                            predicted = measured["predictions"]
                            stop = next((i+1 for i, token in enumerate(predicted) if token in plan["eos_ids"]), 8)
                            if predicted[:stop] != tokens[start:start+stop]:
                                raise ValueError("the intact history diverged before the ordinary first error")
                    if condition == "sham":
                        intact_contract = canonical([run.plan_ref, profile, case, start, "intact", "block8_slot_queries_v1"])
                        intact_path = run.root/"diagnostics"/("children_"+arm+"_intact")/(intact_contract+".json")
                        intact = condition_record(reference(intact_path, budget), budget, contract=intact_contract)
                        if any(measured[key] != intact[key] for key in ("predictions", "alphabet_logits", "witnesses")):
                            raise ValueError("the identical sham changed exact predictions, logits or stage witnesses")
                saved = dict(measured, contract=contract, profile=profile["id"], weights_sha256=fitted["weights_sha256"],
                    condition=condition, record_id=case["id"], root_id=case["root_id"], start=start,
                    execution_owner=dict(stage=run.name, attempt=run.id, plan=run.plan_ref,
                                         resource_receipt=reference(run.path/"resource-policy.json", budget)))
                run.save(path, dict(contract=contract, body=saved, sha256=canonical(saved)))
            if (saved["profile"] != profile["id"] or saved["weights_sha256"] != fitted["weights_sha256"]
                    or saved["condition"] != condition or saved["record_id"] != case["id"] or saved["start"] != start):
                raise ValueError("a saved child diagnostic changed its exact model, history or condition")
            refs.append(reference(path, budget))
            if len(refs) % 50 == 0 or len(refs) == len(jobs):
                run.save(run.root/"diagnostics"/job/"status.json",
                         dict(stage=job, completed=len(refs), total=len(jobs)), replace=True)
                run.event("diagnostic_canvas", stage=job, completed=len(refs), total=len(jobs))
    finally:
        if backend is not None:
            backend.close()
    if len(refs) != children[job]:
        raise ValueError("the complete six-canvas or free-sequence child roster is required")
    return dict(cases=refs, raw_passes=len(refs), condition=condition, profile=profile["id"], artifacts=refs)
