"""Owned first-canvas source exchanges with strict scoped null checks."""

from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import panel_evaluation as panels
from .commitment_inference import backbone_calls
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .ordinary_evaluation import collect
from .prefix_evaluation import evaluation_inputs, profiles
from .prefix_work import evaluation_observed
from .relation_diagnostics import DiagnosticMeter
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, checked, reference


CONDITIONS = ("intact", "sham", "sibling", "magnitude", "local")


def condition_record(ref, budget=None, *, contract=None):
    wrapper = checked(ref, budget)
    if set(wrapper) != {"contract", "body", "sha256"}:
        raise ValueError("the committed diagnostic wrapper changed")
    body = wrapper["body"]
    if not isinstance(body, dict):
        raise ValueError("the committed diagnostic body must be an object")
    if (canonical(body) != wrapper["sha256"]
            or wrapper["contract"] != body["contract"] or contract is not None and body["contract"] != contract):
        raise ValueError("the committed diagnostic body or its exact contract changed")
    return body


def tensor_read(ref, run):
    size = Path(ref["manifest"]).stat().st_size
    if not 0 < size <= 1024**2:
        raise ValueError("a bounded detached first-canvas source artifact is required")
    run.reserve("asset_read_bytes", 2 * size)
    value = torch.load(panels.checked(ref), map_location="cpu", weights_only=True)
    if (set(value) != {"source"} or value["source"].shape != (1, 4096)
            or value["source"].dtype != torch.float32 or value["source"].requires_grad
            or not bool(value["source"].isfinite().all())):
        raise ValueError("the saved physical source vector changed its frozen FP32 contract")
    return value["source"]


def execute(run, plan, arm, fitted):
    from .prefix_study import publication

    budget = DiagnosticMeter(run)
    profile = profiles(plan, arm, fitted, budget)[0]
    roster = bounded_input(plan["prefix_scan"]["rosters"]["sequences"], budget)
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    siblings = {key: pair["members"][1 - index] for pair in roster["families"]
                for index, key in enumerate(pair["members"])}
    if len(cases) != 256 or len(siblings) != 256:
        raise ValueError("every held-out sibling must receive the fixed five conditions")
    job = "eval_" + arm + "_sequences"
    selected, ordinary_cases = evaluation_inputs(run.root, plan, job, budget)
    ordinary = collect(run.plan_ref, publication(run.root, job, plan, budget)["cases"], selected, ordinary_cases, budget)
    intact_outputs = {body["record_id"]: body for body in ordinary.values()
                      if body["profile"] == profile["id"] and body["kind"] == "gold_prefix"}
    free_outputs = {body["record_id"]: body for body in ordinary.values()
                    if body["profile"] == profile["id"] and body["kind"] == "free"}
    output = run.root / "diagnostics" / arm
    jobs = []
    for condition in CONDITIONS:
        for case in cases:
            contract = canonical([run.plan_ref, profile, case, condition, "physical_source_seven_v1"])
            path = output / (contract + ".json")
            cached = condition_record(reference(path, budget), budget, contract=contract) if path.exists() else None
            jobs.append((case, condition, contract, path, cached))
    backend, refs, intact = None, [], {}
    alphabet = plan["prefix_scan"]["diagnostic_alphabet"]
    try:
        if any(cached is None for *_, cached in jobs):
            budget.charge(model_loads=1)
            backend = RealBackend(profile, plan, budget)
        for case, condition, contract, path, cached in jobs:
            if cached is None:
                run.reserve("diagnostic_calls", 1)
                ids = case["variants"]["legacy"]["prompt_ids"]
                budget.charge(model_calls=1, source_positions=len(ids) + 8, answer_positions=8, canvas_positions=8)
                model = backend.model
                device = next(model.parameters()).device
                stamp, captured = parameter_stamp(model), []
                source = None
                perturbation = {}
                if condition in ("sham", "sibling", "magnitude"):
                    recipient = tensor_read(intact[case["id"]]["source_tensor"], run).to(device)
                    donor = tensor_read(intact[siblings[case["id"]]]["source_tensor"], run).to(device)
                    difference = donor - recipient
                    source = recipient if condition == "sham" else donor
                    if condition == "magnitude":
                        source = recipient + difference.roll(difference.shape[-1] // 2, dims=-1)
                    original_norm = float(difference.double().norm())
                    applied_norm = float((source - recipient).double().norm())
                    if condition == "magnitude" and abs(original_norm - applied_norm) > 1e-6 * max(1.0, original_norm):
                        raise ValueError("the rotated perturbation changed its registered magnitude")
                    perturbation = dict(natural_l2=original_norm, applied_l2=applied_norm,
                                        donor_id=siblings[case["id"]], shifted_channels=difference.shape[-1] // 2)
                tensor = torch.tensor([ids], device=device)
                with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), evaluation_observed(backend) as work:
                    scope = model.prefix_scan.diagnostic(mode=condition, source=source,
                                                         observer=lambda x: captured.append(x[:, 6].cpu().clone()))
                    with scope, physical_updates(model) as updates, backbone_calls(model) as calls:
                        result = model(tensor, torch.ones_like(tensor, dtype=torch.bool), return_aux=True)
                        logits = model.backbone.lm_head(result.answer_states)[0]
                        saved_logits = logits[7, alphabet].float().cpu().tolist()
                        logits[:, backend.blocked] = -torch.inf
                        predictions = logits.argmax(-1).cpu().tolist()
                if (len(updates) != 32 or len(result.cumulative_codes) != 16 or calls["calls"] != 1
                        or len(captured) != 1 or model.prefix_scan.diagnostic_active
                        or parameter_stamp(model) != stamp):
                    raise ValueError("the diagnostic changed frozen state or skipped actual native geometry")
                if condition == "intact" and predictions != intact_outputs[case["id"]]["views"][0]["predictions"]:
                    raise ValueError("the observed intact canvas differs from ordinary correct-history and free generation")
                if condition == "intact":
                    stop = next((i + 1 for i, token in enumerate(predictions) if token in plan["eos_ids"]), 8)
                    if predictions[:stop] != free_outputs[case["id"]]["generation"]["token_ids"][:stop]:
                        raise ValueError("the intact diagnostic changed the ordinary free first canvas")
                own = intact.get(case["id"])
                if condition == "sham" or condition == "local" and arm == "local":
                    if predictions != own["predictions"] or saved_logits != own["slot_eight_alphabet_logits"]:
                        raise ValueError("a sham or trained-local rerouting null changed its exact output")
                if condition in ("sibling", "magnitude"):
                    if arm == "prefix" and predictions[:7] != own["predictions"][:7]:
                        raise ValueError("a source-seven exchange changed an earlier prefix-route output")
                    if arm == "local" and (predictions[7] != own["predictions"][7]
                                           or saved_logits != own["slot_eight_alphabet_logits"]):
                        raise ValueError("the local-route source-seven exchange reached output eight")
                source_ref = run.tensor(output / (contract + ".pt"), dict(source=captured[0])) if condition == "intact" else None
                cached = dict(contract=contract, record_id=case["id"], root_id=case["root_id"],
                              condition=condition, profile=profile["id"], weights_sha256=fitted["weights_sha256"],
                              predictions=predictions, slot_eight_alphabet_logits=saved_logits,
                              alphabet=alphabet, source_tensor=source_ref, perturbation=perturbation,
                              prefix_work=dict(work), backbone_calls=1, hierarchy_updates=32,
                              source_positions=calls["first_layer_query_positions"],
                              intervention_source_position=7 if source is not None else None,
                              observed_actual_shape=[1, 8, model.backbone.config.hidden_size])
                run.save(path, dict(contract=contract, body=cached, sha256=canonical(cached)))
                del result, logits, captured
            if condition == "intact":
                tensor_read(cached["source_tensor"], run)
                intact[case["id"]] = cached
            refs.append(reference(path, budget))
            if len(refs) % 50 == 0 or len(refs) == 1280:
                event = dict(stage="prefix_source_diagnostics", arm=arm, completed=len(refs), total=1280)
                run.save(output / "status.json", event, replace=True)
                run.event("diagnostic_canvas", **event)
    finally:
        if backend is not None:
            backend.close()
    if len(refs) != 1280 or len(intact) != 256:
        raise ValueError("the complete fixed first-canvas intervention matrix is required")
    return dict(canvases=refs, raw_canvases=1280, arm=arm, artifacts=refs)
