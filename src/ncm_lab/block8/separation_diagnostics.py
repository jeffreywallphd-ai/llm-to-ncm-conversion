"""All-six-canvas, same-weight ordered-child interventions under gold history."""

from hashlib import sha256

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .commitment_inference import backbone_calls
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .ordinary_evaluation import collect
from .prefix_diagnostics import condition_record
from .relation_diagnostics import DiagnosticMeter
from .separation_evaluation import evaluation_inputs, profiles
from .separation_work import evaluation_observed
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, reference


CONDITIONS = ("intact", "sham", "exchange", "crossover", "folded")


def tensor_hash(value):
    owned = value.detach().cpu().contiguous()
    if not bool(owned.isfinite().all()):
        raise ValueError("a nonfinite diagnostic tensor blocks interpretation")
    return dict(shape=list(owned.shape), dtype=str(owned.dtype),
                sha256=sha256(owned.view(torch.uint8).numpy().tobytes()).hexdigest())


def pair_witness(value):
    before, after = value["before"], value["after"]
    expected = before.flip(1) if value["condition"] == "exchange" else before
    if not torch.equal(after, expected):
        raise ValueError("the actual carried-child intervention differs from its specified permutation")
    return dict(mode=value["mode"], condition=value["condition"],
                before=[tensor_hash(before[:, index]) for index in (0, 1)],
                after=[tensor_hash(after[:, index]) for index in (0, 1)],
                difference_norm=float((before[:, 0].float() - before[:, 1].float()).norm()),
                child_norms=before.float().norm(dim=-1).cpu().tolist(), compact=tensor_hash(value["compact"]))


def check_null(arm, condition, value, intact):
    if condition == "sham" or arm == "tied" and condition == "exchange":
        if any(value[key] != intact[key] for key in ("predictions", "late_alphabet_logits")):
            raise ValueError("the sham or tied-child exchange changed its exact output")
    if arm == "tied" and condition in ("intact", "sham", "exchange") and value["pair"]["difference_norm"] != 0:
        raise ValueError("the actual tied children diverged before update thirty")


def execute(run, plan, arm, fitted):
    from .separation_study import publication

    budget = DiagnosticMeter(run)
    profile = profiles(plan, arm, fitted, budget)[0]
    spec = plan["early_separation"]
    roster = bounded_input(spec["rosters"]["sequences"], budget)
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    if len(cases) != 256 or any((len(case["row"]["answer_ids"]) + 7) // 8 != 6 for case in cases):
        raise ValueError("all 256 held-out siblings and six actual reference canvases are required")
    job = "eval_" + arm + "_sequences"
    selected, ordinary_cases = evaluation_inputs(run.root, plan, job, budget)
    ordinary = collect(run.plan_ref, publication(run.root, job, plan, budget)["cases"], selected, ordinary_cases, budget)
    replays = {body["record_id"]: body for body in ordinary.values()
               if body["profile"] == profile["id"] and body["kind"] == "gold_prefix"}
    free = {body["record_id"]: body for body in ordinary.values()
            if body["profile"] == profile["id"] and body["kind"] == "free"}
    output = run.root / "diagnostics" / arm
    alphabet = spec["diagnostic_alphabet"]
    jobs = []
    for case in cases:
        for view in range(6):
            for condition in CONDITIONS:
                contract = canonical([run.plan_ref, profile, case, 8 * view, condition, "ordered_hidden_pair_pre30_v1"])
                path = output / (contract + ".json")
                cached = condition_record(reference(path, budget), budget, contract=contract) if path.exists() else None
                jobs.append((case, view, condition, contract, path, cached))
    backend, refs, intact = None, [], {}
    try:
        if any(cached is None for *_, cached in jobs):
            budget.charge(model_loads=1)
            backend = RealBackend(profile, plan, budget)
        for case, view, condition, contract, path, cached in jobs:
            key = (case["id"], view)
            if cached is None:
                start = 8 * view
                reference_ids = case["row"]["answer_ids"]
                ids = case["variants"]["legacy"]["prompt_ids"] + reference_ids[:start]
                run.reserve("diagnostic_calls", 1)
                budget.charge(model_calls=1, source_positions=len(ids) + 8, answer_positions=8, canvas_positions=8)
                model, captured = backend.model, []
                stamp = parameter_stamp(model)
                tensor = torch.tensor([ids], device=next(model.parameters()).device)
                with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), evaluation_observed(backend) as work:
                    with model.answer_separation.diagnostic(condition, lambda value: captured.append(pair_witness(value))), physical_updates(
                            model) as updates, backbone_calls(model) as calls:
                        result = model(tensor, torch.ones_like(tensor, dtype=torch.bool), return_aux=True)
                        logits = model.backbone.lm_head(result.answer_states)[0]
                        late_logits = logits[6:8, alphabet].float().cpu().tolist()
                        logits[:, backend.blocked] = -torch.inf
                        predictions = logits.argmax(-1).cpu().tolist()
                if (len(updates) != 32 or len(result.cumulative_codes) != 16 or calls["calls"] != 1
                        or len(captured) != 1 or model.answer_separation.diagnostic_active or parameter_stamp(model) != stamp):
                    raise ValueError("the diagnostic changed state or omitted actual original/hierarchy work")
                if condition == "intact":
                    replay = replays[case["id"]]["views"][view]
                    if replay["start"] != start or replay["predictions"] != predictions:
                        raise ValueError("the intact diagnostic differs from the ordinary same-prefix canvas")
                    tokens = free[case["id"]]["generation"]["token_ids"]
                    if tokens[:start] == reference_ids[:start] and len(tokens) >= start:
                        stop = next((index + 1 for index, token in enumerate(predictions) if token in plan["eos_ids"]), 8)
                        if predictions[:stop] != tokens[start:start + stop]:
                            raise ValueError("free and correct-history output differ before the first history divergence")
                cached = dict(contract=contract, record_id=case["id"], root_id=case["root_id"],
                              condition=condition, profile=profile["id"], weights_sha256=fitted["weights_sha256"],
                              start=start, valid_positions=len(reference_ids[start:start + 8]),
                              reference_ids=reference_ids[start:start + 8], predictions=predictions,
                              alphabet=alphabet, late_alphabet_logits=late_logits, pair=captured[0],
                              separation_work=dict(work), actual_trace=result.trace,
                              backbone_calls=1, hierarchy_updates=32,
                              source_positions=calls["first_layer_query_positions"])
                check_null(arm, condition, cached, cached if condition == "intact" else intact[key])
                run.save(path, dict(contract=contract, body=cached, sha256=canonical(cached)))
                del result, logits
            check_null(arm, condition, cached, cached if condition == "intact" else intact[key])
            if condition == "intact":
                intact[key] = cached
            refs.append(reference(path, budget))
            if len(refs) % 50 == 0 or len(refs) == 7680:
                event = dict(stage="ordered_child_diagnostics", arm=arm, completed=len(refs), total=7680)
                run.save(output / "status.json", event, replace=True)
                run.event("diagnostic_canvas", **event)
    finally:
        if backend is not None:
            backend.close()
    if len(refs) != 7680 or len(intact) != 1536:
        raise ValueError("the complete fixed five-condition, six-canvas diagnostic matrix is required")
    return dict(canvases=refs, raw_canvases=7680, arm=arm, artifacts=refs)
