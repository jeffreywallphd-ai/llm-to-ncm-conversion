"""Raw forced predictive states with explicit causal-history privileges."""

from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from hashlib import sha256
import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .commitment_inference import backbone_calls, require_frozen
from .interface_evaluation import EvaluationMeter
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .ordinary_evaluation import collect
from .predictive_state_cache import read_rows, save_rows
from .predictive_state_plan import ARMS, FORCED
from .predictive_state_targets import group_key
from .prefix_diagnostics import condition_record
from .prefix_study import publication
from .slot_query_work import observed
from .spatial_input_plan import bounded_input
from .spatial_state_evaluation import evaluation_inputs, profiles
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, checked, reference
from ncm_lab.embedded.cache import causal_text_states


CONTRACT = "block8_forced_predictive_states_v1"


def validate_record(run, plan, job, case, start, profile, owner_ref, saved, budget):
    """Check resumed raw vectors against the full fixed checkpoint and history contract."""
    truth = case["row"]["answer_ids"][start:start+8]
    prefix = case["variants"]["legacy"]["prompt_ids"]+case["row"]["answer_ids"][:start]
    native = profile["mode"] == "native"
    absolute = len(prefix) if native else len(prefix)-1
    owner = saved["execution_owner"]
    if Path(owner["attempt"]).name != owner["attempt"]:
        raise ValueError("a forced-state attempt must have its exact local stage owner")
    attempt = run.root/"attempts"/job/owner["attempt"]
    resource = reference(attempt/"resource-policy.json", budget)
    resolved = checked(reference(attempt/"resolved_config.json", budget), budget)
    tensor_path = Path(saved["vectors"]["tensor"]["manifest"])
    if (owner != dict(stage=job, attempt=attempt.name, plan=run.plan_ref, resource_receipt=resource)
            or resolved["name"] != job or resolved["plan"] != run.plan_ref
            or saved["contract"] != canonical([run.plan_ref, profile, case, start, CONTRACT])
            or saved["profile"] != profile["id"] or saved["weights_sha256"] != profile["fingerprint"]
            or saved["record_id"] != case["id"] or saved["root_id"] != case["root_id"]
            or saved["case_sha256"] != canonical(case) or saved["checkpoint_owner"] != owner_ref
            or saved["tokenizer"] != plan["tokenizer"] or saved["executor"] != plan["initial_executor"]
            or saved["start"] != start or saved["reference_ids"] != truth
            or saved["valid_positions"] != len(truth) or saved["prefix_sha256"] != canonical(prefix)
            or saved["answer_indices"] != list(range(start, start+len(truth)))
            or saved["absolute_prediction_indices"] != list(range(absolute, absolute+len(truth)))
            or saved["within_window_gold_history"] != (not native) or not saved["correct_earlier_blocks"]
            or saved["state_location"] != "post_final_norm_pre_head"
            or saved["true_support_selected_after_native_forward"] != native
            or saved["groups"] != [list(group_key(case["row"]["family"], slot, token)) for slot, token in enumerate(truth)]
            or saved["vectors"]["shape"] != [len(truth), 4096] or saved["vectors"]["dtype"] != "bfloat16"
            or tensor_path != attempt/"forced-states"/(saved["contract"]+".pt")
            or tensor_path.resolve() != tensor_path
            or len(saved["predictions"]) != (8 if native else len(truth))
            or any(type(token) is not int or not 0 <= token < 160000 for token in saved["predictions"])
            or len(saved["ce_by_slot"]) != len(truth) or len(saved["label_margins"]) != len(truth)
            or not all(math.isfinite(value) and value >= 0 for value in saved["ce_by_slot"])
            or not all(math.isfinite(value) for value in saved["label_margins"])
            or saved["margin_contract"] != "allowed_vocabulary_label_minus_best_other"):
        raise ValueError("a forced-state record changed its exact checkpoint, labels, history or execution owner")
    work = saved["work"]
    source = len(prefix)+(8 if native else len(truth)-1)
    if (work["backbone_calls"] != 1 or work["source_positions"] != source
            or work["hierarchy_updates"] != (32 if native else 0)
            or (work["physical"] is not None) != native):
        raise ValueError("a forced-state record changed its single-traversal physical work")
    if native:
        from .slot_query_audit import physical_native, slot_work

        if work["physical"]["native"] != physical_native(len(prefix), 1):
            raise ValueError("a forced native state omitted its complete eight-row hierarchy")
        slot_work(work["physical"]["slot"], len(prefix), 1, "late")
        spatial = work["physical"]["spatial"]
        expected = Counter(processor_calls=1, node_rounds=0, dense_incidence_terms=0, location_scores=0,
            coordinate_products=0, projection_calls=1, projection_products=21504,
            projection_gradient_calls=0, trace_values=56, observation_elements=45056)
        read = dict(kind="other", offset=0, public_identity=None, condition="intact",
            used_read=[[0.]*7 for _ in range(8)], used_read_sha256=sha256(bytes(224)).hexdigest(),
            predicted_distance=None)
        if (Counter(spatial["actual"]) != expected or len(spatial["observations"]) != 1
                or spatial["observations"][0]["reads"] != [read]
                or any(spatial["observations"][0][key] != 0 for key in (
                    "fp32_state_projection_norm", "cast_state_projection_norm", "projection_to_original_norm"))):
            raise ValueError("a generic forced state changed its inactive spatial read or projection work")
    return saved


def profile_for_job(run, plan, job, budget):
    arm = job.removeprefix("forced_")
    if arm in ARMS:
        fitted = publication(run.root, "train_"+arm, plan, budget)
        reloaded = publication(run.root, "reload_"+arm, plan, budget)
        if (reloaded is None or not reloaded["normal_loader_verified"]
                or reloaded["export"] != fitted["export"]):
            raise ValueError("a predictive diagnostic needs its completed normal inference reload")
        return profiles(plan, arm, fitted, budget)[0], run.plan_ref, plan
    bound = plan["predictive_state"]["reference_profiles"][job]
    owner = bounded_input(bound["owner_plan"], budget)
    if bound["profile"]["id"] != FORCED[job] or bound["profile"]["mode"] not in ("native", "causal"):
        raise ValueError("the exact original or closed reference checkpoint must own the forced profile")
    return bound["profile"], bound["owner_plan"], owner


def ordinary_replay(profile, owner_ref, owner, budget):
    if profile["mode"] == "causal":
        return {}
    arm = profile["id"].removesuffix("-native")
    root = Path(owner_ref["manifest"]).parent
    job = "eval_"+arm+"_sequences"
    selected, cases = evaluation_inputs(root, owner, job, budget)
    result = publication(root, job, owner, budget)
    records = collect(owner_ref, result["cases"], selected, cases, budget)
    return {body["record_id"]: body for body in records.values()
            if body["profile"] == profile["id"] and body["kind"] == "gold_prefix"}


def window(backend, run, observation_plan, case, start):
    truth = case["row"]["answer_ids"][start:start+8]
    prefix = case["variants"]["legacy"]["prompt_ids"]+case["row"]["answer_ids"][:start]
    native = backend.profile["mode"] == "native"
    source = prefix if native else prefix+truth[:-1]
    count = len(prefix)+8 if native else len(source)
    if not truth or count > (129 if native else 127):
        raise ValueError("the forced diagnostic changed its true support or fixed source geometry")
    backend.budget.charge(cases=1, model_calls=1, source_positions=count,
                          answer_positions=len(truth), canvas_positions=8 if native else 0)
    run.reserve("predictive_forced_windows", 1)
    run.reserve("predictive_forced_supported_rows", len(truth))
    run.reserve("predictive_forced_state_elements", len(truth)*4096)
    run.reserve("predictive_vector_elements", len(truth)*4096*24)
    run.reserve("predictive_scalar_operations", len(truth)*4096*96)
    run.reserve("diagnostic_head_applications", 1)
    model, stamp = backend.model, parameter_stamp(backend.model)
    ids = torch.tensor([source], device=next(model.parameters()).device)
    actual_work, updates = None, []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), backbone_calls(model) as calls:
        require_frozen(model)
        if native:
            context = SimpleNamespace(model=model, arm=backend.profile["id"], prefix_execution_phase="forward")
            # The observed model keeps its real historical owner. All resource
            # reservations still go to this experiment's actual worker ledger.
            observer = SimpleNamespace(plan=observation_plan, reserve=run.reserve)
            with observed(observer, context, expected_views=1, backward=False) as measured, physical_updates(model) as updates:
                output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
                states = output.answer_states
            if len(updates) != 32 or len(output.cumulative_codes) != 16 or states.shape != (1, 8, 4096):
                raise ValueError("the forced native diagnostic omitted its full hierarchy or physical rows")
            actual_work = dict(native=measured["actual"], spatial=measured["spatial_state"], slot=measured["slot_queries"])
            inner = model.backbone
        else:
            inner = model.backbone if hasattr(model, "backbone") else model
            states = causal_text_states(inner, ids)[:, len(prefix)-1:]
        logits = inner.lm_head(states)[0].float()
        labels = torch.tensor(truth, device=logits.device)
        errors = torch.nn.functional.cross_entropy(logits[:len(truth)], labels, reduction="none").cpu().tolist()
        logits[:, backend.blocked] = -torch.inf
        predictions = logits.argmax(-1).cpu().tolist()
        true_logits = logits[torch.arange(len(truth), device=logits.device), labels].clone()
        logits[torch.arange(len(truth), device=logits.device), labels] = -torch.inf
        margins = (true_logits-logits[:len(truth)].max(dim=-1).values).cpu().tolist()
        rows = states[0, :len(truth)].to(dtype=torch.bfloat16, device="cpu").contiguous()
    if (calls != dict(calls=1, first_layer_query_positions=count) or parameter_stamp(model) != stamp
            or rows.shape != (len(truth), 4096) or not bool(torch.isfinite(rows).all())):
        raise ValueError("a forced profile changed frozen parameters, supported states or traversal counts")
    return rows, dict(predictions=predictions, ce_by_slot=errors, label_margins=margins,
        margin_contract="allowed_vocabulary_label_minus_best_other",
        valid_positions=len(truth), reference_ids=truth, start=start, prefix_sha256=canonical(prefix),
        answer_indices=list(range(start, start+len(truth))),
        absolute_prediction_indices=list(range(len(prefix) if native else len(prefix)-1,
                                               (len(prefix) if native else len(prefix)-1)+len(truth))),
        within_window_gold_history=not native, correct_earlier_blocks=True,
        state_location="post_final_norm_pre_head", true_support_selected_after_native_forward=native,
        work=dict(backbone_calls=1, source_positions=count, hierarchy_updates=len(updates), physical=actual_work))


def execute(run, plan, job):
    if job not in FORCED:
        raise ValueError("one predeclared forced-state profile is required")
    budget = EvaluationMeter(run)
    profile, owner_ref, owner = profile_for_job(run, plan, job, budget)
    if profile["id"] != FORCED[job] or not profile.get("fingerprint"):
        raise ValueError("the forced-state role differs from its exact checkpoint contract")
    roster = bounded_input(plan["spatial_state"]["rosters"]["sequences"], budget)
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    if len(cases) != 256:
        raise ValueError("the complete held-out sequence sibling roster is required")
    replay = ordinary_replay(profile, owner_ref, owner, budget)
    requests = []
    for case in cases:
        if (len(case["row"]["answer_ids"])+7)//8 != 6:
            raise ValueError("each forced sequence needs exactly six true reference windows")
        for start in range(0, 48, 8):
            contract = canonical([run.plan_ref, profile, case, start, CONTRACT])
            path = run.root/"diagnostics"/job/(contract+".json")
            saved = condition_record(reference(path, budget), budget, contract=contract) if path.exists() else None
            requests.append((case, start, contract, path, saved))
    backend, refs, supported = None, [], 0
    try:
        if any(saved is None for *_, saved in requests):
            budget.charge(model_loads=1)
            backend = RealBackend(profile, plan, budget)
        for case, start, contract, path, saved in requests:
            if saved is None:
                rows, measured = window(backend, run, owner, case, start)
                if replay and replay[case["id"]]["views"][start//8]["predictions"] != measured["predictions"]:
                    raise ValueError("the new native state capture changed exact ordinary R predictions")
                tensor = save_rows(run, run.path/"forced-states"/(contract+".pt"), rows)
                saved = dict(measured, contract=contract, profile=profile["id"], weights_sha256=backend.fingerprint,
                    record_id=case["id"], root_id=case["root_id"], bank=case["bank"],
                    groups=[list(group_key(case["row"]["family"], slot, token))
                            for slot, token in enumerate(measured["reference_ids"])],
                    case_sha256=canonical(case), vectors=tensor, checkpoint_owner=owner_ref,
                    tokenizer=plan["tokenizer"], executor=plan["initial_executor"],
                    execution_owner=dict(stage=run.name, attempt=run.id, plan=run.plan_ref,
                                         resource_receipt=reference(run.path/"resource-policy.json", budget)))
                run.save(path, dict(contract=contract, body=saved, sha256=canonical(saved)))
            else:
                read_rows(saved["vectors"], budget)
            validate_record(run, plan, job, case, start, profile, owner_ref, saved, budget)
            supported += saved["valid_positions"]
            refs.append(reference(path, budget))
            if len(refs) % 50 == 0 or len(refs) == len(requests):
                run.save(run.root/"diagnostics"/job/"status.json",
                         dict(stage=job, completed=len(refs), total=len(requests)), replace=True)
                run.event("diagnostic_canvas", stage=job, completed=len(refs), total=len(requests))
    finally:
        if backend is not None:
            backend.close()
    if len(refs) != 1536 or supported != 11776:
        raise ValueError("the complete forced-state window and true-label census is required")
    return dict(cases=refs, raw_passes=1536, supported_rows=11776, profile=profile["id"],
                raw_bf16_vectors_retained=True, ordinary_results_pooled=False, artifacts=refs)
