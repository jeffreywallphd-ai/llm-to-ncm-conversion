"""Frozen functional rollouts and reference-only post-forward measurements."""

from contextlib import contextmanager
import math
from pathlib import Path
import random

import torch

from ncm_lab.block8 import mechanism as shared
from ncm_lab.block8 import model as native
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.curriculum_training import model_fingerprint, score_answer
from ncm_lab.block8.panel_statistics import holm, mcnemar, percentile
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import read, reference


def cohort(plan):
    return read(runtime.checked(plan["cohort"]))["records"]


def memory_check(plan, model=None, device=None):
    limits = plan["limits"]
    if model is not None:
        if sum(p.numel()*p.element_size() for p in model.parameters()) > limits["max_live_parameter_bytes"]:
            raise BudgetStop("finite frozen-parameter memory allowance exhausted")
        device = next(model.parameters()).device
    device = torch.device(device or "cpu")
    if device.type == "cuda":
        if model is None and torch.cuda.mem_get_info(device)[0] < limits["max_live_parameter_bytes"] + 2*1024**3:
            raise BudgetStop("frozen-model CUDA headroom admission failed")
        if torch.cuda.max_memory_allocated(device) > limits["max_cuda_allocated_bytes"]:
            raise BudgetStop("finite CUDA allocation allowance exhausted")


@contextmanager
def hierarchy(model):
    previous, observed = model.diagnostic_observer, []

    def record(level, slots, *values):
        observed.append((level, slots))
        if previous is not None:
            previous(level, slots, *values)

    model.diagnostic_observer = record
    try:
        yield observed
    finally:
        model.diagnostic_observer = previous


def logits_measure(logits, truth, suppressed):
    """Labels score detached returned logits; they never change a model input."""
    logits = logits.detach().float()
    if logits.ndim != 2 or len(truth) > logits.shape[0] or not bool(logits.isfinite().all()):
        raise ValueError("finite detached slot logits required")
    logp = logits.log_softmax(-1)
    ce = [-float(logp[i,t]) for i,t in enumerate(truth)]
    masked = logits.clone()
    if suppressed:
        masked[:,suppressed] = -torch.inf
    predictions = masked.argmax(-1).tolist()
    return dict(reference_ids=list(truth), predictions=predictions, token_ce=ce,
        correct=[predictions[i] == t for i,t in enumerate(truth)], valid_positions=len(truth))


@torch.inference_mode()
def traced_native(model, prompt, answer, cap, eos, suppressed, context_cap, charge):
    """Read-only observer: reference IDs and lengths cannot alter generation."""
    views = []

    def observe(_module, _inputs, output):
        if output.shape[:2] != (1,8):
            raise ValueError("actual eight-slot native vocabulary head required")
        start = len(views)*8
        views.append(dict(start=start, **logits_measure(output[0],answer[start:start+8],suppressed)))
        return None  # Never replace or mutate the head's returned logits.

    hook = model.backbone.lm_head.register_forward_hook(observe)
    try:
        with hierarchy(model) as observed:
            generation = generate_committing(model,prompt,dict(max_new_tokens=cap,max_blocks=cap//8),eos,
                commit_tokens=8,max_context_tokens=context_cap,suppressed_ids=suppressed,charge=charge)
    finally:
        hook.remove()
    if len(views) != generation["blocks"] or observed != list(enumerate(model.architecture.resolutions))*len(views):
        raise ValueError("all32 physical updates required for every traced proposal")
    tokens = generation["token_ids"]
    for view in views:
        start = view["start"]
        view["prefix_matches_reference"] = tokens[:start] == answer[:start]
        view["committed_reference_positions"] = max(0,min(view["valid_positions"],len(tokens)-start))
    return generation,views


@torch.inference_mode()
def oracle_native(model, prompt, answer, suppressed, charge):
    """Reference prefixes advance the causal cache; future labels stay outside."""
    if not prompt or not answer or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("frozen model and genuine reference required")
    device = next(model.parameters()).device
    context = torch.tensor([prompt],device=device)
    charge(source=len(prompt),answer=0,canvas=0,steps=1)
    cache = native.prefill(model,context)
    views = []
    with hierarchy(model) as observed:
        for start in range(0,len(answer),8):
            truth = answer[start:start+8]
            if context.tolist()[0] != prompt+answer[:start]:
                raise ValueError("only earlier reference tokens may enter the native prefix")
            charge(source=context.shape[1]+8,answer=8,canvas=8,steps=1)
            output = model.forward_cached_context(context,torch.ones_like(context,dtype=torch.bool),cache)
            if output.answer_states.shape[:2] != (1,8) or len(output.trace) != 36:
                raise ValueError("physical eight-slot/36-layer reference geometry required")
            logits = model.backbone.lm_head(output.answer_states)[0]
            views.append(dict(start=start,**logits_measure(logits,truth,suppressed)))
            committed = torch.tensor([truth],device=device)
            charge(source=context.shape[1]+len(truth),answer=0,canvas=0,steps=1)
            cache = native.prefill(model,committed,cache)
            context = torch.cat((context,committed),1)
    if observed != list(enumerate(model.architecture.resolutions))*len(views):
        raise ValueError("all hierarchy updates must remain physical in oracle probes")
    return views


def outcome(generation, tokenizer, row, plan, charge):
    text = tokenizer.decode(generation["token_ids"],skip_special_tokens=True)
    score = score_answer(text,row,plan["sandbox"],charge)
    return dict(generation=generation,text=text,**score,
        complete_correct=score["task_correct"] and generation["stop_reason"] == "eos",
        exact_reference=generation["token_ids"] == row["answer_ids"])


def record_summary(rows):
    summary = {}
    for group in sorted({r["cohort"] for r in rows}):
        chosen = [r for r in rows if r["cohort"] == group]
        summary[group] = {}
        for width in sorted(chosen[0]["rollouts"]):
            values = [r["rollouts"][width] for r in chosen]
            code = [v["code"] for v in values if v["code"] is not None]
            summary[group][width] = dict(examples=len(values),complete_correct=sum(v["complete_correct"] for v in values),
                task_correct=sum(v["task_correct"] for v in values),eos=sum(v["generation"]["eos_genuine"] for v in values),
                exact_reference=sum(v["exact_reference"] for v in values),code_cases=len(code),
                code_pass=sum(v.get("passed") is True for v in code),code_unadmitted=sum(not v.get("executed") for v in code))
    return summary


def native_job(run,plan,policy,name):
    rows,refs,collected = cohort(plan),[],[]
    model = None
    preflights = {next(r["id"] for r in rows if r["cohort"] == group) for group in ("new_instances","long_composition")}
    for index,row in enumerate(rows,1):
        path = run.root/"cases"/name/(row["id"]+".json")
        if path.exists():
            saved = shared.saved_item(path,plan,name,row["id"])
        else:
            if model is None:
                settings = read(runtime.checked(plan["inputs"]["settings"]))
                memory_check(plan,device=settings["device"])
                run.event("loading_model",completed=index-1,total=len(rows))
                model,tokenizer,settings,eos,suppressed = shared.frozen_model(plan,name)
                memory_check(plan,model)
                stamp = shared.parameter_stamp(model)
                fingerprint = model_fingerprint(model,lambda:run.charge(steps=0))
                if fingerprint != plan["expected_fingerprints"][name]:
                    raise ValueError("loaded native weights differ from completed parent endpoint")
                run.event("loaded_frozen_model",completed=index-1,total=len(rows),weights_sha256=fingerprint,
                    parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()))
            context_cap = settings["data"]["max_context_tokens"]
            generated,trace = traced_native(model,row["prompt_ids"],row["answer_ids"],policy.generation_cap,
                eos,suppressed,context_cap,run.charge)
            preflight = None
            if row["id"] in preflights:
                plain = generate_committing(model,row["prompt_ids"],
                    dict(max_new_tokens=policy.generation_cap,max_blocks=policy.generation_cap//8),eos,
                    commit_tokens=8,max_context_tokens=context_cap,suppressed_ids=suppressed,charge=run.charge)
                changed,_ = traced_native(model,row["prompt_ids"],[eos[0]],policy.generation_cap,eos,suppressed,context_cap,run.charge)
                preflight = dict(observer_did_not_change_generation=plain == generated,
                    changed_reference_ids_and_length_did_not_change_generation=changed == generated)
                if not all(preflight.values()):
                    raise ValueError("post-forward observer changed native generation")
            oracle = oracle_native(model,row["prompt_ids"],row["answer_ids"],suppressed,run.charge)
            rollouts = {"8":dict(**outcome(generated,tokenizer,row,plan,run.charge),proposal_views=trace)}
            if name != "original20k":
                with hierarchy(model) as seen:
                    one = generate_committing(model,row["prompt_ids"],
                        dict(max_new_tokens=policy.generation_cap,max_blocks=policy.generation_cap),eos,
                        commit_tokens=1,max_context_tokens=context_cap,suppressed_ids=suppressed,charge=run.charge)
                if seen != list(enumerate(model.architecture.resolutions))*one["blocks"]:
                    raise ValueError("one-token diagnostic must compute full native hierarchy")
                rollouts["1"] = outcome(one,tokenizer,row,plan,run.charge)
            exact = all(all(v["correct"]) for v in oracle)
            saved = dict(case_id=row["id"],group_id=row["group_id"],family=row["family"],domain=row["domain"],
                cohort=row["cohort"],model=name,weights_sha256=fingerprint,rollouts=rollouts,oracle_views=oracle,
                oracle_all_blocks_exact=exact,oracle_implies_exact_rollout=(not exact or rollouts["8"]["exact_reference"]),
                observer_preflight=preflight)
            if shared.parameter_stamp(model) != stamp or any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise ValueError("native diagnostic modified frozen parameters")
            memory_check(plan,model)
            shared.save_item(run,path,row["id"],saved)
        if not saved["oracle_implies_exact_rollout"]:
            raise ValueError("exact oracle blocks disagree with identically cached greedy rollout; inspect preserved case")
        refs.append(reference(path))
        collected.append(saved)
        run.event("evaluation_case",completed=index,total=len(rows))
    return dict(model=plan["models"][name],cases=refs,artifacts=refs,summaries=record_summary(collected),optimizer_updates=0)


@torch.inference_mode()
def ar_generate(model,prompt,cap,eos,suppressed,context_cap,charge):
    if not prompt or len(prompt)+cap > context_cap:
        raise ValueError("bounded AR control context required")
    device = next(model.parameters()).device
    inputs = torch.tensor([prompt],device=device)
    cache,tokens,reason = None,[],"output_token_cap"
    for _ in range(cap):
        charge(source=len(prompt)+len(tokens),answer=1,canvas=0,steps=1)
        output = model.model(input_ids=inputs,past_key_values=cache,use_cache=True,
            attention_mask=torch.ones((1,len(prompt)+len(tokens)),device=device,dtype=torch.bool))
        logits = model.lm_head(output.last_hidden_state[:,-1])[0].float()
        if not bool(logits.isfinite().all()):
            raise ValueError("finite original-Qwen AR logits required")
        if suppressed:
            logits[suppressed] = -torch.inf
        token = int(logits.argmax())
        tokens.append(token)
        cache = output.past_key_values
        if token in eos:
            reason = "eos"
            break
        inputs = torch.tensor([[token]],device=device)
    return dict(token_ids=tokens,stop_reason=reason,eos_genuine=reason == "eos",censored=reason != "eos",
        backbone_calls=len(tokens),commit_tokens=1,generation_policy="original_frozen_qwen_greedy_ar_control_v1",
        verification_or_repair=False)


@torch.inference_mode()
def ar_reference(model,prompt,answer,suppressed,charge):
    from ncm_lab.teacher.model import prediction_states
    charge(source=len(prompt)+len(answer)-1,answer=len(answer),canvas=0,steps=1)
    states = prediction_states(model,prompt,answer)
    if len(states) != len(answer):
        raise ValueError("causal teacher P-1+j alignment required")
    return [dict(start=start,**logits_measure(model.lm_head(states[start:start+8]),answer[start:start+8],suppressed))
            for start in range(0,len(answer),8)]


def teacher_job(run,plan,policy):
    from ncm_lab.teacher.model import load_original,load_tokenizer
    rows,refs,collected = cohort(plan),[],[]
    model = None
    for index,row in enumerate(rows,1):
        path = run.root/"cases"/"teacher_ar"/(row["id"]+".json")
        if path.exists():
            saved = shared.saved_item(path,plan,"teacher_ar",row["id"])
        else:
            if model is None:
                settings = read(runtime.checked(plan["inputs"]["settings"]))
                memory_check(plan,device=settings["device"])
                run.event("loading_original_qwen",completed=index-1,total=len(rows))
                model = load_original(settings["model"],settings["device"],getattr(torch,settings["dtype"]),frozen=True)
                tokenizer = load_tokenizer(settings["model"])
                eos = plan["eos_ids"]
                suppressed = sorted((set(tokenizer.all_special_ids)|set(range(len(tokenizer),model.config.vocab_size)))-set(eos))
                stamp = shared.parameter_stamp(model)
                memory_check(plan,model)
            generation = ar_generate(model,row["prompt_ids"],policy.generation_cap,eos,suppressed,
                settings["data"]["max_context_tokens"],run.charge)
            saved = dict(case_id=row["id"],group_id=row["group_id"],family=row["family"],domain=row["domain"],
                cohort=row["cohort"],model="teacher_ar",rollouts={"1":outcome(generation,tokenizer,row,plan,run.charge)},
                oracle_views=ar_reference(model,row["prompt_ids"],row["answer_ids"],suppressed,run.charge))
            if shared.parameter_stamp(model) != stamp or any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise ValueError("AR control modified frozen original parameters")
            memory_check(plan,model)
            shared.save_item(run,path,row["id"],saved)
        refs.append(reference(path))
        collected.append(saved)
        run.event("evaluation_case",completed=index,total=len(rows))
    return dict(control="Original pinned Qwen, no native hierarchy or correction of native outputs",cases=refs,artifacts=refs,
        summaries=record_summary(collected),optimizer_updates=0)


def paired_contrast(left,right,rows,policy,rng):
    from ncm_lab.block8.curriculum_data import FAMILIES
    if not rows or len(left) != len(right) or len(left) != len(rows):
        raise ValueError("paired equal-length transfer outcomes required")
    differences = [int(a)-int(b) for a,b in zip(left,right,strict=True)]
    groups = [[i for i,r in enumerate(rows) if r["family"] == family] for family in FAMILIES]
    if any(not g for g in groups):
        raise ValueError("all sixteen short task strata required")
    draws = [sum(differences[rng.choice(g)] for g in groups for _ in g)/len(rows)
             for _ in range(policy.bootstrap_resamples)]
    new,lost = differences.count(1),differences.count(-1)
    alpha = .05/3
    interval = [percentile(draws,alpha/2),percentile(draws,1-alpha/2)]
    if new+lost == 0:
        bound = 1-alpha**(1/len(rows))
        interval = [-bound,bound]
    return dict(difference=sum(differences)/len(rows),new_correct=new,lost_correct=lost,
        interval=interval,interval_level=1-alpha,exact_mcnemar_p=mcnemar(new,lost))


def prefix_summary(rows):
    slots = [dict(positions=0,correct=0,ce_sum=0.) for _ in range(8)]
    gaps,diverged_gaps,diverged,matched = [],[],0,0
    for row in rows:
        oracle = {v["start"]:v for v in row["oracle_views"]}
        for view in oracle.values():
            for i,ce in enumerate(view["token_ce"]):
                slots[i]["positions"] += 1
                slots[i]["correct"] += view["correct"][i]
                slots[i]["ce_sum"] += ce
        if "8" not in row["rollouts"]:
            continue
        differences,diverged_differences = [],[]
        for view in row["rollouts"]["8"]["proposal_views"]:
            gold = oracle.get(view["start"])
            if gold is None:
                continue
            count = view["committed_reference_positions"]
            if not view["prefix_matches_reference"]:
                diverged += count
                diverged_differences.extend(view["token_ce"][i]-gold["token_ce"][i] for i in range(count))
            matched += count
            differences.extend(view["token_ce"][i]-gold["token_ce"][i] for i in range(count))
        if differences:
            gaps.append(sum(differences)/len(differences))
        if diverged_differences:
            diverged_gaps.append(sum(diverged_differences)/len(diverged_differences))
    return dict(oracle_slots=[dict(position=i+1,positions=s["positions"],accuracy=s["correct"]/s["positions"] if s["positions"] else None,
        mean_ce=s["ce_sum"]/s["positions"] if s["positions"] else None) for i,s in enumerate(slots)],
        generated_minus_oracle_mean_case_ce=sum(gaps)/len(gaps) if gaps else None,cases_with_matched_ce=len(gaps),
        diverged_prefix_mean_case_ce_gap=sum(diverged_gaps)/len(diverged_gaps) if diverged_gaps else None,
        cases_with_diverged_prefix_ce=len(diverged_gaps),
        matched_actually_committed_positions=matched,positions_with_diverged_prefix=diverged,
        caveat="Matched absolute positions surviving actual EOS; reference-NLL counterfactual, not semantic error or an architecture floor.")


def compare(run,plan,policy):
    from ncm_lab.block8.transfer import JOBS,result
    records = cohort(plan)
    ids = [r["id"] for r in records]
    values,cases = {},{}
    for name in JOBS[:-1]:
        value = result(run.root,name,plan)
        if not value:
            raise ValueError("all frozen diagnostic conditions required")
        rows = [shared.saved_item(runtime.checked(ref),plan,name,Path(ref["manifest"]).stem) for ref in value["cases"]]
        if [r["case_id"] for r in rows] != ids or any(r["group_id"] != c["group_id"] for r,c in zip(rows,records,strict=True)):
            raise ValueError("paired diagnostic case roster changed")
        values[name],cases[name] = value,rows
    short = [i for i,r in enumerate(records) if r["cohort"] == "new_instances"]
    roster = [records[i] for i in short]
    def correct(name,width):
        return [cases[name][i]["rollouts"][width]["complete_correct"] for i in short]
    rng = random.Random(policy.seed)
    run.charge(steps=3*policy.bootstrap_resamples)
    contrasts = {
        "curriculum8_minus_direct8":paired_contrast(correct("curriculum500","8"),correct("direct500","8"),roster,policy,rng),
        "direct8_minus_direct1":paired_contrast(correct("direct500","8"),correct("direct500","1"),roster,policy,rng),
        "curriculum8_minus_curriculum1":paired_contrast(correct("curriculum500","8"),correct("curriculum500","1"),roster,policy,rng)}
    adjusted = holm({k:v["exact_mcnemar_p"] for k,v in contrasts.items()})
    for key,value in contrasts.items():
        value["holm_p_three_contrasts"] = adjusted[key]
    prefixes,families = {},{}
    for name,rows in cases.items():
        prefixes[name],families[name] = {},{}
        for group in ("new_instances","long_composition"):
            chosen = [r for r in rows if r["cohort"] == group]
            prefixes[name][group] = dict(all_domains=prefix_summary(chosen),
                non_code_exact_format_tasks=prefix_summary([r for r in chosen if r["domain"] != "code"]))
            families[name][group] = {family:record_summary([r for r in chosen if r["family"] == family])[group]
                for family in sorted({r["family"] for r in chosen})}
    for value in contrasts.values():
        if not math.isfinite(value["difference"]):
            raise ValueError("finite paired estimate required")
    return dict(primary_new_instances=contrasts,summaries={n:v["summaries"] for n,v in values.items()},
        per_family=families,prefix_diagnostics=prefixes,optimizer_updates=0,automatic_winner=None,
        artifacts=[reference(run.root/f"results-{n}.json") for n in values],
        scope="Synthetic instance/composition diagnostics; fixed trained exports; no training-seed replication, broad-quality or speed claim.")
