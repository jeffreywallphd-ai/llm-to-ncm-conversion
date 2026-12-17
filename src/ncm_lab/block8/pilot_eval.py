"""Fixed development rollouts, explicit scoring scopes and paired pilot reporting."""

from collections import Counter
from pathlib import Path
import statistics

import torch

from ncm_lab.block8.model import generate
from ncm_lab.block8.hierarchy_ablation import ARMS, AblationRunner, paired_interval
from ncm_lab.block8.inference_experiment import repetition
from ncm_lab.block8.pilot_data import LABELS, domain, normalized, number, python_blocks, reference_text
from ncm_lab.runtime.io import canonical_hash, digest, read, reference
from ncm_lab.training.losses import chunked_ce


def objective_score(parent, text):
    original = reference_text(parent)
    if domain(parent) == "math" and number(original) is not None:
        return dict(reference_agreement=number(text) == number(original),
                    scope="numeric_final_answer_reference_agreement", python_syntax=None)
    if normalized(original) in LABELS:
        return dict(reference_agreement=normalized(text) == normalized(original),
                    scope="classification_reference_agreement", python_syntax=None)
    code = python_blocks(original)
    return dict(reference_agreement=None, scope="semantic_correctness_unmeasured",
                python_syntax=python_blocks(text) is not None if code is not None else None)


def rollout_summary(rows):
    judged = [r for r in rows if r["reference_agreement"] is not None]
    syntax = [r for r in rows if r["python_syntax"] is not None]
    return dict(examples=len(rows), reference_agreement_examples=len(judged),
                reference_agreement=sum(r["reference_agreement"] for r in judged),
                python_syntax_examples=len(syntax), python_syntax_pass=sum(r["python_syntax"] for r in syntax),
                eos=sum(r["stop_reason"] == "eos" for r in rows),
                capped=sum(r["stop_reason"] != "eos" for r in rows),
                empty=sum(not r["text"].strip() for r in rows),
                runs_at_least_32=sum(r["longest_identical_run"] >= 32 for r in rows),
                median_longest_run=statistics.median(r["longest_identical_run"] for r in rows),
                median_output_tokens=statistics.median(len(r["token_ids"]) for r in rows),
                scoring_scopes=dict(Counter(r["scope"] for r in rows)))


def selection_key(summary, reference_ce):
    # Same 256-token cap and same prompts for every eligible milestone.
    return (summary["reference_agreement"], -summary["empty"],
            -summary["runs_at_least_32"], summary["python_syntax_pass"], -reference_ce)


@torch.inference_mode()
def hierarchy_effects(run,model,tokenizer,data,plan,policy):
    runner=AblationRunner(model,tokenizer,run.meter,policy,lambda _:None)
    parents={arm.name:[] for arm in ARMS}
    for case in plan["dev_cases"][:plan["hierarchy_evaluation"]["examples"]]:
        parent=data.parent(case["parent"])
        offsets=sorted({0,(len(parent.answer_ids)-1)//8*8})
        losses={arm.name:[] for arm in ARMS}
        for offset in offsets:
            context,truth=data.view(case["parent"],offset)
            cache=runner.cache(context)
            for arm in ARMS:
                logits,trace=runner.logits(context,cache,arm)
                if len(trace)!=32:
                    raise ValueError("all 32 evaluation hierarchy updates required")
                logp=logits.log_softmax(-1)
                losses[arm.name].extend(float(-logp[i,t]) for i,t in enumerate(truth))
        for arm in ARMS:
            parents[arm.name].append(statistics.mean(losses[arm.name]))
    return dict(examples=len(parents["intact"]),conditions={arm.name:dict(
        mean_parent_ce=statistics.mean(parents[arm.name]),
        paired_ce_change=paired_interval([x-y for x,y in zip(parents[arm.name],parents["intact"])],
                                         2000,policy.selection_seed),
    ) for arm in ARMS},scope="frozen contribution dependence; semantic concepts and retraining effects unmeasured")


def evaluate(run, model, tokenizer, data, plan, policy, label, cap):
    folder = run.root / "evaluations" / label
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "report.json").exists():
        saved = read(folder / "report.json")
        if saved["weights"] != run.weights or saved["cap"] != cap:
            raise ValueError("pilot evaluation weights/cap changed")
        for ref in saved["raw_cases"]:
            checked_report(ref)
        return reference(folder / "report.json")
    model.eval()
    eos = plan["eos_ids"]
    suppressed = sorted((set(tokenizer.all_special_ids) | set(range(
        len(tokenizer), model.backbone.config.vocab_size
    ))) - set(eos))
    # Data-only offsets fixed before training; no output-dependent view selection.
    views = []
    for case in plan["dev_cases"]:
        p = data.parent(case["parent"])
        starts = sorted(set([0, min(8, (len(p.answer_ids) - 1) // 8 * 8),
                             ((len(p.answer_ids) - 1) // 16) * 8,
                             (len(p.answer_ids) - 1) // 8 * 8]))
        views.extend((case["parent"], start) for start in starts)
    total, slots, slot_correct = 0.0, [[] for _ in range(8)], [[] for _ in range(8)]
    with torch.inference_mode():
        for key, start in views:
            context, answer = data.view(key, start)
            run.meter.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
            ids = torch.tensor([context], device=next(model.parameters()).device)
            output = model(ids, torch.ones_like(ids, dtype=torch.bool))
            labels = torch.full((1, 8), -100, device=ids.device, dtype=torch.long)
            labels[0, :len(answer)] = torch.tensor(answer, device=ids.device)
            ce = chunked_ce(model.backbone.lm_head, output.answer_states, labels, labels.ne(-100), 8)
            total += float(ce)
            logits = model.backbone.lm_head(output.answer_states)[0].float()
            logp = logits.log_softmax(-1)
            pred = logits.argmax(-1).tolist()
            for i, truth in enumerate(answer):
                slots[i].append(float(-logp[i, truth]))
                slot_correct[i].append(pred[i] == truth)
        rows = []
        for case in plan["dev_cases"]:
            p = data.parent(case["parent"])
            path = folder / f"case-{case['parent']}.json"
            contract = canonical_hash([run.plan_ref, run.weights, label, cap, p.identity])
            if path.exists():
                saved = read(path)
                if saved["contract"] != contract or canonical_hash(saved["row"]) != saved["sha256"]:
                    raise ValueError("pilot evaluation cache changed")
                row = saved["row"]
            else:
                result = generate(model, p.prompt_ids,
                    dict(max_new_tokens=cap, max_blocks=cap // 8, max_evaluation_examples=policy.dev_examples),
                    eos, max_context_tokens=len(p.prompt_ids) + cap, suppressed_ids=suppressed,
                    charge=run.meter.charge)
                tokens = result["token_ids"]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                row = dict(parent=case["parent"], original_id=p.original_id, group_id=p.group_id,
                           prompt=tokenizer.decode(p.prompt_ids, skip_special_tokens=False),
                           reference=reference_text(p), text=text, token_ids=tokens,
                           stop_reason=result["stop_reason"], cap=cap,
                           reference_tokens=len(p.answer_ids), **repetition(tokens),
                           **objective_score(p, text))
                run.save_json(path, dict(contract=contract, row=row, sha256=canonical_hash(row)))
            rows.append(row)
            run.event("evaluation_case", label=label, completed=len(rows), total=len(plan["dev_cases"]))
    short = []
    for row in rows:
        tokens = row["token_ids"][:policy.short_eval_tokens]
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        p = data.parent(row["parent"])
        short.append(dict(row, token_ids=tokens, text=text,
                          stop_reason="eos" if tokens and tokens[-1] in eos else "output_token_cap",
                          **repetition(tokens), **objective_score(p, text)))
    result = dict(schema="block8_pilot_development_evaluation_v1", label=label, weights=run.weights,
                  examples=len(rows), views=len(views), cap=cap,
                  mean_reference_ce=total / len(views), summary=rollout_summary(rows),
                  short_summary=rollout_summary(short),
                  slots=[dict(position=i + 1, count=len(slots[i]),
                              mean_ce=statistics.mean(slots[i]) if slots[i] else None,
                              accuracy=statistics.mean(slot_correct[i]) if slots[i] else None) for i in range(8)],
                  raw_cases=[reference(folder / f"case-{case['parent']}.json") for case in plan["dev_cases"]],
                  selection_key=list(selection_key(rollout_summary(short), total / len(views))),
                  limitations=["Development selection only; locked test unused.",
                    "Numeric/classification metrics measure reference agreement, not independently proved correctness.",
                    "Python syntax is checked without executing generated code; functional correctness unmeasured.",
                    "Free-form semantic correctness unmeasured; cap rate is censoring, not necessarily failure."])
    if cap == policy.full_eval_tokens:
        result["hierarchy_contributions"] = hierarchy_effects(run,model,tokenizer,data,plan,policy)
    receipt = folder / "report.json"
    if receipt.exists():
        if read(receipt) != result:
            raise ValueError("completed pilot evaluation changed")
    else:
        run.save_json(receipt, result)
    return reference(receipt)


def compare(run, results):
    base = read(checked_report(results["baseline"]["evaluation"]))
    arms = {arm:read(checked_report(results[arm]["evaluation"])) for arm in ("control", "distilled")}
    rows = {}
    for name, result in dict(baseline=base, **arms).items():
        rows[name] = {read(checked_report(ref))["row"]["parent"]:read(checked_report(ref))["row"]
                      for ref in result["raw_cases"]}
    paired = []
    for key in rows["baseline"]:
        if any(key not in group for group in rows.values()):
            raise ValueError("paired pilot evaluation examples differ")
        paired.append(dict(parent=key, **{arm:dict(
            reference_agreement=rows[arm][key]["reference_agreement"],
            python_syntax=rows[arm][key]["python_syntax"],
            longest_identical_run=rows[arm][key]["longest_identical_run"],
            stop_reason=rows[arm][key]["stop_reason"],
        ) for arm in rows}))
    value = dict(schema="block8_two_arm_pilot_comparison_v1", plan=run.plan_ref,
                 evaluations={name:results[name]["evaluation"] for name in ("baseline", "control", "distilled")},
                 summaries={name:result["summary"] for name,result in dict(baseline=base, **arms).items()},
                 reference_ce={name:result["mean_reference_ce"] for name,result in dict(baseline=base, **arms).items()},
                 hierarchy_contributions={name:result.get("hierarchy_contributions")
                     for name,result in dict(baseline=base,**arms).items()},
                 paired_cases=paired, optimizer_steps_per_arm=run.policy.steps,
                 selected_training_examples=run.policy.training_examples,
                 limitations=base["limitations"], automatic_winner=None,
                 conclusion="Inspect paired objective agreement and generation behavior; no automatic claim of semantic superiority.")
    run.save_json(run.path / "comparison.json", value)
    return dict(comparison=reference(run.path / "comparison.json"))


def checked_report(ref):
    path = Path(ref["manifest"])
    if digest(path) != ref["sha256"]:
        raise ValueError("pilot evaluation receipt changed")
    return path
