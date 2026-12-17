"""Complete answers, locked confirmation and conversation-paired coverage tests."""

from collections import defaultdict
import random

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.curriculum_training import corpus, model_fingerprint, score_answer
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.panel_statistics import mcnemar, percentile
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.runtime import admission
from ncm_lab.block8.transfer_evaluation import hierarchy, ar_generate
from ncm_lab.runtime.io import canonical_hash, read, reference
from ncm_lab.teacher.model import load_original, load_tokenizer


def panel_rows(plan, panel):
    if plan.get('schema')=='block8_position_weight_study_v1' and panel in ('confirm','confirm_retention'):
        from ncm_lab.block8.position_weight_study import evaluation_rows
        return evaluation_rows(plan,panel)
    if plan.get('schema')=='block8_latent_weight_study_v1' and panel in ('confirm','confirm_retention'):
        from ncm_lab.block8.latent_weight_study import evaluation_rows
        return evaluation_rows(plan,panel)
    if panel not in ("dev", "retention", "confirm"):
        raise ValueError("evaluation-only panel required")
    rows = [r for r in corpus(plan)["records"] if r["split"] == panel]
    if not 1 <= len(rows) <= 256 or len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("bounded distinct evaluation conversations required")
    return rows


def workflow_result(plan):
    if plan.get('schema') == 'block8_position_weight_study_v1':
        from ncm_lab.block8.position_weight_study import result
    elif plan.get('schema') == 'block8_coverage_scaling_study_v1':
        from ncm_lab.block8.coverage_scaling_study import result
    elif plan.get('schema')=='block8_latent_weight_study_v1':
        from ncm_lab.block8.latent_weight_study import result
    else:
        from ncm_lab.block8.coverage_study import result
    return result


def confirmation_guard(root, plan, policy):
    from ncm_lab.block8.coverage_study import ARMS
    result = workflow_result(plan)
    for arm in ARMS:
        value = result(root, arm, plan)
        if not value or value["completed_steps"] != policy.steps:
            raise ValueError("both fixed endpoints must finish before confirmation")
        meta = read(runtime.checked(value["export"]))["metadata"]
        if meta["selected_step"] != policy.steps or meta["initial"] != plan["checkpoint"]:
            raise ValueError("fixed common-initialization endpoint required")


def summary(rows):
    code = [r for r in rows if r["domain"] == "code"]
    return dict(examples=len(rows), complete_correct=sum(r["complete_correct"] for r in rows),
        task_correct=sum(r["task_correct"] for r in rows), eos=sum(r["generation"]["eos_genuine"] for r in rows),
        code_cases=len(code), code_pass=sum(r["code"].get("passed") is True for r in code),
        code_complete_correct=sum(r["complete_correct"] for r in code),
        code_unadmitted=sum(not r["code"].get("executed") for r in code),
        exact_reference=sum(r["exact_reference"] for r in rows),
        families={f: dict(cases=sum(r["family"] == f for r in rows), complete_correct=sum(r["complete_correct"] for r in rows if r["family"] == f)) for f in sorted({r["family"] for r in rows})})


def suppression(model, tokenizer, eos):
    config = model.backbone.config if hasattr(model, "backbone") else model.config
    return sorted((set(tokenizer.all_special_ids) | set(range(len(tokenizer), config.vocab_size)))-set(eos))


def checked_case(path, contract):
    saved = read(path)
    if saved["contract"] != contract or canonical_hash(saved["row"]) != saved["sha256"]:
        raise ValueError("committed coverage evaluation changed")
    return saved["row"]


def outcome(row, generated, tokenizer, plan, run, width, updates):
    text = tokenizer.decode(generated["token_ids"], skip_special_tokens=True)
    score = score_answer(text, row, plan["sandbox"], run.charge)
    return dict(id=row["id"], group_id=row["group_id"], split=row["split"], family=row["family"], domain=row["domain"],
        commit_tokens=width, generation=generated, text=text, **score,
        complete_correct=score["task_correct"] and generated["stop_reason"] == "eos" and generated["eos_genuine"],
        exact_reference=generated["token_ids"] == row["answer_ids"], physical_hierarchy_updates=updates)


@torch.inference_mode()
def evaluate(run, model, tokenizer, plan, policy, label, step, panels=("dev", "retention"), widths=(8,)):
    from ncm_lab.block8.commitment_inference import backbone_calls
    if any(w not in (1, 8) for w in widths):
        raise ValueError("full8 and physical8/commit1 measurements only")
    if "confirm" in panels or 'confirm_retention' in panels:
        confirmation_guard(run.root, plan, policy)
    model.eval()
    stamp = parameter_stamp(model)
    fingerprint = model_fingerprint(model, run.meter.check)
    directory = run.root/"evaluations"/f"{label}-step-{step:06d}-{fingerprint[:16]}"
    manifest = directory/("manifest-"+"-".join(panels)+"-"+"-".join(map(str, widths))+".json")
    contract = canonical_hash([run.plan_ref, fingerprint, label, step, list(panels), list(widths), policy.generation_cap])
    if manifest.exists():
        value = read(manifest)
        if value["contract"] != contract:
            raise ValueError("coverage evaluation manifest contract changed")
        for ref in value["cases"]:
            runtime.checked(ref)
        return reference(manifest)
    suppressed = suppression(model, tokenizer, plan["eos_ids"])
    context_cap = read(runtime.checked(plan["inputs"]["settings"]))["data"]["max_context_tokens"]
    refs, summaries = [], {}
    total = sum(len(panel_rows(plan, p)) for p in panels)*len(widths)
    generator = generate_committing
    if 'inference_policy' in plan:
        from ncm_lab.block8.coverage_scaling_inference import POLICY, generate_committing as uncached
        if plan['inference_policy'] != POLICY:
            raise ValueError('registered native evaluation path required')
        generator = uncached
    for panel in panels:
        summaries[panel] = {}
        for width in widths:
            outcomes = []
            for row in panel_rows(plan, panel):
                path = directory/f"{row['id']}-commit{width}.json"
                case_contract = canonical_hash([contract, row, width])
                if path.exists():
                    value = checked_case(path, case_contract)
                else:
                    with hierarchy(model) as observed, backbone_calls(model) as counted:
                        generated = generator(model, row["prompt_ids"],
                            dict(max_new_tokens=policy.generation_cap, max_blocks=policy.generation_cap//width),
                            plan["eos_ids"], commit_tokens=width, max_context_tokens=context_cap,
                            suppressed_ids=suppressed, charge=run.charge)
                    if observed != list(enumerate(model.architecture.resolutions))*generated["blocks"]:
                        raise ValueError("all32 physical updates required for every proposal")
                    if counted['calls'] != generated['backbone_calls']:
                        raise ValueError('reported native traversal count differs from actual decoder calls')
                    value = outcome(row, generated, tokenizer, plan, run, width, len(observed))
                    run.save(path, dict(contract=case_contract, row=value, sha256=canonical_hash(value)))
                refs.append(reference(path))
                outcomes.append(value)
                run.event("evaluation_case", step=step, panel=panel, commit_tokens=width, completed=len(refs), total=total)
            summaries[panel][str(width)] = summary(outcomes)
    if parameter_stamp(model) != stamp:
        raise ValueError("coverage evaluation changed model parameters")
    run.save(manifest, dict(contract=contract, plan=run.plan_ref, label=label, step=step, weights_sha256=fingerprint,
        cases=refs, summaries=summaries, scope="Shared-family parameter development/retention; confirmation only after both fixed endpoints."))
    return reference(manifest)


def baseline(run, plan, policy, name):
    prior = name == "prior"
    checkpoint = plan["prior_checkpoint"] if prior else plan["checkpoint"]
    expected = plan["prior_fingerprint"] if prior else plan["expected_initial_fingerprint"]
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    model, tokenizer = warm_model(dict(checkpoint=checkpoint, dataset=plan["original_dataset"]), settings)
    model.requires_grad_(False)
    if model_fingerprint(model, run.meter.check) != expected:
        raise ValueError("frozen baseline parameters differ from sealed export")
    evaluation = evaluate(run, model, tokenizer, plan, policy, name, 0)
    return dict(checkpoint=checkpoint, evaluation=evaluation, artifacts=[evaluation], optimizer_updates=0)


def confirmation(run, plan, policy, arm):
    result = workflow_result(plan)
    confirmation_guard(run.root, plan, policy)
    trained = result(run.root, arm, plan)
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    model, tokenizer = warm_model(dict(checkpoint=trained["export"], dataset=plan["original_dataset"]), settings)
    model.requires_grad_(False)
    if model_fingerprint(model, run.meter.check) != read(runtime.checked(trained["evaluations"][-1]))["weights_sha256"]:
        raise ValueError("endpoint export and final measured parameters differ")
    evaluation = evaluate(run, model, tokenizer, plan, policy, "confirm_"+arm, policy.steps, panels=("confirm",))
    return dict(arm=arm, evaluation=evaluation, artifacts=[evaluation], checkpoint=trained["export"], optimizer_updates=0)


@torch.inference_mode()
def teacher_control(run, plan, policy):
    confirmation_guard(run.root, plan, policy)
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    run.charge_logical(65536)
    admission(run, settings, training=False, kind="teacher")
    # Parameters need version counters for the frozen-state integrity check.
    # Only forward/generation tensors should be created in inference mode.
    with torch.inference_mode(False):
        model = load_original(settings["model"], settings["device"], getattr(torch, settings["dtype"]), frozen=True)
    tokenizer = load_tokenizer(settings["model"])
    stamp = parameter_stamp(model)
    suppressed = suppression(model, tokenizer, plan["eos_ids"])
    refs, values = [], []
    rows = panel_rows(plan, "confirm")
    for index, row in enumerate(rows, 1):
        path = run.root/"cases"/"teacher_ar"/(row["id"]+".json")
        contract = canonical_hash([run.plan_ref, settings["model"], row, policy.generation_cap, "original_AR"])
        if path.exists():
            value = checked_case(path, contract)
        else:
            generated = ar_generate(model, row["prompt_ids"], policy.generation_cap, plan["eos_ids"], suppressed,
                settings["data"]["max_context_tokens"], run.charge)
            value = outcome(row, generated, tokenizer, plan, run, 1, 0)
            run.save(path, dict(contract=contract, row=value, sha256=canonical_hash(value)))
        values.append(value)
        refs.append(reference(path))
        run.event("evaluation_case", panel="confirm", commit_tokens=1, completed=index, total=len(rows))
    if parameter_stamp(model) != stamp or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("original AR capability control must remain frozen")
    path = run.path/"evaluation.json"
    run.save(path, dict(cases=refs, summaries=dict(confirm={"1": summary(values)}),
        scope="Original pinned Qwen AR capability control, different weights; no native correction or matched architecture intervention."))
    return dict(evaluation=reference(path), artifacts=[reference(path)], optimizer_updates=0)


def read_cases(ref, panel, width):
    value = read(runtime.checked(ref))
    rows = []
    for ref in value["cases"]:
        saved = read(runtime.checked(ref))
        if canonical_hash(saved["row"]) != saved["sha256"]:
            raise ValueError("coverage case payload changed")
        if saved["row"]["split"] == panel and saved["row"]["commit_tokens"] == width:
            rows.append(saved["row"])
    result = {r["id"]: r for r in rows}
    if not result or len(rows) != len(result) or len({r["group_id"] for r in rows}) != len(result):
        raise ValueError("distinct measured conversation cases required")
    return result


def paired_effect(left, right, rows, policy, charge):
    ids = [r["id"] for r in rows]
    if set(left) != set(ids) or set(right) != set(ids):
        raise ValueError("paired evaluation roster changed")
    differences = [int(left[i]["complete_correct"])-int(right[i]["complete_correct"]) for i in ids]
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        if left[row["id"]]["group_id"] != row["group_id"] or right[row["id"]]["group_id"] != row["group_id"]:
            raise ValueError("paired conversation identity changed")
        strata[row["family"]].append(i)
    charge(steps=policy.bootstrap_resamples)
    rng = random.Random(getattr(policy, "bootstrap_seed", policy.seed))
    samples = [sum(differences[rng.choice(g)] for _, g in sorted(strata.items()) for _ in g)/len(rows) for _ in range(policy.bootstrap_resamples)]
    new, lost = differences.count(1), differences.count(-1)
    interval = [percentile(samples, .025), percentile(samples, .975)]
    if not new+lost:
        bound = 1-.05**(1/len(rows))
        interval = [-bound, bound]
    return dict(n=len(rows), difference=sum(differences)/len(rows), new_correct=new, lost_correct=lost,
        interval=interval, interval_level=.95, nominal_exact_mcnemar_p=mcnemar(new, lost),
        method="Family-stratified paired conversation bootstrap; zero-discordance conservative binomial bound",
        training_seed_variance_measured=False)


def compare(run, plan, policy):
    from ncm_lab.block8.coverage_study import result, ARMS
    confirmation_guard(run.root, plan, policy)
    completed = {a: result(run.root, a, plan) for a in ARMS}
    confirmations = {a: result(run.root, "confirm_"+a, plan) for a in ARMS}
    init = result(run.root, "initial", plan)
    primary = paired_effect(read_cases(confirmations["expanded"]["evaluation"], "confirm", 8),
        read_cases(confirmations["replay"]["evaluation"], "confirm", 8), panel_rows(plan, "confirm"), policy, run.charge)
    retention = {a: paired_effect(read_cases(completed[a]["evaluations"][-1], "retention", 8),
        read_cases(init["evaluation"], "retention", 8), panel_rows(plan, "retention"), policy, run.charge) for a in ARMS}
    if (completed["replay"]["supervised_positions"] != completed["expanded"]["supervised_positions"]
            or completed["replay"]["terminal_anchors"] != completed["expanded"]["terminal_anchors"]):
        raise ValueError("paired completed label/EOS budgets differ")
    promising = primary["difference"] >= .05 and primary["interval"][0] > 0 and retention["expanded"]["interval"][0] >= -.05
    return dict(primary_expanded_minus_replay_confirmation=primary, short_retention_from_initial=retention,
        promising_for_seed_replication=promising, automatic_winner=None,
        summaries={a: dict(dev_retention=read(runtime.checked(completed[a]["evaluations"][-1]))["summaries"],
            confirmation=read(runtime.checked(confirmations[a]["evaluation"]))["summaries"]) for a in ARMS},
        initial=read(runtime.checked(init["evaluation"]))["summaries"],
        prior=read(runtime.checked(result(run.root, "prior", plan)["evaluation"]))["summaries"],
        original_qwen_AR=read(runtime.checked(result(run.root, "teacher_ar", plan)["evaluation"]))["summaries"],
        completed_steps_each=policy.steps, paired_supervised_positions=completed["replay"]["supervised_positions"],
        paired_terminal_anchors=completed["replay"]["terminal_anchors"],
        artifacts=[reference(run.root/f"results-{name}.json") for name in ("prior", "initial", "replay", "expanded", "confirm_replay", "confirm_expanded", "teacher_ar")],
        scope="One trained seed/arm; case intervals exclude seed variance. Shared-family parameters, not broad instruction quality, architectural superiority or speed.")
