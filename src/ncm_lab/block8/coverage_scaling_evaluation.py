"""Locked confirmation and same-backbone causal controls for coverage scaling."""

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_inference import backbone_calls
from ncm_lab.block8.coverage_evaluation import (
    confirmation_guard, panel_rows, outcome, summary, checked_case,
    suppression, read_cases, paired_effect,
)
from ncm_lab.block8.coverage_scaling_data import ARMS
from ncm_lab.block8.coverage_scaling_inference import causal_generate, POLICY
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.pilot import warm_model
from ncm_lab.runtime.io import canonical_hash, read, reference


@torch.inference_mode()
def causal_control(run,plan,policy,arm):
    from ncm_lab.block8.coverage_scaling_study import result
    if arm not in ARMS or plan['inference_policy'] != POLICY:
        raise ValueError('registered scaling causal control required')
    confirmation_guard(run.root,plan,policy)
    trained = result(run.root,arm,plan)
    settings = read(runtime.checked(plan['inputs']['settings']))
    with torch.inference_mode(False):
        model,tokenizer = warm_model(dict(checkpoint=trained['export'],dataset=plan['original_dataset']),settings)
    model.requires_grad_(False).eval()
    fingerprint = model_fingerprint(model,run.meter.check)
    if fingerprint != read(runtime.checked(trained['evaluations'][-1]))['weights_sha256']:
        raise ValueError('same-backbone causal endpoint identity changed')
    stamp = parameter_stamp(model)
    blocked = suppression(model,tokenizer,plan['eos_ids'])
    refs,summaries = [],{}
    for panel in ('confirm','retention'):
        values = []
        rows = panel_rows(plan,panel)
        for index,row in enumerate(rows,1):
            path = run.root/'cases'/('causal_'+arm)/(row['id']+'.json')
            contract = canonical_hash([run.plan_ref,trained['export'],POLICY,'causal',row,policy.generation_cap])
            if path.exists():
                value = checked_case(path,contract)
            else:
                with backbone_calls(model.backbone) as observed:
                    generated = causal_generate(model.backbone,row['prompt_ids'],policy.generation_cap,
                        plan['eos_ids'],blocked,settings['data']['max_context_tokens'],run.charge)
                if observed['calls'] != generated['backbone_calls']:
                    raise ValueError('actual causal traversal count changed')
                value = outcome(row,generated,tokenizer,plan,run,1,0)
                run.save(path,dict(contract=contract,row=value,sha256=canonical_hash(value)))
            values.append(value)
            refs.append(reference(path))
            run.event('evaluation_case',panel=panel,control='same_adapted_backbone_causal',completed=index,total=len(rows))
        summaries[panel] = {'1':summary(values)}
    if parameter_stamp(model) != stamp or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('causal control changed frozen parameters')
    path = run.path/'evaluation.json'
    run.save(path,dict(plan=run.plan_ref,cases=refs,summaries=summaries,
        weights_sha256=fingerprint,inference_policy=POLICY,
        scope='Same adapted weights, causal generation without hierarchy or cache; no native correction'))
    return dict(arm=arm,evaluation=reference(path),artifacts=[reference(path)],optimizer_updates=0)


def compare(run,plan,policy):
    from ncm_lab.block8.coverage_scaling_study import result
    confirmation_guard(run.root,plan,policy)
    completed = {a:result(run.root,a,plan) for a in ARMS}
    confirmations = {a:result(run.root,'confirm_'+a,plan) for a in ARMS}
    causal = {a:result(run.root,'causal_'+a,plan) for a in ARMS}
    initial = result(run.root,'initial',plan)
    primary = paired_effect(read_cases(confirmations['expanded']['evaluation'],'confirm',8),
        read_cases(confirmations['replay']['evaluation'],'confirm',8),panel_rows(plan,'confirm'),policy,run.charge)
    retention = {a:paired_effect(read_cases(completed[a]['evaluations'][-1],'retention',8),
        read_cases(initial['evaluation'],'retention',8),panel_rows(plan,'retention'),policy,run.charge) for a in ARMS}
    native_ar = {a:paired_effect(read_cases(confirmations[a]['evaluation'],'confirm',8),
        read_cases(causal[a]['evaluation'],'confirm',1),panel_rows(plan,'confirm'),policy,run.charge) for a in ARMS}
    for key in ('supervised_positions','terminal_anchors','short_positions','long_positions'):
        if completed['replay'][key] != completed['expanded'][key] or completed['expanded'][key] != plan['draw_audit'][key]:
            raise ValueError('completed matched scaling exposure changed')
    promising = (primary['difference'] >= plan['design']['practical_margin'] and primary['interval'][0]>0
        and retention['expanded']['interval'][0] >= -plan['design']['retention_margin'])
    value = dict(primary_expanded_minus_replay_confirmation=primary,
        short_retention_from_initial=retention,secondary_native_minus_same_backbone_AR=native_ar,
        promising_for_seed_replication=promising,automatic_winner=None,
        summaries={a:dict(dev_retention=read(runtime.checked(completed[a]['evaluations'][-1]))['summaries'],
            confirmation=read(runtime.checked(confirmations[a]['evaluation']))['summaries'],
            same_backbone_causal=read(runtime.checked(causal[a]['evaluation']))['summaries']) for a in ARMS},
        initial=read(runtime.checked(initial['evaluation']))['summaries'],
        completed_steps_each=policy.steps,paired_exposure=plan['draw_audit'],inference_policy=POLICY,
        artifacts=[reference(run.root/f'results-{n}.json') for n in
            ('initial','replay','expanded','confirm_replay','confirm_expanded','causal_replay','causal_expanded')],
        scope='One seed per arm; descriptive paired case intervals exclude seed variation. Synthetic shared-family problems; no broad quality or speed claim.')
    path = run.path/'report.md'
    lines = ['# Hierarchical Block8 fourfold coverage pilot','',
        '| Panel | Replay | Broader | Cases |','| --- | ---: | ---: | ---: |']
    for panel in ('dev','retention'):
        samples = [value['summaries'][a]['dev_retention'][panel]['8'] for a in ARMS]
        lines.append(f"| {panel} | {samples[0]['complete_correct']} | {samples[1]['complete_correct']} | {samples[0]['examples']} |")
    samples = [value['summaries'][a]['confirmation']['confirm']['8'] for a in ARMS]
    lines.append(f"| confirmation | {samples[0]['complete_correct']} | {samples[1]['complete_correct']} | {samples[0]['examples']} |")
    lines.extend(['',f"Primary paired effect: {100*primary['difference']:.2f}pp;95% descriptive case interval "
        f"[{100*primary['interval'][0]:.2f},{100*primary['interval'][1]:.2f}].",'',value['scope'],''])
    run.markdown(path,'\n'.join(lines))
    value['artifacts'].append(reference(path))
    value['report'] = reference(path)
    return value
