"""Software-only actual tensor/gradient/isolation and closed-publication checks."""

from copy import deepcopy
from dataclasses import asdict, replace
import os
from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from test_commitment import native as _native
from ncm_lab.block8 import objective_diagnostic as study
from ncm_lab.block8.config import Training
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.objective_gradients import copy_gradients, gradient_geometry, slot_observations, summarize_batches
from ncm_lab.block8.training import example_loss
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, read, reference, write_json

native = _native


class ProbeRun:
    def __init__(self):
        self.charges=[]
        self.meter=SimpleNamespace(check=lambda:None)

    def charge(self,**value):
        self.charges.append(value)


def targets_for(tmp_path,model,records):
    refs={}
    for row in records:
        tensor=tmp_path/(row['id']+'.pt')
        fine=torch.arange(len(row['answer_ids'])*model.architecture.latent_width,dtype=torch.float32)
        fine=fine.reshape(len(row['answer_ids']),model.architecture.latent_width)/100
        torch.save(dict(fine=fine),tensor)
        path=tmp_path/(row['id']+'.json')
        write_json(path,dict(tensor=reference(tensor),positions=len(row['answer_ids'])))
        refs[row['id']]=reference(path)
    return dict(targets=refs,teacher_frozen=True,codec_frozen=True,
        scales={str(i):[1.]*model.architecture.latent_width for i in range(1,32,2)})


def options():
    return Training(steps=2,warmup_steps=0,checkpoint_interval=1,validation_interval=1,shard_bytes=4096)


def test_tiled_gradient_geometry_matches_independent_dense_calculation_and_missing_gradients():
    model=torch.nn.Module()
    model.backbone=torch.nn.Linear(3,2,bias=False)
    model.extra=torch.nn.Parameter(torch.zeros(2))
    model.backbone.weight.grad=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    model.extra.grad=torch.tensor([2.,-3.])
    base=copy_gradients(model)
    model.backbone.weight.grad=torch.tensor([[-2.,1.,4.],[3.,-5.,1.]])
    model.extra.grad=None
    actual=gradient_geometry(model,base,tile_elements=2)
    g=torch.cat([model.extra.new_zeros(2),model.backbone.weight.grad.flatten()]).double()
    b=torch.cat([base['extra'],base['backbone.weight'].flatten()]).double()
    assert actual['all']['norm']==pytest.approx(float(g.norm()),abs=1e-12)
    assert actual['all']['cosine_to_native']==pytest.approx(float(g@b/(g.norm()*b.norm())),abs=1e-12)
    assert actual['hierarchy']['norm']==0 and actual['hierarchy']['cosine_to_native'] is None
    assert actual['all']['gradient_elements']==6 and actual['all']['reference_elements']==8
    assert torch.equal(base['backbone.weight'],torch.arange(1.,7.).reshape(2,3))
    with pytest.raises(ValueError,match='tile'):
        gradient_geometry(model,base,0)
    with pytest.raises(ValueError,match='names'):
        gradient_geometry(model,{'missing':torch.ones(1)})
    model.extra.grad=torch.tensor([float('inf'),0.])
    with pytest.raises(ValueError,match='nonfinite'):
        gradient_geometry(model,base,2)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_real_native_component_gradients_true_lengths_all32_and_fixed_weights(native,tmp_path,dtype,checkpointing):
    native.architecture=replace(native.architecture,activation_checkpointing=checkpointing)
    native.to(dtype=dtype).requires_grad_(True).train()
    row=dict(id='case',group_id='whole-conversation',split='long_train',family='copy32',
        prompt_ids=[1,4],answer_ids=[8]*10+[2])
    views=[dict(record_id=row['id'],record_sha256=canonical_hash(row),group_id=row['group_id'],
        cohort='fit_long',family='copy32',anchor=anchor,start=start,length=n)
        for anchor,start,n in [('first',0,8),('terminal',8,3)]]
    targets=targets_for(tmp_path,native,[row])
    before={n:p.detach().clone() for n,p in native.named_parameters()}
    stamp=parameter_stamp(native)
    calls=[]
    handle=native.register_forward_pre_hook(lambda _m,a,k:calls.append((a,k)),with_kwargs=True)
    state=torch.get_rng_state().clone()
    run=ProbeRun()
    try:
        measured=study.diagnostic_batch(run,native,views,{row['id']:row},targets,options(),study.Policy(),[2])
    finally:
        handle.remove()
    assert torch.equal(torch.get_rng_state(),state)
    assert parameter_stamp(native)==stamp and all(p.grad is None for p in native.parameters())
    assert all(torch.equal(p,before[n]) for n,p in native.named_parameters())
    assert len(calls)==10  # Four gradient passes plus MathSDPA; two real views each.
    assert all(a[0].tolist() in ([[1,4]],[[1,4]+[8]*8]) and len(a)==2 for a,k in calls)
    assert all(set(k)<= {'return_aux'} for a,k in calls)
    assert measured['supervised_positions']==11
    for key,row in measured['components'].items():
        assert row['geometry']['all']['norm']>0 and row['geometry']['backbone']['gradient_elements']>0
        if key=='ar_ce':
            assert row['gate_gradients'] is None and row['geometry']['hierarchy']['norm']==0
        else:
            assert len(row['gate_gradients'])==32 and all(torch.isfinite(torch.tensor(row['gate_gradients'])))
    observations=measured['position_observations']
    assert [len(v['default_training']) for v in observations]==[8,3]
    assert observations[1]['default_training'][-1]['is_eos']
    assert all(not p['is_eos'] for p in observations[0]['default_training'])
    # This diagnostic measures backend/mode differences; it does not require
    # agreement or change any existing cached/full-context parity gate.
    native.eval()
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        for observed,view in zip(observations,views,strict=True):
            start,n=view['start'],view['length']
            ids=torch.tensor([[1,4]+[8]*start])
            output=native(ids,torch.ones_like(ids,dtype=torch.bool))
            expected=slot_observations(native,output.answer_states,([8]*10+[2])[start:start+n],[2])
            assert observed['math_evaluation']==expected
    native.train()
    summary=summarize_batches([measured])['fit_long']
    assert summary['logical_groups']==1 and summary['views']==2
    assert summary['positions']['default_training']['full_non_eos_views']['views']==1
    assert summary['backend_compared_positions']==11
    assert summary['backend_top1_disagreements']==sum(a['prediction']!=b['prediction']
        for v in observations for a,b in zip(v['default_training'],v['math_evaluation'],strict=True))
    assert sum(c.get('steps',0) for c in run.charges)==35
    # Independently recompute the true-label-weighted native gradient baseline.
    for view in views:
        row=read(targets['targets']['case']['manifest'])
        fine=torch.load(row['tensor']['manifest'],weights_only=True)['fine']
        n,start=view['length'],view['start']
        values=torch.zeros(1,8,native.architecture.latent_width,dtype=dtype)
        values[0,:n]=fine[start:start+n].to(dtype)
        _,parts,_=example_loss(native,[1,4]+[8]*start,([8]*10+[2])[start:start+n],values,targets['scales'],options())
        (parts['text_ce']*(n/11)).backward()
    expected=gradient_geometry(native,tile_elements=128)
    assert measured['components']['text_ce']['geometry']['all']['norm']==pytest.approx(expected['all']['norm'],rel=1e-6)
    native.zero_grad(set_to_none=True)


def corpus_rows():
    rows=[]
    for split,size in [('long_train',8),('dev',8),('shared',16),('confirm',8)]:
        for i in range(size):
            key=f'{split}-{i}'
            rows.append(dict(id=key,group_id=key,split=split,family=f'family{i}',prompt_ids=[1,4],
                answer_ids=[8,2] if split=='shared' else [8]*10+[2]))
    return dict(records=rows)


def test_probe_selection_is_deterministic_grouped_and_never_uses_confirmation():
    policy=study.Policy(records_per_family=1)
    data=corpus_rows()
    probes=study.probe_batches(data,policy)
    assert probes==study.probe_batches(deepcopy(data),policy)
    assert len(probes)==6 and sum(map(len,probes))==48
    assert {v['cohort'] for b in probes for v in b}=={'fit_long','dev_long','rehearsal'}
    assert not any(v['record_id'].startswith('confirm') for b in probes for v in b)
    assert [v['length'] for b in probes[:2] for v in b]==[8]*8+[3]*8
    data['records'][1]['group_id']=data['records'][0]['group_id']
    with pytest.raises(ValueError,match='whole-group'):
        study.probe_batches(data,policy)
    for field,value in [('records_per_family',5),('short_per_family',2),('batch_size',4),('seed',True),('max_attempts',3)]:
        with pytest.raises(ValueError):
            replace(study.Policy(),**{field:value})


def test_budget_refusal_precedes_any_model_forward(native,tmp_path):
    native.requires_grad_(True).train()
    row=dict(id='case',group_id='case',split='long_train',family='copy32',prompt_ids=[1,4],answer_ids=[8,2])
    targets=targets_for(tmp_path,native,[row])
    view=dict(record_id='case',record_sha256=canonical_hash(row),start=0,length=2)
    calls=[]
    handle=native.register_forward_pre_hook(lambda *_:calls.append(True))
    run=ProbeRun()
    def refuse(**_):
        raise BudgetStop('injected work cap')
    run.charge=refuse
    try:
        with pytest.raises(BudgetStop,match='injected'):
            study.diagnostic_batch(run,native,[view],{'case':row},targets,options(),study.Policy(),[2])
    finally:
        handle.remove()
    assert calls==[] and all(p.grad is None for p in native.parameters())


def test_actual_tensor_workflow_closed_receipt_idempotence_and_plan_tamper(native,tmp_path,monkeypatch):
    native.requires_grad_(True).train()
    initial=deepcopy(native)
    settings=dict(model={'fixture':True},device='cpu')
    settings_path=tmp_path/'settings.json'
    write_json(settings_path,settings)
    corpus=corpus_rows()
    corpus_path=tmp_path/'corpus.json'
    write_json(corpus_path,corpus)
    targets=targets_for(tmp_path,native,corpus['records'])
    target_path=tmp_path/'results-targets.json'
    write_json(target_path,dict(result=targets,sha256=canonical_hash(targets)))
    parent=tmp_path/'parent'
    parent.mkdir()
    write_json(parent/'plan.json',dict(scope='software fixture basis boundary'))
    inputs=dict(parent=reference(parent/'plan.json'),settings=reference(settings_path),corpus=reference(corpus_path),
        targets=reference(target_path),checkpoint=reference(settings_path),original_dataset=reference(corpus_path),
        expected_fingerprint=model_fingerprint(native),optimization=asdict(options()),eos_ids=[2],fixture=True,
        asset_root=str(tmp_path.resolve()))
    monkeypatch.setattr(study,'basis',lambda _:deepcopy(inputs))
    monkeypatch.setattr(study,'warm_model',lambda *_:(deepcopy(initial),None))
    monkeypatch.setattr(study,'admission',lambda *_a,**_k:dict(minimum_declared_memory_bytes=100000,
        weights_bytes=sum(p.numel()*p.element_size() for p in native.parameters()),
        memory_capacity={'effective_capacity_bytes':10**9}))
    output=tmp_path/'diagnostic'
    study.make_plan(parent,output,study.Policy(records_per_family=1))
    path,plan,_=study.load_plan(output)
    assert plan['asset_root']==inputs['asset_root']  # Required by the shared sealed-worker launcher.
    assert study.execute_job(output)==0
    value=study.completed(output,plan)
    assert value['optimizer_updates']==0 and value['full_parameter_fingerprint_unchanged']
    assert value['views']==48 and value['probe_batches']==6 and not value['confirmation_used']
    assert study.execute_job(output)==0 and len(list((output/'attempts/diagnostic').iterdir()))==1
    receipt=read(next((output/'attempts/diagnostic').glob('*/receipt.json')))
    assert receipt['status']=='completed' and receipt['cleanup_errors']==[]
    assert receipt['charged_work'][0]==receipt['charged_work'][1]
    # Exercise the real shared supervisor's command/environment construction.
    # Only the already-completed child process is substituted; tensor execution
    # and its owning receipt above are real software-fixture behavior.
    launched=[]
    class FinishedChild:
        def __init__(self,command,**kwargs):
            launched.append((command,kwargs['env']))
            read_fd,write_fd=os.pipe()
            os.close(write_fd)
            self.stdout=os.fdopen(read_fd,'rb')

        def poll(self):
            return 0

        def wait(self):
            return 0

    with monkeypatch.context() as context:
        context.setattr(study.runtime.subprocess,'Popen',FinishedChild)
        final=study.runtime.supervise(output,loader=study.load_plan,jobs=study.JOBS,worker_module=study.MODULE)
    assert final['status']=='completed' and final['completed']==['diagnostic']
    assert launched[0][1]['NCM_REPO_ROOT']==plan['asset_root']
    assert launched[0][1]['PYTHONPATH']==read(plan['initial_executor']['manifest'])['source_root']
    assert launched[0][0][-3:]==['--execute','--worker','diagnostic']
    original=path.read_bytes()
    damaged=deepcopy(plan)
    damaged['probes'][0][0]['start']=8
    write_json(path,damaged)
    with pytest.raises(ValueError,match='sealed'):
        study.load_plan(output)
    path.write_bytes(original)
    assert study.load_plan(output)[1]==plan
