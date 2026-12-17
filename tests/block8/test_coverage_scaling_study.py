"""Software-only complete execution, sealed confirmation and exact sharded restore."""

from copy import deepcopy
from pathlib import Path
import math
import json

import pytest
import torch

from test_coverage import (
    inputs as _coverage_inputs, long_inputs as _long_inputs,
    transfer_inputs as _transfer_inputs, curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan, export_state, assert_tree_equal,
)
from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import commitment_study as diagnostic
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import coverage_scaling_study as study
from ncm_lab.block8.coverage_scaling_policy import Policy
from ncm_lab.block8.coverage_evaluation import confirmation_guard
from ncm_lab.runtime.io import read,reference,digest,write_json
from ncm_lab.training.checkpoints import CheckpointReader
from ncm_lab.training.optimizer import TiledAdamW

coverage_inputs=_coverage_inputs
long_inputs=_long_inputs
transfer_inputs=_transfer_inputs
curriculum_inputs=_curriculum_inputs
opd_plan=_opd_plan


def test_complete_scaling_program_and_interrupted_tensor_exact_recovery(coverage_inputs,monkeypatch):
    parent,_=coverage_inputs
    for name in coverage.JOBS:
        assert coverage.execute_job(parent,name)==0
    write_json(parent/'status.json',dict(status='completed',completed=list(coverage.JOBS)))
    basis=parent.parent/'basis-diagnostic'
    preparation.prepare(parent,basis/'preparation',policy=preparation.Policy(
        held_per_family=1,fresh_long_per_family=1,fresh_short_per_family=1,
        generation_cap=16,bootstrap_resamples=16))
    diagnostic.make_plan(basis)
    assert diagnostic.execute_job(basis)==0
    write_json(basis/'status.json',dict(status='completed',completed=['diagnostic']))
    policy=Policy(steps=16,replay_per_family=1,train_per_family=4,dev_per_family=1,
        confirm_per_family=1,retention_per_family=1,evaluation_interval=8,
        checkpoint_interval=4,generation_cap=16,bootstrap_resamples=16,shard_bytes=4096)
    root=parent.parent/'scale-control'
    study.make_plan(basis,root,policy)
    path,plan,loaded=study.load_plan(root)
    assert loaded==policy
    assert plan['checkpoint']==read(basis/'plan.json')['checkpoint']
    assert len(plan['arm_record_ids']['expanded'])==32
    assert set(plan['arm_record_ids']['replay'])<set(plan['arm_record_ids']['expanded'])
    assert plan['draw_audit']['expanded_minimum_position_visits']==1
    assert plan['inference_policy']=='native_and_causal_uncached_math_sdpa_v1'
    lineage=read(plan['inputs']['lineage']['manifest'])
    assert read(basis/'plan.json')['corpus'] in lineage['inventories']
    with pytest.raises(ValueError,match='earlier sealed'):
        study.execute_job(root,'confirm_replay')
    with pytest.raises(ValueError,match='both fixed'):
        confirmation_guard(root,plan,policy)
    original=path.read_bytes()
    damaged=deepcopy(plan)
    damaged['arm_record_ids']['replay'].append(plan['arm_record_ids']['expanded'][-1])
    write_json(path,damaged)
    with pytest.raises(ValueError,match='sealed scaling'):
        study.load_plan(root)
    path.write_bytes(original)
    for name in study.JOBS:
        assert study.execute_job(root,name)==0,name
    compared=study.result(root,'compare',plan)
    assert compared['completed_steps_each']==16 and compared['automatic_winner'] is None
    assert compared['primary_expanded_minus_replay_confirmation']['n']==8
    assert compared['paired_exposure']==plan['draw_audit']
    targets=study.result(root,'targets',plan)
    assert targets['teacher_frozen'] and targets['codec_frozen']
    sample=next(iter(targets['targets'].values()))
    target=read(sample['manifest'])
    fine=torch.load(target['tensor']['manifest'],weights_only=True)['fine']
    assert fine.shape[0]==target['positions'] and not fine.requires_grad
    completed=study.result(root,'replay',plan)
    assert completed['selection']=='fixed endpoint'
    assert read(root/'recovery-replay.json')['retired_after_success']
    resumed=parent.parent/'scale-interrupted'
    study.make_plan(basis,resumed,policy)
    resumed_plan=study.load_plan(resumed)[1]
    for name in ('qa','targets','initial'):
        assert study.execute_job(resumed,name)==0
    assert (read(study.result(root,'initial',plan)['evaluation']['manifest'])['weights_sha256']
        ==read(study.result(resumed,'initial',resumed_plan)['evaluation']['manifest'])['weights_sha256'])
    original_step=TiledAdamW.step
    count=0
    def interrupt_after_update(self,*args,**kwargs):
        nonlocal count
        result=original_step(self,*args,**kwargs)
        count+=1
        if count==6:
            raise RuntimeError('injected post-update interruption')
        return result
    with monkeypatch.context() as context:
        context.setattr(TiledAdamW,'step',interrupt_after_update)
        assert study.execute_job(resumed,'replay')==2
    sidecar=read(resumed/'recovery-replay.json')
    assert sidecar['step']==4
    recovery=CheckpointReader(sidecar['checkpoint']['manifest'])
    saved_state=recovery.materialize(recovery.field('training'))
    assert saved_state['step']==4 and saved_state['scheduler']['completed_updates']==4
    failed_manifest=Path(sidecar['checkpoint']['manifest'])
    failed_files={p:digest(failed_manifest.parent/p) for p in recovery.manifest['files']}
    assert study.execute_job(resumed,'replay')==0
    restored=study.result(resumed,'replay',resumed_plan)
    assert_tree_equal(export_state(completed['export']),export_state(restored['export']))
    for name,sha in failed_files.items():
        assert digest(failed_manifest.parent/name)==sha
    assert study.execute_job(resumed,'replay')==0
    attempts=list((resumed/'attempts/replay').iterdir())
    assert len(attempts)==2
    metrics=[read_line for attempt in attempts for read_line in (
        json.loads(line) for line in (attempt/'metrics.jsonl').read_text().splitlines())]
    assert all(len(m['gate_gradients'])==32 and all(math.isfinite(x) for x in m['gate_gradients']) for m in metrics)
    assert all(m['commit_tokens']==8 and m['native_views']==8 for m in metrics)
    assert restored['supervised_positions']==completed['supervised_positions']==plan['draw_audit']['supervised_positions']
    assert reference(failed_manifest)==sidecar['checkpoint']
    publication_root=parent.parent/'scale-publication-failure'
    study.make_plan(basis,publication_root,policy)
    publication_plan=study.load_plan(publication_root)[1]
    finish=study.diagnostic.Run.finish
    def fail_after_publication(self,status,value,plan_path):
        if self.name=='qa':
            return finish(self,'failed',dict(error='injected closure failure'),plan_path)
        return finish(self,status,value,plan_path)
    with monkeypatch.context() as context:
        context.setattr(study.diagnostic.Run,'finish',fail_after_publication)
        assert study.execute_job(publication_root,'qa')==2
    assert (publication_root/'results-qa.json').exists()
    assert study.result(publication_root,'qa',publication_plan) is None
    with pytest.raises(ValueError,match='earlier sealed'):
        study.execute_job(publication_root,'targets')
    assert study.execute_job(publication_root,'qa')==0
    assert study.result(publication_root,'qa',publication_plan)
