"""Actual full-context tensors, all32 updates, true EOS and pre-work refusal."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from test_commitment import native as _native, constant_head
from ncm_lab.block8 import coverage_scaling_inference as inference
from ncm_lab.block8.commitment_inference import backbone_calls
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.transfer_evaluation import hierarchy
from ncm_lab.runtime.budget import BudgetStop

native = _native


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('width',[1,8])
def test_uncached_actual_tensors_positions_full_hierarchy_and_eos(native,dtype,width):
    native.to(dtype=dtype)
    before = parameter_stamp(native)
    handle,_ = constant_head(native,eos_position=0 if width==1 else 5,eos_call=3 if width==1 else 1)
    positions, charges = [],[]
    hook = native.backbone.model.layers[-1].register_forward_pre_hook(
        lambda _m,a,k:positions.append((k['position_ids'][0,-8:].tolist(),list(k['attention_mask'].shape))),with_kwargs=True)
    try:
        with hierarchy(native) as seen, backbone_calls(native) as calls:
            value = inference.generate_committing(native,[1,4],dict(max_new_tokens=16,max_blocks=16//width),[2],
                commit_tokens=width,max_context_tokens=32,charge=lambda **kw:charges.append(kw))
    finally:
        hook.remove()
        handle.remove()
    assert value['token_ids'] == ([8,8,2] if width==1 else [8]*5+[2])
    assert value['eos_genuine'] and not value['censored'] and not value['cache_used']
    assert value['backbone_calls'] == value['blocks'] == calls['calls'] == len(charges)
    assert seen == list(enumerate(native.architecture.resolutions))*value['blocks']
    assert value['hierarchy_updates'] == 32*value['blocks']
    for i,(ids,mask) in enumerate(positions):
        length = 2+i*width
        assert ids == list(range(length,length+8))
        assert mask == [1,1,length+8,length+8]
        assert charges[i] == dict(source=length+8,answer=8,canvas=8,steps=1)
    assert parameter_stamp(native) == before
    assert all(p.grad is None and not p.requires_grad for p in native.parameters())


def test_uncached_matches_direct_native_proposals_and_restores_attention_flags(native):
    flags = [torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        ids = torch.tensor([[1,4]])
        expected = native.backbone.lm_head(native(ids,torch.ones_like(ids,dtype=torch.bool)).answer_states).float().argmax(-1)[0].tolist()
    value = inference.generate_committing(native,[1,4],dict(max_new_tokens=8,max_blocks=1),[2],
        commit_tokens=8,max_context_tokens=16)
    if 2 in expected:
        expected = expected[:expected.index(2)+1]
    assert value['token_ids'] == expected
    assert flags == [torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled()]


def test_uncached_discarded_eos_does_not_stop_and_suppression_preserves_real_eos(native):
    handle,_ = constant_head(native,eos_position=7,eos_call=1)
    try:
        value = inference.generate_committing(native,[1,4],dict(max_new_tokens=8,max_blocks=8),[2],
            commit_tokens=1,max_context_tokens=17,suppressed_ids=[8,2])
    finally:
        handle.remove()
    assert value['token_ids'] == [9]*8 and not value['eos_genuine']
    assert value['stop_reason']=='output_token_cap' and value['backbone_calls']==8
    with pytest.raises(ValueError,match='headroom'):
        inference.generate_committing(native,[1,4],dict(max_new_tokens=8,max_blocks=8),[2],
            commit_tokens=1,max_context_tokens=16)


def test_uncached_budget_refusal_precedes_actual_backbone_work(native):
    executed = []
    handle = native.backbone.model.layers[0].register_forward_hook(lambda *a:executed.append(True))
    def refuse(**kw):
        raise BudgetStop('finite work exhausted')
    try:
        with pytest.raises(BudgetStop):
            inference.generate_committing(native,[1,4],dict(max_new_tokens=8,max_blocks=1),[2],
                commit_tokens=8,max_context_tokens=16,charge=refuse)
    finally:
        handle.remove()
    assert not executed


def test_causal_control_rebuilds_prefix_without_hierarchy_or_cache(native):
    def head(_m,_a,output):
        logits = torch.full_like(output,-10)
        logits[...,2] = 10
        return logits
    handle = native.backbone.lm_head.register_forward_hook(head)
    charges=[]
    try:
        with hierarchy(native) as seen,backbone_calls(native.backbone) as calls:
            value=inference.causal_generate(native.backbone,[1,4],8,[2],[2],16,lambda **kw:charges.append(kw))
    finally:
        handle.remove()
    assert value['token_ids']==[2] and value['eos_genuine'] and not value['cache_used']
    assert calls['calls']==value['backbone_calls']==1 and not seen
    assert charges==[dict(source=2,answer=1,canvas=0,steps=1)]
