"""Full-context inference for the separate coverage pilot; no KV-cache path.

Both arms use the prompt-only native forward also used by their training loss.
This is an explicit precision/execution choice, not a relaxation of the earlier
failed BF16 cached/full-context numerical gate or a speed claim.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.block8.commitment import _token_ids
from ncm_lab.block8.config import Decoding

POLICY = 'native_and_causal_uncached_math_sdpa_v1'


def checked_inputs(model, prompt, eos, suppressed, cap, context_cap, extra=0):
    backbone = model.backbone if hasattr(model, 'backbone') else model
    vocab = backbone.config.vocab_size
    _token_ids(prompt, vocab, nonempty=True)
    _token_ids(eos, vocab, nonempty=True)
    _token_ids(suppressed, vocab)
    if (type(context_cap) is not int or context_cap < 1 or type(cap) is not int or not 1 <= cap <= 1024
            or len(prompt)+cap+extra > context_cap):
        raise ValueError('finite full-canvas context headroom required')
    return vocab, sorted(set(suppressed)-set(eos))


def selected_tokens(logits, vocab, blocked, count):
    if logits.shape != (1,count,vocab) or not bool(logits.isfinite().all()):
        raise ValueError('finite complete vocabulary logits required')
    logits = logits.float()
    if blocked:
        logits[...,blocked] = -torch.inf
    return logits.argmax(-1)[0].tolist()


@torch.inference_mode()
def generate_committing(model, prompt_ids, decoding, eos_ids, *, commit_tokens,
                        max_context_tokens, suppressed_ids=(), charge=None):
    policy = Decoding(**decoding)
    if (type(commit_tokens) is not int or commit_tokens not in (1,8)
            or model.architecture.canvas != 8 or len(model.architecture.resolutions) != 32):
        raise ValueError('physical8/all32 and commitment1 or8 required')
    vocab, blocked = checked_inputs(model,prompt_ids,eos_ids,suppressed_ids,
        policy.max_new_tokens,max_context_tokens,8-commit_tokens)
    model.eval()
    device = next(model.parameters()).device
    answer, calls, processed = [],0,0
    reason = 'output_token_cap'
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(min(policy.max_blocks,policy.max_new_tokens//commit_tokens)):
            context = torch.tensor([list(prompt_ids)+answer],device=device,dtype=torch.long)
            visible = context.shape[1]+8
            if charge:
                charge(source=visible,answer=8,canvas=8,steps=1)
            output = model(context,torch.ones_like(context,dtype=torch.bool))
            if output.answer_states.shape[:2] != (1,8) or len(output.trace) != model.architecture.blocks:
                raise ValueError('all native prediction slots and backbone layers required')
            logits = model.backbone.lm_head(output.answer_states)
            tokens = selected_tokens(logits,vocab,blocked,8)[:commit_tokens]
            if any(t in eos_ids for t in tokens):
                tokens = tokens[:next(i for i,t in enumerate(tokens) if t in eos_ids)+1]
                reason = 'eos'
            answer.extend(tokens)
            calls += 1
            processed += visible
            if reason == 'eos':
                break
        else:
            if calls*commit_tokens < policy.max_new_tokens:
                reason = 'block_cap'
    return dict(token_ids=answer,stop_reason=reason,eos_genuine=reason=='eos',censored=reason!='eos',
        blocks=calls,backbone_calls=calls,processed_input_positions=processed,
        hierarchy_updates=32*calls,architecture=model.architecture.to_dict(),
        commit_tokens=commit_tokens,physical_canvas=8,cache_used=False,
        discarded_prediction_positions=8*calls-len(answer),verification_or_repair=False,
        generation_policy=POLICY)


@torch.inference_mode()
def causal_generate(model,prompt_ids,cap,eos_ids,suppressed_ids,max_context_tokens,charge):
    vocab, blocked = checked_inputs(model,prompt_ids,eos_ids,suppressed_ids,cap,max_context_tokens)
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('frozen causal control required')
    model.eval()
    device = next(model.parameters()).device
    answer, processed = [],0
    reason = 'output_token_cap'
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(cap):
            context = torch.tensor([list(prompt_ids)+answer],device=device,dtype=torch.long)
            charge(source=context.shape[1],answer=1,canvas=0,steps=1)
            states = model.model(input_ids=context,attention_mask=torch.ones_like(context,dtype=torch.bool),use_cache=False)
            token = selected_tokens(model.lm_head(states.last_hidden_state[:,-1:]),vocab,blocked,1)[0]
            answer.append(token)
            processed += context.shape[1]
            if token in eos_ids:
                reason = 'eos'
                break
    return dict(token_ids=answer,stop_reason=reason,eos_genuine=reason=='eos',censored=reason!='eos',
        blocks=len(answer),backbone_calls=len(answer),processed_input_positions=processed,
        hierarchy_updates=0,cache_used=False,verification_or_repair=False,generation_policy=POLICY)
