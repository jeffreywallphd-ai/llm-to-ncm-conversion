"""Diagnostic commit widths with the unchanged eight-slot native hierarchy."""

import torch

from ncm_lab.block8 import model as block8_model
from ncm_lab.block8.config import Decoding


def _token_ids(values, vocab, *, nonempty=False):
    if (not isinstance(values, (list, tuple)) or (nonempty and not values)
            or any(type(token) is not int or not 0 <= token < vocab for token in values)):
        raise ValueError("bounded integer token IDs required")


@torch.inference_mode()
def generate_committing(model, prompt_ids, decoding, eos_ids, *, commit_tokens,
                        max_context_tokens, suppressed_ids=(), charge=None):
    """Predict eight slots per proposal and commit a declared prediction prefix.

    ``max_blocks`` counts native proposals for either width. Width1 therefore
    needs ``max_blocks=max_new_tokens`` to reach the full emitted-token cap.
    Discarded slots, including any EOS there, never affect committed text.
    """
    if type(commit_tokens) is not int or commit_tokens not in {1, 2, 4, 8}:
        raise ValueError("commit_tokens must be1,2,4 or8")
    if commit_tokens == 8:
        # Preserve every legacy result field, validation rule, and work charge.
        return block8_model.generate(model, prompt_ids, decoding, eos_ids,
            max_context_tokens=max_context_tokens, suppressed_ids=suppressed_ids, charge=charge)

    policy = Decoding(**decoding)
    if policy.max_new_tokens > 1024:
        raise ValueError("width1 emitted-token cap must not exceed1024")
    if (type(max_context_tokens) is not int or max_context_tokens < 1
            or model.architecture.canvas != 8 or len(model.architecture.resolutions) != 32):
        raise ValueError("width1 requires a bounded eight-slot/all32-update context")
    vocab = model.backbone.config.vocab_size
    _token_ids(prompt_ids, vocab, nonempty=True)
    _token_ids(eos_ids, vocab, nonempty=True)
    _token_ids(suppressed_ids, vocab)
    if len(prompt_ids) + policy.max_new_tokens + 8 - commit_tokens > max_context_tokens:
        raise ValueError("width1 requires seven extra positions for the full final prediction canvas" if commit_tokens == 1
                         else "commitment requires full final eight-slot canvas headroom")

    model.eval()
    device = next(model.parameters()).device
    context = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    calls, query_positions, layer_positions, attended = 0, 0, 0, 0

    def work(inputs, visible, active, actual_layer_positions=None):
        nonlocal calls, query_positions, layer_positions, attended
        if charge:
            charge(source=visible, canvas=active, answer=active, steps=1)
        calls += 1
        query_positions += inputs
        layer_positions += (actual_layer_positions if actual_layer_positions is not None
                            else inputs * model.architecture.blocks)
        attended += visible

    native_layer_positions = sum(
        [model.architecture.initial_queries] * model.architecture.early_blocks
        + [model.architecture.resolutions[max(0, 2 * i - 1)] if i
           else model.architecture.initial_queries for i in range(model.architecture.hierarchy_blocks)]
        + [8] * model.architecture.late_blocks
    )
    blocked = sorted(set(suppressed_ids) - set(eos_ids))
    work(len(prompt_ids), len(prompt_ids), 0)
    cache = block8_model.prefill(model, context)
    answer, blocks, reason = [], 0, "output_token_cap"
    for _ in range(min(policy.max_blocks, policy.max_new_tokens // commit_tokens)):
        work(8, context.shape[1] + 8, 8, native_layer_positions)
        output = model.forward_cached_context(context, torch.ones_like(context, dtype=torch.bool), cache)
        if output.answer_states.shape[:2] != (1, 8):
            raise ValueError("commitment diagnostic requires all eight native prediction slots")
        logits = model.backbone.lm_head(output.answer_states).float()
        if logits.shape != (1, 8, vocab):
            raise ValueError("complete eight-slot native vocabulary logits required")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("nonfinite hierarchical generation logits")
        if blocked:
            logits[..., blocked] = -torch.inf
        # All eight predictions are evaluated; discarded-slot EOS is irrelevant.
        tokens = logits.argmax(-1)[0, :commit_tokens].tolist()
        if any(token in eos_ids for token in tokens):
            tokens = tokens[:next(i for i, token in enumerate(tokens) if token in eos_ids) + 1]
            reason = "eos"
        answer.extend(tokens)
        blocks += 1
        committed = torch.tensor([tokens], device=device, dtype=torch.long)
        work(len(tokens), context.shape[1] + len(tokens), 0)
        cache = block8_model.prefill(model, committed, cache)
        context = torch.cat((context, committed), 1)
        if reason == "eos":
            break
    else:
        if blocks * commit_tokens < policy.max_new_tokens:
            reason = "block_cap"
    return dict(
        token_ids=answer, stop_reason=reason, eos_genuine=reason == "eos", censored=reason != "eos",
        blocks=blocks, backbone_calls=calls, processed_input_positions=query_positions,
        actual_backbone_query_positions=layer_positions, attended_context_positions=attended,
        hierarchy_updates=blocks * len(model.architecture.resolutions), cache_positions=cache.get_seq_length(),
        architecture=model.architecture.to_dict(), verification_or_repair=False,
        commit_tokens=commit_tokens, discarded_prediction_positions=8 * blocks - len(answer),
        generation_policy=("full_eight_slot_native_hierarchy_then_single_token_commit_diagnostic_v1" if commit_tokens == 1
                           else "full_eight_slot_native_hierarchy_then_prefix_commit_diagnostic_v1"),
    )
