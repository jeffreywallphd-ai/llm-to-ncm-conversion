"""Read-only rollout observations and cache/position gates for four-mode diagnosis."""

from contextlib import contextmanager
from types import SimpleNamespace

import torch

from ncm_lab.block8 import model as native
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.inference_experiment import compare_logits, cache_difference
from ncm_lab.block8.transfer_evaluation import hierarchy, logits_measure

MODES = ('native8', 'native1', 'adapted_ar', 'original_ar')


def require_frozen(model):
    if torch.is_grad_enabled() or model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('diagnostics require frozen parameters and inference mode')


@contextmanager
def backbone_calls(model, reserve=lambda count: None):
    """Observe actual traversals, including native manual layer iteration.

    A hook on the outer causal model misses native traversals. The first decoder
    layer executes once in each complete traversal in both generation paths.
    """
    backbone = model.backbone if hasattr(model, 'backbone') else model
    observed = dict(calls=0, first_layer_query_positions=0)

    def before(_layer, args, kwargs):
        reserve(1)  # Refuse work before executing the layer.
        hidden = args[0] if args else kwargs['hidden_states']
        observed['calls'] += 1
        observed['first_layer_query_positions'] += hidden.shape[0] * hidden.shape[1]

    hook = backbone.model.layers[0].register_forward_pre_hook(before, with_kwargs=True)
    try:
        yield observed
    finally:
        hook.remove()


def deviation(tokens, reference, width):
    mismatch = next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b), None)
    if mismatch is None and len(tokens) != len(reference):
        mismatch = min(len(tokens), len(reference))
    return dict(first_reference_token_deviation=mismatch,
        first_reference_block_deviation=mismatch // width if mismatch is not None else None,
        definition='Zero-based lexical reference mismatch; alternative valid answers may differ.')


@torch.inference_mode()
def traced_native(model, prompt, reference, cap, eos, suppressed, context_cap, charge, width):
    require_frozen(model)
    if type(width) is not int or width not in (1, 8):
        raise ValueError('registered commitment width1 or8 required')
    views = []

    def observe(_module, _inputs, output):
        if output.shape != (1, 8, model.backbone.config.vocab_size):
            raise ValueError('physical eight-slot vocabulary projection required')
        start = len(views) * width
        views.append(dict(start=start, **logits_measure(output[0], reference[start:start + 8], suppressed)))
        return None

    hook = model.backbone.lm_head.register_forward_hook(observe)
    try:
        with hierarchy(model) as seen:
            generation = generate_committing(model, prompt,
                dict(max_new_tokens=cap, max_blocks=cap // width), eos, commit_tokens=width,
                max_context_tokens=context_cap, suppressed_ids=suppressed, charge=charge)
    finally:
        hook.remove()
    if seen != list(enumerate(model.architecture.resolutions)) * generation['blocks'] or len(views) != generation['blocks']:
        raise ValueError('every proposal must execute all32 hierarchy updates')
    tokens = generation['token_ids']
    for view in views:
        start = view['start']
        view['prefix_matches_reference'] = tokens[:start] == reference[:start]
        view['committed_reference_positions'] = min(width, view['valid_positions'], len(tokens) - start)
        view['post_divergence_reference_ce_is_mismatch_probe'] = not view['prefix_matches_reference']
    return generation, views, deviation(tokens, reference, width)


def parity(logits, rebuilt, absolute=.08, relative=.02):
    if (logits.shape != rebuilt.shape or logits.ndim != 2
            or not bool(logits.isfinite().all()) or not bool(rebuilt.isfinite().all())):
        raise ValueError('finite equal-shape parity logits required')
    policy = SimpleNamespace(parity_absolute_tolerance=absolute, parity_relative_tolerance=relative)
    measured = compare_logits(logits, rebuilt, policy)
    return dict(**measured, passed=measured['outside_tolerance_fraction'] == 0
        and measured['argmax_disagreements'] == 0, absolute_tolerance=absolute, relative_tolerance=relative)


@torch.inference_mode()
def native_parity(model, prompt, earlier_tokens, charge, absolute=.08, relative=.02):
    require_frozen(model)
    device = next(model.parameters()).device
    context = prompt + earlier_tokens
    ids = torch.tensor([context], device=device)
    charge(source=len(prompt), steps=1)
    cache = native.prefill(model, torch.tensor([prompt], device=device))
    if earlier_tokens:
        charge(source=len(context), steps=1)
        cache = native.prefill(model, torch.tensor([earlier_tokens], device=device), cache)
    if cache.get_seq_length() != len(context):
        raise ValueError('native parity causal prefix length changed')
    positions, masks = [], []

    def last(_layer, args, kwargs):
        positions.append(kwargs['position_ids'][0, -8:].tolist())
        masks.append(list(kwargs['attention_mask'].shape))

    hook = model.backbone.model.layers[-1].register_forward_pre_hook(last, with_kwargs=True)
    try:
        with hierarchy(model) as seen:
            charge(source=len(context) + 8, answer=8, canvas=8, steps=1)
            cached = model.forward_cached_context(ids, torch.ones_like(ids, dtype=torch.bool), cache, return_aux=True)
            charge(source=len(context) + 8, answer=8, canvas=8, steps=1)
            rebuilt = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
    finally:
        hook.remove()
    expected_positions = list(range(len(context), len(context) + 8))
    if (cache.get_seq_length() != len(context) or seen != list(enumerate(model.architecture.resolutions)) * 2
            or positions != [expected_positions, expected_positions]
            or masks != [[1, 1, 8, len(context) + 8], [1, 1, len(context) + 8, len(context) + 8]]
            or any(o.answer_states.shape[:2] != (1, 8) or len(o.trace) != 36
                   or len(o.cumulative_codes) != 16 for o in (cached, rebuilt))):
        raise ValueError('native cache/mask/position/32-update geometry changed')
    compared = parity(model.backbone.lm_head(cached.answer_states)[0],
        model.backbone.lm_head(rebuilt.answer_states)[0], absolute, relative)
    return dict(kind='native_cached_vs_uncached', prefix_tokens=len(context), earlier_tokens=len(earlier_tokens),
        final_query_positions=positions, final_attention_mask_shapes=masks, cache_positions=cache.get_seq_length(),
        physical_canvas=8, hierarchy_updates_per_proposal=32, backbone_layers=36, **compared)


@torch.inference_mode()
def causal_parity(model, prompt, earlier_tokens, charge, absolute=.08, relative=.02):
    require_frozen(model)
    device = next(model.parameters()).device
    context = prompt + earlier_tokens

    def forward(tokens, cache, visible):
        charge(source=visible, steps=1)
        return model.model(input_ids=torch.tensor([tokens], device=device), past_key_values=cache,
            attention_mask=torch.ones((1, visible), device=device, dtype=torch.bool), use_cache=True)

    incremental = forward(prompt, None, len(prompt))
    if earlier_tokens:
        incremental = forward(earlier_tokens, incremental.past_key_values, len(context))
    rebuilt = forward(context, None, len(context))
    if (incremental.past_key_values.get_seq_length() != len(context)
            or rebuilt.past_key_values.get_seq_length() != len(context)
            or len(incremental.past_key_values.layers) != 36 or len(rebuilt.past_key_values.layers) != 36):
        raise ValueError('causal cache geometry changed')
    for cache in (incremental.past_key_values, rebuilt.past_key_values):
        if any(not bool(t.isfinite().all()) for layer in cache.layers for t in (layer.keys, layer.values)):
            raise ValueError('nonfinite causal cache')
    compared = parity(model.lm_head(incremental.last_hidden_state[:, -1]),
        model.lm_head(rebuilt.last_hidden_state[:, -1]), absolute, relative)
    return dict(kind='causal_incremental_vs_rebuilt', prefix_tokens=len(context), earlier_tokens=len(earlier_tokens),
        cache_positions=len(context), cache_difference=cache_difference(incremental.past_key_values,
            rebuilt.past_key_values), backbone_layers=36, **compared)
