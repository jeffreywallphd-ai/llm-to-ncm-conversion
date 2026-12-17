"""Actual tiny tensors, cache/position parity and strictly read-only observers."""

import pytest
import torch

from test_commitment import native as _native, constant_head
from ncm_lab.block8 import commitment_inference as inference
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.transfer_evaluation import ar_generate, ar_reference
from ncm_lab.runtime.budget import BudgetStop

native = _native


@pytest.mark.parametrize('width', [1, 8])
def test_observation_cannot_change_generation_and_counts_actual_traversals(native, width):
    handle, calls = constant_head(native, eos_position=0 if width == 1 else 4, eos_call=3 if width == 1 else 1)
    charges, reserved = [], []
    before = parameter_stamp(native)
    try:
        with inference.backbone_calls(native, lambda n: reserved.append(n)) as counted:
            first, views, mismatch = inference.traced_native(native, [1, 4], [8] * 10 + [2],
                16, [2], [], 32, lambda **v: charges.append(v), width)
        calls.clear()
        changed, _, _ = inference.traced_native(native, [1, 4], [9, 2],
            16, [2], [], 32, lambda **v: None, width)
        calls.clear()
        plain = generate_committing(native, [1, 4], dict(max_new_tokens=16, max_blocks=16 // width),
            [2], commit_tokens=width, max_context_tokens=32)
    finally:
        handle.remove()
    assert first == changed == plain
    assert counted['calls'] == len(reserved) == first['backbone_calls'] == 1 + 2 * first['blocks']
    assert sum(v['steps'] for v in charges) == counted['calls']
    assert [v['start'] for v in views] == list(range(0, width * len(views), width))
    assert len(views) == first['blocks'] and all(len(v['predictions']) == 8 for v in views)
    assert all(v['prefix_matches_reference'] for v in views)
    assert sum(v['committed_reference_positions'] for v in views) == len(first['token_ids'])
    assert mismatch['first_reference_token_deviation'] == len(first['token_ids']) - 1
    assert parameter_stamp(native) == before and all(p.grad is None and not p.requires_grad for p in native.parameters())


def test_reference_after_divergence_is_labelled_mismatch_probe(native):
    handle, _ = constant_head(native)
    try:
        _, views, _ = inference.traced_native(native, [1, 4], [9] * 11 + [2],
            16, [2], [], 32, lambda **v: None, 1)
    finally:
        handle.remove()
    assert views[0]['prefix_matches_reference'] and not views[0]['post_divergence_reference_ce_is_mismatch_probe']
    assert all(not v['prefix_matches_reference'] and v['post_divergence_reference_ce_is_mismatch_probe'] for v in views[1:])
    assert [v['valid_positions'] for v in views] == [min(8, max(0, 12 - i)) for i in range(16)]


@pytest.mark.parametrize('prefix', [[], [8] * 8])
def test_native_cached_uncached_geometry_and_float32_parity(native, prefix):
    charges = []
    with inference.backbone_calls(native) as observed:
        measured = inference.native_parity(native, [1, 4, 5], prefix,
            lambda **v: charges.append(v), absolute=2e-5, relative=2e-5)
    assert measured['passed'] and measured['outside_tolerance_fraction'] == 0
    assert measured['argmax_disagreements'] == 0 and measured['hierarchy_updates_per_proposal'] == 32
    assert measured['cache_positions'] == 3 + len(prefix)
    assert measured['final_query_positions'] == [list(range(3 + len(prefix), 11 + len(prefix)))] * 2
    assert observed['calls'] == len(charges) == 3 + bool(prefix)


@pytest.mark.parametrize('prefix', [[], [8] * 8])
def test_adapted_causal_incremental_cache_parity_and_no_hierarchy(native, prefix):
    before = parameter_stamp(native)
    updates = []
    native.diagnostic_observer = lambda *args: updates.append(args)
    with inference.backbone_calls(native.backbone) as observed:
        result = inference.causal_parity(native.backbone, [1, 4, 5], prefix,
            lambda **v: None, absolute=2e-5, relative=2e-5)
    assert result['passed'] and observed['calls'] == 2 + bool(prefix)
    assert result['cache_positions'] == 3 + len(prefix) and result['backbone_layers'] == 36
    assert result['cache_difference']['maximum_absolute_error'] < 2e-5
    assert updates == [] and parameter_stamp(native) == before


def test_actual_backbone_budget_refuses_before_layer_execution(native):
    executed = []
    def reserve(n):
        assert n == 1
        raise BudgetStop('backbone call cap')
    hook = native.backbone.model.layers[0].register_forward_hook(lambda *args: executed.append(True))
    try:
        with inference.backbone_calls(native, reserve), torch.inference_mode():
            with pytest.raises(BudgetStop, match='backbone call cap'):
                native(torch.tensor([[1, 4]]), torch.ones((1, 2), dtype=torch.bool))
    finally:
        hook.remove()
    assert executed == []


def test_parity_gate_rejects_numeric_or_argmax_errors_and_nonfinite():
    full = torch.tensor([[1.0, 0.99, -1.0]])
    swapped = torch.tensor([[0.99, 1.0, -1.0]])
    measured = inference.parity(swapped, full)
    assert measured['outside_tolerance_fraction'] == 0 and measured['argmax_disagreements'] == 1
    assert not measured['passed']
    measured = inference.parity(full + 1, full)
    assert measured['outside_tolerance_fraction'] > 0 and not measured['passed']
    with pytest.raises(ValueError, match='finite'):
        inference.parity(full * float('nan'), full)


def test_causal_reference_alignment_true_tail_and_reference_free_rollout(native, monkeypatch):
    prompt, answer, seen = [1, 4, 5], [8] * 10 + [2], []
    original = native.backbone.model.forward
    def forward(*args, **kwargs):
        seen.append(kwargs['input_ids'].tolist()[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(native.backbone.model, 'forward', forward)
    with torch.inference_mode():
        result = ar_reference(native.backbone, prompt, answer, [], lambda **v: None)
        assert seen == [prompt + answer[:-1]]
        states = original(input_ids=torch.tensor([prompt + answer[:-1]]), use_cache=False).last_hidden_state
        logits = native.backbone.lm_head(states[0, len(prompt) - 1:])
        ce = -logits.float().log_softmax(-1)[torch.arange(len(answer)), torch.tensor(answer)]
        assert torch.allclose(torch.tensor([v for block in result for v in block['token_ce']]), ce, atol=1e-6)
        assert [block['valid_positions'] for block in result] == [8, 3]
        assert sum(len(block['correct']) for block in result) == len(answer)
        seen.clear()
        generated = ar_generate(native.backbone, prompt, 16, [2], [], 32, lambda **v: None)
    assert seen[0] == prompt
    assert all(ids == [generated['token_ids'][i - 1]] for i, ids in enumerate(seen[1:], 1))
    assert all(p.grad is None and not p.requires_grad for p in native.parameters())


def test_training_model_is_rejected(native):
    native.train()
    with pytest.raises(ValueError, match='frozen'):
        inference.traced_native(native, [1, 4], [8, 2], 8, [2], [], 32, lambda **v: None, 8)
