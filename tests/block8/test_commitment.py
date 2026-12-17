"""Tiny CPU software checks; these fixtures cannot establish research quality."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8 import commitment
from ncm_lab.block8 import model as block8_model
from ncm_lab.config.architecture import tiny_architecture
from ncm_lab.embedded.model import EmbeddedGenerator
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.teacher.model import load_original
from ncm_lab.validation.fixtures import model_spec


@pytest.fixture
def native():
    spec = model_spec()
    spec["config"].update(hidden_size=8, intermediate_size=16, num_attention_heads=1, head_dim=8)
    return EmbeddedGenerator(load_original(spec, frozen=False),
        tiny_architecture(8, activation_checkpointing=False)).requires_grad_(False).eval()


def run(model, *, cap=8, blocks=8, prompt=(1, 4, 5), context=None, **kwargs):
    return commitment.generate_committing(model, prompt,
        dict(max_new_tokens=cap, max_blocks=blocks, max_evaluation_examples=1), [2],
        commit_tokens=1, max_context_tokens=context if context is not None else len(prompt) + cap + 7,
        **kwargs)


def constant_head(model, *, eos_position=None, eos_call=1):
    calls = []

    def hook(module, args, output):
        assert output.shape == (1, 8, model.backbone.config.vocab_size)
        assert not torch.is_grad_enabled() and not model.training
        calls.append(output.shape)
        logits = torch.full_like(output, -100)
        logits[..., 8] = 10
        logits[..., 9] = 9
        if eos_position is not None and len(calls) == eos_call:
            logits[:, eos_position, 2] = 100
        return logits

    return model.backbone.lm_head.register_forward_hook(hook), calls


def test_eight_delegates_arguments_and_return_object_unchanged(monkeypatch):
    sentinel = defaultdict(list, token_ids=[8, 2], legacy_field="preserve")
    model, charge = object(), object()
    prompt, eos = [1, 4], [2]
    decoding = defaultdict(int, max_new_tokens=16, max_blocks=2)
    suppressed = (3, 7)
    captured = []

    def legacy(*args, **kwargs):
        captured.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(block8_model, "generate", legacy)
    result = commitment.generate_committing(model, prompt, decoding, eos, commit_tokens=8,
        max_context_tokens=32, suppressed_ids=suppressed, charge=charge)
    assert result is sentinel
    assert all(a is b for a, b in zip(captured[0][0], (model, prompt, decoding, eos), strict=True))
    assert captured[0][1] == dict(max_context_tokens=32, suppressed_ids=suppressed, charge=charge)


def test_eight_matches_real_legacy_tokens_eos_fields_and_charges(native):
    hook, calls = constant_head(native, eos_position=5)
    legacy_charges, delegated_charges = [], []
    decode = dict(max_new_tokens=16, max_blocks=2)
    try:
        old = block8_model.generate(native, [1, 4], decode, [2], max_context_tokens=32,
                                   charge=lambda **value: legacy_charges.append(value))
        calls.clear()
        new = commitment.generate_committing(native, [1, 4], decode, [2], commit_tokens=8,
            max_context_tokens=32, charge=lambda **value: delegated_charges.append(value))
    finally:
        hook.remove()
    assert new == old and new["token_ids"] == [8] * 5 + [2]
    assert delegated_charges == legacy_charges
    assert "commit_tokens" not in new and "discarded_prediction_positions" not in new


def test_one_uses_all_eight_slots_all_32_updates_and_only_committed_cache(native, monkeypatch):
    before = {name: p.detach().clone() for name, p in native.named_parameters()}
    updates, contexts, native_positions, traces, physical_queries = [], [], [], [], []
    original = native.forward_cached_context
    in_native = [False]

    def observed(ids, mask, cache):
        assert cache.get_seq_length() == ids.shape[1] and bool(mask.all())
        contexts.append(ids.tolist()[0])
        in_native[0] = True
        try:
            output = original(ids, mask, cache)
        finally:
            in_native[0] = False
        assert cache.get_seq_length() == ids.shape[1]
        assert output.answer_states.shape == (1, 8, 8)
        traces.append(output.trace)
        return output

    def query_shape(module, args, kwargs):
        physical_queries.append(args[0].shape[1])

    def last_positions(module, args, kwargs):
        if in_native[0]:
            native_positions.append(kwargs["position_ids"].tolist()[0])

    monkeypatch.setattr(native, "forward_cached_context", observed)
    native.diagnostic_observer = lambda level, slots, *_: updates.append((level, slots))
    handles = [layer.register_forward_pre_hook(query_shape, with_kwargs=True)
               for layer in native.backbone.model.layers]
    handles.append(native.backbone.model.layers[-1].register_forward_pre_hook(last_positions, with_kwargs=True))
    hook, head_calls = constant_head(native)
    charges = []
    try:
        result = run(native, charge=lambda **value: charges.append(value))
    finally:
        hook.remove()
        for handle in handles:
            handle.remove()
        native.diagnostic_observer = None
    assert contexts == [[1, 4, 5] + [8] * i for i in range(8)]
    assert native_positions == [list(range(3 + i, 3 + i + 8)) for i in range(8)]
    assert native_positions[-1][-1] == 17  # Exactly the P+cap+7 context boundary minus1.
    assert updates == [(i, slots) for i, slots in enumerate(native.architecture.resolutions)] * 8
    assert len(head_calls) == len(traces) == result["blocks"] == 8
    assert all(len(trace) == 36 and trace[-1]["answer_positions"] == 8 for trace in traces)
    assert result["actual_backbone_query_positions"] == sum(physical_queries)
    assert result["processed_input_positions"] == 3 + 8 * (8 + 1)
    expected = [dict(source=3, canvas=0, answer=0, steps=1)]
    for index in range(8):
        expected.extend([dict(source=3 + index + 8, canvas=8, answer=8, steps=1),
                         dict(source=3 + index + 1, canvas=0, answer=0, steps=1)])
    assert charges == expected
    assert result["attended_context_positions"] == sum(row["source"] for row in charges)
    assert result["token_ids"] == [8] * 8 and result["cache_positions"] == 11
    assert result["backbone_calls"] == 17 and result["hierarchy_updates"] == 256
    assert result["commit_tokens"] == 1 and result["discarded_prediction_positions"] == 56
    assert result["stop_reason"] == "output_token_cap" and result["censored"] and not result["eos_genuine"]
    assert result["verification_or_repair"] is False
    assert "diagnostic" in result["generation_policy"]
    assert all(not p.requires_grad and p.grad is None and torch.equal(p, before[name])
               for name, p in native.named_parameters())


@pytest.mark.parametrize("position", range(1, 8))
def test_discarded_eos_never_stops_or_enters_context(native, position):
    hook, _ = constant_head(native, eos_position=position)
    try:
        result = run(native, blocks=2)
    finally:
        hook.remove()
    assert result["token_ids"] == [8, 8]
    assert result["stop_reason"] == "block_cap" and not result["eos_genuine"]
    assert result["hierarchy_updates"] == 64 and result["discarded_prediction_positions"] == 14
    assert result["cache_positions"] == 5


@pytest.mark.parametrize("eos_call", [1, 2, 8])
def test_first_slot_eos_is_committed_even_at_token_cap(native, eos_call):
    hook, _ = constant_head(native, eos_position=0, eos_call=eos_call)
    try:
        result = run(native)
    finally:
        hook.remove()
    assert result["token_ids"] == [8] * (eos_call - 1) + [2]
    assert result["blocks"] == eos_call and result["cache_positions"] == 3 + eos_call
    assert result["eos_genuine"] and not result["censored"] and result["stop_reason"] == "eos"
    assert result["discarded_prediction_positions"] == 7 * eos_call


@pytest.mark.parametrize("cap", [0, -8, 1, 7, 9, 1025, 1032, True, 8.0])
def test_bad_caps_rejected_before_work(native, monkeypatch, cap):
    monkeypatch.setattr(block8_model, "prefill", lambda *a, **k: pytest.fail("invalid cap computed"))
    with pytest.raises(ValueError):
        run(native, cap=cap, context=2048)


@pytest.mark.parametrize("blocks", [0, -1, True])
def test_invalid_native_proposal_budgets(native, blocks):
    with pytest.raises(ValueError, match="finite integer allowance"):
        run(native, blocks=blocks)


def test_upper_cap_and_tail_headroom_and_native_block_cap(native, monkeypatch):
    with pytest.raises(ValueError, match="seven extra"):
        run(native, context=17, blocks=1)
    hook, _ = constant_head(native)
    try:
        result = run(native, cap=1024, blocks=1, context=3 + 1024 + 7)
    finally:
        hook.remove()
    assert result["token_ids"] == [8] and result["stop_reason"] == "block_cap"
    for context in (0, True, 18.0):
        with pytest.raises(ValueError, match="bounded"):
            run(native, context=context)
    for geometry in (SimpleNamespace(canvas=16, resolutions=range(32)),
                     SimpleNamespace(canvas=8, resolutions=range(16))):
        monkeypatch.setattr(native, "architecture", geometry)
        with pytest.raises(ValueError, match="eight-slot/all32"):
            run(native)


@pytest.mark.parametrize("field,value", [
    ("prompt", []), ("prompt", [-1]), ("prompt", [32]), ("prompt", [True]), ("prompt", [[1]]),
    ("eos", []), ("eos", [-1]), ("eos", [32]), ("eos", [True]),
    ("suppressed", [-1]), ("suppressed", [32]), ("suppressed", [False]),
])
def test_invalid_ids_rejected_before_any_model_work(native, monkeypatch, field, value):
    monkeypatch.setattr(block8_model, "prefill", lambda *a, **k: pytest.fail("invalid IDs computed"))
    arguments = dict(prompt=[1, 4, 5], eos=[2], suppressed=())
    arguments[field] = value
    with pytest.raises(ValueError, match="integer token IDs"):
        commitment.generate_committing(native, arguments["prompt"], dict(max_new_tokens=8, max_blocks=8),
            arguments["eos"], commit_tokens=1, max_context_tokens=32, suppressed_ids=arguments["suppressed"])


@pytest.mark.parametrize("width", [0, -1, 3, 5, True, 1.0])
def test_invalid_commit_widths(native, width):
    with pytest.raises(ValueError, match="commit_tokens"):
        commitment.generate_committing(native, [1, 4], dict(max_new_tokens=8, max_blocks=8), [2],
                                       commit_tokens=width, max_context_tokens=32)


def test_suppression_preserves_eos_override_and_scores_complete_head(native):
    hook, _ = constant_head(native)
    try:
        result = run(native, blocks=1, suppressed_ids=[8, 2])
        only_eos = run(native, suppressed_ids=list(range(32)))
    finally:
        hook.remove()
    assert result["token_ids"] == [9]
    assert only_eos["token_ids"] == [2] and only_eos["eos_genuine"]


@pytest.mark.parametrize("bad,position", [(float("nan"), 7), (float("inf"), 0), (-float("inf"), 5)])
def test_nonfinite_even_in_discarded_slots_stops_before_commit(native, bad, position):
    def nonfinite(module, args, output):
        output = output.clone()
        output[0, position, 4] = bad
        return output

    hook = native.backbone.lm_head.register_forward_hook(nonfinite)
    charges = []
    try:
        with pytest.raises(ValueError, match="nonfinite"):
            run(native, charge=lambda **value: charges.append(value))
    finally:
        hook.remove()
    assert len(charges) == 2  # Prefill and complete proposal; no causal commit.


@pytest.mark.parametrize("shape", [(1, 7, 32), (1, 8, 33)])
def test_incomplete_native_logits_rejected(native, shape):
    hook = native.backbone.lm_head.register_forward_hook(lambda module, args, output: output.new_zeros(shape))
    try:
        with pytest.raises(ValueError, match="eight-slot native vocabulary"):
            run(native)
    finally:
        hook.remove()


@pytest.mark.parametrize("rejected_charge", [0, 1, 2])
def test_work_reservations_precede_prefill_native_and_commit(native, monkeypatch, rejected_charge):
    events = []
    original_prefill, original_native = block8_model.prefill, native.forward_cached_context

    def prefill(*args):
        events.append("prefill")
        return original_prefill(*args)

    def forward(*args):
        events.append("native")
        return original_native(*args)

    calls = []

    def charge(**work):
        index = len(calls)
        calls.append(work)
        if index == rejected_charge:
            raise BudgetStop("finite software-test work reservation exhausted")

    monkeypatch.setattr(block8_model, "prefill", prefill)
    monkeypatch.setattr(native, "forward_cached_context", forward)
    with pytest.raises(BudgetStop, match="reservation"):
        run(native, charge=charge)
    assert events == [[], ["prefill"], ["prefill", "native"]][rejected_charge]
    assert len(calls) == rejected_charge + 1


@pytest.mark.parametrize("width", [2, 4])
def test_intermediate_actual_cache_positions_canvas_updates_and_frozen_weights(native, monkeypatch, width):
    before = {name: p.detach().clone() for name, p in native.named_parameters()}
    contexts, updates, positions, queries, charges = [], [], [], [], []
    original = native.forward_cached_context

    def forward(ids, mask, cache):
        assert cache.get_seq_length() == ids.shape[1]
        contexts.append(ids.tolist()[0])
        return original(ids, mask, cache)

    monkeypatch.setattr(native, "forward_cached_context", forward)
    native.diagnostic_observer = lambda level, slots, *_: updates.append((level, slots))
    handles = [layer.register_forward_pre_hook(lambda m, a, k: queries.append(a[0].shape[1]), with_kwargs=True)
               for layer in native.backbone.model.layers]
    handles.append(native.backbone.model.layers[-1].register_forward_pre_hook(
        lambda m, a, k: positions.append(k["position_ids"].tolist()[0]) if a[0].shape[1] == 8 else None, with_kwargs=True))
    hook, _ = constant_head(native)
    try:
        result = commitment.generate_committing(native, [1, 4, 5], dict(max_new_tokens=8, max_blocks=8 // width), [2],
            commit_tokens=width, max_context_tokens=3 + 8 + 8 - width, charge=lambda **v: charges.append(v))
    finally:
        hook.remove()
        native.diagnostic_observer = None
        for h in handles:
            h.remove()
    assert contexts == [[1, 4, 5] + [8] * i for i in range(0, 8, width)]
    assert positions == [list(range(3 + i, 3 + i + 8)) for i in range(0, 8, width)]
    assert updates == list(enumerate(native.architecture.resolutions)) * (8 // width)
    assert result["token_ids"] == [8] * 8 and result["cache_positions"] == 11
    assert result["hierarchy_updates"] == 32 * (8 // width)
    assert result["actual_backbone_query_positions"] == sum(queries)
    assert result["attended_context_positions"] == sum(v["source"] for v in charges)
    assert result["discarded_prediction_positions"] == (8 - width) * (8 // width)
    assert [v["canvas"] for v in charges] == [0] + [8, 0] * (8 // width)
    assert all(torch.equal(p, before[n]) and p.grad is None and not p.requires_grad for n, p in native.named_parameters())
    with pytest.raises(ValueError, match="headroom"):
        commitment.generate_committing(native, [1, 4, 5], dict(max_new_tokens=8, max_blocks=8), [2],
            commit_tokens=width, max_context_tokens=3 + 8 + 7 - width)


@pytest.mark.parametrize("width,position", [(w, p) for w in (2, 4) for p in range(8)])
def test_intermediate_eos_only_within_committed_prefix(native, width, position):
    hook, _ = constant_head(native, eos_position=position)
    try:
        result = commitment.generate_committing(native, [1, 4, 5], dict(max_new_tokens=8, max_blocks=8 // width), [2],
            commit_tokens=width, max_context_tokens=32)
    finally:
        hook.remove()
    expected = [8] * position + [2] if position < width else [8] * 8
    assert result["token_ids"] == expected
    assert result["eos_genuine"] == (position < width)
    assert result["cache_positions"] == 3 + len(expected)
    assert result["discarded_prediction_positions"] == result["blocks"] * 8 - len(expected)
