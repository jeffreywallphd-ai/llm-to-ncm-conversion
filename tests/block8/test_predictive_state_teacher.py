"""Actual causal masks, pre-target state indexing and same-length suffix isolation."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.model import load_model
from ncm_lab.block8.predictive_state_teacher import predictive_states
from ncm_lab.embedded.cache import causal_text_states
from ncm_lab.inference.export import fixture_tokenizer


@pytest.mark.parametrize("length", range(1, 9))
def test_real_36_layer_teacher_uses_post_norm_pretarget_states_and_true_eos_support(block8_fixture, length):
    torch.manual_seed(763)
    model = load_model(block8_fixture["settings"]).eval().requires_grad_(False)
    tokenizer = fixture_tokenizer()
    used = Counter()
    run = SimpleNamespace(plan=dict(eos_ids=[2]),
        reserve=lambda key, count: used.update({key: count}), charge=lambda **amounts: used.update(amounts))
    prefix, answer = [1, 4, 7], [8]*(length-1)+[2]
    raw, predictions, work = predictive_states(run, model, tokenizer, prefix, answer, witness=True)
    with torch.inference_mode():
        expected = causal_text_states(model.backbone, torch.tensor([prefix+answer[:-1]]))[0, len(prefix)-1:]
    assert torch.equal(raw, expected.to(torch.bfloat16))
    assert len(predictions) == length and raw.shape == (length, 8)
    assert work["layer_witnesses"] == list(range(36))
    assert used["predictive_teacher_calls"] == 1 and used["predictive_teacher_layer_calls"] == 36
    assert used["source"] == used["predictive_teacher_source_positions"] == 3+length-1
    assert used["predictive_teacher_supported_rows"] == length
    assert used["predictive_teacher_attention_cells"] == 36*(3+length-1)**2
    assert all(value.grad is None for value in model.parameters())


def test_current_and_future_teacher_labels_do_not_reach_their_earlier_predictive_states(block8_fixture):
    torch.manual_seed(767)
    model = load_model(block8_fixture["settings"]).eval().requires_grad_(False)
    run = SimpleNamespace(plan=dict(eos_ids=[2]), reserve=lambda *_args: None, charge=lambda **_work: None)
    prefix, answer = [1, 4, 7], [8, 9, 10, 11, 12, 13, 14, 2]
    tokenizer = fixture_tokenizer()
    expected, predictions, _ = predictive_states(run, model, tokenizer, prefix, answer, witness=True)
    source = prefix+answer[:-1]
    for index in range(len(prefix)+3, len(source)):
        source[index] += 1
    changed, actual, _ = predictive_states(run, model, tokenizer, prefix, answer, source_ids=source, witness=True)
    # Row 3 predicts answer[3] before that input token is visible. Changed
    # inputs begin at answer[3], so all predictive rows through 3 are protected.
    assert torch.equal(expected[:4], changed[:4]) and predictions[:4] == actual[:4]
    assert not torch.equal(expected[4:], changed[4:])
    with pytest.raises(ValueError, match="same-length"):
        predictive_states(run, model, tokenizer, prefix, answer, source_ids=source[:-1])


def test_teacher_rejects_trainable_parameters_and_empty_prefix(block8_fixture):
    model = load_model(block8_fixture["settings"]).eval()
    run = SimpleNamespace(plan=dict(eos_ids=[2]), reserve=lambda *_args: None, charge=lambda **_work: None)
    with pytest.raises(ValueError, match="frozen causal"):
        predictive_states(run, model, fixture_tokenizer(), [1, 4, 7], [2])
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen causal"):
        predictive_states(run, model, fixture_tokenizer(), [], [2])
