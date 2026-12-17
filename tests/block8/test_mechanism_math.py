"""Finite CPU tensor checks, not model-quality or functional-code evidence."""

import json
import math

import pytest
import torch

from ncm_lab.block8.mechanism_math import ConditionalAccumulator


def logs(probabilities, rows=8):
    return torch.tensor(probabilities, dtype=torch.float64).log().repeat(rows, 1)


def accumulator(p=(0.5, 0.5), predictions=None, greedy_length=8, eos_ids=(1,)):
    return ConditionalAccumulator(logs(p), [0] * 8 if predictions is None else predictions,
                                  greedy_length, list(eos_ids))


def fill(acc, q=(0.5, 0.5), tokens=None):
    tokens = [0] * 8 if tokens is None else tokens
    for _ in range(8):
        acc.add(logs(q, len(tokens)), tokens, "sample")


def test_hand_mixture_exact_decomposition_ignores_reference_and_greedy():
    acc = accumulator()
    acc.add(logs([0.99, 0.01]), [0] * 8, "reference")
    acc.add(logs([0.95, 0.05]), [0] * 8, "greedy")
    for _ in range(4):
        acc.add(logs([0.8, 0.2]), [0] * 8, "sample")
        acc.add(logs([0.2, 0.8]), [0] * 8, "sample")
    summary, qbar = acc.finish()
    expected = 0.8 * math.log(1.6) + 0.2 * math.log(0.4)
    for slot in summary["slots"]:
        assert slot["sample_count"] == 8
        assert slot["mean_forward_kl"] == pytest.approx(expected, abs=1e-12)
        assert slot["target_variation"] == pytest.approx(expected, abs=1e-12)
        assert slot["marginal_fit"] == pytest.approx(0, abs=1e-12)
        assert abs(slot["residual"]) <= 5e-6
    torch.testing.assert_close(qbar, torch.full((8, 2), 0.5))
    assert qbar.dtype == torch.float32 and not qbar.requires_grad
    assert summary["trajectory_counts"] == dict(reference=1, greedy=1, sample=8)
    assert summary["first_slot"]["variation_above_tolerance"]
    assert not summary["first_slot"]["sample_targets_exactly_equal"]
    assert summary["decomposition_within_tolerance"]  # Variation is a flag, not a rejected identity.
    json.dumps(summary, allow_nan=False)


def test_nonzero_marginal_fit_and_every_vocabulary_entry_is_used():
    vocab = 257
    p = torch.full((8, vocab), 0.2 / (vocab - 1), dtype=torch.float64)
    p[:, 0] = 0.8
    q = p.clone()
    q[:, 1:129] *= 1.5
    q[:, 129:] *= 0.5
    acc = ConditionalAccumulator(p.log(), [0] * 8, 8, [vocab - 1])
    for _ in range(8):
        acc.add(q.log(), [0] * 8, "sample")
    summary, qbar = acc.finish()
    expected = float((q[0] * (q[0].log() - p[0].log())).sum())
    assert expected > 0
    assert summary["trajectories"][0]["positions"][0]["q_over_p"] == pytest.approx(1)
    assert summary["slots"][0]["marginal_fit"] == pytest.approx(expected)
    assert abs(summary["slots"][0]["target_variation"]) < 1e-12
    torch.testing.assert_close(qbar, q.float())
    assert acc._sum_q.dtype == acc._sum_q_entropy.dtype == acc._sum_q_log_p.dtype == torch.float64


def test_actual_eos_survival_no_padding_and_no_data_rows():
    acc = accumulator((0.7, 0.2, 0.1), eos_ids=(2,))
    short = logs([0.2, 0.3, 0.5], 1)
    long = logs([0.4, 0.4, 0.2], 3)
    acc.add(logs([0.1, 0.1, 0.8], 4), [0, 0, 0, 2], "reference")
    acc.add(logs([0.7, 0.2, 0.1]), [0] * 8, "greedy")
    for _ in range(4):
        acc.add(short, [2], "sample")
        acc.add(long, [0, 1, 2], "sample")
    summary, qbar = acc.finish()
    assert [s["sample_count"] for s in summary["slots"]] == [8, 4, 4, 0, 0, 0, 0, 0]
    torch.testing.assert_close(qbar[0], torch.tensor([0.3, 0.35, 0.35]))
    torch.testing.assert_close(qbar[1:3], torch.tensor([[0.4, 0.4, 0.2]] * 2))
    assert not bool(qbar[3:].any())
    for slot in summary["slots"][3:]:
        for field in ("mean_teacher_entropy", "qbar_entropy", "mean_forward_kl", "target_variation",
                      "marginal_fit", "residual", "residual_within_tolerance"):
            assert slot[field] is None
    for trajectory in summary["trajectories"]:
        assert len(trajectory["tokens"]) == len(trajectory["positions"]) == trajectory["length"]
    assert len(summary["trajectories"][2]["positions"]) == 1


def test_policy_prediction_raw_probability_eos_mass_and_emitted_mask():
    p = logs([0.7, 0.2, 0.1])
    predictions = [1, 2, 0, 0, 0, 0, 0, 0]
    acc = ConditionalAccumulator(p, predictions, 2, [2])
    acc.add(logs([0.1, 0.3, 0.6], 2), [1, 2], "greedy")
    for _ in range(8):
        acc.add(logs([0.1, 0.3, 0.6], 3), [1, 1, 2], "sample")
    summary, _ = acc.finish()
    first = summary["trajectories"][0]["positions"][0]
    assert first["policy_prediction"] == 1 and first["p_raw_argmax"] == 0
    assert first["p_h"] == pytest.approx(0.2) and first["q_h"] == pytest.approx(0.3)
    assert first["q_over_p"] == pytest.approx(1.5)
    assert first["p_minus_q"] == pytest.approx(-0.1)
    assert first["q_eos"] == pytest.approx(0.6) and first["p_eos"] == pytest.approx(0.1)
    assert first["q_token"] == pytest.approx(0.3) and first["p_token"] == pytest.approx(0.2)
    assert first["q_argmax"] == 2 and not first["argmax_agreement"]
    assert first["greedy_emitted"] and not summary["trajectories"][1]["positions"][2]["greedy_emitted"]


@pytest.mark.parametrize("p_h,q_h", [(0.99, 0.786), (0.60, 0.786)])
def test_forward_kl_logit_gradient_is_p_minus_q_not_absolute_teacher_support(p_h, q_h):
    logits = torch.tensor([math.log(p_h), math.log(1 - p_h)], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([q_h, 1 - q_h], dtype=torch.float64)
    loss = (q * (q.log() - logits.log_softmax(-1))).sum()
    gradient, = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(gradient, logits.detach().softmax(-1) - q)
    p_log = logits.detach().log_softmax(-1).repeat(8, 1)
    acc = ConditionalAccumulator(p_log, [0] * 8, 8, [1])
    fill(acc, (q_h, 1 - q_h))
    summary, _ = acc.finish()
    position = summary["trajectories"][0]["positions"][0]
    assert position["p_minus_q"] == pytest.approx(float(gradient[0]))
    assert (position["q_over_p"] > 1) == (position["p_minus_q"] < 0)
    if p_h > q_h:
        assert position["q_h"] > 0.75 and position["p_minus_q"] > 0  # Direct gradient descent lowers h.


def test_numerical_extremes_are_json_safe_without_probability_clipping():
    p = torch.tensor([0.0, -1000.0], dtype=torch.float64).repeat(8, 1)
    q = torch.tensor([-1000.0, 0.0], dtype=torch.float64).repeat(8, 1)
    acc = ConditionalAccumulator(p, [1] * 8, 8, [0])
    for _ in range(8):
        acc.add(q, [1] * 8, "sample")
    summary, qbar = acc.finish()
    position = summary["trajectories"][0]["positions"][0]
    assert position["p_h"] == 0 and position["q_h"] == 1
    assert position["q_over_p"] is None and position["log_q_over_p"] == 1000
    assert "overflow" in position["q_over_p_status"] and position["p_h_underflow"]
    assert summary["slots"][0]["mean_forward_kl"] == pytest.approx(1000)
    assert summary["slots"][0]["residual"] == pytest.approx(0)
    assert bool(torch.isfinite(qbar).all())
    json.dumps(summary, allow_nan=False)
    reverse = ConditionalAccumulator(q, [1] * 8, 8, [0])
    for _ in range(8):
        reverse.add(p, [1] * 8, "sample")
    position = reverse.finish()[0]["trajectories"][0]["positions"][0]
    assert position["q_over_p"] == 0 and "underflow" in position["q_over_p_status"]


def test_first_slot_equality_and_variation_flags_are_separate_from_identity_tolerance():
    acc = accumulator()
    fill(acc)
    summary, _ = acc.finish()
    assert summary["first_slot"]["sample_targets_exactly_equal"]
    assert not summary["first_slot"]["variation_above_tolerance"]
    assert summary["first_slot"]["maximum_logprob_difference"] == 0
    assert summary["first_slot"]["diagnostic_flag_only"]


@pytest.mark.parametrize("mutation", ["shape", "vocab", "nan", "inf", "unnormalized", "half", "gradient"])
def test_invalid_native_input_is_rejected(mutation):
    p = logs([0.6, 0.4])
    if mutation == "shape":
        p = p[:7]
    elif mutation == "vocab":
        p = p[:, :0]
    elif mutation == "nan":
        p[0, 0] = float("nan")
    elif mutation == "inf":
        p[0, 0] = float("-inf")
    elif mutation == "unnormalized":
        p += 0.01
    elif mutation == "half":
        p = p.half()
    else:
        p.requires_grad_(True)
    with pytest.raises(ValueError):
        ConditionalAccumulator(p, [0] * 8, 8, [1])


@pytest.mark.parametrize("tokens,q,kind", [
    ([0, 1, 0], logs([0.6, 0.4], 3), "sample"),
    ([2], logs([0.6, 0.4], 1), "sample"),
    ([True], logs([0.6, 0.4], 1), "sample"),
    ([0], logs([0.6, 0.4], 2), "sample"),
    ([0], logs([0.2, 0.3, 0.5], 1), "sample"),
    ([0], logs([0.6, 0.4], 1) + 0.1, "sample"),
    ([0], logs([0.6, 0.4], 1).requires_grad_(), "sample"),
    ([0], logs([0.6, 0.4], 1), "unexpected"),
    ([0], logs([0.6, 0.4], 1), []),
    ([0], logs([0.6, 0.4], 1), "greedy"),
])
def test_invalid_trajectory_is_transactional(tokens, q, kind):
    acc = accumulator()
    with pytest.raises(ValueError):
        acc.add(q, tokens, kind)
    assert acc._kind_counts == dict(reference=0, greedy=0, sample=0)
    assert not bool(acc._sum_q.any()) and not bool(acc._counts.any())


def test_invalid_eos_policy_and_finite_trajectory_limits():
    for predictions, length, eos in [([0] * 8, 2, [1]), ([1] + [0] * 7, 8, [1]),
                                     ([0] * 8, 8, [1, 1]), ([0] * 8, 8, [])]:
        with pytest.raises(ValueError):
            ConditionalAccumulator(logs([0.6, 0.4]), predictions, length, eos)
    acc = accumulator()
    acc.add(logs([0.6, 0.4]), [0] * 8, "reference")
    with pytest.raises(ValueError, match="allowance"):
        acc.add(logs([0.6, 0.4]), [0] * 8, "reference")
    with pytest.raises(ValueError, match="eight"):
        acc.finish()
    fill(acc)
    with pytest.raises(ValueError, match="allowance"):
        acc.add(logs([0.6, 0.4]), [0] * 8, "sample")
    first, qbar = acc.finish()
    again, qbar2 = acc.finish()
    assert first == again
    torch.testing.assert_close(qbar, qbar2)
    with pytest.raises(ValueError, match="finished"):
        acc.add(logs([0.6, 0.4]), [0] * 8, "greedy")


def test_input_buffers_are_snapshots_and_no_teacher_distributions_are_retained():
    p = logs([0.6, 0.4])
    acc = ConditionalAccumulator(p, torch.zeros(8, dtype=torch.long), 8, [1])
    p.fill_(-99)
    q = logs([0.7, 0.3])
    for _ in range(8):
        acc.add(q, torch.zeros(8, dtype=torch.int64), "sample")
    q.fill_(-99)
    summary, qbar = acc.finish()
    assert summary["trajectories"][0]["positions"][0]["p_h"] == pytest.approx(0.6)
    assert summary["trajectories"][0]["positions"][0]["q_h"] == pytest.approx(0.7)
    torch.testing.assert_close(qbar, torch.tensor([[0.7, 0.3]] * 8))
    assert acc._first_sample_logq.shape == (2,)
    assert len(acc._trajectories) == 8
    json.dumps(summary, allow_nan=False)  # No tensor/distribution object leaks into per-trajectory records.


def test_float64_accumulation_overflow_is_rejected_before_mutating_sample_state():
    p = torch.tensor([0.0, -1e308], dtype=torch.float64).repeat(8, 1)
    q = torch.tensor([-1000.0, 0.0], dtype=torch.float64).repeat(8, 1)
    acc = ConditionalAccumulator(p, [0] * 8, 8, [1])
    acc.add(q, [0] * 8, "sample")
    with pytest.raises(ValueError, match="overflow"):
        acc.add(q, [0] * 8, "sample")
    assert acc._kind_counts["sample"] == 1 and acc._counts.tolist() == [1] * 8
