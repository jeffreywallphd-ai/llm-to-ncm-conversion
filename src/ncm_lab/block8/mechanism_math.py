"""Streaming CPU diagnostics for conditional teacher targets and fixed native slots.

This finite counterfactual mixture is conditional on each slot's observed
survival. Its target-variation term is not a global architectural loss floor.
No model, sampler, teacher alignment or generated-program execution lives here.
"""

import math
import sys

import torch

SLOTS = 8
SAMPLES = 8


def _integers(value, length, vocab, name):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.requires_grad or value.grad_fn is not None:
            raise ValueError(name + " must be detached CPU integers")
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(name + " must contain integers")
        value = value.tolist()
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(type(x) is not int or not 0 <= x < vocab for x in value)):
        raise ValueError(name + " length/vocabulary differs")
    return list(value)


def _log_probs(value, rows, vocab, tolerance, name):
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
            or value.requires_grad or value.grad_fn is not None):
        raise ValueError(name + " must be a frozen detached CPU tensor")
    if (value.dtype not in (torch.float32, torch.float64) or value.ndim != 2
            or tuple(value.shape) != (rows, vocab)):
        raise ValueError(name + " must have the expected float32/float64 shape")
    result = value.to(dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(result).all()):
        raise ValueError(name + " must be finite log probabilities")
    errors = torch.logsumexp(result, dim=-1).abs()
    if not bool((errors <= tolerance).all()):
        raise ValueError(name + " must be normalized over the full vocabulary")
    return result, errors


def _ratio(log_ratio):
    if log_ratio > math.log(sys.float_info.max):
        return None, "overflow; use log_q_over_p"
    ratio = math.exp(log_ratio)
    return ratio, "underflow; use log_q_over_p" if ratio == 0 else "finite"


class ConditionalAccumulator:
    """At most one reference, one greedy and exactly eight sample trajectories.

    Inputs must already be detached CPU tensors. The supplied eight policy
    predictions may differ from the *raw* native argmax after token suppression.
    q/p and p-q always use the raw, unmasked native probability of that supplied
    prediction. Only kind='sample' contributes to the mixture.
    """

    def __init__(self, p_log_probs, policy_predictions, greedy_length, eos_ids, tolerance=5e-6):
        if (type(tolerance) not in (int, float) or not math.isfinite(tolerance)
                or not 0 < tolerance <= 1e-3):
            raise ValueError("positive finite numerical tolerance at most1e-3 required")
        if (not isinstance(p_log_probs, torch.Tensor) or p_log_probs.ndim != 2
                or p_log_probs.shape[0] != SLOTS or not 1 <= p_log_probs.shape[1] <= 200000):
            raise ValueError("native log probabilities must have bounded shape[8,V]")
        self.vocab = p_log_probs.shape[1]
        self.tolerance = float(tolerance)
        self._p_log, self._p_norm_errors = _log_probs(
            p_log_probs, SLOTS, self.vocab, self.tolerance, "native log probabilities")
        self.predictions = _integers(policy_predictions, SLOTS, self.vocab, "policy predictions")
        if isinstance(eos_ids, (set, frozenset)):
            eos_ids = sorted(eos_ids)
        if not isinstance(eos_ids, (list, tuple)) or not eos_ids:
            raise ValueError("nonempty unique EOS IDs required")
        self.eos_ids = _integers(eos_ids, len(eos_ids), self.vocab, "EOS IDs")
        if len(set(self.eos_ids)) != len(self.eos_ids):
            raise ValueError("unique EOS IDs required")
        if type(greedy_length) is not int or not 1 <= greedy_length <= SLOTS:
            raise ValueError("actual greedy length must be in1..8")
        self.greedy_length = greedy_length
        actual = self.predictions[:greedy_length]
        if (any(t in self.eos_ids for t in actual[:-1])
                or (greedy_length < SLOTS and actual[-1] not in self.eos_ids)):
            raise ValueError("greedy length must stop at its genuine first EOS")
        p = self._p_log.exp()
        self._p_entropy = -(p * self._p_log).sum(-1)
        self._p_eos = p[:, self.eos_ids].sum(-1)
        self._p_raw_argmax = self._p_log.argmax(-1)
        self._sum_q = torch.zeros_like(self._p_log)
        self._sum_q_entropy = torch.zeros(SLOTS, dtype=torch.float64)
        self._sum_q_log_p = torch.zeros(SLOTS, dtype=torch.float64)
        self._counts = torch.zeros(SLOTS, dtype=torch.int64)
        self._kind_counts = dict(reference=0, greedy=0, sample=0)
        self._trajectories = []
        self._first_sample_logq = None
        self._first_exact_equal = True
        self._first_max_difference = 0.0
        self._teacher_max_norm_error = 0.0
        self._finished = False

    def add(self, logq, tokens, kind):
        if self._finished:
            raise ValueError("finished accumulator cannot accept more trajectories")
        if not isinstance(kind, str) or kind not in self._kind_counts:
            raise ValueError("trajectory kind must be reference/greedy/sample")
        maximum = SAMPLES if kind == "sample" else 1
        if self._kind_counts[kind] >= maximum:
            raise ValueError("finite trajectory allowance exhausted for " + kind)
        if not isinstance(logq, torch.Tensor) or logq.ndim != 2 or not 1 <= logq.shape[0] <= SLOTS:
            raise ValueError("teacher log probabilities must have actual shape[L,V],1<=L<=8")
        length = logq.shape[0]
        tokens = _integers(tokens, length, self.vocab, "trajectory tokens")
        if any(t in self.eos_ids for t in tokens[:-1]):
            raise ValueError("no target or token may follow a genuine EOS")
        if kind == "greedy" and (length != self.greedy_length or tokens != self.predictions[:length]):
            raise ValueError("greedy trajectory must match policy predictions and actual length")
        qlog, norm_errors = _log_probs(logq, length, self.vocab, self.tolerance, "teacher log probabilities")
        q = qlog.exp()
        entropy = -(q * qlog).sum(-1)
        qlogp = (q * self._p_log[:length]).sum(-1)
        if kind == "sample" and (not bool(torch.isfinite(self._sum_q_entropy[:length] + entropy).all())
                or not bool(torch.isfinite(self._sum_q_log_p[:length] + qlogp).all())):
            raise ValueError("float64 accumulator overflow; target magnitudes are unsupported")
        positions = []
        for j, token in enumerate(tokens):
            h = self.predictions[j]
            lp, lq = float(self._p_log[j, h]), float(qlog[j, h])
            p_h, q_h = math.exp(lp), math.exp(lq)
            log_ratio = lq - lp
            ratio, ratio_status = _ratio(log_ratio)
            q_argmax, p_argmax = int(qlog[j].argmax()), int(self._p_raw_argmax[j])
            positions.append(dict(slot=j, position=j + 1, policy_prediction=h,
                q_h=q_h, p_h=p_h, q_over_p=ratio, q_over_p_status=ratio_status,
                log_q_over_p=log_ratio, p_minus_q=p_h - q_h,
                q_h_underflow=q_h == 0, p_h_underflow=p_h == 0,
                q_eos=float(q[j, self.eos_ids].sum()), p_eos=float(self._p_eos[j]),
                q_entropy=float(entropy[j]), p_entropy=float(self._p_entropy[j]),
                q_argmax=q_argmax, p_raw_argmax=p_argmax,
                argmax_agreement=q_argmax == h, raw_argmax_agreement=q_argmax == p_argmax,
                policy_prediction_matches_raw_argmax=h == p_argmax,
                token_id=token, q_token=math.exp(float(qlog[j, token])),
                p_token=math.exp(float(self._p_log[j, token])),
                greedy_emitted=j < self.greedy_length,
                forward_kl=float(-entropy[j] - qlogp[j])))
        if kind == "sample":
            self._sum_q[:length] += q
            self._sum_q_entropy[:length] += entropy
            self._sum_q_log_p[:length] += qlogp
            self._counts[:length] += 1
            if self._first_sample_logq is None:
                self._first_sample_logq = qlog[0].clone()
            else:
                self._first_exact_equal &= torch.equal(qlog[0], self._first_sample_logq)
                self._first_max_difference = max(self._first_max_difference,
                    float((qlog[0] - self._first_sample_logq).abs().max()))
        self._teacher_max_norm_error = max(self._teacher_max_norm_error, float(norm_errors.max()))
        self._trajectories.append(dict(kind=kind, kind_index=self._kind_counts[kind],
                                       length=length, tokens=tokens, positions=positions))
        self._kind_counts[kind] += 1

    def finish(self):
        if self._kind_counts["sample"] != SAMPLES:
            raise ValueError("exactly eight counterfactual sample trajectories required")
        qbar = torch.zeros_like(self._sum_q)
        slots = []
        residuals = []
        for j, count in enumerate(self._counts.tolist()):
            value = dict(slot=j, position=j + 1, sample_count=count,
                         conditional_on_sample_survival=True, greedy_emitted=j < self.greedy_length)
            if not count:
                value.update(mean_teacher_entropy=None, qbar_entropy=None, mean_forward_kl=None,
                             target_variation=None, marginal_fit=None, residual=None,
                             residual_within_tolerance=None, target_variation_nonnegative_within_tolerance=None)
            else:
                qbar[j] = self._sum_q[j] / count
                hbar = -float(torch.special.xlogy(qbar[j], qbar[j]).sum())
                mean_entropy = float(self._sum_q_entropy[j] / count)
                mean_kl = -mean_entropy - float(self._sum_q_log_p[j] / count)
                variation = hbar - mean_entropy
                fit = -hbar - float((qbar[j] * self._p_log[j]).sum())
                residual = mean_kl - (variation + fit)
                if not all(math.isfinite(x) for x in (hbar, mean_entropy, mean_kl, variation, fit, residual)):
                    raise ValueError("nonfinite streaming decomposition")
                if abs(residual) > self.tolerance:
                    raise ValueError("streaming KL decomposition residual exceeds tolerance")
                residuals.append(abs(residual))
                value.update(mean_teacher_entropy=mean_entropy, qbar_entropy=hbar,
                    mean_forward_kl=mean_kl, target_variation=variation, marginal_fit=fit,
                    residual=residual, residual_within_tolerance=True,
                    target_variation_nonnegative_within_tolerance=variation >= -self.tolerance)
            slots.append(value)
        first = slots[0]
        summary = dict(schema="native_conditional_mixture_diagnostics_v1", vocab_size=self.vocab,
            native_predictions=list(self.predictions), greedy_length=self.greedy_length, eos_ids=list(self.eos_ids),
            mixture_kinds=["sample"], trajectory_counts=dict(self._kind_counts), slots=slots,
            trajectories=self._trajectories, numerical_tolerance=self.tolerance,
            native_log_normalization_errors=self._p_norm_errors.tolist(),
            teacher_max_log_normalization_error=self._teacher_max_norm_error,
            max_abs_decomposition_residual=max(residuals), decomposition_within_tolerance=True,
            first_slot=dict(sample_count=first["sample_count"], target_variation=first["target_variation"],
                variation_nonzero=first["target_variation"] != 0,
                variation_above_tolerance=abs(first["target_variation"]) > self.tolerance,
                sample_targets_exactly_equal=bool(self._first_exact_equal),
                maximum_logprob_difference=self._first_max_difference,
                diagnostic_flag_only=True),
            interpretation=["Mixture includes only eight counterfactual sample trajectories, conditional on actual slot survival.",
                "Reference and greedy trajectories are paired diagnostics, never mixture members.",
                "p-q is the fixed-target forward-KL direct logit gradient; parameter/optimizer dynamics can differ.",
                "q/p uses the supplied policy prediction with raw unmasked native probabilities.",
                "A first-slot variation flag is separate from the numerical identity tolerance and needs context/alignment investigation.",
                "Finite-mixture target variation is not a global architectural loss floor or semantic correctness evidence."])
        self._finished = True
        return summary, qbar.to(dtype=torch.float32)
