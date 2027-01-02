"""Raw-state residual alignment and signed whole-family uncertainty."""

import math

import numpy as np
import torch

from .predictive_state_targets import normalize


def residual_components(actual, teacher, prototypes, mean, scale):
    if (actual.shape != teacher.shape or prototypes.shape != actual.shape
            or actual.ndim != 2 or actual.dtype != torch.bfloat16 or teacher.dtype != torch.bfloat16
            or actual.requires_grad or teacher.requires_grad or prototypes.requires_grad
            or prototypes.dtype != torch.float32 or actual.device.type != "cpu" or teacher.device.type != "cpu"):
        raise ValueError("aligned detached raw BF16 states and training-only FP32 prototypes are required")
    # z is defined in FP32. Subtract the sealed FP32 prototype and reduce the
    # resulting inner products in fixed-order CPU FP64 for the diagnostic.
    left = normalize(actual, mean, scale).double()-prototypes.double()
    right = normalize(teacher, mean, scale, require_nonzero=True).double()-prototypes.double()
    numerator = (left*right).sum(dim=-1)
    denominator = right.square().sum(dim=-1)
    if not bool(torch.isfinite(numerator).all() and torch.isfinite(denominator).all()):
        raise ValueError("residual alignment contains nonfinite row components")
    return numerator.tolist(), denominator.tolist()


def alignment_contrast(left, right, metadata, bootstrap):
    """Resample complete families and recompute signed alignment ratios."""
    if not left or set(left) != set(right) or set(left) != set(metadata):
        raise ValueError("alignment contrasts require the identical complete family cohort")
    keys, matrix, identity = bootstrap.matrix(metadata)
    values = np.asarray([[*left[key], *right[key]] for key in keys], dtype=np.float64)
    if (values.shape != (len(keys), 4) or not np.isfinite(values).all()
            or (values[:, [1, 3]] < 0).any()):
        raise ValueError("signed alignment numerators need finite nonnegative energy denominators")
    totals = values.sum(axis=0)
    if min(totals[1], totals[3]) <= 0:
        raise ValueError("the alignment cohort has zero teacher residual energy")
    bootstrap.budget.charge(scalar_reductions=4*bootstrap.draws*len(keys))
    sums = values[matrix].sum(axis=1)
    valid = (sums[:, 1] > 0) & (sums[:, 3] > 0)
    samples = np.sort(sums[valid, 0]/sums[valid, 1]-sums[valid, 2]/sums[valid, 3])
    interval = [float(samples[124]), float(samples[4874])] if valid.all() else None
    if hasattr(bootstrap, "weights"):
        bootstrap.budget.charge(scalar_reductions=4*bootstrap.draws*len(keys))
        independent = bootstrap.weights[identity]@values
        independently_valid = (independent[:, 1] > 0) & (independent[:, 3] > 0)
        if not np.array_equal(valid, independently_valid):
            raise ValueError("independent alignment resamples changed their energy support")
        if valid.all():
            rebuilt = np.sort(independent[:, 0]/independent[:, 1]-independent[:, 2]/independent[:, 3])
            if not np.allclose([rebuilt[124], rebuilt[4874]], interval, rtol=0, atol=1e-12):
                raise ValueError("independent signed alignment quantiles differ")
    own, other = float(totals[0]/totals[1]), float(totals[2]/totals[3])
    omitted = totals[None, :]-values
    defined_omissions = (omitted[:, 1] > 0) & (omitted[:, 3] > 0)
    leave_one = omitted[defined_omissions, 0]/omitted[defined_omissions, 1]-omitted[defined_omissions, 2]/omitted[defined_omissions, 3]
    return dict(families=len(keys), left=own, right=other, difference=own-other,
        numerator_denominator_left=totals[:2].tolist(), numerator_denominator_right=totals[2:].tolist(),
        interval=interval, defined=bool(valid.all()), undefined_draws=int((~valid).sum()),
        leave_one_family_difference=[float(leave_one.min()), float(leave_one.max())]
            if defined_omissions.all() and len(leave_one) else None,
        seed=bootstrap.seed, resamples=bootstrap.draws, draw_matrix=identity,
        ratio_recomputed_within_resample=True, nominal_multiple_comparisons_unadjusted=True)


def sum_alignment(rows):
    if not rows or any(len(row) != 2 or not all(math.isfinite(value) for value in row) or row[1] < 0 for row in rows):
        raise ValueError("finite signed numerator and nonnegative residual-energy rows are required")
    numerator = math.fsum(row[0] for row in rows)
    denominator = math.fsum(row[1] for row in rows)
    if denominator <= 0:
        raise ValueError("the alignment cohort has no teacher residual energy")
    return dict(value=numerator/denominator, numerator=numerator, denominator=denominator, rows=len(rows))
