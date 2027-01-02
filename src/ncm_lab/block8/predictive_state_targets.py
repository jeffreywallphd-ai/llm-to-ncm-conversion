"""Training-only, context-matched predictive states and token-mean controls."""

from collections import Counter

import torch


ROLES = ("trajavg", "trajctx")
STUDY_SCHEMA = "block8_predictive_state_study_v1"
CATEGORIES = ("move_copy", "sort16", "long", "short")
EPSILON = 1e-6


def _rows(value, width):
    if (value.ndim != 2 or value.shape[1] != width or not value.shape[0]
            or not value.is_floating_point() or value.requires_grad
            or not bool(torch.isfinite(value).all())):
        raise ValueError("finite detached predictive rows with the declared width are required")


def channel_statistics(chunks, count, width):
    """Accumulate the ordered BF16 cache in CPU FP64, with population variance."""
    if type(count) is not int or count <= 0 or type(width) is not int or width <= 0:
        raise ValueError("positive frozen row and channel counts are required")
    total = torch.zeros(width, dtype=torch.float64)
    squared = torch.zeros_like(total)
    seen = 0
    for chunk in chunks:
        _rows(chunk, width)
        if chunk.device.type != "cpu" or chunk.dtype != torch.bfloat16:
            raise ValueError("normalization statistics require the actual CPU BF16 cache")
        seen += chunk.shape[0]
        if seen > count:
            raise ValueError("the training cache exceeds its sealed occurrence count")
        values = chunk.to(dtype=torch.float64)
        total += values.sum(dim=0)
        squared += values.square().sum(dim=0)
    if seen != count:
        raise ValueError("every ordered supported training occurrence is required")
    mean = total/count
    variance = (squared/count-mean.square()).clamp_min(0)
    floor = .1*variance.mean().sqrt()
    scale = torch.maximum(variance.sqrt(), floor).clamp_min(EPSILON)
    return mean.float(), scale.float()


def normalize(states, mean, scale, *, require_nonzero=False):
    """Whiten with training-only statistics and apply FP32 row normalization."""
    if (states.ndim < 2 or not states.is_floating_point() or mean.ndim != 1 or mean.shape != scale.shape
            or states.shape[-1] != mean.numel() or mean.requires_grad or scale.requires_grad
            or mean.dtype != torch.float32 or scale.dtype != torch.float32
            or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all())
            or not bool((scale > 0).all()) or not bool(torch.isfinite(states).all())):
        raise ValueError("finite predictive states and frozen FP32 channel statistics are required")
    whitened = (states.float()-mean.to(states.device))/scale.to(states.device)
    norm = whitened.norm(dim=-1, keepdim=True)
    if require_nonzero and bool((norm < EPSILON).any()):
        raise ValueError("a teacher predictive row has zero normalized direction")
    return whitened/norm.clamp_min(EPSILON)


def group_key(category, slot, token):
    if category not in CATEGORIES or type(slot) is not int or not 0 <= slot < 8:
        raise ValueError("a supported training category and physical answer slot are required")
    if type(token) is not int or token < 0:
        raise ValueError("a genuine nonnegative target token ID is required")
    return category, slot, token


def prototype_means(chunks, keys, roots, groups, mean, scale):
    """Keep the unnormalized mean of unit teacher rows, including multiplicity."""
    keys, roots, groups = tuple(keys), tuple(roots), tuple(groups)
    if (not keys or len(keys) != len(roots) or len(set(groups)) != len(groups)
            or set(keys) != set(groups) or tuple(sorted(groups)) != groups
            or any(not isinstance(root, str) or not root for root in roots)):
        raise ValueError("the complete ordered training-only group and root joins are required")
    for key in groups:
        if group_key(*key) != key:
            raise ValueError("a prototype group differs from its canonical training key")
    indices = {key: index for index, key in enumerate(groups)}
    sums = torch.zeros(len(groups), mean.numel(), dtype=torch.float64)
    counts = Counter()
    owners = {key: set() for key in groups}
    cursor = 0
    for chunk in chunks:
        _rows(chunk, mean.numel())
        if chunk.device.type != "cpu" or chunk.dtype != torch.bfloat16:
            raise ValueError("prototypes require the reloaded CPU BF16 teacher cache")
        stop = cursor+chunk.shape[0]
        if stop > len(keys):
            raise ValueError("prototype rows exceed the sealed supported occurrence count")
        unit = normalize(chunk, mean, scale, require_nonzero=True).double()
        for index, key in enumerate(keys[cursor:stop]):
            sums[indices[key]] += unit[index]
            counts[key] += 1
            owners[key].add(roots[cursor+index])
        cursor = stop
    if cursor != len(keys):
        raise ValueError("every repeated training occurrence must contribute to its prototype")
    means = torch.stack([sums[indices[key]]/counts[key] for key in groups]).float()
    return means, [counts[key] for key in groups], [len(owners[key]) for key in groups]


def alignment_losses(student, targets):
    """The mean control preserves the expected permutation loss and gradient."""
    if (student.shape != targets.shape or student.ndim != 2
            or targets.requires_grad or targets.dtype != student.dtype
            or targets.device != student.device
            or not bool(torch.isfinite(student).all()) or not bool(torch.isfinite(targets).all())):
        raise ValueError("aligned finite rows and detached same-precision targets are required")
    return 1-(student*targets).sum(dim=-1)


def state_losses(states, teacher, prototypes, mean, scale):
    """Both targets use identical cached BF16 states and FP32 normalization."""
    _rows(teacher, states.shape[-1])
    if (states.shape != teacher.shape or teacher.dtype != torch.bfloat16 or prototypes.shape != states.shape
            or prototypes.dtype != torch.float32 or prototypes.requires_grad):
        raise ValueError("every supported native row needs its exact teacher and token mean")
    student = normalize(states, mean, scale)
    contextual = normalize(teacher.to(states.device), mean, scale, require_nonzero=True)
    averages = prototypes.to(states.device)
    return alignment_losses(student, contextual), alignment_losses(student, averages)
