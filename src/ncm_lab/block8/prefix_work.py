"""Durable per-forward affine work charges and scoped ordinary observations."""

from collections import Counter
from contextlib import contextmanager


UNITS = dict(canvases=1, slots=8, pair_cells=64, affine_coordinates=56 * 128,
             parallel_rounds=3, matmul_terms=17301504)


@contextmanager
def observed(model, run):
    module = getattr(model, "prefix_scan", None)
    actual = Counter()
    if module is None:
        yield actual
        return

    def charge(batch, backward):
        values = {key: batch * unit for key, unit in UNITS.items()}
        for key, count in values.items():
            run.reserve("prefix_" + key, count)
        if backward:
            run.reserve("prefix_backward_matmul_terms", 3 * values["matmul_terms"])
            run.reserve("prefix_backward_affine_coordinates", 3 * values["affine_coordinates"])
        actual.update(values)

    with module.work_observation(charge):
        yield actual


@contextmanager
def evaluation_observed(backend):
    if getattr(backend.model, "prefix_scan", None) is None or backend.profile["mode"] != "native":
        yield Counter()
        return
    with observed(backend.model, backend.budget.run) as actual:
        yield actual
