"""Precharged physical work for the parameter-free answer geometry study."""

from collections import Counter
from contextlib import contextmanager


def reserve(run, batch, prompt, mode, backward):
    row_layers, square_rows = (217, 1415) if mode is None else (232, 1592)
    values = dict(canvases=batch, original_layers=36 * batch,
                  answer_row_layers=row_layers * batch, compact_cells=184 * batch,
                  hierarchy_updates=32 * batch,
                  dense_attention_cells=batch * (36 * prompt**2 + 2 * row_layers * prompt + square_rows))
    for key, count in values.items():
        run.reserve("separation_" + key, count)
    if backward:
        run.reserve("separation_backward_answer_row_layers", row_layers * batch)
    return values


@contextmanager
def observed(model, run):
    module = getattr(model, "answer_separation", None)
    actual = Counter()
    if module is None:
        yield actual
        return

    def charge(batch, prompt, mode, backward):
        actual.update(reserve(run, batch, prompt, mode, backward))

    with module.work_observation(charge):
        yield actual


@contextmanager
def evaluation_observed(backend):
    if getattr(backend.model, "answer_separation", None) is None or backend.profile["mode"] != "native":
        yield Counter()
        return
    with observed(backend.model, backend.budget.run) as actual:
        yield actual
