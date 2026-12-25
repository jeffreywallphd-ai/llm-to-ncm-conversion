"""Reserve finite worst-case learned-processor work before a native traversal."""

from collections import Counter
from contextlib import contextmanager

from ncm_lab.embedded.relation_input import MAX_ADDRESS, MAX_ARCS, MAX_NODES, routing


def reserve(run, prompt_ids, canvases=1):
    route = routing(prompt_ids)
    if route is None:
        return
    if type(canvases) is not int or not 1 <= canvases <= 12:
        raise ValueError("a bounded native case or training-view reservation is required")
    kind, _, offset = route
    steps = 0
    if kind == "maze":
        if offset + 8 * (canvases - 1) + 7 > MAX_ADDRESS:
            raise ValueError("the learned address reservation exceeds the registered horizon")
        steps = canvases * (offset + 7) + 4 * canvases * (canvases - 1)
    amounts = dict(canvases=canvases, rounds=64 * canvases,
                   node_rounds=64 * MAX_NODES * canvases,
                   arc_rounds=64 * MAX_ARCS * canvases,
                   transition_entries=MAX_NODES**2 * canvases if kind == "maze" else 0,
                   address_steps=steps, slot_projections=8 * canvases,
                   dense_terms=5 * MAX_NODES**2 * 64 * canvases + steps * MAX_NODES**2)
    for key, count in amounts.items():
        run.reserve("relation_" + key, count)


@contextmanager
def observed(backend, prompt_ids, canvases):
    module = getattr(backend.model, "relations", None)
    actual = Counter()
    if module is None or backend.profile["mode"] != "native":
        yield actual
        return
    if module.work_observer is not None:
        raise ValueError("learned-operation observations cannot nest")
    backend.budget.reserve_relations(prompt_ids, canvases)
    module.work_observer = actual.update
    try:
        yield actual
    finally:
        module.work_observer = None
