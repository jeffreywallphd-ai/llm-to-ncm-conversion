"""Precharged and observed original-geometry native forward and replay work."""

from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from .separation_geometry import ORIGINAL_ROWS


@contextmanager
def observed(run, context, *, expected_views=8, backward=True, allow_spatial_state=False,
             allow_slot_queries=False):
    model = context.model
    if (model.architecture.canvas != 8 or len(model.backbone.model.layers) != 36
            or model.answer_separation is not None or model.prefix_scan is not None
            or model.relations is not None or model.native_work_observer is not None
            or getattr(model, "spatial_state", None) is not None and not allow_spatial_state
            or getattr(model, "slot_queries", None) is not None and not allow_slot_queries):
        raise ValueError("the isolated original Block8 geometry is required")
    dense = getattr(model, "slot_queries", None) is not None and model.slot_queries.dense()
    rows_by_layer = [8]*36 if dense else ORIGINAL_ROWS
    answer_row_layers = sum(rows_by_layer)
    if sum(ORIGINAL_ROWS) != 217 or sum(model.architecture.resolutions) != 184:
        raise ValueError("the registered original answer and compact row censuses changed")
    replay = bool(backward and model.architecture.activation_checkpointing and torch.is_grad_enabled())
    packets, current, actual = [], None, Counter()
    previous_geometry = model.geometry_observer

    def completed(packet):
        if (not packet["complete"] or packet["forward"] != [1] * 36
                or packet["backward"] != [int(replay)] * 36):
            raise ValueError("an observed native canvas omitted a declared layer or backward replay")

    def begin(_model, args, kwargs):
        nonlocal current
        if current is not None:
            completed(current)
        ids = args[0] if args else kwargs["prompt_input_ids"]
        batch, prompt = ids.shape
        values = dict(canvases=batch, original_layers=36 * batch,
            backward_original_layers=36 * batch * int(replay), answer_row_layers=answer_row_layers * batch,
            backward_answer_row_layers=answer_row_layers * batch * int(replay), compact_cells=184 * batch,
            hierarchy_updates=32 * batch,
            dense_attention_cells=batch * sum((prompt + rows)**2 for rows in rows_by_layer))
        for key, value in values.items():
            run.reserve("native_" + key, value)
        current = dict(batch=batch, prompt=prompt, auxiliary=kwargs.get("return_aux", False),
                       forward=[0] * 36, backward=[0] * 36,
                       refinements=[], complete=False)
        packets.append(current)
        actual.update(values)

    def layer(index, prompt, shape, mask_shape):
        phase = getattr(context, "prefix_execution_phase", "forward")
        if current is None or phase not in ("forward", "backward") or not 0 <= index < 36:
            raise ValueError("a native layer executed outside its observed phase")
        batch, rows = current["batch"], rows_by_layer[index]
        if (prompt != current["prompt"] or list(shape[:2]) != [batch, prompt + rows]
                or list(mask_shape) != [batch, 1, prompt + rows, prompt + rows]
                or current[phase][index] >= (int(replay) if phase == "backward" else 1)):
            raise ValueError("an actual native layer exceeded its original physical geometry or work lease")
        current[phase][index] += 1

    def refinement(level, before, coarse, after, compact_before, compact_after, bridge):
        if current is None or level != len(current["refinements"]) or (bridge is not None) != dense:
            raise ValueError("an original refinement executed outside its observed order")
        slots = model.architecture.resolutions[level]
        preceding = model.architecture.initial_queries if level == 0 else model.architecture.resolutions[level - 1]
        if (before.shape[1] != (8 if dense else preceding) or coarse.shape[1] != slots
                or after.shape[1] != (8 if dense else slots)
                or compact_before.shape[1] != slots or compact_after.shape != compact_before.shape):
            raise ValueError("an actual original refinement changed its answer or compact row count")
        current["refinements"].append(dict(level=level, answer_rows=slots, compact_rows=slots))
        if previous_geometry is not None:
            previous_geometry(level, before, coarse, after, compact_before, compact_after, bridge)

    def finish(_model, _args, output):
        if output is None:
            return
        if (current is None or len(current["refinements"]) != 32
                or len(output.cumulative_codes) != (16 if current["auxiliary"] else 0)
                or any(code.shape[1] != model.architecture.resolutions[2 * index + 1]
                       for index, code in enumerate(output.cumulative_codes))):
            raise ValueError("the native result omitted an observed refinement or cumulative code")
        current["complete"] = True

    model.native_work_observer = layer
    model.geometry_observer = refinement
    hooks = [model.register_forward_pre_hook(begin, with_kwargs=True), model.register_forward_hook(finish)]
    try:
        yield dict(packets=packets, actual=actual)
        for packet in packets:
            completed(packet)
        required = 0 if context.arm in ("causal", "causal_copy") else expected_views
        if required is not None and len(packets) != required:
            raise ValueError("the update executed an unexpected number of native canvases")
    finally:
        for hook in hooks:
            hook.remove()
        model.native_work_observer = None
        model.geometry_observer = previous_geometry


@contextmanager
def evaluation_observed(backend):
    if "short_goal" not in backend.plan or backend.profile["mode"] != "native":
        yield None
        return
    context = SimpleNamespace(model=backend.model, arm=backend.profile["id"],
                              prefix_execution_phase="forward")
    observer = observed
    if "spatial_state" in backend.plan:
        from .spatial_state_work import observed as spatial_observed

        observer = spatial_observed
    if getattr(backend.model, "slot_queries", None) is not None:
        from .slot_query_work import observed as slot_observed

        observer = slot_observed
    with observer(backend.budget.run, context, expected_views=None, backward=False) as work:
        yield work
