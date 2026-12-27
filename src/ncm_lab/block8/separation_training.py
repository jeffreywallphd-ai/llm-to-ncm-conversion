"""Unchanged-loss fitting observations and exact frozen R5 target reuse."""

from contextlib import contextmanager
from pathlib import Path

import torch

from .interface_evaluation import EvaluationMeter
from .prefix_training import verify_target_tensor
from .separation_work import observed
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import checked
from ncm_lab.training.losses import chunked_ce


ARMS = ("tied", "early")
MODES = dict(tied="tied_v1", early="early_v1")


def initialize(run, model, arm):
    if arm not in ARMS or run.plan["early_separation"]["models"][arm]["mode"] != MODES[arm]:
        raise ValueError("a registered tied or early answer geometry is required")
    before = {name: (parameter.data_ptr(), parameter.shape, parameter.dtype)
              for name, parameter in model.named_parameters()}
    model.enable_answer_separation(MODES[arm])
    after = {name: (parameter.data_ptr(), parameter.shape, parameter.dtype)
             for name, parameter in model.named_parameters()}
    if before != after or list(model.answer_separation.parameters()) or list(model.answer_separation.buffers()):
        raise ValueError("the answer geometry must preserve every weight without adding trainable state")
    run.save(run.path / "geometry-initialization.json", dict(
        base_fingerprint=run.plan["expected_initial_fingerprint"],
        model_spec=model.answer_separation.specification(), new_parameters=0,
        architecture=model.architecture.to_dict()))


def targets(run, plan):
    from .concentration_plan import owned

    budget = EvaluationMeter(run)
    spec = plan["early_separation"]
    parent = bounded_input(spec["parent"], budget)
    result = owned(spec["parent"], parent, "targets", spec["parent_targets"], budget)
    rows = bounded_input(plan["corpus"], budget)["records"]
    if (len(rows) != 2199 or set(result["targets"]) != {row["id"] for row in rows}
            or not result["teacher_frozen"] or not result["codec_frozen"]
            or any(plan[key] != parent[key] for key in ("corpus", "draws", "teacher", "codec", "original_dataset"))):
        raise ValueError("the complete identical R5 target, draw, teacher and codec ownership is required")
    sources = result["target_sources"]
    original = sources["original_targets"]
    overlay = sources["overlay_targets"]
    old_plan = bounded_input(sources["original"], budget)
    from .spatial_input_training import target_sources

    source_rows = target_sources(old_plan, budget)
    old_overlay = old_plan["spatial_input"]["overlay"]
    source_rows.update({row["id"]: (old_overlay, row)
                        for row in bounded_input(old_overlay, budget)["records"]})
    for row in rows:
        ref = result["targets"][row["id"]]
        value = checked(ref, budget)
        run.reserve("asset_read_bytes", 2 * Path(value["tensor"]["manifest"]).stat().st_size)
        if row["id"] in overlay:
            if ref != overlay[row["id"]]:
                raise ValueError("the new-sequence target ownership changed")
            verify_target_tensor(ref, row, plan, sources["overlay"])
        elif row["id"] in original:
            if ref != original[row["id"]]:
                raise ValueError("the original target ownership changed")
            source_ref, source_row = source_rows[row["id"]]
            if source_row != row:
                raise ValueError("the original contextual training row changed")
            verify_target_tensor(ref, row, plan, source_ref)
        else:
            raise ValueError("an unowned target entered the reused mapping")
    return dict(result, fresh_targets=0, reused_targets=2199, reused_from=spec["parent_targets"],
                optimizer_updates=0, teacher_calls=0, codec_calls=0)


@contextmanager
def observation(run, context, row, answer):
    pair = []

    def capture(value):
        before = value["before"].float()
        difference = before[:, 0] - before[:, 1]
        pair.append(dict(mode=value["mode"], condition=value["condition"],
                         child_difference_norm=float(difference.norm()),
                         child_norms=before.norm(dim=-1).tolist(),
                         compact_shape=list(value["compact"].shape)))

    def criterion(head, states, labels, valid):
        loss = chunked_ce(head, states, labels, valid, context.options.head_chunk)
        run.reserve("diagnostic_head_applications", 1)
        with torch.no_grad():
            logits = head(states.detach()).float()
            predictions = logits.argmax(-1)[0].tolist()
            errors = torch.nn.functional.cross_entropy(
                logits[0, :len(answer)], labels[0, :len(answer)], reduction="none").tolist()
        if len(pair) != 1:
            raise ValueError("each native view must expose its actual pre-thirtieth-update pair once")
        context.separation_views.append(dict(
            id=row["id"], family=row["family"], valid_positions=len(answer),
            terminal=answer[-1] in run.plan["eos_ids"], predictions=predictions,
            correct=[a == b for a, b in zip(predictions, answer, strict=False)],
            ce_by_position=errors, pair=pair[0]))
        return loss, loss.new_zeros(()), {}

    with observed(context.model, run) as work, context.model.answer_separation.observation(capture):
        yield criterion
    context.separation_work.update(work)
