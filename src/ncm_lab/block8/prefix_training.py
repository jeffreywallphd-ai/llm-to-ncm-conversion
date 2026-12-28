"""Exact target ownership, private initialization and unchanged-loss observations."""

from contextlib import contextmanager
from pathlib import Path

import torch

from . import panel_evaluation as panels
from .curriculum_training import targets as fresh_targets
from .interface_evaluation import EvaluationMeter
from .latent_weight_recovery import fingerprint_tree
from .prefix_work import observed
from .relation_training import parity_observe, targets as verified_parent_targets, verify_parity
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import canonical, checked
from ncm_lab.training.losses import chunked_ce


def targets(run, plan):
    budget = EvaluationMeter(run)
    spec = plan["prefix_scan"]
    parent = bounded_input(spec["parent"], budget)
    original = verified_parent_targets(run, dict(parent, learned_relations=dict(
        parent=spec["parent"], parent_audit=spec["parent_audit"])))
    fresh_rows = bounded_input(spec["overlay"], budget)["records"]
    rows = bounded_input(plan["corpus"], budget)["records"]
    old_rows = bounded_input(parent["corpus"], budget)["records"]
    if (len(fresh_rows) != 512 or rows != [*old_rows, *fresh_rows]
            or any(row["split"] != "train" for row in fresh_rows)
            or any(plan[key] != parent[key] for key in ("teacher", "codec", "original_dataset"))):
        raise ValueError("exact original and new training-only contextual target owners are required")
    run.reserve("asset_read_bytes", 128 * 1024**3)
    run.reserve("teacher_calls", len(fresh_rows) + 5 * len(spec["alignment"]))
    fresh = fresh_targets(run, dict(plan, corpus=spec["overlay"]),
                          alignment_ids=spec["alignment"], alignment_limit=8)
    if (fresh["scales"] != original["scales"] or len(fresh["targets"]) != 512
            or len(fresh["independent_prefix_alignment"]) != 8
            or not fresh["teacher_frozen"] or not fresh["codec_frozen"]
            or set(fresh["targets"]) & set(original["targets"])):
        raise ValueError("the new target overlay changed frozen scales, alignment or original ownership")
    if set(fresh["targets"]) != {row["id"] for row in fresh_rows}:
        raise ValueError("every new training row requires exactly one owned target")
    for row in fresh_rows:
        ref = fresh["targets"][row["id"]]
        value = checked(ref, budget)
        run.reserve("asset_read_bytes", 2 * Path(value["tensor"]["manifest"]).stat().st_size)
        verify_target_tensor(ref, row, plan, spec["overlay"])
    return dict(fresh, targets=original["targets"] | fresh["targets"],
                artifacts=[*original["artifacts"], *fresh["artifacts"]], reused_targets=1687, fresh_targets=512,
                original_alignment=original["independent_prefix_alignment"], target_sources=dict(
                    original=spec["parent"], overlay=spec["overlay"],
                    original_targets=original["targets"], overlay_targets=fresh["targets"]))


def initialize(run, model, corpus, arm):
    spec = run.plan["prefix_scan"]
    if arm not in ("local", "prefix"):
        raise ValueError("a separately initialized local or prefix arm is required")
    rows = {row["id"]: row for row in corpus["records"]}
    gate = run.name in ("gate_" + arm, "restore_" + arm)
    parity_rows = [min(rows.values(), key=lambda row: (len(row["prompt_ids"]), row["id"])),
                   max(rows.values(), key=lambda row: (len(row["prompt_ids"]), row["id"]))]
    before = parity_observe(run, model, parity_rows) if gate else None
    model.enable_prefix_scan(spec["models"][arm])
    added = {name: parameter for name, parameter in model.named_parameters() if name.startswith("prefix_scan.")}
    actual = fingerprint_tree(added, run.meter.check)
    if actual != spec["initialized_parameters"]:
        raise ValueError("the actual private FP32 initialization differs from its sealed bytes")
    evidence = dict(base_fingerprint=run.plan["expected_initial_fingerprint"],
                    added_parameters=actual, model_spec=spec["models"][arm])
    if gate:
        with observed(model, run):
            after = parity_observe(run, model, parity_rows)
        evidence["parity"] = verify_parity(before, after)
    run.save(run.path / "prefix-initialization.json", evidence)


def before_update(context):
    context.prefix_views = []
    context.prefix_before = {name: parameter.detach().clone() for name, parameter
                             in context.model.prefix_scan.named_parameters()}


@contextmanager
def backbone_observation(run, context):
    """Precharge bounded original-layer traversals and observe backward replays."""
    if hasattr(context, "prefix_execution_phase"):
        raise ValueError("original-layer observations cannot nest")
    layers = context.model.backbone.model.layers
    if len(layers) != 36:
        raise ValueError("the declared 36 original backbone layers are required")
    replay = bool(context.model.architecture.activation_checkpointing and torch.is_grad_enabled())
    traversals = 8 if getattr(context, "arm", None) in ("causal_copy", "causal") else 16
    maximum = dict(forward=traversals, backward=traversals if replay else 0)
    run.reserve("training_original_forward_layers", 36 * maximum["forward"])
    run.reserve("training_original_backward_replay_layers", 36 * maximum["backward"])
    counts = {phase: [0] * 36 for phase in maximum}
    hooks = []

    def observer(index):
        def capture(_module, _inputs):
            phase = context.prefix_execution_phase
            if phase not in maximum or counts[phase][index] >= maximum[phase]:
                raise ValueError("an original layer exceeded its precharged forward or replay bound")
            counts[phase][index] += 1
        return capture

    context.prefix_execution_phase = "forward"
    try:
        for index, layer in enumerate(layers):
            hooks.append(layer.register_forward_pre_hook(observer(index)))
        yield counts
        if any(values != [maximum[phase]] * 36 for phase, values in counts.items()):
            raise ValueError("the update omitted a native, anchor or checkpoint-replay layer traversal")
    finally:
        for hook in hooks:
            hook.remove()
        del context.prefix_execution_phase


@contextmanager
def observation(run, context, row, answer):
    module = context.model.prefix_scan
    statistics = []

    def criterion(head, states, labels, valid):
        loss = chunked_ce(head, states, labels, valid, context.options.head_chunk)
        run.reserve("diagnostic_head_applications", 1)
        with torch.no_grad():
            logits = head(states.detach()).float()
            predicted = logits.argmax(-1)[0].tolist()
            errors = torch.nn.functional.cross_entropy(logits[0, :len(answer)], labels[0, :len(answer)],
                                                       reduction="none").tolist()
        context.prefix_views.append(dict(id=row["id"], family=row["family"], valid_positions=len(answer),
                                         terminal=answer[-1] in run.plan["eos_ids"],
                                         predictions=predicted, correct=[a == b for a, b in zip(predicted, answer, strict=False)],
                                         ce_by_position=errors, computation=statistics.copy()))
        return loss, loss.new_zeros(()), {}

    with observed(context.model, run), module.training_observation(statistics.append):
        yield criterion


def gradient_trace(context):
    return {name: dict(norm=float(parameter.grad.float().norm()),
                       nonzero=int(parameter.grad.count_nonzero()))
            for name, parameter in context.model.prefix_scan.named_parameters()}


def after_update(context, gradients):
    changes = {name: float((parameter.detach() - context.prefix_before[name]).norm())
               for name, parameter in context.model.prefix_scan.named_parameters()}
    del context.prefix_before
    if context.state["step"] >= 2 and any(value["nonzero"] == 0 for value in gradients.values()):
        raise ValueError("every added affine tensor requires a live upstream gradient after the zero-output first update")
    return dict(gradients_after_clipping=gradients, parameter_change_norm=changes,
                views=context.prefix_views.copy())


def verify_target_tensor(ref, row, plan, source_ref):
    value = checked(ref)
    fine = torch.load(panels.checked(value["tensor"]), map_location="cpu", weights_only=True)["fine"]
    if (value["contract"] != canonical([source_ref, row, plan["codec"], plan["teacher"]])
            or value["positions"] != len(row["answer_ids"]) or fine.shape != (len(row["answer_ids"]), 384)
            or fine.dtype != torch.float32
            or fine.requires_grad or not bool(fine.isfinite().all()) or not value["teacher_frozen"]
            or not value["codec_frozen"] or Path(value["tensor"]["manifest"]).stat().st_size > 1024**2):
        raise ValueError("the owned contextual target has invalid frozen tensor geometry")
    return fine
