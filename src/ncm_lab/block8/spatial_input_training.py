"""Reuse exact non-maze targets and prepare changed-context frozen codes."""

from pathlib import Path

import torch

from . import panel_evaluation as panels
from .concentration_plan import owned
from .curriculum_training import targets
from .interface_evaluation import EvaluationMeter
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import canonical, checked


def target_sources(parent, budget=None):
    orientation = bounded_input(parent["goal_state"]["parent"], budget)
    references = (orientation["orientation"]["original_target_corpus"],
                  orientation["orientation"]["overlay"], parent["goal_state"]["overlay"])
    sources = {}
    for ref in references:
        for row in bounded_input(ref, budget)["records"]:
            if row["id"] in sources:
                raise ValueError("the original target lineage contains repeated row IDs")
            sources[row["id"]] = ref, row
    if len(sources) != 1687:
        raise ValueError("all 1687 original frozen row contracts are required")
    return sources


def spatial_targets(run, plan):
    budget = EvaluationMeter(run)
    contract = plan["spatial_input"]
    parent_ref = contract["parent"]
    parent = bounded_input(parent_ref, budget)
    if any(plan[key] != parent[key] for key in ("teacher", "codec", "original_dataset")):
        raise ValueError("the exact original frozen teacher and codec are required")
    prior = owned(parent_ref, parent, "targets", contract["publications"]["targets"], budget)
    previous = bounded_input(contract["original_corpus"], budget)
    corpus = bounded_input(plan["corpus"], budget)
    overlay = bounded_input(contract["overlay"], budget)
    changed = {row["id"]: row for row in overlay["records"]}
    old = {row["id"]: row for row in previous["records"]}
    if (len(corpus["records"]), len(changed), set(prior["targets"])) != (1687, 494, set(old)):
        raise ValueError("the complete 494-row changed-context overlay differs")
    original_sources = target_sources(parent, budget)
    reused = {}
    for row in corpus["records"]:
        original = old[row["id"]]
        if row["id"] in changed:
            if row != changed[row["id"]] or row != dict(original, prompt_ids=row["prompt_ids"]):
                raise ValueError("the changed training factor must be restricted to public prompt IDs")
            continue
        source_ref, source_row = original_sources[row["id"]]
        ref = prior["targets"][row["id"]]
        value = checked(ref, budget)
        size = Path(value["tensor"]["manifest"]).stat().st_size
        if (row != original or row != source_row
                or value["contract"] != canonical([source_ref, row, plan["codec"], plan["teacher"]])
                or value["positions"] != len(row["answer_ids"]) or not value["teacher_frozen"]
                or not value["codec_frozen"] or not 0 < size <= 1024**2):
            raise ValueError("a reused target differs from its exact original context or frozen owner")
        run.reserve("asset_read_bytes", 2 * size)
        fine = torch.load(panels.checked(value["tensor"]), map_location="cpu", weights_only=True)["fine"]
        if (fine.shape != (len(row["answer_ids"]), 384) or fine.requires_grad
                or not fine.is_floating_point() or not bool(fine.isfinite().all())):
            raise ValueError("a reused detached target has the wrong actual tensor length or values")
        reused[row["id"]] = ref
        del fine
    if len(reused) != 1193 or set(reused) & set(changed):
        raise ValueError("exactly 1193 unchanged contexts must be reused")
    alignment = contract["alignment"]
    if len(alignment) != 8 or not set(alignment) <= set(changed):
        raise ValueError("all eight alignment witnesses must use changed maze prompts")
    run.reserve("asset_read_bytes", 128 * 1024**3)
    run.reserve("teacher_calls", len(changed) + 5 * len(alignment))
    fresh = targets(run, dict(plan, corpus=contract["overlay"]), alignment_ids=alignment, alignment_limit=8)
    if (fresh["scales"] != prior["scales"] or set(fresh["targets"]) != set(changed)
            or len(fresh["independent_prefix_alignment"]) != 8
            or not fresh["teacher_frozen"] or not fresh["codec_frozen"]):
        raise ValueError("the new target overlay changed its frozen codec or alignment contract")
    return dict(fresh, targets=reused | fresh["targets"],
                artifacts=[*reused.values(), *fresh["artifacts"]], reused_targets=1193, fresh_targets=494,
                target_sources=dict(prior=contract["publications"]["targets"],
                                    original_corpus=contract["original_corpus"], overlay=contract["overlay"],
                                    reused_targets=reused, overlay_targets=fresh["targets"]),
                prior_prefix_alignment=prior["independent_prefix_alignment"])
