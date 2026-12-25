"""Exact frozen-target reuse and before-update native parity admission."""

from pathlib import Path

import torch

from . import panel_evaluation as panels
from .concentration_plan import owned
from .interface_evaluation import EvaluationMeter
from .opd_training import physical_updates
from .spatial_input_plan import bounded_input
from .spatial_input_training import target_sources
from .structured_eval.runtime import canonical, checked, reference


def targets(run, plan):
    budget = EvaluationMeter(run)
    spec = plan["learned_relations"]
    parent_ref = spec["parent"]
    parent = bounded_input(parent_ref, budget)
    parent_root = Path(parent_ref["manifest"]).parent
    prior_ref = reference(parent_root / "results-targets.json", budget)
    prior = owned(parent_ref, parent, "targets", prior_ref, budget)
    if any(plan[key] != parent[key] for key in ("corpus", "draws", "teacher", "codec", "original_dataset")):
        raise ValueError("frozen-code reuse requires identical full source and target geometry")
    rows = bounded_input(plan["corpus"], budget)["records"]
    source_rows = target_sources(parent, budget)
    overlay_ref = parent["spatial_input"]["overlay"]
    overlay = {row["id"]: row for row in bounded_input(overlay_ref, budget)["records"]}
    if len(rows) != 1687 or len(overlay) != 494 or len(prior["targets"]) != 1687:
        raise ValueError("the complete predecessor target ownership is required")
    actual_bytes = 0
    for row in rows:
        source_ref, source_row = (overlay_ref, overlay[row["id"]]) if row["id"] in overlay else source_rows[row["id"]]
        value = checked(prior["targets"][row["id"]], budget)
        size = Path(value["tensor"]["manifest"]).stat().st_size
        if (source_row != row or value["contract"] != canonical([source_ref, row, plan["codec"], plan["teacher"]])
                or value["positions"] != len(row["answer_ids"]) or not value["teacher_frozen"]
                or not value["codec_frozen"] or not 0 < size <= 1024**2):
            raise ValueError("a target differs from its exact immutable contextual source")
        run.reserve("asset_read_bytes", 2 * size)
        fine = torch.load(panels.checked(value["tensor"]), map_location="cpu", weights_only=True)["fine"]
        if (fine.shape != (len(row["answer_ids"]), 384) or fine.requires_grad
                or not fine.is_floating_point() or not bool(fine.isfinite().all())):
            raise ValueError("an actual frozen target has invalid length, dtype or values")
        actual_bytes += size
        del fine
    alignment = prior["independent_prefix_alignment"]
    if (len(alignment) != 8 or set(alignment) != set(parent["spatial_input"]["alignment"])
            or any(value["policy"] != "same_geometry_causal_alignment_v1" or not value["cache_exact"]
                   for value in alignment.values())):
        raise ValueError("the identical eight actual frozen-target alignment witnesses are required")
    return dict(prior, reused_targets=1687, fresh_targets=0, teacher_calls=0, actual_target_bytes=actual_bytes,
                provenance=dict(publication=prior_ref, audit=spec["parent_audit"],
                                independent_prefix_alignment="exact contextual reuse"),
                artifacts=list(prior["targets"].values()))


def parity_inputs(records):
    active = max((row for row in records.values() if row["family"] == "maze"),
                 key=lambda row: (len(row["prompt_ids"]), row["id"]))
    inactive = max((row for row in records.values() if row["family"] not in ("maze", "graph", "sudoku", "conceptarc")),
                   key=lambda row: (len(row["prompt_ids"]), row["id"]))
    return [active, inactive]


def parity_observe(run, model, rows):
    model.eval()
    results = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for row in rows:
            ids = row["prompt_ids"]
            run.charge(source=len(ids) + 8, answer=0, canvas=8, steps=1)
            if model.relations is not None:
                from .relation_work import reserve

                reserve(run, ids)
            prefix = torch.tensor([ids], device=device)
            with physical_updates(model) as updates:
                value = model(prefix, torch.ones_like(prefix, dtype=torch.bool), return_aux=True)
            if len(updates) != 32 or len(value.cumulative_codes) != 16:
                raise ValueError("zero-B parity must execute every original refinement and latent output")
            results.append(dict(id=row["id"], states=value.answer_states.detach().cpu(),
                                levels=[level.detach().cpu() for level in value.cumulative_codes], trace=value.trace))
    return results


def verify_parity(before, after):
    if len(before) != 2 or len(after) != 2:
        raise ValueError("active and inactive zero-B parity inputs are required")
    for left, right in zip(before, after, strict=True):
        if (left["id"] != right["id"] or left["trace"] != right["trace"]
                or not torch.equal(left["states"], right["states"])
                or any(not torch.equal(a, b) for a, b in zip(left["levels"], right["levels"], strict=True))):
            raise ValueError("the zero-initialized read changed native answer states or hierarchy outputs")
    return dict(status="passed", exact=True, examples=[row["id"] for row in before], native_calls=4)
