"""Frozen per-context targets with explicit inherited and new row owners."""

from pathlib import Path

from .concentration_plan import owned
from .curriculum_training import targets as build_targets
from .interface_evaluation import EvaluationMeter
from .prefix_training import verify_target_tensor
from .separation_training import targets as verify_inherited
from .short_goal_io import read_index
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import checked


def fresh(run, plan, size):
    if size not in ("9", "13"):
        raise ValueError("a registered contextual-target board size is required")
    budget, spec = EvaluationMeter(run), plan["short_goal"]
    source = spec["overlays"][size]
    rows = read_index(source, budget=budget)["records"]
    witnesses = spec["alignment"][size]
    if len(rows) != 1280 or len(set(witnesses)) != 6 or not set(witnesses) <= {row["id"] for row in rows}:
        raise ValueError("the complete size overlay and six contextual alignment witnesses are required")
    run.reserve("target_model_loads", 2)
    run.reserve("teacher_calls", len(rows) + 5 * len(witnesses))
    run.reserve("codec_calls", len(rows) + 6 * len(witnesses))
    run.reserve("asset_read_bytes", 128 * 1024**3)
    result = build_targets(run, dict(plan, corpus=source), alignment_ids=witnesses, alignment_limit=6)
    if (len(result["targets"]) != 1280 or len(result["independent_prefix_alignment"]) != 6
            or not result["teacher_frozen"] or not result["codec_frozen"]):
        raise ValueError("every contextual target requires its frozen aligned teacher and codec")
    for row in rows:
        ref = result["targets"][row["id"]]
        tensor = checked(ref, budget)["tensor"]
        run.reserve("asset_read_bytes", 2 * Path(tensor["manifest"]).stat().st_size)
        verify_target_tensor(ref, row, plan, source)
    return dict(result, source_corpus=source, size=int(size), fresh_targets=1280,
                source_owners={row["id"]: source for row in rows}, optimizer_updates=0)


def inherited_owners(source, budget):
    from .spatial_input_training import target_sources

    previous = bounded_input(source["original"], budget)
    owners = target_sources(previous, budget)
    overlay = previous["spatial_input"]["overlay"]
    owners.update({row["id"]: (overlay, row) for row in bounded_input(overlay, budget)["records"]})
    new_overlay = source["overlay"]
    owners.update({row["id"]: (new_overlay, row) for row in bounded_input(new_overlay, budget)["records"]})
    return owners


def merge(run, plan):
    from .short_goal_study import publication

    budget, spec = EvaluationMeter(run), plan["short_goal"]
    previous = bounded_input(spec["original_target_plan"], budget)
    inherited = owned(spec["original_target_plan"], previous, "targets",
                      spec["original_target_publication"], budget)
    verified = verify_inherited(run, previous)
    if inherited["targets"] != verified["targets"] or inherited["scales"] != verified["scales"]:
        raise ValueError("the exact independently verified inherited target mapping changed")
    sources = inherited_owners(inherited["target_sources"], budget)
    targets = dict(inherited["targets"])
    owners = {key: value[0] for key, value in sources.items()}
    if len(targets) != 2199 or sources.keys() != targets.keys():
        raise ValueError("all 2199 inherited rows require their exact contextual source owner")
    alignment, artifacts = {}, [spec["original_target_publication"]]
    for size in ("9", "13"):
        value = publication(run.root, "targets_" + size, plan, budget)
        if (value is None or value["source_corpus"] != spec["overlays"][size]
                or value["scales"] != inherited["scales"] or value["fresh_targets"] != 1280
                or set(value["targets"]) & set(targets)
                or not value["teacher_frozen"] or not value["codec_frozen"]):
            raise ValueError("the two closed target overlays must have disjoint rows and identical frozen scales")
        targets.update(value["targets"])
        owners.update(value["source_owners"])
        alignment[size] = value["independent_prefix_alignment"]
        artifacts.extend(value["artifacts"])
    rows = read_index(plan["corpus"], budget=budget)["records"]
    if len(targets) != 4759 or targets.keys() != {row["id"] for row in rows} or owners.keys() != targets.keys():
        raise ValueError("the joined target mapping lost a complete contextual row or its source owner")
    for row in rows:
        if row["id"] in sources and row != sources[row["id"]][1]:
            raise ValueError("an inherited target row changed during the contextual-goal join")
        tensor = checked(targets[row["id"]], budget)["tensor"]
        run.reserve("asset_read_bytes", 2 * Path(tensor["manifest"]).stat().st_size)
        verify_target_tensor(targets[row["id"]], row, plan, owners[row["id"]])
    return dict(targets=targets, scales=inherited["scales"], source_owners=owners,
        original_target_sources=inherited["target_sources"], fresh_targets=2560, reused_targets=2199,
        original_target_publication=spec["original_target_publication"],
        independent_prefix_alignment=alignment, teacher_frozen=True, codec_frozen=True,
        pointwise_gold_prefix_reuse=True, optimizer_updates=0, artifacts=artifacts)
