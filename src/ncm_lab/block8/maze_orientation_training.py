"""Merge the original exact cache with fresh codes for the orientation overlay."""

from .concentration_plan import owned
from .curriculum_training import targets
from .structured_eval.runtime import checked


def orientation_targets(run, plan):
    from .interface_study import verify_reused_targets

    study = plan["orientation"]
    parent_ref = study["parent"]
    parent = checked(parent_ref)
    original, overlay = checked(study["original_target_corpus"]), checked(study["overlay"])
    corpus = checked(plan["corpus"])
    kept, changed = original["records"], overlay["records"]
    if (any(plan[key] != parent[key] for key in ("teacher", "codec", "original_dataset"))
            or study["original_target_corpus"] != parent["corpus"] or len(changed) != 48
            or corpus["records"] != kept+changed
            or len({row["id"] for row in corpus["records"]}) != len(corpus["records"])):
        raise ValueError("exact original and transposed target row contracts required")
    prior = owned(parent_ref, parent, "targets", study["original_targets"])
    prior = verify_reused_targets(run, parent, prior)
    if any(checked(ref)["original_dataset"] != plan["original_dataset"] for ref in prior["targets"].values()):
        raise ValueError("reused codec targets have a different original dataset")
    old_prompts = {row["id"]: len(row["prompt_ids"]) for row in kept}
    representatives = {}
    for row in changed:
        delta = len(row["prompt_ids"]) - old_prompts[row["id"].removesuffix("-transpose")]
        if delta:
            representatives.setdefault((row["difficulty"], delta > 0), row["id"])
    if len(representatives) != 4:
        raise ValueError("target alignment must cover both sizes and prompt-length change directions")
    run.reserve("asset_read_bytes", 128*1024**3)
    run.reserve("teacher_calls", len(changed)+5*len(representatives))
    fresh = targets(run, dict(plan, corpus=study["overlay"]), alignment_ids=tuple(representatives.values()))
    if fresh["scales"] != prior["scales"] or set(fresh["targets"]) != {row["id"] for row in changed}:
        raise ValueError("the new orientation targets changed the original frozen codec contract")
    return dict(fresh, targets=prior["targets"] | fresh["targets"],
                artifacts=[*prior["artifacts"], *fresh["artifacts"]],
                target_sources=dict(original=study["original_targets"], original_corpus=study["original_target_corpus"],
                                    overlay=study["overlay"], overlay_targets=fresh["targets"]),
                reused_targets=len(kept), fresh_targets=len(changed),
                prior_prefix_alignment=prior["independent_prefix_alignment"])
