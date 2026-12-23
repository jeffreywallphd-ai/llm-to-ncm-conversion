"""Own state sidecars, frozen targets and the matched loss-only intervention."""

from contextlib import contextmanager
from pathlib import Path

import torch

from . import panel_evaluation as runtime
from .concentration_plan import owned
from .constraint_data import view_key
from .curriculum_training import targets
from .goal_state_loss import basis_identity, capture_native_codes, readout_basis, relation_loss
from .structured_eval.runtime import canonical, checked
from ncm_lab.training.losses import chunked_ce


def configure_relations(context, plan):
    contract = plan["goal_state"]
    states = checked(contract["states"])
    if states["corpus"] != plan["corpus"] or states["draws"] != plan["draws"]:
        raise ValueError("verified state labels differ from the exact fitting corpus and views")
    basis = readout_basis()
    if basis_identity(basis) != contract["basis"]["sha256"]:
        raise ValueError("the actual fixed readout differs from its frozen FP32 identity")
    context.relation_basis = basis.to(next(context.model.parameters()).device)
    context.relation_targets = states["targets"]
    context.relation_coefficient = contract["relation_coefficients"][context.arm]
    context.goal_pairs = {member: pair for pair in checked(contract["panel"])["pairs"] for member in pair["members"]}
    context.goal_diagnostics = []


@contextmanager
def state_criterion(run, context, draw, answer):
    target = context.relation_targets.get(view_key(draw))
    row = context.records[draw["id"]]
    if row["family"] in ("maze", "sudoku") and target is None:
        raise ValueError("a scheduled structured view is missing its verified state sidecar")
    if target is not None and (target["draw"] != draw or target["answer_ids"] != answer):
        raise ValueError("relation labels changed their actual token alignment")
    with capture_native_codes(context.model) as captured:
        def criterion(head, states, labels, valid):
            text = chunked_ce(head, states, labels, valid, context.options.head_chunk)
            auxiliary, components = relation_loss(captured["codes"], target, context.relation_basis)
            if target is not None and target["eligible"]:
                entry = dict(id=row["id"], root=row["group_id"], family=row["family"], start=draw["start"],
                             eligible=target["eligible"])
                if row["family"] == "maze" and draw["start"] == 0:
                    run.reserve("diagnostic_head_applications", 1)
                    with torch.no_grad():
                        prediction = head(states).float().argmax(-1)[0].tolist()
                    leading = 0
                    for a, b in zip(prediction, answer, strict=False):
                        if a != b:
                            break
                        leading += 1
                    pair = context.goal_pairs.get(row["id"])
                    entry.update(predictions=prediction, first_eight_exact=leading >= 8, leading=min(leading, 8))
                    if pair is not None:
                        stop = pair["pivot"] + 2
                        entry.update(pair=pair["root"], through_pivot=prediction[:stop] == answer[:stop],
                                     focal=pair["focal"])
                context.goal_diagnostics.append(entry)
            return text, context.relation_coefficient * auxiliary, dict(state_loss=auxiliary, **components)

        yield criterion


def goal_targets(run, plan):
    contract = plan["goal_state"]
    parent_ref = contract["parent"]
    parent = checked(parent_ref)
    if any(plan[key] != parent[key] for key in ("teacher", "codec", "original_dataset")):
        raise ValueError("goal-state targets require the identical frozen teacher and codec")
    prior = owned(parent_ref, parent, "targets", contract["original_targets"])
    old = checked(contract["original_target_corpus"])
    overlay = checked(contract["overlay"])
    if checked(plan["corpus"])["records"] != old["records"] + overlay["records"]:
        raise ValueError("the old and new exact target rows must form the complete fitting corpus")
    source_refs = (parent["orientation"]["original_target_corpus"], parent["orientation"]["overlay"])
    sources = {row["id"]: (ref, row) for ref in source_refs for row in checked(ref)["records"]}
    if (len(sources), len(prior["targets"]), len(overlay["records"])) != (1303, 1303, 384):
        raise ValueError("goal-state targets require all 1303 prior and 384 fresh rows")
    run.reserve("asset_read_bytes", 2 * 1024**3)
    for row in old["records"]:
        source_ref, original = sources[row["id"]]
        value = checked(prior["targets"][row["id"]])
        if (row != original or value["contract"] != canonical([source_ref, row, plan["codec"], plan["teacher"]])
                or value["positions"] != len(row["answer_ids"]) or not value["teacher_frozen"]
                or not value["codec_frozen"] or Path(value["tensor"]["manifest"]).stat().st_size > 1024**2):
            raise ValueError("a reused frozen target changed its original row contract")
        runtime.checked(value["tensor"])
    groups = {}
    for row in overlay["records"]:
        source = row["evaluation_row"]
        key = len(source["truth"]["maze"]), source["truth"]["distance"], source["lineage"]["pivot"]
        groups.setdefault(key, []).append(row)
    alignment = [min(groups[key], key=lambda row: canonical([20261223, "alignment", row["id"]]))["id"]
                 for key in sorted(groups)]
    if len(alignment) != 8:
        raise ValueError("alignment witnesses must cover all eight size, distance and pivot cells")
    run.reserve("asset_read_bytes", 128 * 1024**3)
    run.reserve("teacher_calls", 384 + 5 * len(alignment))
    fresh = targets(run, dict(plan, corpus=contract["overlay"]), alignment_ids=alignment, alignment_limit=8)
    if fresh["scales"] != prior["scales"] or set(fresh["targets"]) != {row["id"] for row in overlay["records"]}:
        raise ValueError("the new frozen rows differ from the registered codec contract")
    return dict(fresh, targets=prior["targets"] | fresh["targets"],
                artifacts=[*prior["artifacts"], *fresh["artifacts"]], reused_targets=1303, fresh_targets=384,
                target_sources=dict(prior=contract["original_targets"], corpus=contract["original_target_corpus"],
                                    overlay=contract["overlay"], overlay_targets=fresh["targets"]),
                prior_prefix_alignment=prior["independent_prefix_alignment"])
