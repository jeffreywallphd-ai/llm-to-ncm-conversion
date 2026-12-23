"""Frozen state probes and registered bridge interventions after fixed fitting."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
import random

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .commitment_inference import backbone_calls
from .curriculum_training import model_fingerprint
from .goal_state_loss import basis_identity, readout_basis, readouts
from .goal_state_targets import READOUT_FIELDS, RESOLUTIONS
from .hierarchy_ablation import Arm, ContributionMask
from .interface_evaluation import EvaluationMeter
from .mechanism import parameter_stamp
from .opd_training import physical_updates
from .ordinary_evaluation import adapted
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, checked, read, reference, write
from .transfer_evaluation import logits_measure


MASKS = dict(early=Arm("goal_state_early", 0, 8), middle=Arm("goal_state_middle", 12, 20),
             late=Arm("goal_state_late", 24, 32))


class StateContributionMask(ContributionMask):
    """Use the existing physical intervention with this study's exact ranges."""

    def __init__(self, model, arm):
        if arm not in MASKS.values():
            raise ValueError("a registered goal-state bridge range is required")
        self.model, self.arm = model, arm
        self.handles, self.trace = [], []


def fixed_scores(logits, relation):
    result = []
    for depth, operations in enumerate(relation[key] for key in ("early", "middle", "late")):
        values = logits[depth].mean(1, keepdim=True) if depth == 0 else logits[depth]
        for operation in operations:
            for field in operation["fields"]:
                selected = values[0, operation["slot"], field["offset"]:field["offset"] + field["count"]]
                predicted = selected.gt(0).tolist() if field["kind"] == "flags" else int(selected.argmax())
                result.append(dict(depth=depth, name=field["name"], slot=operation["slot"],
                                   token_slot=operation.get("token_slot", operation["slot"]),
                                   target=field["value"], predicted=predicted, correct=predicted == field["value"]))
    return result


def first_canvas(run, backend, item, mode, basis):
    case = item["case"]
    variant, = case["variants"].values()
    prompt, truth = variant["prompt_ids"], variant["answer_ids"][:8]
    model = backend.model
    run.reserve("diagnostic_calls", 1)
    run.charge(source=len(prompt) + 8, answer=8, canvas=8, steps=1)
    ids = torch.tensor([prompt], device=next(model.parameters()).device)
    before = parameter_stamp(model)
    mask = nullcontext() if mode == "intact" else StateContributionMask(model, MASKS[mode])
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), mask, physical_updates(model) as updates:
        with backbone_calls(model) as actual:
            output = model(ids, torch.ones_like(ids, dtype=torch.bool), return_aux=True)
        if len(updates) != 32 or len(output.trace) != 36 or actual["calls"] != 1:
            raise ValueError("a diagnostic must retain one traversal and all 32 physical updates")
        logits = model.backbone.lm_head(output.answer_states)[0].float()
        measured = logits_measure(logits, truth, backend.blocked)
        masked = logits.clone()
        masked[:, backend.blocked] = -torch.inf
        top, tokens = masked.topk(2, dim=-1)
        margins = [float(masked[i, token] - top[i, int(tokens[i, 0] == token)]) for i, token in enumerate(truth)]
        value = dict(id=case["id"], root=case["root_id"], cohort=item["cohort"], mode=mode,
                     weights_sha256=backend.fingerprint, labels=item["probe_labels"],
                     **measured, margins=margins, hierarchy_updates=len(updates), backbone_calls=actual["calls"])
        if mode == "intact":
            values, normalized = readouts(output.cumulative_codes, basis)
            value.update(features=[code.mean(1)[0].cpu().tolist() for code in normalized],
                         fixed=fixed_scores(values, item["relation"]),
                         all_readouts=[code[0].cpu().tolist() for code in values],
                         mean_readouts=[code.mean(1)[0].cpu().tolist() for code in values])
    if parameter_stamp(model) != before:
        raise ValueError("a frozen diagnostic changed model parameters")
    return value


def ridge_probes(run, records):
    train = [row for row in records if row["mode"] == "intact" and row["cohort"] == "train"]
    intact = [row for row in records if row["mode"] == "intact"]
    if len(train) != 128 or len({row["root"] for row in train}) != 64:
        raise ValueError("ridge fitting requires exactly 64 whole training pairs")
    groups = defaultdict(list)
    for index, row in enumerate(train):
        groups[row["root"]].append(index)
    roots = sorted(groups)
    shuffled = roots[:]
    random.Random(20261225).shuffle(shuffled)
    permutation = dict(zip(roots, shuffled, strict=True))
    permuted = [None] * len(train)
    for root, indexes in groups.items():
        left = sorted(indexes, key=lambda i: train[i]["id"])
        right = sorted(groups[permutation[root]], key=lambda i: train[i]["id"])
        for a, b in zip(left, right, strict=True):
            permuted[a] = b
    result = {}
    for depth in range(3):
        features = np.asarray([row["features"][depth] for row in train], dtype=np.float64)
        if features.shape != (128, 384) or not np.isfinite(features).all():
            raise ValueError("finite frozen 384-wide training features required")
        mean = features.mean(0)
        centered = features - mean
        gram = centered.T @ centered + np.eye(384, dtype=np.float64)
        for task, classes in (("first_move", 4), ("alternatives", 3), ("distance", 5)):
            labels = np.asarray([row["labels"][task] for row in train], dtype=np.int64)
            for control in ("true", "permuted"):
                run.reserve("ridge_fits", 1)
                truth = labels if control == "true" else labels[permuted]
                target = np.eye(classes)[truth]
                target_mean = target.mean(0)
                weights = np.linalg.solve(gram, centered.T @ (target - target_mean))
                intercept = target_mean - mean @ weights
                majority = int(np.bincount(truth, minlength=classes).argmax())
                cohorts = {}
                for cohort in sorted({row["cohort"] for row in intact}):
                    rows = [row for row in intact if row["cohort"] == cohort and row["labels"][task] is not None]
                    if not rows:
                        continue
                    x = np.asarray([row["features"][depth] for row in rows], dtype=np.float64)
                    y = np.asarray([row["labels"][task] for row in rows], dtype=np.int64)
                    prediction = (x @ weights + intercept).argmax(1)
                    cohorts[cohort] = dict(correct=int((prediction == y).sum()), total=len(y),
                                           majority_correct=int((y == majority).sum()),
                                           classes=np.bincount(y, minlength=classes).tolist())
                result[f"{depth}/{task}/{control}"] = dict(cohorts=cohorts, ridge_lambda=1.0,
                    training_groups=64, training_queries=128, majority_class=majority,
                    fitted_sha256=sha256(weights.tobytes() + intercept.tobytes()).hexdigest())
    return result


def summarize(records):
    fixed, cross_depth, interventions = defaultdict(list), defaultdict(list), defaultdict(list)
    intact = {row["id"]: row for row in records if row["mode"] == "intact"}
    for row in records:
        if row["mode"] == "intact":
            for field in row["fixed"]:
                fixed[f"{row['cohort']}/{field['depth']}/{field['name']}"].append(field)
                offset, count = READOUT_FIELDS[field["name"]]
                for tap, size in enumerate(RESOLUTIONS):
                    values = row["mean_readouts"][tap]
                    if field["depth"]:
                        slot = next(i for i in range(size) if 8 * i // size <= field["token_slot"] < 8 * (i + 1) // size)
                        values = row["all_readouts"][tap][slot]
                    selected = values[offset:offset + count]
                    predicted = [value > 0 for value in selected] if isinstance(field["target"], list) else int(np.argmax(selected))
                    key = f"{row['cohort']}/target{field['depth']}/read{tap}/{field['name']}"
                    cross_depth[key].append(dict(target=field["target"], predicted=predicted,
                                                 correct=predicted == field["target"]))
        else:
            interventions[f"{row['cohort']}/{row['mode']}"].append((row, intact[row["id"]]))
    fields = {}
    for name, rows in [*fixed.items(), *(("cross/" + key, rows) for key, rows in cross_depth.items())]:
        counts = Counter(json.dumps(row["target"]) for row in rows)
        fields[name] = dict(correct=sum(row["correct"] for row in rows), total=len(rows),
                            majority_count=max(counts.values()), observed_target_counts=dict(counts))
        width = READOUT_FIELDS[name.rsplit("/", 1)[1]][1]
        if isinstance(rows[0]["target"], list):
            positives = [sum(row["target"][i] for row in rows) for i in range(width)]
            recovered = [sum(row["target"][i] and row["predicted"][i] for row in rows) for i in range(width)]
        else:
            positives = [sum(row["target"] == i for row in rows) for i in range(width)]
            recovered = [sum(row["target"] == i and row["correct"] for row in rows) for i in range(width)]
        present = [i for i, count in enumerate(positives) if count]
        fields[name].update(class_support=positives, class_recovered=recovered,
                            absent_classes=[i for i in range(width) if i not in present],
                            macro_recall=sum(recovered[i] / positives[i] for i in present) / len(present) if present else None)
    effects = {}
    for name, pairs in interventions.items():
        effects[name] = dict(queries=len(pairs),
            intact_exact=sum(all(b["correct"]) for _, b in pairs), masked_exact=sum(all(a["correct"]) for a, _ in pairs),
            prediction_changes=sum(a["predictions"] != b["predictions"] for a, b in pairs),
            intact_correct_slots=sum(sum(b["correct"]) for _, b in pairs),
            masked_correct_slots=sum(sum(a["correct"]) for a, _ in pairs),
            mean_margin_change=sum(sum(b["margins"]) - sum(a["margins"]) for a, b in pairs)
            / sum(len(a["margins"]) for a, _ in pairs))
    return dict(fixed_fields=fields, bridge_effects=effects,
                cross_depth_alignment="global early means; actual eligible token intervals for middle and late targets")


def diagnose(run, plan, arm, fitted):
    from .goal_state_evaluation import evaluation_inputs

    budget = EvaluationMeter(run)
    roster = checked(plan["goal_state"]["probes"], budget)
    basis = readout_basis()
    if basis_identity(basis) != plan["goal_state"]["basis"]["sha256"]:
        raise ValueError("diagnostic readout identity differs from the frozen training basis")
    assay = checked(plan["baseline_plan"], budget)
    profile = adapted(assay["profiles"][:1], arm, fitted)[0]
    evaluation = checked(reference(run.root / f"results-eval_{arm}.json", budget), budget)["result"]
    profiles, cases, _ = evaluation_inputs(plan, "eval_" + arm, fitted, budget)
    from .ordinary_evaluation import collect

    outcomes = collect(run.plan_ref, evaluation["cases"], profiles, cases, budget)
    deployed = {key[1]: body["views"][0]["predictions"] for key, body in outcomes.items()
                if key[0] == profile["id"] and key[3] == "gold_prefix"}
    jobs = []
    folder = run.root / "diagnostics" / arm
    for item in roster["records"]:
        modes = ("intact",) if item["cohort"] == "train" else ("intact", *MASKS)
        for mode in modes:
            contract = canonical([run.plan_ref, profile, item, mode, plan["goal_state"]["basis"]])
            path = folder / "cases" / (canonical([item["case"]["id"], mode]) + ".json")
            cached = read(path, budget) if path.exists() else None
            if cached is not None and (cached["contract"] != contract or cached["sha256"] != canonical(cached["body"])
                                        or cached["body"]["weights_sha256"] != profile["fingerprint"]):
                raise ValueError("a committed diagnostic changed its exact owner or content")
            jobs.append((item, mode, contract, path, cached))
    if len(jobs) != 1024:
        raise ValueError("the complete frozen diagnostic requires exactly 1024 canvases")
    records, refs, backend = [], [], None
    try:
        for item, mode, contract, path, cached in jobs:
            if cached is None:
                if backend is None:
                    budget.charge(model_loads=1)
                    backend = RealBackend(profile, plan, budget)
                    basis = basis.to(next(backend.model.parameters()).device)
                body = first_canvas(run, backend, item, mode, basis)
                if mode == "intact" and item["cohort"] != "train" and body["predictions"] != deployed[item["case"]["id"]]:
                    raise ValueError("intact probe predictions differ from the deployed first canvas")
                cached = dict(contract=contract, body=body, sha256=canonical(body))
                ref = write(path, cached, budget=budget)
                run.event("diagnostic_canvas", completed=len(records) + 1, total=1024)
            else:
                ref = reference(path, budget)
            records.append(cached["body"])
            refs.append(ref)
            if len(records) % 50 == 0 or len(records) == 1024:
                print(json.dumps(dict(probe=arm, completed=len(records), total=1024)), flush=True)
        if backend is not None:
            run.reserve("asset_read_bytes", 17_000_000_000)
            if model_fingerprint(backend.model, run.meter.check) != fitted["weights_sha256"]:
                raise ValueError("the full fixed model changed during mechanism diagnostics")
    finally:
        if backend is not None:
            backend.close()
    report = dict(status="completed", canvases=len(records), weights_sha256=fitted["weights_sha256"],
                  deployed_intact_comparisons=224, **summarize(records), ridge=ridge_probes(run, records),
                  scope="Frozen first-canvas readouts and out-of-distribution bridge interventions")
    ref = write(folder / "report.json", report, budget=budget)
    return dict(report=ref, cases=refs, diagnostic_calls=len(records), artifacts=[ref, *refs])
