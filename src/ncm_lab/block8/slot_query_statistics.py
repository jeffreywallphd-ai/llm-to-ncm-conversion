"""Whole-family child-event reductions from closed reference-history outputs."""

from collections import Counter, defaultdict
import math

import numpy as np

from .short_goal_replay import cohorts, pair_counts


def summarize(records, roster, eos_ids):
    cases = {case["id"]: case for case in roster["cases"] if case["role"] == "heldout_sequence"}
    expected = {(key, start) for key in cases for start in range(0, 48, 8)}
    found, tables, events, margins = {}, {}, defaultdict(dict), {}
    alphabet = {token for case in cases.values() if case["bank"] == "move"
                for token in case["row"]["answer_ids"] if token not in eos_ids}
    support = 0
    for body in records:
        key = body["record_id"], body["start"]
        if key not in expected or key in found:
            raise ValueError("a child reduction contains an unknown or repeated canvas")
        found[key] = body
        case = cases[key[0]]
        start = key[1]
        truth = case["row"]["answer_ids"][start:start+8]
        predictions = body["predictions"]
        if (body["reference_ids"] != truth or body["valid_positions"] != len(truth)
                or len(predictions) != 8 or len(body["alphabet_logits"]) != 8
                or any(len(row) != len(body["alphabet"]) for row in body["alphabet_logits"])
                or any(not math.isfinite(x) for row in body["alphabet_logits"] for x in row)):
            raise ValueError("the child reduction changed true support, physical predictions or finite logits")
        support += len(truth)
        for cohort in cohorts(case, start):
            counts = tables.setdefault(cohort, dict(slots=[Counter() for _ in range(8)],
                adjacent=[Counter() for _ in range(4)], late_pairs=dict(equal=Counter(), unequal=Counter())))
            for slot, (actual, expected_token) in enumerate(zip(predictions, truth, strict=False)):
                counts["slots"][slot].update(supported=1, wrong=actual != expected_token,
                    eos=expected_token in eos_ids, eos_errors=expected_token in eos_ids and actual != expected_token)
            for pair in range(4):
                slot = 2*pair
                if slot+1 >= len(truth):
                    continue
                labels, predicted = truth[slot:slot+2], predictions[slot:slot+2]
                measured = pair_counts(labels, predicted, alphabet)
                counts["adjacent"][pair].update(measured)
                eligible = all(15 <= token <= 24 for token in labels) if case["bank"] == "sort" else all(
                    token in alphabet for token in labels)
                if pair != 3 or not eligible:
                    continue
                name = "unequal" if labels[0] != labels[1] else "equal"
                counts["late_pairs"][name].update(measured)
                event = key[0]+"/"+str(start)+"/6"
                events[cohort+"/late_"+name][event] = dict(root=case["root_id"],
                    length=case["row"]["metadata"].get("length", 0), labels=labels, **measured)
                if cohort == "move_independent_later" and name == "unequal":
                    a, b = (body["alphabet"].index(token) for token in labels)
                    logits = body["alphabet_logits"]
                    margins[event] = dict(root=case["root_id"], length=case["row"]["metadata"]["length"],
                        value=logits[6][a]+logits[7][b]-logits[6][b]-logits[7][a])
    if set(found) != expected:
        raise ValueError("the complete held-out six-canvas child roster is required")
    converted = {name: dict(slots=[dict(row) for row in counts["slots"]],
        adjacent=[dict(row) for row in counts["adjacent"]],
        late_pairs={key: dict(row) for key, row in counts["late_pairs"].items()}) for name, counts in tables.items()}
    return dict(canvases=len(found), supported_positions=support,
                sequence=dict(tables=converted, events=dict(events)), margins=margins)


def margin_contrast(left, right, families, bootstrap):
    if set(left) != set(right):
        raise ValueError("signed-margin comparisons require identical supported occasions")
    chosen = {key: row for key, row in families.items() if row["pattern"] == "independent"}
    if not chosen:
        raise ValueError("signed-margin comparisons require their whole independent-movement family support")
    metadata = {key: row["length"] for key, row in chosen.items()}
    sums, counts = dict.fromkeys(chosen, 0.), dict.fromkeys(chosen, 0)
    for key, own in left.items():
        other = right[key]
        if own["root"] != other["root"] or own["length"] != other["length"] or own["root"] not in chosen:
            raise ValueError("a margin changed its whole-family or stratum binding")
        sums[own["root"]] += own["value"]-other["value"]
        counts[own["root"]] += 1
    keys, matrix, identity = bootstrap.matrix(metadata)
    numerator = np.asarray([sums[key] for key in keys], dtype=np.float64)
    denominator = np.asarray([counts[key] for key in keys], dtype=np.int64)
    bootstrap.budget.charge(scalar_reductions=2*bootstrap.draws*len(keys))
    sampled_counts = denominator[matrix].sum(1)
    valid = sampled_counts > 0
    samples = np.sort(numerator[matrix].sum(1)[valid]/sampled_counts[valid])
    defined = bool(denominator.sum() and valid.all())
    return dict(families=len(keys), occasions=int(denominator.sum()),
        mean=float(numerator.sum()/denominator.sum()) if denominator.sum() else None,
        interval=[float(samples[124]), float(samples[4874])] if defined else None,
        defined=defined, undefined_draws=int((~valid).sum()), zero_opportunity_roots=sum(value == 0 for value in counts.values()),
        whole_family_sums=sums, whole_family_opportunities=counts,
        seed=bootstrap.seed, resamples=bootstrap.draws, draw_matrix=identity)


def localization(zero, folded):
    if set(zero) != set(folded):
        raise ValueError("dense and folded localization require every identical canvas")
    matches = support = 0
    for key, body in zero.items():
        other = folded[key]
        if body["reference_ids"] != other["reference_ids"] or body["valid_positions"] != other["valid_positions"]:
            raise ValueError("dense and folded localization changed actual label support")
        valid = body["valid_positions"]
        matches += sum(a == b for a, b in zip(body["predictions"][:valid], other["predictions"][:valid], strict=True))
        support += valid
    return dict(matches=matches, supported=support, agreement=matches/support)
