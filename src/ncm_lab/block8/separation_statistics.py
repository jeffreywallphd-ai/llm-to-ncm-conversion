"""Whole-family sequence and ordered-child measurements with fixed denominators."""

from collections import Counter, defaultdict
import math
import random
import statistics

from .goal_state_statistics import paired_statistics


SEED = 20261227


def sequence_contrast(left, right, budget, *, bank=None, pattern=None):
    selected = {key: value for key, value in left["pairs"].items()
                if (bank is None or value["bank"] == bank) and (pattern is None or value["pattern"] == pattern)}
    metadata = {key: (value["bank"], value["edit"], value.get("length", 0)) for key, value in selected.items()}
    return paired_statistics({key: value["complete"] for key, value in selected.items()},
                             {key: right["pairs"][key]["complete"] for key in selected}, metadata, budget, seed=SEED)


def continuous(values, metadata, budget):
    if not values or set(values) != set(metadata) or any(not math.isfinite(value) for value in values.values()):
        raise ValueError("finite matched whole-family observations are required")
    strata = defaultdict(list)
    for key in sorted(values):
        strata[metadata[key]].append(values[key])
    budget.charge(bootstrap_draws=5000 * len(values))
    rng = random.Random(SEED)
    samples = sorted(sum(rng.choice(group) for group in strata.values() for _ in group) / len(values)
                     for _ in range(5000))
    total = sum(values.values())
    return dict(families=len(values), mean=statistics.mean(values.values()),
                positive=sum(value > 0 for value in values.values()), negative=sum(value < 0 for value in values.values()),
                ties=sum(value == 0 for value in values.values()), interval=[samples[124], samples[4874]],
                leave_one_family_mean=[(total - max(values.values())) / (len(values) - 1),
                                       (total - min(values.values())) / (len(values) - 1)] if len(values) > 1 else None,
                seed=SEED, resamples=5000, nominal_multiple_comparisons_unadjusted=True)


def event_contrast(left, right, budget):
    if set(left) != set(right) or not left:
        raise ValueError("event comparisons require every identical fixed occasion")
    families = defaultdict(list)
    lengths = {}
    gains = losses = 0
    for key in sorted(left):
        own, prior = left[key], right[key]
        if any(own[field] != prior[field] for field in ("root", "length", "labels")):
            raise ValueError("an event comparison changed its whole-family or answer binding")
        delta = int(prior["failed"]) - int(own["failed"])
        gains += delta > 0
        losses += delta < 0
        families[own["root"]].append(delta)
        lengths[own["root"]] = own["length"]
    strata = defaultdict(list)
    for key in sorted(families):
        strata[lengths[key]].append(key)
    budget.charge(bootstrap_draws=5000 * len(families))
    rng = random.Random(SEED)
    draws = []
    for _ in range(5000):
        selected = [rng.choice(group) for group in strata.values() for _ in group]
        draws.append(sum(sum(families[key]) for key in selected) / sum(len(families[key]) for key in selected))
    draws.sort()
    total = sum(map(sum, families.values()))
    return dict(occasions=len(left), families=len(families), avoided_failures=total, gains=gains, losses=losses,
                ties=len(left) - gains - losses, difference=total / len(left), interval=[draws[124], draws[4874]],
                leave_one_family_net=[total - max(map(sum, families.values())), total - min(map(sum, families.values()))],
                seed=SEED, resamples=5000, nominal_multiple_comparisons_unadjusted=True)


def diagnostic_summary(records, roster, arm, eos_ids, budget):
    from .separation_diagnostics import CONDITIONS, check_null

    cases = {case["id"]: case for case in roster["cases"] if case["role"] == "heldout_sequence"}
    families = {member: pair for pair in roster["families"] for member in pair["members"]}
    grouped = defaultdict(dict)
    for body in records:
        key = (body["record_id"], body["start"])
        if key[0] not in cases or key[1] not in range(0, 48, 8) or body["condition"] in grouped[key]:
            raise ValueError("the diagnostic contains an unknown or repeated case, canvas or condition")
        grouped[key][body["condition"]] = body
    if len(grouped) != 1536 or any(set(value) != set(CONDITIONS) for value in grouped.values()):
        raise ValueError("every held-out canvas requires all five ordered-child conditions")
    summary = {condition: dict(adjacent={str(index): Counter() for index in range(4)},
                               independent_later_adjacent={str(index): Counter() for index in range(4)},
                               by_canvas={str(index): Counter() for index in range(6)},
                               unequal_late={}, equal_late={}, earlier_wrong=0, supported=0)
               for condition in CONDITIONS}
    folded_matches = folded_support = 0
    tied_condition = "intact" if arm == "tied" else "crossover"
    action_ids = {token for case in cases.values() if case["bank"] == "move"
                  for token in case["row"]["answer_ids"] if token not in eos_ids}
    for (key, start), conditions in sorted(grouped.items()):
        case, family = cases[key], families[key]
        labels = case["row"]["answer_ids"][start:start + 8]
        independent_later = family["pattern"] == "independent" and start in (8, 16, 24, 32)
        folded_matches += sum(a == b for a, b in zip(conditions[tied_condition]["predictions"][:len(labels)],
                                                   conditions["folded"]["predictions"][:len(labels)], strict=True))
        folded_support += len(labels)
        for condition, body in conditions.items():
            if body["reference_ids"] != labels or body["valid_positions"] != len(labels) or len(body["predictions"]) != 8:
                raise ValueError("the diagnostic lost the true partial-answer or full-canvas geometry")
            check_null(arm, condition, body, conditions["intact"])
            value = summary[condition]
            predictions = body["predictions"]
            view = value["by_canvas"][str(start // 8)]
            wrong = [a != b for a, b in zip(predictions, labels, strict=False)]
            view.update(positions=len(labels), wrong=sum(wrong), exact_canvases=not any(wrong), canvases=1,
                        eos_errors=sum(actual != truth for actual, truth in zip(predictions, labels, strict=False) if truth in eos_ids))
            value["supported"] += len(labels)
            if independent_later:
                value["earlier_wrong"] += sum(wrong[:6])
            for pair_index in range(4):
                slot = 2 * pair_index
                if slot + 1 >= len(labels):
                    continue
                truth, actual = labels[slot:slot + 2], predictions[slot:slot + 2]
                unequal = truth[0] != truth[1]
                failed = actual != truth
                collapsed = unequal and actual[0] == actual[1]
                counts = dict(opportunities=1, unequal=unequal, failures=failed, collapses=collapsed,
                    valid_action_collapses=collapsed and all(token in action_ids for token in actual),
                    wrong_labels=sum(a != b for a, b in zip(actual, truth, strict=True)),
                    opposite_substitutions=sum(actual[index] != truth[index] and actual[index] == truth[1 - index]
                                               for index in (0, 1)))
                value["adjacent"][str(pair_index)].update(counts)
                if independent_later:
                    value["independent_later_adjacent"][str(pair_index)].update(counts)
                if independent_later and pair_index == 3:
                    event = dict(root=case["root_id"], length=family["length"], labels=truth,
                                 predictions=actual, failed=failed, collapsed=collapsed)
                    if unequal:
                        alphabet = body["alphabet"]
                        a, b = alphabet.index(truth[0]), alphabet.index(truth[1])
                        logits = body["late_alphabet_logits"]
                        event["margin"] = .5 * (logits[0][a] - logits[0][b] + logits[1][b] - logits[1][a])
                    value["unequal_late" if unequal else "equal_late"][key + "/" + str(start)] = event
    if folded_support != 11776 or any(len(row["unequal_late"]) != 198 or len(row["equal_late"]) != 58
                                     or row["supported"] != 11776 for row in summary.values()):
        raise ValueError("the registered supported-label and unequal/equal occasion denominators changed")
    margins = defaultdict(list)
    lengths = {}
    for key, own in summary["intact"]["unequal_late"].items():
        exchange = summary["exchange"]["unequal_late"][key]
        margins[own["root"]].append(own["margin"] - exchange["margin"])
        lengths[own["root"]] = own["length"]
    oriented = continuous({key: statistics.mean(value) for key, value in margins.items()}, lengths, budget)
    effects = {condition: event_contrast(summary["intact"]["unequal_late"], summary[condition]["unequal_late"], budget)
               for condition in ("exchange", "crossover")}
    tied_failures = sum(row["failed"] for row in summary[tied_condition]["unequal_late"].values())
    folded_failures = sum(row["failed"] for row in summary["folded"]["unequal_late"].values())
    folded = dict(tied_condition=tied_condition, supported=folded_support, matches=folded_matches,
                  greedy_agreement=folded_matches / folded_support, tied_failures=tied_failures,
                  folded_failures=folded_failures, failure_difference=folded_failures - tied_failures,
                  passed=folded_matches / folded_support >= .99 and abs(folded_failures - tied_failures) <= 3)
    return dict(conditions=summary, oriented_margin=oriented, effects=effects, folded_qualification=folded)
