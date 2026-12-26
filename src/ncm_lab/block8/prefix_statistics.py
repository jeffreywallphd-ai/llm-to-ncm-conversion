"""Whole-family sequence and source-exchange measurements from sealed outputs."""

from collections import Counter, defaultdict
import math
import random
import statistics

from .goal_state_statistics import paired_statistics
from .prefix_scoring import score
from .structured_eval.runtime import canonical


SEED = 20261226


def sequence_summary(values, roster, eos_ids):
    cases = {case["id"]: case for case in roster["cases"]}
    free = {body["record_id"]: body for body in values if body["kind"] == "free"}
    replay = {body["record_id"]: body for body in values if body["kind"] == "gold_prefix"}
    if set(free) != set(cases) or replay and set(replay) != set(cases):
        raise ValueError("the complete matched sequence roster is required")
    individuals, replay_rows = {}, {}
    for key, case in cases.items():
        body = free[key]
        scored = score(case["row"], body["text"], body["generation"]["token_ids"],
                       body["generation"]["eos_genuine"], eos_ids)
        if scored != body["score"]:
            raise ValueError("a raw sequence score does not reproduce")
        tokens, reference = body["generation"]["token_ids"], case["row"]["answer_ids"]
        first_error = next((index for index, token in enumerate(reference)
                            if index >= len(tokens) or tokens[index] != token), None)
        individuals[key] = dict(scored, first_eight=tokens[:8] == reference[:8],
                                 first_error=first_error, prefix_correct=[tokens[:n] == reference[:n] for n in range(1, 9)],
                                 bank=case["bank"], role=case["role"], root=case["root_id"],
                                 raw_text=body["text"], token_ids=tokens,
                                 uninterrupted_correct_prefix=len(reference) if first_error is None else first_error)
        if key not in replay:
            continue
        counts = Counter()
        by_slot = {str(i): Counter() for i in range(1, 9)}
        seen = []
        for view in replay[key]["views"]:
            start, labels, predicted = view["start"], view["reference_ids"], view["predictions"]
            if labels != reference[start:start + 8] or len(predicted) != 8 or len(labels) != view["valid_positions"]:
                raise ValueError("the replay's physical, label and partial-view geometry differs")
            if start != len(seen):
                raise ValueError("every original label block must appear exactly once in replay")
            seen.extend(labels)
            counts.update(blocks=1, exact_blocks=all(view["correct"]))
            for slot, (actual, expected) in enumerate(zip(predicted, labels, strict=False)):
                position = start + slot
                correct = actual == expected
                kind = "eos" if expected in eos_ids else "digit" if case["bank"] == "sort" and position % 3 != 2 else (
                    "punctuation" if case["bank"] == "sort" else "move")
                counts.update(positions=1, correct=correct)
                counts[kind + "_positions"] += 1
                counts[kind + "_correct"] += correct
                by_slot[str(slot + 1)].update(positions=1, correct=correct)
                if kind == "digit":
                    counts["late_digit_errors"] += int(slot in (6, 7) and not correct)
                    counts["early_digit_errors"] += int(slot in (0, 1) and not correct)
                    counts["tens_errors" if position % 3 == 0 else "units_errors"] += not correct
            if start == 0:
                stop = next((i + 1 for i, token in enumerate(predicted) if token in eos_ids), 8)
                if tokens[:stop] != predicted[:stop]:
                    raise ValueError("free and replay first-canvas predictions disagree")
        if seen != reference:
            raise ValueError("the replay omitted original labels or the terminal EOS")
        replay_rows[key] = dict(counts=dict(counts), by_slot={key: dict(value) for key, value in by_slot.items()})
    pairs = {}
    for pair in roster["families"]:
        members = [individuals[key] for key in pair["members"]]
        pairs[pair["id"]] = dict(pair, complete=all(row["complete"] for row in members),
                                 first_eight=all(row["first_eight"] for row in members),
                                 admitted=sum(row["admitted"] for row in members),
                                 joint_prefix={str(n): all(row["prefix_correct"][n - 1] for row in members) for n in range(1, 9)},
                                 untouched_positions_changed=sum(
                                     members[0]["token_ids"][i:i + 1] != members[1]["token_ids"][i:i + 1]
                                     for i in range(48 if pair["bank"] == "sort" else pair["length"] + 1)
                                     if i not in (6, 7) or i == 7 and pair["edit"] == "stable"))
    banks = {}
    for bank in ("sort", "move"):
        group = {key: row for key, row in pairs.items() if row["bank"] == bank}
        bank_ids = {key for key, case in cases.items() if case["bank"] == bank and case["role"] == "heldout_sequence"}
        fit_ids = {key for key, case in cases.items() if case["bank"] == bank and case["role"] == "fit_sequence"}
        fit = dict(queries=len(fit_ids), admitted=sum(individuals[key]["admitted"] for key in fit_ids),
                   complete=sum(individuals[key]["complete"] for key in fit_ids))
        if replay:
            fit.update(replay_blocks=sum(replay_rows[key]["counts"]["blocks"] for key in fit_ids),
                       exact_replay_blocks=sum(replay_rows[key]["counts"]["exact_blocks"] for key in fit_ids))
            fit["reliable_acquisition"] = fit["admitted"] >= 14 and fit["complete"] >= 12 and fit["exact_replay_blocks"] >= 90
            fit["failed_acquisition_at_dose"] = fit["admitted"] >= 14 and fit["complete"] <= 4 and fit["exact_replay_blocks"] < 72
        totals = Counter()
        for key in bank_ids:
            totals.update(replay_rows.get(key, {}).get("counts", {}))
        banks[bank] = dict(pairs=len(group), exact_pairs=sum(row["complete"] for row in group.values()),
                           first_eight_pairs=sum(row["first_eight"] for row in group.values()),
                           queries=len(bank_ids), admitted=sum(individuals[key]["admitted"] for key in bank_ids),
                           complete=sum(individuals[key]["complete"] for key in bank_ids), fit=fit,
                           replay=dict(totals), by_edit={edit: dict(
                               pairs=sum(row["edit"] == edit for row in group.values()),
                               complete=sum(row["edit"] == edit and row["complete"] for row in group.values()))
                               for edit in ("changed", "stable")})
    return dict(individuals=individuals, pairs=pairs, banks=banks, replay=replay_rows)


def binary_contrast(left, right, budget, *, field="complete", bank=None, edit=None):
    selected = {key: row for key, row in left["pairs"].items()
                if (bank is None or row["bank"] == bank) and (edit is None or row["edit"] == edit)}
    metadata = {key: (row["bank"], row["edit"], row.get("length", 0)) for key, row in selected.items()}
    return paired_statistics({key: row[field] for key, row in selected.items()},
                             {key: right["pairs"][key][field] for key in selected}, metadata, budget, seed=SEED)


def continuous_interval(values, metadata, budget):
    if set(values) != set(metadata) or not values or any(not math.isfinite(value) for value in values.values()):
        raise ValueError("finite whole-family intervention effects with matched strata are required")
    strata = defaultdict(list)
    for key, value in values.items():
        strata[metadata[key]].append(value)
    budget.charge(bootstrap_draws=5000 * len(values))
    rng = random.Random(SEED)
    samples = sorted(sum(rng.choice(group) for group in strata.values() for _ in group) / len(values) for _ in range(5000))
    return dict(families=len(values), mean=statistics.mean(values.values()), median=statistics.median(values.values()),
                positive=sum(value > 0 for value in values.values()), ties=sum(value == 0 for value in values.values()),
                negative=sum(value < 0 for value in values.values()), interval=[samples[124], samples[4874]],
                seed=SEED, resamples=5000, nominal=True)


def source_exchange(records, roster, budget):
    grouped = defaultdict(dict)
    for value in records:
        if value["condition"] in grouped[value["record_id"]]:
            raise ValueError("a diagnostic condition is repeated")
        grouped[value["record_id"]][value["condition"]] = value
    cases = {case["id"]: case for case in roster["cases"] if case["role"] == "heldout_sequence"}
    if set(grouped) != set(cases) or any(set(value) != {"intact", "sham", "sibling", "magnitude", "local"} for value in grouped.values()):
        raise ValueError("the full first-canvas intervention matrix is required")
    effects, metadata, directional, pairs = {}, {}, {}, {}
    unchanged_losses = wrong_seventh_shifts = 0
    for pair in roster["families"]:
        family_effects = []
        pair_rows = [grouped[key] for key in pair["members"]]
        pairs[pair["id"]] = dict(pair, intact=all(
            row["intact"]["predictions"] == cases[key]["row"]["answer_ids"][:8]
            for key, row in zip(pair["members"], pair_rows, strict=True)), rerouted=all(
            row["local"]["predictions"] == cases[key]["row"]["answer_ids"][:8]
            for key, row in zip(pair["members"], pair_rows, strict=True)))
        for index, key in enumerate(pair["members"]):
            row = grouped[key]
            donor = pair["members"][1 - index]
            truth, other = cases[key]["row"]["answer_ids"], cases[donor]["row"]["answer_ids"]
            intact, sibling, magnitude = (row[name] for name in ("intact", "sibling", "magnitude"))
            if row["sham"]["predictions"] != intact["predictions"] or row["sham"]["slot_eight_alphabet_logits"] != intact["slot_eight_alphabet_logits"]:
                raise ValueError("the saved sham null does not reproduce")
            if pair["edit"] == "stable":
                unchanged_losses += intact["predictions"][7] == truth[7] and sibling["predictions"][7] != truth[7]
                wrong_seventh_shifts += sibling["predictions"][7] == other[6] and other[6] != truth[7]
                continue
            alphabet = intact["alphabet"]
            if truth[7] == other[7] or any(row[name]["alphabet"] != alphabet for name in row):
                raise ValueError("the changed-eighth contrast has inconsistent fixed alphabet or truth")
            recipient_index, donor_index = alphabet.index(truth[7]), alphabet.index(other[7])

            def contrast(value):
                logits = value["slot_eight_alphabet_logits"]
                return logits[donor_index] - logits[recipient_index]

            sibling_effect = contrast(sibling) - contrast(intact)
            magnitude_effect = contrast(magnitude) - contrast(intact)
            family_effects.append(sibling_effect - magnitude_effect)
            directional[key] = dict(sibling=sibling_effect, magnitude=magnitude_effect,
                                    difference=sibling_effect - magnitude_effect,
                                    toward_donor=intact["predictions"][7] != other[7] and sibling["predictions"][7] == other[7],
                                    away_from_donor=intact["predictions"][7] == other[7] and sibling["predictions"][7] != other[7])
        if family_effects:
            effects[pair["id"]] = statistics.mean(family_effects)
            metadata[pair["id"]] = pair["bank"], pair.get("length", 0)
    if len(effects) != 64:
        raise ValueError("all 64 changed-eighth whole families are required")
    signed = continuous_interval(effects, metadata, budget)
    use = paired_statistics({key: value["intact"] for key, value in pairs.items()},
                             {key: value["rerouted"] for key, value in pairs.items()},
                             {key: (value["bank"], value["edit"], value.get("length", 0)) for key, value in pairs.items()}, budget, seed=SEED)
    by_bank = {bank: continuous_interval({key: value for key, value in effects.items() if metadata[key][0] == bank},
                                         {key: value for key, value in metadata.items() if value[0] == bank}, budget)
               for bank in ("sort", "move")}
    use_by_bank = {bank: sum(value["intact"] - value["rerouted"] for value in pairs.values() if value["bank"] == bank)
                   for bank in ("sort", "move")}
    return dict(signed=signed, by_bank=by_bank, effects=effects, directional=directional,
                intact_minus_local=use, intact_minus_local_net_by_bank=use_by_bank,
                unchanged_eighth_losses=unchanged_losses, wrong_seventh_shifts=wrong_seventh_shifts,
                diagnostic_pairs=pairs,
                intervention_gate=signed["positive"] >= 40 and signed["interval"][0] > 0
                    and min(value["positive"] for value in by_bank.values()) >= 17
                    and use["net"] >= 6 and min(use_by_bank.values()) > 0 and unchanged_losses <= 4,
                influence_scope="Fixed-source intervention on one added path, with a shifted equal-magnitude control; mechanism localization is separate from natural task performance")


def training_trace(refs, read):
    rows = {}
    for ref in refs:
        for row in read(ref):
            step = row["step"]
            previous = rows.get(step)
            if previous is not None and any(previous[key] != row[key] for key in (
                    "text_ce", "losses", "prefix_training", "supervised_positions", "terminal_anchors", "scheduler")):
                raise ValueError("the resumed update changed its exact scientific trace")
            rows[step] = row
    if set(rows) != set(range(1, 769)):
        raise ValueError("all 768 fixed completed update traces are required")
    windows = {}
    for start in range(0, 768, 192):
        chosen = [rows[step] for step in range(start + 1, start + 193)]
        windows[str(start // 192 + 1)] = dict(first_step=start + 1, last_step=start + 192,
            mean_losses={key: statistics.mean(row["losses"][key] for row in chosen) for key in chosen[0]["losses"]},
            clipped_updates=sum(row["gradient_clip_factor"] < 1 for row in chosen),
            mean_preclip_norm=statistics.mean(row["gradient_norm"] for row in chosen),
            mean_relative_residual_rms=statistics.mean(view["computation"][0]["relative_residual_rms"]
                for row in chosen for view in row["prefix_training"]["views"]),
            views_by_family=dict(Counter(view["family"] for row in chosen for view in row["prefix_training"]["views"])))
    return dict(unique_steps=768, windows=windows, final_exposure=rows[768]["supervised_positions"],
                final_terminal_anchors=rows[768]["terminal_anchors"], trace_sha256=canonical(rows), pre_update_views=True)
