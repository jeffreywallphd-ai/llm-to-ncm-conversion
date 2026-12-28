"""Admission-qualified route choices, execution, neutral edits and near probes."""

from collections import Counter, defaultdict

from .constraint_data import next_cell
from .structured_eval.scoring import MOVES
from .structured_eval.serialization_data import parse_answer, score_output


PREFIXES = (1, 2, 4, 6, 8)


def individual(body, case, eos_ids):
    generated = body["generation"]
    tokens = generated["token_ids"]
    if not tokens or len(tokens) > case["cap"] or any(token in eos_ids for token in tokens[:-1]):
        raise ValueError("the operation record changed its committed horizon or first terminal")
    eos = tokens[-1] in eos_ids and generated["stop_reason"] == "eos"
    if generated["eos_genuine"] != eos or generated["censored"] != (not eos):
        raise ValueError("the committed operation EOS flags disagree")
    score = score_output(case["row"], body["text"], eos, "legacy")
    if score != body["score"]:
        raise ValueError("the independently rescored operation output changed")
    actions = parse_answer(case["row"], body["text"], "legacy") if score["syntax"] else []
    reference = case["row"]["reference"].split(",")
    answer_ids = case["variants"]["legacy"]["answer_ids"]
    truth = case["row"]["truth"]
    here, visited, first_wall, first_revisit, revisits = tuple(truth["start"]), {tuple(truth["start"])}, None, None, 0
    for position, action in enumerate(actions):
        following = next_cell(truth["maze"], here, action)
        if following is None:
            first_wall = position
            break
        if following in visited:
            first_revisit = position if first_revisit is None else first_revisit
            revisits += 1
        visited.add(following)
        here = following
    arrived = bool(score["admitted"] and first_wall is None and here == tuple(truth["goal"]))
    if arrived != score["complete"]:
        raise ValueError("independent public-wall execution disagrees with the saved outcome")
    raw_actions = {str(k): len(actions) >= k and actions[:k] == reference[:k] if k <= len(reference) else None
                   for k in PREFIXES}
    raw_tokens = {str(k): len(tokens) >= k and tokens[:k] == answer_ids[:k] if k <= len(reference) else None
                  for k in PREFIXES}
    qualified = {key: bool(value and score["admitted"]) if value is not None else None
                 for key, value in raw_actions.items()}
    qualified_tokens = {key: bool(value and qualified[key]) if value is not None else None
                        for key, value in raw_tokens.items()}
    leading = next((position for position, pair in enumerate(zip(actions, reference, strict=False))
                    if pair[0] != pair[1]), min(len(actions), len(reference)))
    all_prefixes = {str(k): dict(raw_actions=len(actions) >= k and actions[:k] == reference[:k],
        raw_tokens=len(tokens) >= k and tokens[:k] == answer_ids[:k],
        admitted_actions=bool(score["admitted"] and len(actions) >= k and actions[:k] == reference[:k]),
        admitted_tokens=bool(score["admitted"] and len(tokens) >= k and tokens[:k] == answer_ids[:k]))
        for k in range(1, min(8, len(reference)) + 1)}
    first = actions[0] if actions else None
    delta = (sum((truth["goal"][axis] - truth["start"][axis]) * MOVES[first][axis] for axis in (0, 1))
             if first is not None else None)
    return dict(admitted=score["admitted"], syntax=score["syntax"], genuine_eos=eos,
        semantic=score["semantic"], exact=score["exact"], arrived=arrived,
        optimal=arrived and len(actions) == len(reference), actions=actions, token_ids=tokens,
        expected_actions=reference, first=first, first_token=tokens[0], first_wall=first_wall,
        first_revisit=first_revisit, revisits=revisits, leading=leading,
        first_action_direction=(None if delta is None else "toward" if delta > 0 else "away" if delta < 0 else "perpendicular"),
        raw_prefix=raw_actions, prefix=qualified, raw_token_prefix=raw_tokens, token_prefix=qualified_tokens,
        every_prefix=all_prefixes,
        route_decisions=[dict(position=index + 1, kind="choice" if index % 2 == 0 else "repeated_cell",
            correct=index < len(actions) and actions[index] == reference[index],
            previous_correct=actions[:index] == reference[:index],
            admitted=score["admitted"]) for index in range(len(reference))],
        repeated_cells=[dict(position=index + 1, available=len(actions) > index,
            equal=len(actions) > index and actions[index - 1] == actions[index],
            correct_prefix=actions[:index + 1] == reference[:index + 1])
            for index in range(1, min(8, len(reference)), 2)],
        first_correct_then_second_wrong=bool(qualified["1"] and not qualified["2"]) if qualified["2"] is not None else None,
        raw_correct_path_missing_eos=actions == reference and not eos,
        attempted_actions=len(actions), reference_actions=len(reference), cap_hit=len(tokens) == case["cap"] and not eos,
        errors=score["errors"])


def pair(members):
    if len(members) != 2:
        raise ValueError("an operation family requires both bound siblings")
    return dict(admitted=sum(row["admitted"] for row in members),
        j={str(k): all(row["prefix"][str(k)] for row in members)
           if all(row["prefix"][str(k)] is not None for row in members) else None for k in PREFIXES},
        token_j={str(k): all(row["token_prefix"][str(k)] for row in members)
                 if all(row["token_prefix"][str(k)] is not None for row in members) else None for k in PREFIXES},
        raw_j={str(k): all(row["raw_prefix"][str(k)] for row in members)
               if all(row["raw_prefix"][str(k)] is not None for row in members) else None for k in PREFIXES},
        raw_token_j={str(k): all(row["raw_token_prefix"][str(k)] for row in members)
                     if all(row["raw_token_prefix"][str(k)] is not None for row in members) else None for k in PREFIXES},
        optimal=all(row["optimal"] for row in members), arrived=all(row["arrived"] for row in members),
        individual_optimal=sum(row["optimal"] for row in members),
        individual_twos=sum(bool(row["prefix"]["2"]) for row in members),
        same_first=members[0]["first"] is not None and members[0]["first"] == members[1]["first"],
        same_first_token=members[0]["first_token"] == members[1]["first_token"])


def operation_summary(rows, roster, eos_ids, *, native):
    cases = {case["id"]: case for case in roster["cases"]}
    free, replay = {}, {}
    for body in rows:
        if body["record_id"] not in cases:
            continue
        destination = free if body["kind"] == "free" else replay if body["kind"] == "gold_prefix" else None
        if destination is None or body["record_id"] in destination:
            raise ValueError("the operation profile contains an unknown kind or duplicate question")
        destination[body["record_id"]] = body
    if (set(free) != set(cases) or (native and set(replay) != set(cases))
            or (not native and replay)):
        raise ValueError("the complete free and applicable replay operation roster is required")
    individuals = {key: individual(body, cases[key], eos_ids) for key, body in free.items()}
    families = {}
    for entry in roster["families"]:
        full = [individuals[key] for key in entry["full"]]
        near = [individuals[key] for key in entry["near"]]
        horizon = entry["horizon"]
        near_value = pair(near)
        value = dict(entry, full=pair(full), near=near_value,
            near_raw_exact=near_value["raw_token_j"][str(horizon)],
            near_admitted_exact=near_value["token_j"][str(horizon)],
            near_optimal=near_value["optimal"])
        if "nuisance" in entry:
            neutral, source = individuals[entry["nuisance"]], full[entry["nuisance_member"]]
            value["neutral"] = dict(admitted=neutral["admitted"],
                unstable_first=source["first"] is None or neutral["first"] is None or source["first"] != neutral["first"],
                lost_correct_two=bool(source["prefix"]["2"] and not neutral["prefix"]["2"]),
                triple={str(k): bool(value["full"]["j"][str(k)] and neutral["prefix"][str(k)]) for k in PREFIXES},
                triple_optimal=value["full"]["optimal"] and neutral["optimal"],
                neither_branch=neutral["first"] is not None and neutral["first"] not in {
                    row["expected_actions"][0] for row in full})
        families[entry["id"]] = value
    if len(families) != 96 or sum(row["split"] == "dev" for row in families.values()) != 64:
        raise ValueError("all 64 tracking and 32 exposed families are required")
    totals = {}
    for split, expected in (("dev", 64), ("train", 32)):
        values = [value for value in families.values() if value["split"] == split]
        counts = dict(families=len(values), full_queries=2 * len(values),
            admitted=sum(row["full"]["admitted"] for row in values),
            j={str(k): sum(bool(row["full"]["j"][str(k)]) for row in values) for k in PREFIXES},
            token_j={str(k): sum(bool(row["full"]["token_j"][str(k)]) for row in values) for k in PREFIXES},
            raw_j={str(k): sum(bool(row["full"]["raw_j"][str(k)]) for row in values) for k in PREFIXES},
            optimal_pairs=sum(row["full"]["optimal"] for row in values),
            individual_optimal=sum(row["full"]["individual_optimal"] for row in values),
            individual_twos=sum(row["full"]["individual_twos"] for row in values),
            invariant_firsts=sum(row["full"]["same_first"] for row in values),
            near_raw_exact=sum(row["near_raw_exact"] for row in values),
            near_admitted_exact=sum(row["near_admitted_exact"] for row in values),
            near_optimal_pairs=sum(row["near_optimal"] for row in values),
            near_by_horizon={str(h): dict(families=sum(row["horizon"] == h for row in values),
                raw_exact=sum(row["horizon"] == h and row["near_raw_exact"] for row in values),
                admitted_exact=sum(row["horizon"] == h and row["near_admitted_exact"] for row in values),
                optimal=sum(row["horizon"] == h and row["near_optimal"] for row in values)) for h in (2, 4, 6, 8)})
        if len(values) != expected:
            raise ValueError("the operation split denominator changed")
        if split == "dev":
            counts["neutral"] = dict(queries=64,
                admitted=sum(row["neutral"]["admitted"] for row in values),
                unstable_firsts=sum(row["neutral"]["unstable_first"] for row in values),
                lost_correct_twos=sum(row["neutral"]["lost_correct_two"] for row in values),
                triple={str(k): sum(row["neutral"]["triple"][str(k)] for row in values) for k in PREFIXES},
                triple_optimal=sum(row["neutral"]["triple_optimal"] for row in values),
                neither_branch=sum(row["neutral"]["neither_branch"] for row in values))
        totals[split] = counts
    strata = defaultdict(Counter)
    for key, case in cases.items():
        result = individuals[key]
        operation = case["operation"]
        stratum = (operation["split"], operation["role"], operation["size"], operation["distance"], operation["horizon"])
        strata[stratum].update(queries=1, admitted=result["admitted"], syntax=result["syntax"],
            genuine_eos=result["genuine_eos"], optimal=result["optimal"], arrived=result["arrived"],
            wall=result["first_wall"] is not None, revisit=result["first_revisit"] is not None,
            missing_eos=not result["genuine_eos"], cap_hit=result["cap_hit"],
            raw_correct_path_missing_eos=result["raw_correct_path_missing_eos"])
    return dict(individuals=individuals, families=families, totals=totals,
                strata=[dict(split=key[0], role=key[1], size=key[2], distance=key[3], horizon=key[4], **value)
                        for key, value in sorted(strata.items())], replay_available=bool(replay))


def mode_conversion(native, causal):
    if set(native["individuals"]) != set(causal["individuals"]):
        raise ValueError("same-weight mode conversion requires all identical operation questions")
    common = [key for key, row in native["individuals"].items()
              if row["prefix"]["1"] and causal["individuals"][key]["prefix"]["1"]]
    return dict(common_correct_firsts=len(common),
        rescued_twos=sum(not native["individuals"][key]["prefix"]["2"]
                         and bool(causal["individuals"][key]["prefix"]["2"]) for key in common),
        lost_twos=sum(bool(native["individuals"][key]["prefix"]["2"])
                      and not causal["individuals"][key]["prefix"]["2"] for key in common),
        by_prefix={str(k): dict(supported=sum(native["individuals"][key]["prefix"][str(k)] is not None for key in common),
            native=sum(bool(native["individuals"][key]["prefix"][str(k)]) for key in common),
            causal=sum(bool(causal["individuals"][key]["prefix"][str(k)]) for key in common)) for k in PREFIXES})


def family_contrast(left, right, resampling, field=("full", "j", "2"), *, split="dev", size=None,
                    distance=None, non_toward=None, horizon=None):
    selected = {key: row for key, row in left["families"].items() if row["split"] == split
                and (size is None or row["size"] == size) and (distance is None or row["distance"] == distance)
                and (non_toward is None or row["non_toward"] == non_toward)
                and (horizon is None or row["horizon"] == horizon)}

    def value(row):
        for key in field:
            row = row[key]
        return row

    metadata = {key: (row["size"], row["distance"], row["non_toward"]) if split == "dev" and horizon is None
                else (row["size"], row["distance"]) for key, row in selected.items()}
    return resampling.paired({key: value(row) for key, row in selected.items()},
        {key: value(right["families"][key]) for key in selected}, metadata)


def choice_gates(left, right, control, resampling):
    contrast = family_contrast(left, right, resampling)
    against_p = family_contrast(left, control, resampling)
    own, other = left["totals"]["dev"], right["totals"]["dev"]
    marginals = {name + str(value): family_contrast(left, right, resampling, **{name: value})
                 for name, choices in (("size", (9, 13)), ("distance", (10, 12))) for value in choices}
    non_toward = family_contrast(left, right, resampling, non_toward=True)
    requirements = dict(joint_twos=own["j"]["2"] >= 24, net=contrast["net"] >= 10,
        positive_lower=contrast["interval"][0] > 0, net_over_p=against_p["net"] >= 6,
        positive_marginals=all(row["net"] > 0 for row in marginals.values()),
        non_toward_count=non_toward["left"] >= 10, non_toward_net=non_toward["net"] >= 4,
        adequate_admissions=min(own["admitted"], other["admitted"]) >= 122,
        admission_nonregression=own["admitted"] >= other["admitted"] - 2,
        individual_twos=own["individual_twos"] >= 88)
    return dict(passed=all(requirements.values()), requirements=requirements, primary=contrast,
                against_p=against_p, marginals=marginals, non_toward=non_toward,
                ceiling_limited=other["j"]["2"] > 54)


def acquisition(summary):
    own = summary["totals"]["train"]
    families = [value for value in summary["families"].values() if value["split"] == "train"]
    j8_by_size = {str(size): sum(row["size"] == size and row["full"]["token_j"]["8"] for row in families)
                  for size in (9, 13)}
    requirements = dict(admissions=own["admitted"] >= 60, joint_twos=own["j"]["2"] >= 20,
                        joint_eights=own["token_j"]["8"] >= 8,
                        both_sizes=min(j8_by_size.values()) >= 3,
                        individual_optimal=own["individual_optimal"] >= 12)
    passed = all(requirements.values())
    failed = own["admitted"] >= 60 and own["j"]["2"] <= 8 and own["token_j"]["8"] <= 2
    near = {split: values["near_raw_exact"] >= (24 if split == "train" else 40)
            and all(row["raw_exact"] >= (4 if split == "train" else 8)
                    for row in values["near_by_horizon"].values())
            for split, values in summary["totals"].items()}
    return dict(requirements=requirements, passed=passed, failed_acquisition_at_dose=failed,
                status="passed" if passed else "failed_at_dose" if failed else "mixed",
                joint_eights_by_size=j8_by_size, near_raw_prefix=near)


def specificity(summary):
    value = summary["totals"]["dev"]["neutral"]
    requirements = dict(admitted=value["admitted"] >= 60, stable_first=value["unstable_firsts"] <= 6,
                        preserved_correct_twos=value["lost_correct_twos"] <= 4,
                        joint_siblings_and_neutral=value["triple"]["2"] >= 20)
    return dict(passed=all(requirements.values()), requirements=requirements, observed=value)


def execution_gates(left, right, control, resampling):
    fields = dict(j8=("full", "token_j", "8"), optimal=("full", "optimal"))
    contrasts = {name + "_over_" + label: family_contrast(left, previous, resampling, field)
                 for name, field in fields.items() for label, previous in (("matched", right), ("p", control))}
    values = [row for row in left["families"].values() if row["split"] == "dev"]
    own = left["totals"]["dev"]
    individual_net = {name: own["individual_optimal"] - previous["totals"]["dev"]["individual_optimal"]
                      for name, previous in (("matched", right), ("p", control))}
    requirements = dict(joint_eights=own["token_j"]["8"] >= 8,
        j8_nets=min(contrasts["j8_over_" + name]["net"] for name in ("matched", "p")) >= 5,
        non_toward_j8=sum(row["non_toward"] and row["full"]["token_j"]["8"] for row in values) >= 3,
        represented_marginals=all(any(row[name] == value and row["full"]["token_j"]["8"] for row in values)
            for name, choices in (("size", (9, 13)), ("distance", (10, 12))) for value in choices),
        individual_optimal=own["individual_optimal"] >= 12, individual_nets=min(individual_net.values()) >= 6,
        optimal_pairs=own["optimal_pairs"] >= 3,
        non_toward_optimal_pair=any(row["non_toward"] and row["full"]["optimal"] for row in values))
    return dict(passed=all(requirements.values()), requirements=requirements,
                contrasts=contrasts, individual_nets=individual_net)


def causal_advantage(left, right, resampling):
    comparisons = dict(j2=family_contrast(left, right, resampling),
                      j8=family_contrast(left, right, resampling, ("full", "token_j", "8")))
    admitted = min(left["totals"]["dev"]["admitted"], right["totals"]["dev"]["admitted"]) >= 122
    return dict(comparisons=comparisons, adequate_admission=admitted,
                flagged=admitted and any(value["net"] >= threshold and value["interval"][0] > 0
                    for name, threshold in (("j2", 10), ("j8", 8)) for value in (comparisons[name],)))
