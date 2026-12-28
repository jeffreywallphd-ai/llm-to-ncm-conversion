"""Whole-family execution scores and bounded paired development uncertainty."""

from collections import Counter, defaultdict
import math
import random

from .constraint_data import next_cell
from .structured_eval.serialization_data import parse_answer


def paired_statistics(left, right, metadata, budget, *, maximum=1, seed=20261224):
    shared = getattr(budget, "paired_statistics", None)
    if shared is not None:
        return shared(left, right, metadata, maximum=maximum, seed=budget.bootstrap_seed)
    keys = sorted(left)
    if not keys or set(keys) != set(right) or set(keys) != set(metadata):
        raise ValueError("paired uncertainty requires identical nonempty whole-family rosters")
    delta = {key: int(left[key]) - int(right[key]) for key in keys}
    strata = defaultdict(list)
    for key in keys:
        strata[metadata[key]].append(delta[key])
    draws = 5000
    budget.charge(bootstrap_draws=draws * len(keys))
    rng = random.Random(seed)
    samples = sorted(sum(rng.choice(group) for group in strata.values() for _ in group) / len(keys)
                     for _ in range(draws))
    gains, losses = sum(value > 0 for value in delta.values()), sum(value < 0 for value in delta.values())
    interval = [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]
    zero_bound = 1 - .05 ** (1 / len(keys))
    if gains + losses == 0:
        interval = [-maximum * zero_bound, maximum * zero_bound]
    discordances = gains + losses
    probability = None
    if maximum == 1 and discordances:
        probability = min(1.0, 2 * sum(math.comb(discordances, i)
                                      for i in range(max(gains, losses), discordances + 1)) / 2 ** discordances)
    total = sum(delta.values())
    return dict(roots=len(keys), net=total, difference=total / len(keys), gains=gains, losses=losses,
                interval=interval, interval_level=.95, resamples=draws, seed=seed,
                zero_discordance_probability_upper_95=zero_bound if not discordances else None,
                exact_discordant_sign_probability=probability,
                leave_one_root_net=[total - max(delta.values()), total - min(delta.values())],
                training_seed_variance_measured=False, nominal_multiple_comparisons_unadjusted=True)


def individual_goal(body, case):
    reference = case["row"]["reference"].split(",")
    actions = parse_answer(case["row"], body["text"], "legacy") if body["score"]["syntax"] else []
    leading = 0
    for actual, expected in zip(actions[:8], reference[:8], strict=False):
        if actual != expected:
            break
        leading += 1
    admitted = body["score"]["admitted"]
    truth = case["row"]["truth"]
    here, visited, revisits, illegal = tuple(truth["start"]), {tuple(truth["start"])}, 0, None
    for index, action in enumerate(actions):
        nxt = next_cell(truth["maze"], here, action)
        if nxt is None:
            illegal = index
            break
        revisits += int(nxt in visited)
        visited.add(nxt)
        here = nxt
    solved = admitted and illegal is None and here == tuple(truth["goal"])
    if solved != body["score"]["complete"]:
        raise ValueError("independent goal reachability differs from the saved scorer")
    tokens = body["generation"]["token_ids"]
    expected_tokens = case["variants"]["legacy"]["answer_ids"]
    return dict(admitted=admitted, leading=leading if admitted else 0,
                j8=admitted and leading == 8 and tokens[:8] == expected_tokens[:8],
                solved=solved, optimal=solved and len(actions) == truth["distance"],
                revisits=revisits, first_illegal=illegal, actions=len(actions),
                reference_actions=len(reference), first_eight=actions[:8],
                token_first_eight=tokens[:8])


def goal_scores(rows, panel, cases, eos):
    free = {body["record_id"]: body for body in rows if body["kind"] == "free"}
    replay = {body["record_id"]: body for body in rows if body["kind"] == "gold_prefix"}
    individuals = {key: individual_goal(body, cases[key]) for key, body in free.items()}
    for key, body in replay.items():
        predictions = body["views"][0]["predictions"]
        stop = next((i + 1 for i, token in enumerate(predictions) if token in eos), 8)
        if free[key]["generation"]["token_ids"][:stop] != predictions[:stop]:
            raise ValueError("free and correct-prefix first canvas predictions differ")
    pairs = {}
    for pair in panel["pairs"]:
        if pair["split"] != "dev" and not pair["focal"]:
            continue
        members = [individuals[key] for key in pair["members"]]
        stop = pair["pivot"] + 2
        through = all(member["admitted"] and member["first_eight"][:stop]
                      == cases[key]["row"]["reference"].split(",")[:stop]
                      and member["token_first_eight"][:stop] == cases[key]["variants"]["legacy"]["answer_ids"][:stop]
                      for key, member in zip(pair["members"], members, strict=True))
        pairs[pair["root"]] = dict(pair, j8=all(member["j8"] for member in members), through=through,
                                   leading=min(member["leading"] for member in members),
                                   solved=all(member["solved"] for member in members),
                                   solved_queries=sum(member["solved"] for member in members),
                                   optimal_queries=sum(member["optimal"] for member in members),
                                   admitted_queries=sum(member["admitted"] for member in members))
    if len(individuals) != 144 or len(pairs) != 72:
        raise ValueError("all 64 held-out and eight exposed pairs are required")
    summary = {}
    for split in ("dev", "train"):
        selected = [value for value in pairs.values() if value["split"] == split]
        summary[split] = dict(pairs=len(selected), **{metric: sum(value[metric] for value in selected)
                             for metric in ("j8", "through", "leading", "solved", "solved_queries",
                                            "optimal_queries", "admitted_queries")})
        summary[split]["mean_leading"] = summary[split]["leading"] / len(selected)
    return dict(pairs=pairs, individuals=individuals, summary=summary,
                direction_counts=dict(Counter(action for value in individuals.values()
                                               for action in value["first_eight"])))


def goal_contrasts(left, right, budget):
    comparisons = {}
    for label, pivot in (("all", None), ("opening", 0), ("late", 4)):
        keys = [key for key, value in left["pairs"].items()
                if value["split"] == "dev" and (pivot is None or value["pivot"] == pivot)]
        metadata = {key: tuple(left["pairs"][key][name] for name in ("size", "distance", "pivot", "detour"))
                    for key in keys}
        comparisons[label] = {metric: paired_statistics(
            {key: left["pairs"][key][metric] for key in keys},
            {key: right["pairs"][key][metric] for key in keys}, metadata, budget,
            maximum=8 if metric == "leading" else 1) for metric in ("j8", "through", "solved", "leading")}
    return comparisons
