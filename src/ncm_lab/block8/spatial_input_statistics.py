"""Family-paired route execution, local choices and remote-wall sensitivity."""

from collections import Counter

from .constraint_data import next_cell
from .constraint_evaluation import maze_progress
from .goal_state_statistics import individual_goal, paired_statistics
from .structured_eval.serialization_data import parse_answer
from .structured_eval.serialization_results import oracle_summary


def toward(here, goal, action):
    delta = dict(N=(-1, 0), E=(0, 1), S=(1, 0), W=(0, -1))[action]
    before = abs(here[0] - goal[0]) + abs(here[1] - goal[1])
    after = abs(here[0] + delta[0] - goal[0]) + abs(here[1] + delta[1] - goal[1])
    return after < before


def correctness_bits(values):
    """Retain one binary flag per action without expanding repeated JSON lists."""
    return "".join("1" if value else "0" for value in values)


def trajectory(body, case):
    """Keep admitted primary credit separate from raw syntactically valid actions."""
    value = individual_goal(body, case)
    truth = case["row"]["truth"]
    actions = parse_answer(case["row"], body["text"], "legacy") if body["score"]["syntax"] else []
    reference = case["row"]["reference"].split(",")
    labels, tokens = case["variants"]["legacy"]["answer_ids"], body["generation"]["token_ids"]
    start, goal = tuple(truth["start"]), tuple(truth["goal"])
    exits = [move for move in "NESW" if next_cell(truth["maze"], start, move) is not None]
    expected_toward = toward(start, goal, reference[0])
    pivot = case["row"].get("lineage", {}).get("pivot", 0)
    pivot_here = start
    for move in reference[:pivot]:
        pivot_here = next_cell(truth["maze"], pivot_here, move)
    pivot_away = not toward(pivot_here, goal, reference[pivot])
    away_kind = None
    if not expected_toward:
        away_kind = "single_exit" if len(exits) == 1 else (
            "toward_distractor" if any(toward(start, goal, move) for move in exits) else "no_toward_exit")
    first = actions[0] if actions else None
    admitted = value["admitted"]
    correct_first = admitted and first == reference[0] and tokens[:1] == labels[:1]
    exact = {str(stop): admitted and actions[:stop] == reference[:stop] and tokens[:stop] == labels[:stop]
             for stop in (1, 2, 4, 6, 8)}
    here, visited, first_goal, first_revisit, first_wall = start, {start}, None, None, None
    free_local, gold_local, gold_here = [], [], start
    for index, action in enumerate(actions):
        target = reference[index] if index < len(reference) else None
        gold_local.append(target == action)
        free_local.append(target == action and here == gold_here and first_wall is None)
        if target is not None:
            gold_here = next_cell(truth["maze"], gold_here, target)
        nxt = next_cell(truth["maze"], here, action)
        if nxt is None:
            first_wall = index
            break
        if nxt in visited and first_revisit is None:
            first_revisit = index
        visited.add(nxt)
        here = nxt
        if here == goal and first_goal is None:
            first_goal = index + 1
    divergence = value["leading"] if admitted else None
    divergence_kind = None
    if divergence is not None and divergence < min(8, len(reference)):
        if divergence >= len(actions):
            divergence_kind = "missing"
        else:
            location = start
            for move in reference[:divergence]:
                location = next_cell(truth["maze"], location, move)
            divergence_kind = "wall" if next_cell(truth["maze"], location, actions[divergence]) is None else "open_branch"
    repeats = [admitted and len(actions) > index + 1 and actions[index] == actions[index + 1]
               for index in (0, 2, 4, 6)]
    return dict(value, exact=exact, correct_first=correct_first, away_kind=away_kind,
                gold_toward=expected_toward, pivot_away=pivot_away, single_exit=len(exits) == 1,
                legal_opening=admitted and first in exits,
                predicted_toward=admitted and first is not None and toward(start, goal, first),
                false_toward_wall=admitted and first is not None and first not in exits and toward(start, goal, first),
                first_wall=first_wall, first_revisit=first_revisit, first_goal=first_goal,
                illegal_after_goal=first_wall is not None and first_goal is not None,
                stopped_early=admitted and len(actions) < len(reference) and not value["solved"],
                true_length_success=value["solved"] and len(actions) == len(reference),
                divergence_kind=divergence_kind, repeats=repeats,
                repeats_on_exact_prefix=[repeats[i // 2] and tokens[:i + 1] == labels[:i + 1] for i in (0, 2, 4, 6)],
                local_correctness=dict(encoding="binary flags in action order through the first illegal move",
                                       free_prefix=correctness_bits(free_local),
                                       reference_locations=correctness_bits(gold_local)),
                raw=dict(first=first, first_legal=first in exits, actions=len(actions)),
                progress=maze_progress(body, case["row"]))


def pair_scores(rows, pairs, cases):
    free = {row["record_id"]: row for row in rows if row["kind"] == "free"}
    if set(free) != set(cases):
        raise ValueError("the route cohort must include every unique semantic query")
    individuals = {key: trajectory(body, cases[key]) for key, body in free.items()}
    result = {}
    for pair in pairs:
        members = [individuals[key] for key in pair["members"]]
        stop = pair["pivot"] + 2
        through = all(value["admitted"] and value["first_eight"][:stop]
                      == cases[key]["row"]["reference"].split(",")[:stop]
                      and value["token_first_eight"][:stop] == cases[key]["variants"]["legacy"]["answer_ids"][:stop]
                      for key, value in zip(pair["members"], members, strict=True))
        result[pair["root"]] = dict(pair, j8=all(value["j8"] for value in members), through=through,
                                   leading=min(value["leading"] for value in members),
                                   solved=all(value["solved"] for value in members),
                                   solved_queries=sum(value["solved"] for value in members),
                                   admitted_queries=sum(value["admitted"] for value in members),
                                   correct_first=sum(value["correct_first"] for value in members),
                                   exact={str(n): all(value["exact"][str(n)] for value in members) for n in (1, 2, 4, 6, 8)})
    totals = {metric: sum(value[metric] for value in result.values())
              for metric in ("j8", "through", "leading", "solved", "solved_queries", "admitted_queries", "correct_first")}
    totals.update(pairs=len(result), mean_leading=totals["leading"] / len(result),
                  exact_pairs={str(n): sum(value["exact"][str(n)] for value in result.values()) for n in (1, 2, 4, 6, 8)},
                  exact_queries={str(n): sum(value["exact"][str(n)] for value in individuals.values()) for n in (1, 2, 4, 6, 8)})
    return dict(pairs=result, individuals=individuals, totals=totals)


def route_contrasts(left, right, budget):
    result = {}
    for label, pivot in (("all", None), ("opening", 0), ("late", 4)):
        keys = [key for key, row in left["pairs"].items() if pivot is None or row["pivot"] == pivot]
        metadata = {key: tuple(left["pairs"][key][field] for field in ("size", "distance", "pivot", "detour")) for key in keys}
        result[label] = {metric: paired_statistics(
            {key: left["pairs"][key][metric] for key in keys}, {key: right["pairs"][key][metric] for key in keys},
            metadata, budget, maximum=8 if metric == "leading" else 2 if metric == "correct_first" else 1)
            for metric in ("j8", "through", "leading", "solved", "correct_first")}
        result[label]["exact_prefixes"] = {str(n): paired_statistics(
            {key: left["pairs"][key]["exact"][str(n)] for key in keys},
            {key: right["pairs"][key]["exact"][str(n)] for key in keys}, metadata, budget) for n in (2, 4, 6, 8)}
    return result


def local_summary(scored):
    values = list(scored["individuals"].values())
    counts = {name: sum(bool(row[name]) for row in values) for name in (
        "admitted", "correct_first", "legal_opening", "predicted_toward", "false_toward_wall", "single_exit",
        "solved", "optimal", "illegal_after_goal", "stopped_early", "true_length_success")}
    counts.update(toward_correct=sum(row["correct_first"] and row["gold_toward"] for row in values),
                  away_correct=sum(row["correct_first"] and not row["gold_toward"] for row in values),
                  first_wall=sum(row["admitted"] and row["first_wall"] == 0 for row in values),
                  dropped_firsts=sum(row["correct_first"] and not row["exact"]["2"] for row in values),
                  repeats=[sum(row["repeats"][i] for row in values) for i in range(4)],
                  repeats_on_exact_prefix=[sum(row["repeats_on_exact_prefix"][i] for row in values) for i in range(4)],
                  divergence=dict(Counter(row["divergence_kind"] or "none" for row in values)),
                  away={kind: dict(total=sum(row["away_kind"] == kind for row in values),
                                  correct=sum(row["away_kind"] == kind and row["correct_first"] for row in values))
                        for kind in ("single_exit", "no_toward_exit", "toward_distractor")})
    return counts


def coordination(native, causal):
    first = native["individuals"]
    second = causal["individuals"]
    common = [key for key in first if first[key]["correct_first"] and second[key]["correct_first"]]
    native_lost = sum(value["correct_first"] and not value["exact"]["2"] for value in first.values())
    causal_lost = sum(value["correct_first"] and not value["exact"]["2"] for value in second.values())
    converted = sum(second[key]["exact"]["2"] and not first[key]["exact"]["2"] for key in common)
    return dict(common_correct_firsts=len(common), native_dropped=native_lost, causal_dropped=causal_lost,
                common_causal_conversions=converted,
                material_gap=native_lost >= 10 and causal_lost <= 3 and converted >= 8)


def correct_history(rows, cases, eos):
    replay = {row["record_id"]: row for row in rows if row["kind"] == "gold_prefix"}
    if not replay:
        return dict(available=False, decoding="causal_free")
    if set(replay) != set(cases):
        raise ValueError("correct-history diagnostics require every requested reference query")
    first_exact = later_exact = later_total = eos_correct = 0
    blocks = {}
    for key, body in replay.items():
        labels = cases[key]["variants"]["legacy"]["answer_ids"]
        if labels[-1] not in eos or any(token in eos for token in labels[:-1]):
            raise ValueError("correct-history queries require one genuine terminal EOS")
        starts = list(range(0, len(labels), 8))
        if [view["start"] for view in body["views"]] != starts:
            raise ValueError("correct-history diagnostics lost a reference block")
        for view in body["views"]:
            start = view["start"]
            truth = labels[start:start + 8]
            predicted = view["predictions"]
            matched = [a == b for a, b in zip(truth, predicted[:len(truth)], strict=True)]
            if (len(predicted) != 8 or view["reference_ids"] != truth
                    or view["valid_positions"] != len(truth) or view["correct"] != matched):
                raise ValueError("correct-history token lengths or slot alignment changed")
            exact = all(matched)
            if start == 0:
                first_exact += exact
            else:
                later_exact += exact
                later_total += 1
            entry = blocks.setdefault(str(start // 8 + 1), dict(views=0, exact=0, positions=0, correct=0))
            entry["views"] += 1
            entry["exact"] += exact
            entry["positions"] += len(truth)
            entry["correct"] += sum(matched)
            if start <= len(labels) - 1 < start + len(truth):
                eos_correct += predicted[len(labels) - 1 - start] == labels[-1]
    return dict(available=True, **oracle_summary(list(replay.values())), first_block_exact=first_exact,
                later_blocks_exact=later_exact, later_blocks=later_total,
                terminal_eos=[eos_correct, len(replay)], by_block=blocks)


def switch_scores(rows, switches, cases, goal_scores):
    free = {row["record_id"]: row for row in rows if row["kind"] == "free"}
    pairs = {}
    for item in switches["records"]:
        key = item["raster"]["id"]
        first = goal_scores["individuals"][item["source_id"]]
        second = trajectory(free[key], cases[key])
        pairs[item["source_family"]] = dict(size=item["size"], source_id=item["source_id"], edited_id=key,
            source=first, edited=second, admitted=int(first["admitted"]) + int(second["admitted"]),
            first=first["correct_first"] and second["correct_first"],
            opening=first["exact"]["2"] and second["exact"]["2"],
            j8=first["j8"] and second["j8"], solved=first["solved"] and second["solved"],
            changed=first["admitted"] and second["admitted"] and first["raw"]["first"] != second["raw"]["first"],
            wrong_changed=first["admitted"] and second["admitted"] and not first["correct_first"]
                          and not second["correct_first"] and first["raw"]["first"] != second["raw"]["first"],
            contains_away=not first["gold_toward"] or not second["gold_toward"])
    totals = {metric: sum(row[metric] for row in pairs.values())
              for metric in ("admitted", "first", "opening", "j8", "solved", "changed", "wrong_changed")}
    totals["away_openings"] = sum(row["opening"] and row["contains_away"] for row in pairs.values())
    return dict(pairs=pairs, totals=totals)


def switch_contrast(left, right, budget):
    result = {}
    for name, size in (("all", None), ("9", 9), ("13", 13)):
        keys = [key for key, row in left["pairs"].items() if size is None or row["size"] == size]
        meta = {key: left["pairs"][key]["size"] for key in keys}
        result[name] = {metric: paired_statistics({key: left["pairs"][key][metric] for key in keys},
                           {key: right["pairs"][key][metric] for key in keys}, meta, budget)
                        for metric in ("first", "opening", "j8", "solved")}
    return result


def interaction(cells, budget, *, remotes=None):
    """Keep each family's complete four-cell tuple together when resampling."""
    pt, pr, et, er = (cells[name]["pairs"] for name in ("P/table", "P/raster", "E/table", "E/raster"))
    meta = {key: tuple(pt[key][field] for field in ("size", "distance", "pivot", "detour")) for key in pt}
    result = {metric: paired_statistics({key: int(pt[key][metric]) - int(pr[key][metric]) for key in pt},
                                      {key: int(et[key][metric]) - int(er[key][metric]) for key in pt},
                                      meta, budget, maximum=16 if metric == "leading" else 2)
            for metric in ("j8", "through", "solved", "leading")}
    if remotes is not None:
        for name in cells:
            if not set(remotes[name]["pairs"]) <= set(pt):
                raise ValueError("each wall switch must retain its original goal-family cluster")
        def opening(name, key):
            return int(remotes[name]["pairs"].get(key, {}).get("opening", False))
        result["remote_opening"] = paired_statistics(
            {key: opening("P/table", key) - opening("P/raster", key) for key in pt},
            {key: opening("E/table", key) - opening("E/raster", key) for key in pt}, meta, budget, maximum=2)
        result["remote_opening"]["selected_families"] = len(remotes["P/table"]["pairs"])
        result["remote_opening"]["resampling_clusters"] = "All held-out families with their goals and selected wall switch"
    return result
