"""Measure maze progress and general capability on unchanged evaluation cases."""

from collections import Counter, defaultdict
import random

from .concentration_evaluation import controls, profiles as concentrated_profiles
from .concentration_plan import owned
from .constraint_data import maze_support, next_cell, sudoku_support
from .constraint_loss import MODES
from .interface_evaluation import EvaluationMeter, contrast, scores
from .ordinary_evaluation import CONTRACT, adapted, collect, panel_details, solve_effect
from .structured_eval.runtime import checked
from .structured_eval.serialization_data import SUITES, parse_answer
from .structured_eval.serialization_results import oracle_summary


def profiles(plan, fitted, budget):
    baseline = checked(plan["baseline_plan"], budget)["profiles"][:2]
    if [profile["mode"] for profile in baseline] != ["native", "causal"]:
        raise ValueError("the constraint evaluation requires both matched decoding modes")
    return adapted(baseline, fitted["training_arm"], fitted)


def maze_progress(case, row):
    if not case["score"]["admitted"]:
        return dict(p8=0, wall_only_p8=0, shortest_prefix=0, legal_moves=0, first_wall=None,
                    first_revisit=None, stopped_early=False, goal=False, optimal=False, admitted=False)
    truth = row["truth"]
    actions = parse_answer(row, case["text"], case["encoding"])
    gold = parse_answer(row, row["reference"], "legacy")
    here, goal = tuple(truth["start"]), tuple(truth["goal"])
    visited = {here}
    first_wall = first_revisit = first_goal = None
    shortest_prefix = next((i for i, (a, b) in enumerate(zip(actions, gold)) if a != b), min(len(actions), len(gold)))
    for index, move in enumerate(actions):
        nxt = next_cell(truth["maze"], here, move)
        if nxt is None:
            first_wall = index
            break
        if nxt in visited and first_revisit is None:
            first_revisit = index
        visited.add(nxt)
        here = nxt
        if here == goal and first_goal is None:
            first_goal = index+1
    legal = len(actions) if first_wall is None else first_wall
    p8 = min(8, legal, *[i for i in (first_revisit, first_goal) if i is not None])
    reached = first_wall is None and here == goal
    return dict(p8=p8, wall_only_p8=min(8, legal), shortest_prefix=shortest_prefix, legal_moves=legal,
                first_wall=first_wall, first_revisit=first_revisit, stopped_early=len(actions) < len(gold) and not reached,
                goal=reached, optimal=reached and len(actions)==len(gold), admitted=True)


class LocalSearch:
    def __init__(self):
        self.nodes = 0

    def charge(self, *, solver_nodes):
        self.nodes += solver_nodes
        if self.nodes > 5_000_000:
            raise ValueError("bounded evaluation legality recount exhausted")


def sudoku_free(body, row):
    puzzle = row["truth"]["puzzle"]
    solution = row["truth"]["solution"]
    missing = [(r, c) for r in range(9) for c in range(9) if not puzzle[r][c]]
    if not body["score"]["admitted"]:
        return 0, len(missing)
    board = parse_answer(row, body["text"], body["encoding"])
    return sum(board[r][c] == solution[r][c] for r, c in missing), len(missing)


def oracle_blocks(body, case, alphabets, budget):
    family = body["suite"]
    truth = case["row"]["truth"]
    labels = case["variants"]["legacy"]["answer_ids"]
    digit_tokens = {token: digit for digit, token in alphabets["digit"].items()}
    move_tokens = {token: direction for name in ("first_move", "later_move")
                   for direction, token in alphabets[name].items()}
    values = digit_tokens if family == "sudoku" else move_tokens
    numbered = [(position, value) for position, token in enumerate(labels) if (value := values.get(token))]
    puzzle = [value for row in truth.get("puzzle", ()) for value in row]
    total = Counter()
    for view in body["views"]:
        start = view["start"]
        emitted = view["predictions"]
        target = view["reference_ids"]
        if len(emitted) != 8 or target != labels[start:start+8] or len(target) != view["valid_positions"]:
            raise ValueError("the correct-prefix record differs from its frozen token view")
        active = [(i, j, symbol) for j, (i, symbol) in enumerate(numbered)
                  if start <= i < start+len(target) and (family == "maze" or not puzzle[j])]
        if not active:
            continue
        predicted = [values.get(emitted[index-start], "?") for index, _, _ in active]
        if family == "maze":
            for position, ((index, _, _), symbol) in enumerate(zip(active, predicted, strict=True)):
                if alphabets["first_move" if index == 0 else "later_move"].get(symbol) != emitted[index-start]:
                    predicted[position] = "?"
            earlier = [symbol for index, symbol in numbered if index < start]
            legal = maze_support(truth["maze"], truth["start"], earlier, len(active), budget)
        else:
            earlier = [(j, symbol) for j, (index, symbol) in enumerate(numbered) if index < start]
            legal = sudoku_support(truth["puzzle"], earlier, [j for _, j, _ in active], budget)
        allowed = [set(column) for column in zip(*legal, strict=True)]
        exact = all(symbol == gold for symbol, (_, _, gold) in zip(predicted, active, strict=True))
        supported = all(symbol in domain for symbol, domain in zip(predicted, allowed, strict=True))
        legal_tuple = "".join(predicted) in legal
        total.update(blocks=1, positions=len(active), exact=exact, locally_legal=legal_tuple,
                     unsupported=not supported, incompatible=supported and not legal_tuple,
                     values_correct=sum(symbol == gold for symbol, (_, _, gold) in zip(predicted, active, strict=True)),
                     first_blocks=start == 0, exact_first=start == 0 and exact)
    return total


def diagnostics(rows, roster, alphabets, budget):
    mazes, sudoku, oracle = {}, defaultdict(lambda: [0, 0]), defaultdict(Counter)
    sorting = [row for row in rows if row["kind"] == "gold_prefix" and row["suite"] == "language"
               and row["difficulty"] == "sort16"]
    for body in rows:
        suite, role = body["suite"], body["role"]
        if suite not in ("maze", "sudoku") or role not in ("solve", "fit_solve"):
            continue
        case = roster[body["record_id"]]
        if body["encoding"] != "legacy":
            raise ValueError("constraint diagnostics require the frozen legacy representation")
        if body["kind"] == "gold_prefix":
            oracle[f"{suite}_{role}"].update(oracle_blocks(body, case, alphabets, budget))
        elif suite == "maze" and role == "solve":
            mazes[body["root_id"]] = maze_progress(body, case["row"])
        elif suite == "sudoku":
            correct, total = sudoku_free(body, case["row"])
            sudoku[role][0] += correct
            sudoku[role][1] += total
    if len(mazes) != 8 or sudoku["solve"][1] != 328 or sudoku["fit_solve"][1] != 169:
        raise ValueError("the maze and Sudoku mechanism diagnostics require the exact roster")
    return dict(maze_development=mazes, maze_p8=sum(item["p8"] for item in mazes.values()),
                sudoku_free=dict(sudoku), oracle={key: dict(counts) for key, counts in oracle.items()},
                sorting_correct_prefix=oracle_summary(sorting) if sorting else None)


def paired_p8(left, right, roots, seed, budget):
    delta = {key: item["p8"]-right[key]["p8"] for key, item in left.items()}
    strata = defaultdict(list)
    for key in sorted(delta):
        strata[roots[key]["difficulty"]].append(delta[key])
    budget.charge(bootstrap_draws=1000*len(delta))
    rng = random.Random(seed)
    resampled = sorted(sum(rng.choice(values) for values in strata.values() for _ in values)/len(delta)
                       for _ in range(1000))
    return dict(root_deltas=delta, total_gain=sum(delta.values()), improved=sum(x > 0 for x in delta.values()),
                mean_interval=[resampled[24], resampled[974]], draws=1000)


def concentrated_controls(plan, roster, budget):
    """Return all legacy controls through the audited concentrated checkpoint."""
    lock = plan["constraints"]
    parent_ref, parent = lock["parent"], checked(lock["parent"], budget)
    if any(plan[key] != parent[key] for key in (*CONTRACT, "evaluation_roster", "baseline_plan", "baseline")):
        raise ValueError("constraint controls must retain their exact inference contracts")
    _, groups = controls(parent, roster, budget)
    publications = lock["publications"]
    control_fit = owned(parent_ref, parent, "train_joint_copy", publications["train_joint_copy"], budget)
    control_eval = owned(parent_ref, parent, "eval_concentrated", publications["eval_concentrated"], budget)
    reuse = collect(parent_ref, control_eval["cases"], concentrated_profiles(parent, control_fit, budget), roster, budget)
    for item in reuse.values():
        groups[item["profile"]].append(item)
    return groups


def compare(run, plan, fits, measurements):
    budget = EvaluationMeter(run)
    lock = plan["constraints"]
    roster = checked(plan["evaluation_roster"], budget)["cases"]
    cases = {row["id"]: row for row in roster}
    roots = {row["root_id"]: dict(difficulty=row["difficulty"], distribution="tracking") for row in roster}
    groups = concentrated_controls(plan, roster, budget)
    prior = checked(lock["report"], budget)
    fresh = {}
    for arm in MODES:
        fresh.update(collect(run.plan_ref, measurements[arm]["cases"], profiles(plan, fits[arm], budget), roster, budget))
    reused = sum(map(len, groups.values()))
    if (len(fresh), reused) != (1296, 4104):
        raise ValueError("constraint study measured or reused pass count differs")
    for item in fresh.values():
        groups[item["profile"]].append(item)
    output, decisions = {}, {}
    alphabets = checked(lock["supports"], budget)["alphabets"]
    local = LocalSearch()
    for name, items in groups.items():
        row, decisions[name] = scores(items)
        seen = prior["profiles"].get(name)
        if seen and any(row[key] != seen[key] for key in ("structured", "language", "oracle")):
            raise ValueError("rescoring changed the audited control outcome")
        fingerprint, = {item["weights_sha256"] for item in items}
        row.update(panel_details(items, roster), diagnostics=diagnostics(items, cases, alphabets, local),
                   weights_sha256=fingerprint, new_passes=0 if seen else len(items),
                   reused_passes=len(items) if seen else 0)
        output[name] = row
    baseline_p8 = {key: output[key]["diagnostics"]["maze_p8"] for key in
                   ("joint_concentrated-native", "joint_ordinary-native", "joint_concentrated-causal", "original-causal")}
    if list(baseline_p8.values()) != [18, 19, 16, 0]:
        raise ValueError("maze progress rescoring did not reproduce the frozen control totals")
    for arm in MODES:
        for mode in ("native", "causal"):
            name = f"{arm}-{mode}"
            row = output[name]
            for base in ("joint_concentrated", "joint_ordinary", "uniform_content_ce"):
                reference = f"{base}-{mode}"
                delta = contrast(row, decisions[name], output[reference], decisions[reference], roots, budget, plan["seed"])
                row["against_"+base] = dict(delta, **solve_effect(delta["paired_roots"]))
    joint = output["joint_legal-native"]
    p8 = {name: paired_p8(joint["diagnostics"]["maze_development"], output[name]["diagnostics"]["maze_development"],
                          roots, plan["seed"], budget) for name in ("joint_concentrated-native", "projection-native")}
    keep = joint["against_joint_concentrated"]
    nonregression = all(keep["net_solved_roots"][suite] >= 0 for suite in SUITES)
    admission = sum(x["admitted"] for x in joint["diagnostics"]["maze_development"].values())
    sudoku = joint["diagnostics"]
    retention = {name: all(value["against_"+base]["retention_gate"]
                           for base in ("joint_concentrated", "joint_ordinary", "uniform_content_ce"))
                 for name, value in output.items() if value["new_passes"]}
    guard = (nonregression and admission == 8 and all(retention.values())
             and joint["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3
             and sudoku["oracle"]["sudoku_solve"]["values_correct"] >= 232
             and sudoku["sudoku_free"]["solve"][0] >= 118)
    return dict(profiles=output, new_passes=len(fresh), reused_passes=reused, paired_p8=p8,
                primary_maze_progress=guard and joint["diagnostics"]["maze_p8"] >= 30
                and p8["projection-native"]["total_gain"] >= 8 and p8["joint_concentrated-native"]["improved"] >= 4,
                complete_solve_gate=guard and keep["solve_gate"], guard=guard, retention=retention,
                legality_solver_nodes=local.nodes, concentration_report=lock["report"])
