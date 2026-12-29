"""Independent public-wall, paired-prefix and bootstrap arithmetic checks."""

from collections import Counter, defaultdict, deque
import random

import numpy as np

from .short_goal_bootstrap import FamilyBootstrap
from .short_goal_graph import SEED
from .structured_eval.runtime import canonical
from .structured_eval.serialization_data import parse_answer


def require(condition, message):
    if not condition:
        raise ValueError(message)


class VerifiedBootstrap(FamilyBootstrap):
    """Check index draws independently and use multiplicities for reductions."""

    def __init__(self, budget, *, seed=SEED):
        super().__init__(budget,seed=seed)
        self.weights = {}

    def matrix(self, metadata):
        keys, indices, identity = super().matrix(metadata)
        if indices is None or identity in self.weights:
            return keys, indices, identity
        strata = {}
        for index, key in enumerate(keys):
            strata.setdefault(canonical(metadata[key]), []).append(index)
        self.budget.charge(bootstrap_draws=self.draws * len(keys))
        rng = random.Random(self.seed)
        independently_drawn = np.empty_like(indices)
        for draw in range(self.draws):
            column = 0
            for group in strata.values():
                for _ in group:
                    independently_drawn[draw, column] = group[rng.randrange(len(group))]
                    column += 1
        require(np.array_equal(indices, independently_drawn), "the registered independent family draws differ")
        multiplicities = np.zeros((self.draws, len(keys)), dtype=np.int32)
        for column in range(len(keys)):
            multiplicities[np.arange(self.draws), independently_drawn[:, column]] += 1
        self.weights[identity] = multiplicities
        return keys, indices, identity

    def paired(self, left, right, metadata, **options):
        value = super().paired(left, right, metadata, **options)
        if not value["defined"]:
            return value
        keys = sorted(metadata)
        delta = np.asarray([int(left[key]) - int(right[key]) for key in keys], dtype=np.int64)
        self.budget.charge(scalar_reductions=self.draws * len(keys))
        values = sorted((self.weights[value["draw_matrix"]] @ delta / len(keys)).tolist())
        require(value["point_bootstrap_interval"] == [values[124], values[4874]]
            and value["net"] == sum(delta) and value["gains"] == sum(delta > 0)
            and value["losses"] == sum(delta < 0) and value["ties"] == sum(delta == 0),
            "independent paired count or quantile arithmetic differs")
        if not value["gains"] + value["losses"]:
            maximum = options.get("maximum", 1)
            bound = maximum * (1 - .05 ** (1 / len(keys)))
            require(value["interval"] == [-bound, bound], "zero-discordance decision uncertainty differs")
        return value

    def ratio(self, left, right, metadata):
        value = super().ratio(left, right, metadata)
        if not metadata:
            return value
        keys = sorted(metadata)
        operands = np.asarray([(*left[key], *right[key]) for key in keys], dtype=np.int64)
        self.budget.charge(scalar_reductions=4 * self.draws * len(keys))
        totals = self.weights[value["draw_matrix"]] @ operands
        valid = (totals[:, 1] != 0) & (totals[:, 3] != 0)
        require(value["undefined_draws"] == int((~valid).sum()), "undefined conditional draw count differs")
        if valid.all():
            values = sorted((totals[:, 0] / totals[:, 1] - totals[:, 2] / totals[:, 3]).tolist())
            require(value["interval"] == [values[124], values[4874]], "independent ratio quantiles differ")
        else:
            require(value["interval"] is None and not value["defined"], "undefined conditional intervals require explicit status")
        return value


def route_length(truth):
    """BFS directly on the public raster, independent of the training solver."""
    board, source, goal = truth["maze"], tuple(truth["start"]), tuple(truth["goal"])
    queue, seen = deque([(source, 0)]), {source}
    while queue:
        here, distance = queue.popleft()
        if here == goal:
            return distance
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            cell = here[0] + dr, here[1] + dc
            if (0 <= cell[0] < len(board) and 0 <= cell[1] < len(board[0])
                    and board[cell[0]][cell[1]] != "#" and cell not in seen):
                seen.add(cell)
                queue.append((cell, distance + 1))
    raise ValueError("an operation question has no reachable goal")


def operation_recount(values, roster, saved, eos_ids):
    free = {row["record_id"]: row for row in values if row["kind"] == "free"
            and row["record_id"] in {case["id"] for case in roster["cases"]}}
    cases = {case["id"]: case for case in roster["cases"]}
    require(set(free) == set(cases), "the independent operation matrix is incomplete")
    result = {}
    directions = dict(N=(-1, 0), E=(0, 1), S=(1, 0), W=(0, -1))
    for key, case in cases.items():
        body, truth = free[key], case["row"]["truth"]
        ids, expected = body["generation"]["token_ids"], case["variants"]["legacy"]["answer_ids"]
        reference = case["row"]["reference"].split(",")
        require(route_length(truth) == len(reference), "the public reference is nonoptimal")
        actions = parse_answer(case["row"], body["text"], "legacy") if body["score"]["syntax"] else []
        admitted = body["score"]["syntax"] and ids[-1] in eos_ids
        position, legal = tuple(truth["start"]), True
        for action in actions:
            dr, dc = directions[action]
            position = position[0] + dr, position[1] + dc
            if (not 0 <= position[0] < len(truth["maze"]) or not 0 <= position[1] < len(truth["maze"][0])
                    or truth["maze"][position[0]][position[1]] == "#"):
                legal = False
                break
        solved = admitted and legal and position == tuple(truth["goal"]) and len(actions) == len(reference)
        action_prefix, token_prefix = {}, {}
        for length in (1, 2, 4, 6, 8):
            supported = length <= len(reference)
            action_prefix[str(length)] = (admitted and actions[:length] == reference[:length]) if supported else None
            token_prefix[str(length)] = (admitted and ids[:length] == expected[:length]
                                         and action_prefix[str(length)]) if supported else None
        observed = saved["individuals"][key]
        require(observed["prefix"] == action_prefix and observed["token_prefix"] == token_prefix
                and observed["optimal"] == solved and observed["admitted"] == admitted,
                "independent public-wall or admission-qualified prefix arithmetic differs")
        result[key] = dict(admitted=admitted, optimal=solved, action=action_prefix, token=token_prefix,
                           first=actions[0] if actions else None)
    totals = defaultdict(Counter)
    for family in roster["families"]:
        members = [result[key] for key in family["full"]]
        own = totals[family["split"]]
        own.update(families=1, admitted=sum(row["admitted"] for row in members),
                   individual_optimal=sum(row["optimal"] for row in members),
                   optimal_pairs=all(row["optimal"] for row in members))
        for k in (1, 2, 4, 6, 8):
            own["j" + str(k)] += all(row["action"][str(k)] for row in members)
            own["token_j" + str(k)] += all(row["token"][str(k)] for row in members)
        near_ids = [free[key]["generation"]["token_ids"][:family["horizon"]] for key in family["near"]]
        near_truth = [cases[key]["variants"]["legacy"]["answer_ids"][:family["horizon"]] for key in family["near"]]
        own["near_raw_exact"] += near_ids == near_truth
    for split, observed in totals.items():
        prior = saved["totals"][split]
        for key in ("families", "admitted", "individual_optimal", "optimal_pairs", "near_raw_exact"):
            require(observed[key] == prior[key], "independent whole-family operation totals differ")
        for prefix in ("j", "token_j"):
            require({str(k): observed[prefix + str(k)] for k in (1, 2, 4, 6, 8)} == prior[prefix],
                    "independent sibling prefix totals differ")
    return dict(status="passed", questions=len(cases), families=len(roster["families"]),
                total_counts={key: dict(value) for key, value in totals.items()})
