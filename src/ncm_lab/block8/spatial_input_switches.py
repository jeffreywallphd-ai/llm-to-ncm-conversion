"""Certified held-out wall changes with identical endpoint-local inputs."""

from collections import Counter, defaultdict
from copy import deepcopy

from .maze_orientation_data import certify_route, maze_prompt, topology
from .spatial_input_data import original_case, table_case
from .spatial_input_serialization import DIRECTIONS, public_maze
from .structured_eval.runtime import canonical
from .structured_eval.serialization_data import paired_prompt


SWITCHES = "21089927f131f7cbcb59aea0243b332b8237414889822a504d84e181bd746853"
TOKEN_WITNESS = "47aabad60ff4184d9ac4d2a9594b1500313945a67f0797dc4586de64f46d8701"
DELTAS = {name: (dr, dc) for name, dr, dc in DIRECTIONS}


def ports(board, here):
    r, c = here
    return tuple(board[r + dr][c + dc] == "." for _, dr, dc in DIRECTIONS)


def toward(start, goal, move):
    dr, dc = DELTAS[move]
    return (goal[0] - start[0]) * dr + (goal[1] - start[1]) * dc > 0


def alternatives(case, budget):
    source = case["row"]
    board, start, goal = public_maze(source["prompt"])
    truth = source["truth"]
    reference = source["reference"].replace(",", "")
    if ((board, start, goal) != (truth["maze"], truth["start"], truth["goal"])
            or certify_route(board, start, goal, budget) != reference
            or len(reference) not in (10, 12, 18, 20)):
        raise ValueError("wall switches require the unchanged certified held-out goal route")
    size = len(board)
    closed = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)
              if (r + c) % 2 and board[r][c] == "#"
              and all(abs(r - endpoint[0]) + abs(c - endpoint[1]) != 1 for endpoint in (start, goal))]
    positions, here = [tuple(start)], tuple(start)
    for move in reference:
        dr, dc = DELTAS[move]
        here = here[0] + dr, here[1] + dc
        positions.append(here)
    found = []
    for offset in range(2, len(reference) - 2, 2):
        i, j = positions[offset + 1]
        for u, v in closed:
            budget.charge(candidates=1)
            revised = deepcopy(board)
            revised[i][j], revised[u][v] = "#", "."
            path = certify_route(revised, start, goal, budget)
            if path is None or len(path) != len(reference) or path[0] == reference[0]:
                continue
            if ports(revised, start) != ports(board, start) or ports(revised, goal) != ports(board, goal):
                raise ValueError("a remote switch changed an endpoint's incident public ports")
            budget.charge(solver_nodes=8 * size * size)
            revised_root = topology(revised)
            selection = canonical([20261224, "switch", case["root_id"], case["id"], i, j, u, v])
            found.append(dict(selection=selection, source=case, closed=[i, j], opened=[u, v],
                              board=revised, path=path, root=revised_root))
    return found


def build_switches(panel, blocked, tokenizer, budget):
    if len(blocked) != 448:
        raise ValueError("all 448 prior dataset, fitting and evaluation maze families must be excluded")
    by_root = defaultdict(list)
    eligible, count = 0, 0
    for case in panel["cases"]:
        if case["role"] != "solve":
            continue
        found = alternatives(case, budget)
        eligible += bool(found)
        count += len(found)
        by_root[case["root_id"]].extend(found)
    by_root = {root: values for root, values in by_root.items() if values}
    if (eligible, count, len(by_root)) != (56, 249, 39):
        raise ValueError("the independent qualifying wall-change inventory differs")
    excluded, records, light, full = set(blocked), [], [], []
    source_pivots, lengths, transitions = Counter(), Counter(), Counter()
    for root in sorted(by_root):
        chosen = next((entry for entry in sorted(by_root[root], key=lambda entry: entry["selection"])
                       if entry["root"] not in excluded), None)
        if chosen is None:
            raise ValueError("an eligible registered family lost its nonoverlapping wall switch")
        excluded.add(chosen["root"])
        case = chosen["source"]
        source, truth = case["row"], case["row"]["truth"]
        revised = dict(source, id="maze-switch-" + canonical([case["id"], chosen["root"]]),
                       root_id=chosen["root"], split="dev", distribution="tracking",
                       prompt=maze_prompt(chosen["board"], truth["start"], truth["goal"]),
                       reference=",".join(chosen["path"]),
                       truth=dict(truth, maze=chosen["board"]),
                       lineage=dict(source["lineage"], switch_of=case["id"], source_goal_family=root,
                                    closed=chosen["closed"], opened=chosen["opened"]))
        raster = paired_prompt(revised, "solve", 0, tokenizer, budget)
        if raster is None:
            raise ValueError("every registered switch must fit its original context and output cap")
        raster = original_case(dict(raster, variants=dict(legacy=raster["variants"]["legacy"])))
        table = table_case(raster, tokenizer, budget)
        old_table = table_case(case, tokenizer, budget)
        left, right = old_table["variants"]["legacy"]["prompt_ids"], table["variants"]["legacy"]["prompt_ids"]
        if len(left) != len(right) or sum(a != b for a, b in zip(left, right, strict=True)) != 4:
            raise ValueError("every table switch must preserve length and change exactly four tokens")
        item = [root, case["id"], *chosen["closed"], *chosen["opened"], chosen["root"], chosen["path"]]
        light.append(item)
        full.append([*item, raster["variants"]["legacy"]["prompt_ids"],
                     table["variants"]["legacy"]["prompt_ids"], raster["variants"]["legacy"]["answer_ids"]])
        source_pivots[str(source["lineage"]["pivot"])] += 1
        lengths[str(truth["distance"])] += 1
        flags = [toward(truth["start"], truth["goal"], move)
                 for move in (source["reference"][0], chosen["path"][0])]
        transitions["_".join("toward" if flag else "away" for flag in flags)] += 1
        records.append(dict(source_family=root, source_id=case["id"], source_pivot=source["lineage"]["pivot"],
                            size=len(chosen["board"]), distance=truth["distance"], source_toward=flags[0],
                            switch_toward=flags[1], closed=chosen["closed"], opened=chosen["opened"],
                            raster=raster, table=table))
    if (len(records), canonical(light), canonical(full), dict(source_pivots), dict(lengths), dict(transitions)) != (
            39, SWITCHES, TOKEN_WITNESS, {"0": 29, "4": 10}, {"10": 9, "12": 9, "18": 13, "20": 8},
            {"toward_toward": 13, "toward_away": 14, "away_toward": 5, "away_away": 7}):
        raise ValueError("the exact switched-wall, tokenizer or difficulty witness differs")
    return dict(schema="block8_endpoint_fixed_wall_switches_v1", records=records,
                blocked_roots=448, eligible_sources=56, qualifying_edits=249,
                compact_witness=SWITCHES, token_witness=TOKEN_WITNESS,
                source_pivots=dict(source_pivots), lengths=dict(lengths), transitions=dict(transitions))
