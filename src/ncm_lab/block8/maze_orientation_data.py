"""Materialize the preregistered maze orientation contrast and its held-out edits."""

from collections import Counter, defaultdict
import json

from .constraint_data import next_cell, token_layout
from .curriculum_data import parts
from .interface_data import measure_schedule
from .structured_eval.data import dihedral, maze
from .structured_eval.runtime import canonical
from .structured_eval.scoring import MOVES, shortest_path
from .structured_eval.serialization_data import paired_prompt


SWAP_SEED = 20261220
PANEL_SEED = 20261222
ASSIGNMENT_SHA256 = "36357aa41224e74e09c04ec937c5655736185266c94ac6add7e9a00dffdf10cb"
ARMS = ("balanced", "crossed")
REFLECT = str.maketrans("NESW", "WSEN")
SIZES = (9, 13)


def topology(board):
    return "maze:" + canonical(min(json.dumps(value) for value in dihedral(board)))


def maze_prompt(board, start, goal):
    rows = json.dumps(["".join(row) for row in board])
    return (f"Maze rows: {rows}. # is a wall, . is open. Start at zero-based{start}, goal{goal}. "
            "Return only comma-separated N,E,S,W moves reaching the goal; no explanation.")


def tree_route(board, start, goal, budget):
    """Verify an owned perfect maze with an independent depth-first room traversal."""
    size = len(board)
    if any(len(row) != size or set(row) - {"#", "."} for row in board):
        raise ValueError("maze must be a square wall/open grid")
    opened = {(row, col) for row in range(size) for col in range(size) if board[row][col] == "."}
    rooms = {(row, col) for row in range(1, size - 1, 2) for col in range(1, size - 1, 2)}
    if not rooms <= opened or any(
        not (0 < row < size - 1 and 0 < col < size - 1) or (row % 2 == col % 2 == 0)
        for row, col in opened
    ):
        raise ValueError("maze cells do not follow the complete room lattice")
    edges = len(opened) - len(rooms)
    if edges != len(rooms) - 1 or tuple(start) not in rooms or tuple(goal) not in rooms:
        return None
    stack = [tuple(start)]
    parents = {tuple(start): None}
    while stack:
        here = stack.pop()
        budget.charge(solver_nodes=4)
        for move, (dr, dc) in MOVES.items():
            mid, nxt = (here[0]+dr, here[1]+dc), (here[0]+2*dr, here[1]+2*dc)
            if mid in opened and nxt in rooms and nxt not in parents:
                parents[nxt] = here, move
                stack.append(nxt)
    if parents.keys() != rooms:
        return None
    path, cursor = [], tuple(goal)
    while parents[cursor] is not None:
        cursor, move = parents[cursor]
        path.append(move * 2)
    return "".join(reversed(path))


def certify_route(board, start, goal, budget):
    path = tree_route(board, start, goal, budget)
    if path is not None:
        budget.charge(solver_nodes=4 * len(board)**2)
        if list(path) != shortest_path(board, start, goal):
            raise ValueError("independent room and cell traversals disagree")
    return path


def transposed(source, budget):
    truth = source["truth"]
    board = [list(row) for row in zip(*truth["maze"], strict=True)]
    start, goal = truth["start"][::-1], truth["goal"][::-1]
    path = certify_route(board, start, goal, budget)
    expected = source["reference"].replace(",", "").translate(REFLECT)
    if (path != expected or len(expected) != truth["distance"]
            or topology(truth["maze"]) != source["root_id"] or topology(board) != source["root_id"]
            or start != truth["start"] or goal != truth["goal"]):
        raise ValueError("diagonal transpose must preserve the registered maze family and exact route")
    return dict(source, id=source["id"]+"-transpose", prompt=maze_prompt(board, start, goal),
                reference=",".join(path), truth=dict(maze=board, start=start, goal=goal, distance=len(path)),
                lineage=dict(source["lineage"], diagonal_transpose_of=source["id"]))


def transformed_row(row, tokenizer, budget):
    source = transposed(row["evaluation_row"], budget)
    case = paired_prompt(source, "solve", 0, tokenizer, budget)
    if case is None or len(case["variants"]["legacy"]["answer_ids"]) != len(row["answer_ids"]):
        raise ValueError("transpose must preserve label lengths and actual terminal EOS")
    variant = case["variants"]["legacy"]
    revised = dict(row, id=row["id"]+"-transpose", prompt_ids=variant["prompt_ids"],
                   answer_ids=variant["answer_ids"], evaluation_row=source)
    token_layout(row, tokenizer, budget)
    token_layout(revised, tokenizer, budget)
    return revised


def orientations(row):
    moves = row["evaluation_row"]["reference"].replace(",", "")
    if len(moves) < 8 or moves[0] not in "ES":
        raise ValueError("the registered entrance must face east or south and fill the first block")
    return (len(row["evaluation_row"]["truth"]["maze"]),
            moves[:8] if moves[0] == "E" else moves[:8].translate(REFLECT), int(moves[0] == "E"))


def assignment(records, positions, witness):
    encoded = witness["short_id_orient_and_exchanges"]
    by_key = {row_id.removeprefix("maze-")[:5]: row_id for row_id in positions}
    resolved = [[by_key[key], east, swaps] for key, east, swaps in encoded]
    if (witness["schema"] != "block8_maze_orientation_assignment_v1"
            or witness["full_assignment_sha256"] != ASSIGNMENT_SHA256
            or len(resolved) != len(by_key) or len(by_key) != len(positions)
            or len({row[0] for row in resolved}) != len(resolved)
            or canonical(resolved) != ASSIGNMENT_SHA256
            or resolved != sorted(resolved, key=lambda row: (*orientations(records[row[0]])[:2], row[0]))):
        raise ValueError("the preregistered maze orientation assignment differs")
    for row_id, east, swaps in resolved:
        if east not in (0, 1) or not 0 <= swaps <= len(positions[row_id]):
            raise ValueError("invalid orientation or exchanged exposure count")
    return resolved


def draw_for(draw, row):
    return dict(draw, id=row["id"], record_sha256=canonical(row))


def paired_swaps(assigned, focused, positions, rows, original, variants, draws):
    quotas, exchange, exposure = Counter(), defaultdict(list), Counter()
    for row_id, east, swaps in assigned:
        size, opening, _ = orientations(rows[row_id])
        count, focal = len(positions[row_id]), row_id in focused
        quotas[size, east] += count
        quotas[size, east, "focal"] += count if focal else 0
        if focal and (count, swaps) != (10, 5):
            raise ValueError("each focal maze must retain ten starts with five exchanges")
        exposure[size, "changed"] += swaps
        exposure[size, "varied"] += int(0 < swaps < count)
        exposure[size, "balanced"] += min(swaps, count-swaps)
        alt = variants[original[row_id, 1-east]]
        fitted = variants[original[row_id, east]]
        ordered = sorted(positions[row_id], key=lambda pos: canonical([SWAP_SEED, "swap", row_id, *pos]))
        for step, slot in ordered[:swaps]:
            lengths = (len(fitted["prompt_ids"]), len(alt["prompt_ids"]))
            key = (*lengths, row_id, step, slot) if east == 0 else (*lengths[::-1], row_id, step, slot)
            exchange[size, opening, east].append((key, step, slot, alt))
    if (tuple(quotas[size, east] for size in SIZES for east in (1, 0)) != (46, 45, 55, 56)
            or any(quotas[size, east, "focal"] != 10 for size in SIZES for east in (0, 1))
            or [tuple(exposure[size, key] for key in ("balanced", "varied", "changed"))
                for size in SIZES] != [(29, 17, 36), (38, 23, 44)]):
        raise ValueError("scheduled orientation exposure differs from the certified assignment")
    for size, opening in sorted({(size, opening) for size, opening, _ in exchange}):
        southward = sorted(exchange[size, opening, 0])
        eastward = sorted(exchange[size, opening, 1])
        for (_, step_a, slot_a, row_a), (_, step_b, slot_b, row_b) in zip(southward, eastward, strict=True):
            draws[step_a][slot_a] = draw_for(draws[step_a][slot_a], row_b)
            draws[step_b][slot_b] = draw_for(draws[step_b][slot_b], row_a)


def certify_schedules(original, fixed, varied, rows, oriented, eos):
    summary, drifts = {}, []
    for arm, draw_list in zip(ARMS, (fixed, varied), strict=True):
        audit = measure_schedule(list(oriented.values()), draw_list, eos)
        geometry = max(len(oriented[draw["id"]]["prompt_ids"])+draw["start"]+8
                       for batch in draw_list for draw in batch)
        if (audit["updates"], sum(audit["supervised_positions"].values()), sum(audit["eos_by_slot"].values()),
                sum(audit["source_positions"].values()), geometry) != (1000, 54069, 2289, 3955576, 2329):
            raise ValueError("orientation schedule is outside the registered training geometry")
        summary[arm] = audit
    roots = {arm: Counter() for arm in ARMS}
    directions = {arm: defaultdict(set) for arm in ARMS}
    costs = Counter()
    lengths = Counter()
    old_maze, old_starts, old_moves = 0, 0, 0
    for base_batch, batch_a, batch_b in zip(original, fixed, varied, strict=True):
        for base, a, b in zip(base_batch, batch_a, batch_b, strict=True):
            row_a, row_b = oriented[a["id"]], oriented[b["id"]]
            (_, pa, ya), = parts(row_a, a, 8)
            (_, pb, yb), = parts(row_b, b, 8)
            old = rows[base["id"]]
            if ya != yb or a["pool"] != b["pool"] or a["start"] != b["start"] or a["length"] != b["length"]:
                raise ValueError("arms differ at a supervised token, pool or offset")
            costs.update(balanced=len(pa)+len(ya)-1, crossed=len(pb)+len(yb)-1)
            if old["family"] != "maze":
                if a != base or b != base:
                    raise ValueError("changes are restricted to the maze draws")
                continue
            old_maze += 1
            old_moves += int(base["start"] < len(old["answer_ids"])-1)
            old_starts += int(base["start"] == 0)
            if a != b:
                if base["start"] != 0 or row_a["group_id"] == row_b["group_id"] or len(ya) != 8:
                    raise ValueError("only opposing first views of distinct roots may exchange")
                drifts.append(abs(len(pa)-len(pb)))
                lengths[orientations(old)[0]] += len(pb)-len(pa)
            if base["start"] == 0:
                for arm, row in zip(ARMS, (row_a, row_b), strict=True):
                    roots[arm][row["group_id"]] += 1
                    directions[arm][row["group_id"]].add(orientations(row)[2])
    mixed = {arm: sum(len(values) == 2 for values in roots_by_arm.values())
             for arm, roots_by_arm in directions.items()}
    if ((old_maze, old_moves, old_starts) != (547, 449, 202)
            or roots[ARMS[0]] != roots[ARMS[1]] or len(drifts) != 80
            or max(drifts) > 13 or sum(drifts) > 304 or any(lengths.values())
            or mixed != {"balanced": 0, "crossed": 40}
            or tuple(costs[arm] for arm in ARMS) != (3937645, 3937645)):
        raise ValueError("matched root exposure and source-position bounds differ")
    return summary, dict(swapped_draws=len(drifts), max_prompt_delta=max(drifts),
                         total_absolute_prompt_delta=sum(drifts),
                         source_delta_by_size={str(size): value for size, value in lengths.items()},
                         causal_source_positions=dict(costs), both_orientations=mixed)


def training_schedules(corpus, draws, roster, witness, tokenizer, budget):
    rows = {row["id"]: row for row in corpus["records"]}
    maze_rows = {row_id: row for row_id, row in rows.items() if row["family"] == "maze"}
    positions = defaultdict(list)
    for step, batch in enumerate(draws):
        for slot, draw in enumerate(batch):
            if draw["id"] in maze_rows and draw["start"] == 0:
                positions[draw["id"]].append((step, slot))
    members = {case["root_id"] for case in roster if (case["suite"], case["role"]) == ("maze", "fit_solve")}
    focused = {key for key, row in maze_rows.items() if row["group_id"] in members}
    if (len(maze_rows), len(positions), len(focused)) != (62, 61, 4):
        raise ValueError("the sealed maze corpus or exposed maze families differ")
    resolved = assignment(rows, positions, witness)
    options, variants = {}, dict(rows)
    selected = {row_id: east for row_id, east, _ in resolved}
    for row_id in positions:
        row = rows[row_id]
        variant = transformed_row(row, tokenizer, budget)
        _, _, east = orientations(row)
        options[row_id, east] = row_id
        options[row_id, 1-east] = variant["id"]
        variants[variant["id"]] = variant
    fixed = [[draw_for(draw, variants[options[draw["id"], selected[draw["id"]]]])
              if draw["id"] in selected else draw for draw in batch] for batch in draws]
    varied = [batch[:] for batch in fixed]
    paired_swaps(resolved, focused, positions, rows, options, variants, varied)
    schedules = dict(zip(ARMS, (fixed, varied), strict=True))
    audits, proof = certify_schedules(draws, fixed, varied, rows, variants, tokenizer.eos_ids)
    used = {draw["id"] for batch in varied + fixed for draw in batch}
    overlay = [variants[key] for key in sorted(used - rows.keys())]
    if len(overlay) != 48 or len({canonical(row["prompt_ids"]) for row in overlay}) != 48:
        raise ValueError("the exact new target overlay differs")
    return dict(corpus, records=corpus["records"]+overlay), overlay, schedules, audits, resolved, proof


def wall_edits(source, pivot, budget):
    """Swap one forward door at the named pivot while preserving the perfect tree."""
    truth = source["truth"]
    board, start, goal = truth["maze"], truth["start"], truth["goal"]
    path = source["reference"].replace(",", "")
    here, previous = tuple(start), None
    for move in path[:pivot]:
        previous, here = here, next_cell(board, here, move)
    forward = [(move, nxt) for move in MOVES if (nxt := next_cell(board, here, move)) not in (None, previous)]
    if len(forward) != 1 or forward[0][0] != path[pivot]:
        return
    original_move, closed = forward[0]
    size = len(board)
    for move, (dr, dc) in MOVES.items():
        room = here[0]+2*dr, here[1]+2*dc
        opened = here[0]+dr, here[1]+dc
        if (move == original_move or not all(0 < value < size-1 for value in room)
                or board[opened[0]][opened[1]] != "#" or board[room[0]][room[1]] != "."):
            continue
        revised = [row[:] for row in board]
        revised[closed[0]][closed[1]], revised[opened[0]][opened[1]] = "#", "."
        route = certify_route(revised, start, goal, budget)
        if (route is None or len(route) != len(path) or route[:pivot] != path[:pivot]
                or route[pivot:pivot+2] != move*2):
            continue
        if sum(a != b for row, copy in zip(board, revised, strict=True)
               for a, b in zip(row, copy, strict=True)) != 2:
            raise ValueError("a paired edit must change exactly two wall cells")
        root = topology(revised)
        yield dict(source, root_id=root, id=root.replace(":", "-")+"-edit",
                   prompt=maze_prompt(revised, start, goal), reference=",".join(route),
                   truth=dict(maze=revised, start=start, goal=goal, distance=len(route)),
                   lineage=dict(source["lineage"], edit_of=source["root_id"], pivot=pivot,
                                closed=closed, opened=opened))


def legacy_case(source, role, tokenizer, budget):
    case = paired_prompt(source, "solve", 0, tokenizer, budget)
    if case is None:
        return None
    return dict(case, role=role, variants={"legacy": case["variants"]["legacy"]})


def matched_edit(source, pivot, blocked_roots, source_prompts, tokenizer, budget):
    original = legacy_case(source, "solve", tokenizer, budget)
    if original is None:
        return None
    left = original["variants"]["legacy"]["prompt_ids"]
    if len(left) > 192 or canonical(left) in source_prompts:
        return None
    for edit in wall_edits(source, pivot, budget):
        if edit["root_id"] in blocked_roots or edit["root_id"] == source["root_id"]:
            continue
        revised = legacy_case(edit, "solve", tokenizer, budget)
        if revised is None:
            continue
        right = revised["variants"]["legacy"]["prompt_ids"]
        if len(right) != len(left) or right == left or canonical(right) in source_prompts:
            continue
        truth = source["truth"]
        if certify_route(truth["maze"], truth["start"], truth["goal"], budget) != source["reference"].replace(",", ""):
            raise ValueError("original route differs from the independent perfect-tree proof")
        return original, revised
    return None


def panel(corpus, legacy, source_rows, tokenizer, budget, candidate_limit=20_000):
    """Generate paired edits without consulting any model outputs."""
    mazes = [case for case in legacy if case["suite"] == "maze"]
    tracking = [case for case in mazes if case["role"] in ("solve", "fit_solve")]
    evaluation_roots = {case["root_id"] for case in legacy if case["role"] not in ("fit", "fit_solve")}
    train_prompts = {canonical(row["prompt_ids"]) for row in corpus["records"]}
    if evaluation_roots & {row["group_id"] for row in corpus["records"]}:
        raise ValueError("nested training families overlap a held-out legacy family")
    cases, equivalents, interventions = [], [], []
    source_prompts = train_prompts | {canonical(variant["prompt_ids"]) for case in legacy
                                      for variant in case["variants"].values()}
    blocked_roots = {topology(row["truth"]["maze"]) for row in source_rows if row["suite"] == "maze"}
    blocked_roots.update(row["group_id"] for row in corpus["records"] if row["family"] == "maze")
    blocked_roots.update(case["root_id"] for case in mazes)
    for original in tracking:
        source = transposed(original["row"], budget)
        varied = legacy_case(source, original["role"], tokenizer, budget)
        if varied is None or varied["root_id"] != original["root_id"] or varied["id"] == original["id"]:
            raise ValueError("held-out transpose changed family or token admission")
        prompt = canonical(varied["variants"]["legacy"]["prompt_ids"])
        if original["role"] == "solve" and prompt in source_prompts:
            raise ValueError("held-out transposed prompt repeats a seen prompt")
        source_prompts.add(prompt)
        cases.append(varied)
        equivalents.append(dict(original=original["id"], transpose=varied["id"], root=original["root_id"],
                                role=original["role"]))
    if (len(cases), Counter(case["role"] for case in cases)) != (12, Counter(solve=8, fit_solve=4)):
        raise ValueError("twelve registered legacy families required for orientation evaluation")
    remaining = {(size, pivot, head): count for size in SIZES
                 for pivot, head, count in ((0, "", 6), (4, "E", 3), (4, "S", 3))}
    examined = 0
    for index in range(candidate_limit):
        if not any(remaining.values()):
            break
        size = (9, 13, 17)[index % 3]
        if size not in SIZES or not any(count for (side, _, _), count in remaining.items() if side == size):
            continue
        budget.charge(candidates=1, solver_nodes=4*size**2)
        examined += 1
        row = maze(index, PANEL_SEED, budget)
        root = row["root_id"]
        if root in blocked_roots or not 8 <= row["truth"]["distance"] <= 63:
            continue
        source = dict(row, id=root.replace(":", "-")+"-diagnostic", split="dev",
                      distribution="wall_edit_diagnostic")
        for pivot in (0, 4):
            stratum = size, pivot, "" if pivot == 0 else source["reference"][0]
            if not remaining.get(stratum):
                continue
            matched = matched_edit(source, pivot, blocked_roots, source_prompts, tokenizer, budget)
            if matched is None:
                continue
            a, b = matched
            remaining[stratum] -= 1
            blocked_roots.update((a["root_id"], b["root_id"]))
            pair_id = canonical([PANEL_SEED, a["root_id"], b["root_id"], pivot])
            interventions.append(dict(pair=pair_id, members=[a["id"], b["id"]],
                                      size=size, pivot=pivot, prefix=source["reference"][0]))
            for case in matched:
                source_prompts.add(canonical(case["variants"]["legacy"]["prompt_ids"]))
                cases.append(case)
            break
    if any(remaining.values()) or len(interventions) != 24 or len({case["id"] for case in cases}) != 60:
        raise ValueError(f"wall-edit preparation quotas incomplete after {examined} candidates: {remaining}")
    cases.sort(key=lambda case: canonical([PANEL_SEED, "presentation", case["id"]]))
    return dict(cases=cases, transpositions=equivalents, edits=interventions, candidates=examined)
