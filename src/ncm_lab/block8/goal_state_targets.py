"""Build verified spatial and Sudoku states outside the generator API."""

from collections import Counter

from .constraint_data import next_cell, peers, token_layout, view_key
from .structured_eval.data import sudoku_solutions
from .structured_eval.runtime import canonical
from .structured_eval.scoring import MOVES, validate_truth


TAPS = (2, 9, 15)
RESOLUTIONS = (4, 6, 8)
READOUT_FIELDS = dict(alternatives=(0, 3), goal_row=(3, 3), goal_col=(6, 3), exits=(9, 4),
                      candidates=(13, 9), row=(22, 4), col=(26, 4), distance=(30, 5),
                      move=(35, 4), digit=(39, 9))


def field(name, value):
    start, count = READOUT_FIELDS[name]
    flags = name in ("exits", "candidates")
    if flags:
        if len(value) != count or any(type(flag) is not bool for flag in value):
            raise ValueError("verified binary flags must match their readout width")
    elif type(value) is not int or not 0 <= value < count:
        raise ValueError("verified category lies outside its readout field")
    return dict(name=name, offset=start, count=count, kind="flags" if flags else "class", value=value)


def alternative_fields(flags, name):
    count = sum(flags)
    if not count:
        raise ValueError("an eligible operation must have a supported alternative")
    return [field("alternatives", min(count, 3) - 1), field(name, flags)]


def maze_states(source, budget):
    truth = source["truth"]
    board, origin, goal = truth["maze"], tuple(truth["start"]), tuple(truth["goal"])
    path = source["reference"].replace(",", "")
    distances, queue = {goal: 0}, [goal]
    for here in queue:
        for move in MOVES:
            budget.charge(solver_nodes=1)
            nxt = next_cell(board, here, move)
            if nxt is not None and nxt not in distances:
                distances[nxt] = distances[here] + 1
                queue.append(nxt)
    visited, here, result = {origin}, origin, []
    for index, move in enumerate(path):
        budget.charge(solver_nodes=4)
        exits = [(nxt := next_cell(board, here, action)) is not None and nxt not in visited for action in MOVES]
        if distances.get(here) != len(path) - index or not exits[list(MOVES).index(move)]:
            raise ValueError("reference transition must make shortest unvisited goal progress")
        distance = distances[here]
        bucket = next((i for i, cap in enumerate((2, 4, 8, 16)) if distance <= cap), 4)
        result.append(dict(position=here, exits=exits, distance=bucket,
                           goal_row=(goal[0] > here[0]) - (goal[0] < here[0]) + 1,
                           goal_col=(goal[1] > here[1]) - (goal[1] < here[1]) + 1,
                           move=list(MOVES).index(move)))
        here = next_cell(board, here, move)
        visited.add(here)
    if here != goal or len(path) != truth["distance"]:
        raise ValueError("the full verified route must end at its declared goal")
    return result


def domains(board, budget):
    """Check candidate flags by independent peer and grid enumeration."""
    result = []
    for cell, value in enumerate(board):
        budget.charge(solver_nodes=81)
        if value:
            result.append({value})
            continue
        primary = set(range(1, 10)) - {board[i] for i in peers(cell)}
        r, c = divmod(cell, 9)
        used = {board[r * 9 + j] for j in range(9)} | {board[i * 9 + c] for i in range(9)}
        used.update(board[i * 9 + j] for i in range(r // 3 * 3, r // 3 * 3 + 3)
                    for j in range(c // 3 * 3, c // 3 * 3 + 3))
        if not primary or primary != set(range(1, 10)) - used:
            raise ValueError("independent Sudoku candidate enumeration differs or contradicts")
        result.append(primary)
    return result


def sudoku_entry(source, layout, start, budget):
    truth = source["truth"]
    board = [value for row in truth["puzzle"] for value in row]
    solution = [value for row in truth["solution"] for value in row]
    if any(int(digit) != solution[cell] for _, cell, digit in layout):
        raise ValueError("actual Sudoku label tokens must equal the verified unique solution")
    for index, cell, digit in layout:
        if index < start:
            if board[cell] not in (0, int(digit)):
                raise ValueError("completed earlier blocks changed a Sudoku clue")
            board[cell] = int(digit)
    before = domains(board, budget)
    propagated = board[:]
    for cell, choices in enumerate(before):
        if not board[cell] and len(choices) == 1:
            propagated[cell] = next(iter(choices))
    after = domains(propagated, budget)
    if any(solution[cell] not in a or solution[cell] not in b
           for cell, (a, b) in enumerate(zip(before, after, strict=True))):
        raise ValueError("simultaneous Sudoku propagation excluded the true solution")
    return before, after


def operations(row, draw, layout, budget, maze=None):
    start, stop = draw["start"], draw["start"] + draw["length"]
    family, source = row["family"], row["evaluation_row"]
    puzzle = [value for line in source["truth"].get("puzzle", ()) for value in line]
    eligible = [(index, cell, digit) for index, cell, digit in layout if start <= index < stop
                and (family == "maze" or puzzle[cell] == 0)]
    if not eligible:
        return dict(early=[], middle=[], late=[], eligible=0)
    early, middle, late = [], [], []
    if family == "maze":
        first = maze[eligible[0][1]]
        early = alternative_fields(first["exits"], "exits") + [
            field("goal_row", first["goal_row"]), field("goal_col", first["goal_col"])]
    else:
        before, after = sudoku_entry(source, layout, start, budget)
        flags = [value in before[eligible[0][1]] for value in range(1, 10)]
        early = alternative_fields(flags, "candidates")
    for slot in range(6):
        left, right = start + slot * 8 // 6, start + (slot + 1) * 8 // 6
        operation = next((value for value in eligible if left <= value[0] < right), None)
        if operation is None:
            continue
        _, cell, _ = operation
        if family == "maze":
            state = maze[cell]
            side = len(source["truth"]["maze"])
            fields = [field("row", 4 * state["position"][0] // side),
                      field("col", 4 * state["position"][1] // side),
                      field("exits", state["exits"]), field("distance", state["distance"])]
        else:
            fields = alternative_fields([value in after[cell] for value in range(1, 10)], "candidates")
        middle.append(dict(slot=slot, token_slot=operation[0] - start, fields=fields))
    for index, cell, digit in eligible:
        target = field("move", maze[cell]["move"]) if family == "maze" else field("digit", int(digit) - 1)
        late.append(dict(slot=index - start, fields=[target]))
    return dict(early=[dict(slot=0, fields=early)], middle=middle, late=late, eligible=len(eligible))


def build_states(corpus, schedule, tokenizer, budget):
    """Bind every scheduled label to its independently verified state sidecar."""
    records = {row["id"]: row for row in corpus["records"]}
    layouts, traces, verified, targets, census = {}, {}, set(), {}, Counter()
    for batch in schedule:
        for draw in batch:
            row = records[draw["id"]]
            if row["family"] not in ("maze", "sudoku"):
                continue
            key = view_key(draw)
            if key not in targets:
                source = row["evaluation_row"]
                if row["id"] not in layouts:
                    validate_truth(source)
                    layouts[row["id"]] = token_layout(row, tokenizer, budget)
                    if row["family"] == "maze":
                        traces[row["id"]] = maze_states(source, budget)
                    elif row["group_id"] not in verified:
                        puzzle = source["truth"]["puzzle"]
                        found = sudoku_solutions(puzzle, budget)
                        if found != [source["truth"]["solution"]]:
                            raise ValueError("state supervision requires the unique original Sudoku solution")
                        verified.add(row["group_id"])
                value = operations(row, draw, layouts[row["id"]], budget, traces.get(row["id"]))
                targets[key] = dict(value, family=row["family"], draw=draw,
                                    answer_ids=row["answer_ids"][draw["start"]:draw["start"] + draw["length"]])
            target = targets[key]
            if target["eligible"]:
                census[row["family"] + "_views"] += 1
                census[row["family"] + "_values"] += target["eligible"]
                for depth in ("early", "middle", "late"):
                    census[row["family"] + "_" + depth] += len(target[depth])
    expected = dict(maze_views=4449, maze_values=27176, sudoku_views=1437, sudoku_values=3180)
    if any(census[key] != value for key, value in expected.items()):
        raise ValueError("verified relation eligibility differs from the prospective census")
    return dict(schema="block8_verified_goal_states_v1", taps=TAPS, resolutions=RESOLUTIONS,
                fields=READOUT_FIELDS, targets=targets, census=dict(census),
                layout_hashes={key: canonical(value) for key, value in layouts.items()})
