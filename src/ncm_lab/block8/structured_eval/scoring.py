"""Trusted static validators. Model outputs are data and are never executed."""

from collections import deque
import json
import re


def grid(value, height=None, width=None):
    if (not isinstance(value, list) or not 1 <= len(value) <= 30
            or any(not isinstance(row, list) for row in value)):
        raise ValueError("grid_shape")
    widths = {len(row) for row in value}
    if len(widths) != 1 or not 1 <= next(iter(widths)) <= 30:
        raise ValueError("grid_shape")
    if height is not None and (len(value) != height or next(iter(widths)) != width):
        raise ValueError("grid_dimensions")
    if any(type(cell) is not int for row in value for cell in row):
        raise ValueError("grid_cell_type")
    return value


def bfs(edges, start):
    adjacency = {}
    for a, b in edges:
        adjacency.setdefault(a, []).append(b)
    distances, queue = {start: 0}, deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adjacency.get(node, []):
            if nxt not in distances:
                distances[nxt] = distances[node] + 1
                queue.append(nxt)
    return distances


MOVES = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}


def shortest_path(maze, start, goal):
    queue, previous = deque([tuple(start)]), {tuple(start): None}
    height, width = len(maze), len(maze[0])
    while queue:
        here = queue.popleft()
        if here == tuple(goal):
            actions = []
            while previous[here] is not None:
                here, action = previous[here]
                actions.append(action)
            return list(reversed(actions))
        for action, (dr, dc) in MOVES.items():
            nxt = (here[0] + dr, here[1] + dc)
            if (0 <= nxt[0] < height and 0 <= nxt[1] < width
                    and maze[nxt[0]][nxt[1]] != "#" and nxt not in previous):
                previous[nxt] = (here, action)
                queue.append(nxt)
    return None


def validate_truth(row):
    """Reject corrupt references before model execution; no neural calls."""
    suite, truth = row["suite"], row["truth"]
    if suite == "sudoku":
        board = grid(truth["puzzle"], 9, 9)
        solution = grid(truth["solution"], 9, 9)
        if any(not 0 <= x <= 9 for r in board for x in r):
            raise ValueError("invalid_sudoku_clue")
        scored = score(row, json.dumps(solution), True)
        if not scored["complete_correct"]:
            raise ValueError("invalid_sudoku_reference")
    elif suite == "graph":
        distances = bfs(truth["edges"], truth["start"])
        reachable = [v for v in truth["options"] if v in distances]
        if reachable != [truth["target"]] or distances[truth["target"]] != truth["distance"]:
            raise ValueError("graph_oracle_mismatch")
        if row["reference"] != truth["target"]:
            raise ValueError("graph_reference_mismatch")
    elif suite == "maze":
        path = shortest_path(truth["maze"], truth["start"], truth["goal"])
        if path is None or len(path) != truth["distance"]:
            raise ValueError("maze_oracle_mismatch")
        if not score(row, row["reference"], True)["optimal"]:
            raise ValueError("maze_reference_mismatch")
    elif suite == "conceptarc":
        target = grid(truth["output"])
        if any(not 0 <= x <= 9 for r in target for x in r):
            raise ValueError("arc_color_range")
        if json.loads(row["reference"]) != target:
            raise ValueError("arc_reference_mismatch")
    else:
        raise ValueError("unknown structured suite")


def score(row, text, eos_genuine):
    if not isinstance(text, str) or len(text) > 32768 or type(eos_genuine) is not bool:
        raise ValueError("bounded text/EOS required")
    truth, suite, errors = row["truth"], row["suite"], []
    extras = {}
    semantic = False
    try:
        if suite == "sudoku":
            board = grid(json.loads(text), 9, 9)
            if any(not 1 <= n <= 9 for r in board for n in r):
                errors.append("digit_range")
            clues = [(r, c) for r in range(9) for c in range(9) if truth["puzzle"][r][c]]
            missing = [(r, c) for r in range(9) for c in range(9) if not truth["puzzle"][r][c]]
            violations = sum(board[r][c] != truth["puzzle"][r][c] for r, c in clues)
            if violations:
                errors.append("clue_changed")
            expected = set(range(1, 10))
            if any(set(r) != expected for r in board):
                errors.append("row_constraint")
            if any({board[r][c] for r in range(9)} != expected for c in range(9)):
                errors.append("column_constraint")
            if any({board[r+i][c+j] for i in range(3) for j in range(3)} != expected
                   for r in (0, 3, 6) for c in (0, 3, 6)):
                errors.append("box_constraint")
            extras.update(clue_violations=violations, unknown_cells=len(missing),
                          unknown_cells_correct=sum(board[r][c] == truth["solution"][r][c]
                                                    for r, c in missing))
            semantic = not errors
        elif suite == "graph":
            answer = text.strip()
            if answer not in truth["options"]:
                errors.append("answer_format")
            elif answer != truth["target"]:
                errors.append("wrong_target")
            semantic = not errors
        elif suite == "maze":
            answer = text.strip()
            if not re.fullmatch(r"[NESW](?:,[NESW])*", answer):
                raise ValueError("action_format")
            actions = answer.split(",")
            if len(actions) > 4096:
                raise ValueError("action_count")
            maze, here = truth["maze"], tuple(truth["start"])
            for index, action in enumerate(actions):
                dr, dc = MOVES[action]
                nxt = (here[0] + dr, here[1] + dc)
                if (not 0 <= nxt[0] < len(maze) or not 0 <= nxt[1] < len(maze[0])
                        or maze[nxt[0]][nxt[1]] == "#"):
                    errors.append("illegal_move")
                    extras["first_illegal_move"] = index
                    break
                here = nxt
            if not errors and here != tuple(truth["goal"]):
                errors.append("wrong_goal")
            semantic = not errors
            extras.update(actions=len(actions), shortest_actions=truth["distance"],
                          optimal=semantic and len(actions) == truth["distance"],
                          excess_actions=len(actions) - truth["distance"] if semantic else None)
        elif suite == "conceptarc":
            answer = grid(json.loads(text))
            if any(not 0 <= n <= 9 for r in answer for n in r):
                errors.append("color_range")
            if [len(answer), len(answer[0])] != [len(truth["output"]), len(truth["output"][0])]:
                errors.append("grid_dimensions")
            elif answer != truth["output"]:
                errors.append("grid_cells")
            semantic = not errors
        else:
            raise ValueError("unknown_suite")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        errors.append("format:" + (str(exc) if type(exc) is ValueError else type(exc).__name__))
    if not eos_genuine:
        errors.append("no_genuine_eos")
    return dict(semantic_correct=semantic, complete_correct=semantic and eos_genuine,
                errors=errors, **extras)
