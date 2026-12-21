"""Training-only Sudoku and maze supports over native eight-token views."""

from collections import Counter
from itertools import product
import json
import math
import re

from .structured_eval.data import dihedral, sudoku_root, sudoku_solutions
from .structured_eval.runtime import canonical
from .structured_eval.scoring import MOVES, validate_truth
from .structured_eval.serialization_data import format_answer, parse_answer


FAMILIES = ("sudoku", "maze")
MAX_TUPLES = 1024
EXPECTED = {
    "sudoku": dict(blocks=605, draws=1437, values=3180, non_cartesian_draws=256,
                   tuples=1605, scheduled_tuples=4325, maximum=121),
    "maze": dict(blocks=173, draws=449, values=3176, non_cartesian_draws=442,
                 tuples=31326, scheduled_tuples=60992, maximum=682),
}


def view_key(draw):
    return f"{draw['id']}:{draw['record_sha256']}:{draw['start']}"


def next_cell(board, here, action):
    dr, dc = MOVES[action]
    r, c = here[0] + dr, here[1] + dc
    if 0 <= r < len(board) and 0 <= c < len(board[0]) and board[r][c] != "#":
        return r, c
    return None


def maze_support(board, start, earlier, count, budget):
    position = tuple(start)
    for move in earlier:
        position = next_cell(board, position, move)
        if position is None:
            raise ValueError("reference maze history contains an illegal move")
    walks = [(position, "")]
    for _ in range(count):
        budget.charge(solver_nodes=len(walks) * len(MOVES))
        walks = [(nxt, path + action) for here, path in walks
                 for action in sorted(MOVES) if (nxt := next_cell(board, here, action)) is not None]
        if len(walks) > MAX_TUPLES:
            raise ValueError("maze walk support exceeded its finite per-view bound")
    return tuple(path for _, path in walks)


def peers(index):
    r, c = divmod(index, 9)
    return {r * 9 + i for i in range(9)} | {i * 9 + c for i in range(9)} | {
        (r // 3 * 3 + i) * 9 + c // 3 * 3 + j for i in range(3) for j in range(3)}


def sudoku_support(puzzle, earlier, cells, budget):
    known = {i: str(value) for i, value in enumerate(value for row in puzzle for value in row) if value}
    for cell, value in earlier:
        if cell in known and known[cell] != value:
            raise ValueError("reference Sudoku history changed a clue")
        known[cell] = value
    related = [peers(cell) for cell in cells]
    domains = [sorted(set("123456789") - {known[i] for i in nearby if i in known}) for nearby in related]
    budget.charge(solver_nodes=math.prod(map(len, domains)))
    pairs = [(i, j) for i, nearby in enumerate(related) for j in range(i) if cells[j] in nearby]
    supports = tuple("".join(values) for values in product(*domains)
                     if all(values[i] != values[j] for i, j in pairs))
    if len(supports) > MAX_TUPLES:
        raise ValueError("Sudoku support exceeded its finite per-view bound")
    return supports


def verify_support(truth, family, history, active, symbols, budget):
    """Independent backtracking and edge enumeration over the same known state."""
    if family == "maze":
        board, origin = truth["maze"], tuple(truth["start"])
        walkable = {(r, c) for r, row in enumerate(board) for c, value in enumerate(row) if value != "#"}
        neighbors = {p: {k: (p[0]+d[0], p[1]+d[1]) for k, d in MOVES.items()
                         if (p[0]+d[0], p[1]+d[1]) in walkable} for p in walkable}
        for action in history:
            origin = neighbors[origin][action]

        def paths(here, prefix):
            budget.charge(solver_nodes=1)
            if len(prefix) == len(active):
                yield prefix
            else:
                for action, nxt in neighbors[here].items():
                    yield from paths(nxt, prefix+action)

        found = set(paths(origin, ""))
    else:
        board = [value for row in truth["puzzle"] for value in row]
        for cell, digit in history:
            board[cell] = int(digit)

        def assignments(depth, prefix):
            budget.charge(solver_nodes=1)
            if depth == len(active):
                yield prefix
                return
            cell = active[depth]
            used = {board[i] for i in peers(cell)}
            for value in range(1, 10):
                if value not in used:
                    board[cell] = value
                    yield from assignments(depth+1, prefix+str(value))
            board[cell] = 0

        found = set(assignments(0, ""))
    if found != set(symbols):
        raise ValueError("independent local constraint recount differs")


def token_alphabets(tokenizer, budget):
    alphabet = dict(digit=list("123456789"), first_move=list(MOVES), later_move=[","+move for move in MOVES])
    result = {}
    for name, values in alphabet.items():
        result[name] = {}
        for value in values:
            tokens = tokenizer.answer(value)
            budget.charge(tokenizer_positions=len(tokens))
            if len(tokens) != 2 or tokens[1] not in tokenizer.eos_ids or tokens[0] in tokenizer.eos_ids:
                raise ValueError("planned value must be exactly one actual tokenizer token")
            if tokenizer.inner.decode(tokens[:1], clean_up_tokenization_spaces=False) != value:
                raise ValueError("planned value does not round trip")
            result[name][value[-1]] = tokens[0]
    return result


def token_layout(row, tokenizer, budget):
    source = row["evaluation_row"]
    encoded = row["answer_ids"]
    expected = format_answer(source, parse_answer(source, source["reference"], "legacy"), "legacy")
    budget.charge(tokenizer_positions=len(encoded) * 2)
    if (encoded != tokenizer.answer(expected) or encoded[-1] not in tokenizer.eos_ids
            or any(token in tokenizer.eos_ids for token in encoded[:-1])):
        raise ValueError("training view requires the exact verified answer alignment")
    pieces = [tokenizer.inner.decode([token], clean_up_tokenization_spaces=False) for token in encoded[:-1]]
    if "".join(pieces) != expected:
        raise ValueError("value positions must follow exact tokenizer fragments")
    if row["family"] == "maze":
        if pieces != [expected[0], *[","+move for move in expected.split(",")[1:]]]:
            raise ValueError("maze move fragments do not match the planned tokenizer")
        return [(index, index, move[-1]) for index, move in enumerate(pieces)]
    digits = [(index, value) for index, value in enumerate(pieces) if re.fullmatch("[1-9]", value)]
    if len(digits) != 81 or any(re.search("[0-9]", part) and not re.fullmatch("[1-9]", part) for part in pieces):
        raise ValueError("Sudoku requires one token per cell")
    return [(index, cell, value) for cell, (index, value) in enumerate(digits)]


def support_for(row, draw, layout, alphabets, budget):
    family, truth = row["family"], row["evaluation_row"]["truth"]
    start, stop = draw["start"], draw["start"] + draw["length"]
    puzzle = [value for line in truth.get("puzzle", ()) for value in line]
    view = [(index, cell, value) for index, cell, value in layout if start <= index < stop
            and (family == "maze" or puzzle[cell] == 0)]
    if not view:
        return None
    active = [cell for _, cell, _ in view]
    if family == "maze":
        earlier = [value for index, _, value in layout if index < start]
        legal = maze_support(truth["maze"], truth["start"], earlier, len(view), budget)
        kinds = ["first_move" if cell == 0 else "later_move" for cell in active]
    else:
        earlier = [(cell, value) for index, cell, value in layout if index < start]
        legal = sudoku_support(truth["puzzle"], earlier, active, budget)
        kinds = ["digit"] * len(view)
    slots = [index-start for index, _, _ in view]
    reference = "".join(value for _, _, value in view)
    if not legal or reference not in legal or tuple(sorted(set(legal))) != legal:
        raise ValueError("local support must include the reference with no duplicate tuples")
    if any(alphabets[k][value] != row["answer_ids"][index]
           for (index, _, value), k in zip(view, kinds, strict=True)):
        raise ValueError("local constraint token does not match the exact reference slot")
    verify_support(truth, family, earlier, active, legal, budget)
    budget.charge(tuple_entries=len(legal))
    projection_size = math.prod(len(set(column)) for column in zip(*legal, strict=True))
    return dict(family=family, slots=slots, alphabets=kinds, symbols=" ".join(legal),
                rows=len(legal), non_cartesian=len(legal) != projection_size)


def build_supports(records, draws, source_rows, heldout_rows, roster, tokenizer, budget):
    weights = Counter(view_key(draw) for batch in draws for draw in batch)
    rows = {row["id"]: row for row in records}
    holdouts = {row["root_id"] for row in heldout_rows}
    held_prompts = {canonical(row["prompt"]) for row in heldout_rows}
    eval_prompts = {canonical(variant["prompt_ids"]) for case in roster if case["role"] not in ("fit", "fit_solve")
                    for variant in case["variants"].values()}
    alphabets = token_alphabets(tokenizer, budget)
    layouts, supports, seen = {}, {}, set()
    stats = {key: Counter() for key in FAMILIES}
    for batch in draws:
        for draw in batch:
            row = rows[draw["id"]]
            family, key = row["family"], view_key(draw)
            if family not in FAMILIES or key in seen:
                continue
            seen.add(key)
            if canonical(row) != draw["record_sha256"] or not 1 <= draw["length"] <= 8:
                raise ValueError("structured draw differs from the sealed schedule")
            if row["id"] not in layouts:
                source = source_rows[row["source_id"]]
                truth = source["truth"]
                equivalence = (sudoku_root(truth["solution"]) if family == "sudoku"
                               else canonical(min(json.dumps(value) for value in dihedral(truth["maze"]))))
                if (row["split"] != source["split"] or source["split"] != "train"
                        or source["root_id"] != row["group_id"] or source["root_id"] != f"{family}:{equivalence}"
                        or source["root_id"] in holdouts or canonical(source["prompt"]) in held_prompts
                        or canonical(row["prompt_ids"]) in eval_prompts or row["evaluation_row"] != source):
                    raise ValueError("constraint supports require disjoint verified training roots")
                validate_truth(source)
                if family == "sudoku" and sudoku_solutions(truth["puzzle"], budget) != [truth["solution"]]:
                    raise ValueError("constraint supports require a unique Sudoku solution")
                layouts[row["id"]] = token_layout(row, tokenizer, budget)
            support = support_for(row, draw, layouts[row["id"]], alphabets, budget)
            if support is None:
                continue
            supports[key] = support
            count = stats[family]
            count.update(blocks=1, draws=weights[key], values=weights[key]*len(support["slots"]),
                         non_cartesian_draws=weights[key]*support["non_cartesian"], tuples=support["rows"],
                         scheduled_tuples=weights[key]*support["rows"])
            count["maximum"] = max(count["maximum"], support["rows"])
    observed = {family: dict(count) for family, count in stats.items()}
    if observed != EXPECTED or len(layouts) != 126:
        raise ValueError(f"constraint-support census differs from the registered plan: {observed}")
    return dict(alphabets=alphabets, supports=supports, census=observed)


def decode_support(value, alphabets):
    columns = [alphabets[name] for name in value["alphabets"]]
    tuples = [[column[symbol] for column, symbol in zip(columns, row, strict=True)]
              for row in value["symbols"].split(" ")]
    return dict(slots=value["slots"], tuples=tuples,
                domains=[sorted(set(column)) for column in zip(*tuples, strict=True)])
