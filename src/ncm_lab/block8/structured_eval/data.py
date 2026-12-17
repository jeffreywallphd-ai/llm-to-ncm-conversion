"""Owned procedural roots and pinned official ConceptARC task conversion."""

from collections import Counter
import json
import random
import re

from .runtime import canonical
from .scoring import bfs, grid, shortest_path, validate_truth


def sudoku_solutions(board, budget, stop=2, rng=None):
    """Exact bounded MRV search; stops once non-uniqueness is established."""
    grid(board, 9, 9)
    if any(not 0 <= n <= 9 for row in board for n in row):
        raise ValueError("Sudoku digits must be0..9")
    units = [row for row in board] + [[board[r][c] for r in range(9)] for c in range(9)]
    units += [[board[r+i][c+j] for i in range(3) for j in range(3)]
              for r in (0, 3, 6) for c in (0, 3, 6)]
    if any(len([n for n in unit if n]) != len({n for n in unit if n}) for unit in units):
        return []
    board = [row[:] for row in board]
    solutions = []

    def visit():
        budget.charge(solver_nodes=1)
        selected, choices = None, None
        for r in range(9):
            for c in range(9):
                if board[r][c]:
                    continue
                used = set(board[r]) | {board[i][c] for i in range(9)}
                used |= {board[r//3*3+i][c//3*3+j] for i in range(3) for j in range(3)}
                candidates = set(range(1, 10)) - used
                if not candidates:
                    return
                if choices is None or len(candidates) < len(choices):
                    selected, choices = (r, c), candidates
        if selected is None:
            solutions.append([row[:] for row in board])
            return
        values = sorted(choices)
        if rng:
            rng.shuffle(values)
        r, c = selected
        for value in values:
            board[r][c] = value
            visit()
            if len(solutions) >= stop:
                break
        board[r][c] = 0

    visit()
    return solutions


def symbol_normalized(board):
    seen = {}
    return [seen.setdefault(n, len(seen)+1) for row in board for n in row]


def dihedral(board):
    current = board
    for _ in range(4):
        yield current
        yield [row[::-1] for row in current]
        current = [list(row) for row in zip(*current[::-1])]


def sudoku_root(board):
    # Deliberately not described as full band/stack/Sudoku-orbit canonicalization.
    return canonical(min(symbol_normalized(x) for x in dihedral(board)))


def sudoku(index, seed, budget):
    rng = random.Random(canonical([seed, "sudoku", index]))
    solution = sudoku_solutions([[0]*9 for _ in range(9)], budget, stop=1, rng=rng)[0]
    puzzle = [row[:] for row in solution]
    clue_target = (40, 35, 30)[index % 3]
    positions = list(range(81))
    rng.shuffle(positions)
    for position in positions:
        if sum(bool(x) for row in puzzle for x in row) <= clue_target:
            break
        r, c = divmod(position, 9)
        old, puzzle[r][c] = puzzle[r][c], 0
        if len(sudoku_solutions(puzzle, budget)) != 1:
            puzzle[r][c] = old
    clues = sum(bool(x) for row in puzzle for x in row)
    if clues != clue_target:
        return None
    return dict(root_id="sudoku:" + sudoku_root(solution), suite="sudoku",
                difficulty=f"clues{clues}", reference=json.dumps(solution, separators=(",", ":")),
                prompt="Solve this standard9x9 Sudoku (0 means blank). Preserve clues. Return only a JSON9x9 integer matrix with digits1..9, no explanation.\n" + json.dumps(puzzle),
                truth=dict(puzzle=puzzle, solution=solution, unique=True, clues=clues),
                lineage=dict(generator="random_exact_MRV_unique_v1", candidate=index,
                             equivalence="source solution + digit renaming + D4; full band/stack orbit not certified"))


def graph(index, seed, budget):
    budget.charge(solver_nodes=1)
    rng = random.Random(canonical([seed, "graph", index]))
    depth = (2, 3, 4, 6, 8)[index % 5]
    width = (2, 3, 4)[index % 3]
    # Two disconnected, identically sized layered components prevent a target
    # with a trivial unique degree from always being the negative option.
    nodes = 2 * (1 + depth * width) + 3
    edges = []
    component = 1 + depth * width
    for offset in (0, component):
        previous = [offset]
        for level in range(depth):
            current = [offset + 1 + level * width + i for i in range(width)]
            for child in current:
                parents = rng.sample(previous, rng.randint(1, len(previous)))
                edges.extend((p, child) for p in parents)
            previous = current
    # Directed convergence makes the options weakly connected without making
    # the negative option reachable; undirected component lookup is insufficient.
    leaves = [offset+1+(depth-1)*width+i for offset in (0, component) for i in range(width)]
    for leaf in leaves:
        for sink in rng.sample(range(2*component, 2*component+3), rng.randint(1, 3)):
            edges.append((leaf, sink))
    source_root = canonical(sorted(edges))
    names = list(range(nodes))
    rng.shuffle(names)
    named = {i: f"v{names[i]}" for i in range(nodes)}
    edges = [[named[a], named[b]] for a, b in edges]
    rng.shuffle(edges)
    start = named[0]
    target = named[1 + (depth-1)*width + rng.randrange(width)]
    other = named[component + 1 + (depth-1)*width + rng.randrange(width)]
    options = [target, other] if index % 2 == 0 else [other, target]
    distances = bfs(edges, start)
    return dict(root_id="graph:" + source_root,
                suite="graph", difficulty=f"depth{depth}_branch{width}",
                prompt=f"Directed edges are {json.dumps(edges)}. Starting at {start}, which of {options[0]} or {options[1]} is reachable by following directed edges? Return only that vertex label.",
                reference=target, truth=dict(edges=edges, start=start, options=options,
                                             target=target, distance=distances[target]),
                lineage=dict(generator="layered_DAGs_with_directed_convergence_v2", candidate=index,
                             equivalence="source graph before vertex renaming, grouped across queries; general graph isomorphism not certified"))


def maze(index, seed, budget):
    rng = random.Random(canonical([seed, "maze", index]))
    size = (9, 13, 17)[index % 3]
    board = [["#"]*size for _ in range(size)]
    board[1][1] = "."
    stack = [(1, 1)]
    while stack:
        budget.charge(solver_nodes=1)
        r, c = stack[-1]
        options = [(dr, dc) for dr, dc in ((-2, 0), (0, 2), (2, 0), (0, -2))
                   if 0 < r+dr < size-1 and 0 < c+dc < size-1 and board[r+dr][c+dc] == "#"]
        if not options:
            stack.pop()
            continue
        dr, dc = rng.choice(options)
        board[r+dr//2][c+dc//2] = board[r+dr][c+dc] = "."
        stack.append((r+dr, c+dc))
    start, goal = [1, 1], [size-2, size-2]
    path = shortest_path(board, start, goal)
    key = min(json.dumps(value) for value in dihedral(board))
    return dict(root_id="maze:" + canonical(key), suite="maze", difficulty=f"size{size}",
                prompt=f"Maze rows: {json.dumps([''.join(r) for r in board])}. # is a wall, . is open. Start at zero-based{start}, goal{goal}. Return only comma-separated N,E,S,W moves reaching the goal; no explanation.",
                reference=",".join(path), truth=dict(maze=board, start=start, goal=goal, distance=len(path)),
                lineage=dict(generator="owned_random_DFS_perfect_maze_v1", candidate=index,
                             equivalence="source topology + D4; arbitrary graph isomorphism not certified"))


def assign(records, counts, seed):
    roots = sorted(records, key=lambda r: canonical([seed, r["root_id"]]))
    cursor = 0
    for split in ("train", "dev", "test"):
        for row in roots[cursor:cursor+counts[split]]:
            row["split"] = split
        cursor += counts[split]
    if cursor != len(roots):
        raise ValueError("root split counts differ")


def procedural(config, budget):
    records, rejected = [], []
    for name, factory in (("sudoku", sudoku), ("graph", graph), ("maze", maze)):
        counts = config["roots_per_split"]
        if counts["test"] % 2:
            raise ValueError("test count must pair ID and transfer roots")
        total = sum(counts.values())
        selected, seen = [], set()
        remaining = dict(train=counts["train"], dev=counts["dev"],
                         test_id=counts["test"]//2, test_ood=counts["test"]//2)
        for index in range(config["candidate_limit"]):
            budget.charge(candidates=1)
            row = factory(index, config["seed"], budget)
            if row is None or row["root_id"] in seen:
                rejected.append(dict(suite=name, candidate=index, reason="unique_clue_target_or_duplicate_root"))
                continue
            ood = (name == "sudoku" and row["truth"]["clues"] == 30
                   or name == "graph" and row["truth"]["distance"] >= 6
                   or name == "maze" and len(row["truth"]["maze"]) == 17)
            bucket = "test_ood" if ood else next((s for s in ("train", "dev", "test_id") if remaining[s]), None)
            if bucket is None or not remaining[bucket]:
                rejected.append(dict(suite=name, candidate=index, reason="prespecified_distribution_quota"))
                continue
            row["split"] = "test" if bucket.startswith("test") else bucket
            row["distribution"] = "transfer" if ood else "in_distribution"
            remaining[bucket] -= 1
            selected.append(row)
            seen.add(row["root_id"])
            if len(selected) == total:
                break
        if len(selected) != total:
            raise ValueError("finite procedural candidate supply exhausted: " + name)
        if name == "graph":
            for split in ("train", "dev", "test"):
                strata = {}
                for row in selected:
                    if row["split"] == split:
                        strata.setdefault((row["difficulty"], row["distribution"]), []).append(row)
                odd_position = 0
                for stratum, values in sorted(strata.items()):
                    positions = [0, 1]*(len(values)//2)
                    if len(values) % 2:
                        positions.append(odd_position)
                        odd_position = 1-odd_position
                    rng = random.Random(canonical([config["seed"], split, stratum, "option_order"]))
                    rng.shuffle(positions)
                    for row, position in zip(sorted(values, key=lambda r: r["root_id"]), positions, strict=True):
                        truth = row["truth"]
                        other = next(x for x in truth["options"] if x != truth["target"])
                        truth["options"] = [other, other]
                        truth["options"][position] = truth["target"]
                        row["prompt"] = (f"Directed edges are {json.dumps(truth['edges'])}. Starting at {truth['start']}, "
                            f"which of {truth['options'][0]} or {truth['options'][1]} is reachable by following directed edges? Return only that vertex label.")
        records.extend(selected)
    return records, rejected


def conceptarc(tasks, counts, seed, revision, heldout_groups=4, *, fixture=False):
    groups = {}
    for path, task in tasks.items():
        group = path.split("/")[-2]
        groups.setdefault(group, []).append((path, task))
    if len(groups) != 16 or any(len(v) != 10 for v in groups.values()):
        raise ValueError("complete official16x10 ConceptARC corpus required")
    if sum(counts.values()) != 10:
        raise ValueError("all10 roots per ConceptARC group must be assigned")
    records = []
    if not 0 <= heldout_groups <= 8:
        raise ValueError("bounded held-out concept count required")
    held = set(sorted(groups)[-heldout_groups:]) if heldout_groups else set()
    for group, values in sorted(groups.items()):
        values.sort(key=lambda x: canonical([seed, x[0]]))
        splits = (["test"]*10 if group in held else
                  [s for s in ("train", "dev", "test") for _ in range(counts[s])])
        for (path, task), split in zip(values, splits, strict=True):
            if not 1 <= len(task["train"]) <= 5 or len(task["test"]) != 3:
                raise ValueError("official task demonstration/test cardinality changed")
            for pair in task["train"] + task["test"]:
                for k in ("input", "output"):
                    value = grid(pair[k])
                    if any(not 0 <= n <= 9 for r in value for n in r):
                        raise ValueError("official ARC color range")
            root = "conceptarc:" + path
            for query, pair in enumerate(task["test"]):
                prompt = ("Infer the grid transformation from the examples. Return only the output grid as a JSON integer matrix, colors0..9, no explanation.\nExamples:"
                          + json.dumps(task["train"], separators=(",", ":"))
                          + "\nInput:" + json.dumps(pair["input"], separators=(",", ":")))
                records.append(dict(root_id=root, suite="conceptarc", split=split, difficulty=group,
                    distribution="transfer" if group in held else "in_distribution",
                    query_index=query, prompt=prompt, reference=json.dumps(pair["output"], separators=(",", ":")),
                    truth=dict(output=pair["output"]),
                    lineage=dict(kind="software_fixture" if fixture else "official_ConceptARC", revision=revision, file=path,
                                 task_sha256=canonical(task), public_pretraining_overlap_unknown=True)))
    return records


def validate_dataset(value, *, allow_fixture=False):
    if (value.get("schema") != "ncm_structured_dataset_v1"
            or type(value.get("fixture")) is not bool or value["fixture"] and not allow_fixture):
        raise ValueError("real structured dataset schema required")
    rows = value["records"]
    if not 1 <= len(rows) <= 8192 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("bounded distinct records required")
    roots = {}
    for row in rows:
        if not re.fullmatch(r"[a-z]+-[a-f0-9]{64}", row["id"]):
            raise ValueError("safe immutable record identifier required")
        if row["split"] not in ("train", "dev", "test") or row["suite"] not in ("sudoku", "graph", "maze", "conceptarc"):
            raise ValueError("invalid suite/split")
        roots.setdefault(row["root_id"], []).append(row)
        validate_truth(row)
    for root, grouped in roots.items():
        if len({r["split"] for r in grouped}) != 1:
            raise ValueError("root crosses training/development/test")
        if grouped[0]["suite"] == "conceptarc" and sorted(r["query_index"] for r in grouped) != [0, 1, 2]:
            raise ValueError("ConceptARC root must retain all three test queries")
    if set(r["suite"] for r in rows) != {"sudoku", "graph", "maze", "conceptarc"}:
        raise ValueError("all four suites required")
    return dict(records=len(rows), roots=len(roots), split_records=dict(Counter(r["split"] for r in rows)),
                suite_roots=dict(Counter(rs[0]["suite"] for rs in roots.values())))
