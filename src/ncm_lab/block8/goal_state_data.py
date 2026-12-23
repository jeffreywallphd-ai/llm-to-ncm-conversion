"""Verified paired-goal mazes and a shared dense Block8 fitting schedule."""

from collections import Counter, defaultdict
from itertools import combinations
import random

from .constraint_data import token_layout
from .interface_data import all_views, measure_schedule
from .maze_orientation_data import certify_route, maze_prompt, topology
from .structured_eval.runtime import canonical
from .structured_eval.scoring import MOVES
from .structured_eval.serialization_data import paired_prompt


SEED = 20261223
ARMS = ("exposure", "state_supervised")
WITNESS = "dfc52efbb21b768d3ac8c44a718074960679f8735af667f48aca128add4d62eb"
SIZES = {9: (10, 12), 13: (18, 20)}


def kruskal(size, index, budget):
    """Generate a spanning tree with the registered edge and random ordering."""
    if size not in SIZES or not 0 <= index < 5000:
        raise ValueError("registered bounded maze generator required")
    budget.charge(candidates=1)
    board = [["#"] * size for _ in range(size)]
    cells = [(r, c) for r in range(1, size - 1, 2) for c in range(1, size - 1, 2)]
    parent = {cell: cell for cell in cells}
    for r, c in cells:
        board[r][c] = "."
    edges = [((r, c), (r + dr, c + dc)) for r, c in cells
             for dr, dc in ((2, 0), (0, 2)) if (r + dr, c + dc) in parent]
    random.Random(canonical([SEED, "tree", size, index])).shuffle(edges)

    def representative(cell):
        while parent[cell] != cell:
            budget.charge(solver_nodes=1)
            cell = parent[cell]
        return cell

    for left, right in edges:
        budget.charge(solver_nodes=1)
        a, b = representative(left), representative(right)
        if a != b:
            parent[b] = a
            board[(left[0] + right[0]) // 2][(left[1] + right[1]) // 2] = "."
    return board


def paired_routes(board, start, budget):
    """Enumerate equal-distance goals in deterministic room-BFS order."""
    paths, queue, distances = {start: ""}, [start], defaultdict(list)
    for here in queue:
        for move, (dr, dc) in MOVES.items():
            budget.charge(solver_nodes=1)
            r, c = here[0] + dr, here[1] + dc
            if board[r][c] != "#":
                destination = r + dr, c + dc
                if destination not in paths:
                    paths[destination] = paths[here] + move * 2
                    queue.append(destination)
                    distances[len(paths[destination])].append((destination, paths[destination]))
    for distance, goals in distances.items():
        if distance not in SIZES[len(board)]:
            continue
        for (a_goal, a), (b_goal, b) in combinations(goals, 2):
            budget.charge(solver_nodes=1)
            pivot = next(i for i in range(distance) if a[i] != b[i])
            if pivot not in (0, 4) or len(str(a_goal)) != len(str(b_goal)):
                continue
            here = tuple(start[axis] + sum(MOVES[move][axis] for move in a[:pivot]) for axis in range(2))
            detour = any(sum((goal[axis] - here[axis]) * MOVES[path[pivot]][axis]
                             for axis in range(2)) <= 0 for path, goal in ((a, a_goal), (b, b_goal)))
            yield distance, pivot, detour, (*start, a, b, a_goal, b_goal)


def requests(size):
    return [(split, distance, pivot, detour)
            for pivot in (0, 4) for distance in SIZES[size] for detour in (True, False)
            for split, count in (("dev", 4), ("train", 12)) for _ in range(count)]


def render_pair(board, selected, size, index, split, distance, pivot, detour, tokenizer, budget):
    r, c, a, b, a_goal, b_goal = selected
    root = topology(board)
    cases = []
    for member, (path, goal) in enumerate(((a, a_goal), (b, b_goal))):
        if certify_route(board, [r, c], list(goal), budget) != path:
            raise ValueError("independent room and cell route certification differs")
        source = dict(id=root.replace(":", "-") + f"-goal-{member}", root_id=root, suite="maze",
                      split=split, distribution="goal_state_v1", difficulty=f"size{size}",
                      prompt=maze_prompt(board, [r, c], list(goal)), reference=",".join(path),
                      truth=dict(maze=board, start=[r, c], goal=list(goal), distance=distance),
                      lineage=dict(generator="kruskal_goal_pair_v1", seed=SEED, candidate=index,
                                   paired_root=root, member=member, pivot=pivot, detour=detour))
        case = paired_prompt(source, "solve", 0, tokenizer, budget)
        if case is None:
            raise ValueError("a preregistered goal pair failed token admission")
        cases.append(dict(case, variants={"legacy": case["variants"]["legacy"]}))
    lengths = [len(case["variants"]["legacy"]["prompt_ids"]) for case in cases]
    if lengths[0] != lengths[1] or not 1 <= lengths[0] <= 192:
        raise ValueError("goal pair prompt lengths differ or exceed the registered geometry")
    witness = [size, index, distance, pivot, detour, split, r, c,
               list(a_goal), list(b_goal), a, b, lengths[0]]
    return cases, witness


def goal_bank(blocked_roots, used_prompts, tokenizer, budget):
    """Reproduce the prospective witness without observing model outcomes."""
    blocked, prompts = set(blocked_roots), set(used_prompts)
    accepted, witness, examined = [], [], {}
    for size in SIZES:
        remaining, covered = requests(size), Counter()
        for index in range(5000):
            if not remaining:
                break
            board = kruskal(size, index, budget)
            root = topology(board)
            if root in blocked:
                continue
            choices = defaultdict(list)
            for r in range(1, size - 1, 2):
                for c in range(1, size - 1, 2):
                    for distance, pivot, detour, row in paired_routes(board, (r, c), budget):
                        choices[distance, pivot, detour].append(row)
            for slot, (split, distance, pivot, detour) in enumerate(remaining):
                available = choices.get((distance, pivot, detour))
                if not available:
                    continue

                def cost(row):
                    budget.charge(solver_nodes=6)
                    score = sum((10 if k == pivot else 1) * covered[split, pivot, k, path[k]]
                                for path in row[2:4] for k in (0, 4, 6))
                    return score, canonical([SEED, index, row])

                row = min(available, key=cost)
                cases, certificate = render_pair(board, row, size, index, split, distance,
                                                pivot, detour, tokenizer, budget)
                for case, path in zip(cases, row[2:4], strict=True):
                    ids = case["variants"]["legacy"]["prompt_ids"]
                    if canonical(ids) in prompts:
                        raise ValueError("goal witness collides with a frozen prompt")
                    prompts.add(canonical(ids))
                    covered.update((split, pivot, k, move) for k, move in enumerate(path))
                accepted.append(dict(root=root, cases=cases, witness=certificate))
                witness.append(certificate)
                blocked.add(root)
                remaining.pop(slot)
                break
        examined[str(size)] = index
        if remaining:
            raise ValueError("finite goal-pair generator exhausted before registered quotas")
    if len(accepted) != 256 or canonical(witness) != WITNESS:
        raise ValueError("actual paired-goal selection differs from the independent planning witness")
    return accepted, dict(witness_sha256=canonical(witness), selected=witness,
                          candidate_loop_end=examined, blocked_roots=len(blocked_roots),
                          original_prompt_hashes=len(used_prompts))


def focus_pairs(pairs):
    selected = {}
    for pair in sorted(pairs, key=lambda item: canonical([SEED, "focus", item["witness"]])):
        size, _, distance, pivot, _, split, *_ = pair["witness"]
        if split == "train":
            selected.setdefault((size, distance, pivot), pair["root"])
    if len(selected) != 8:
        raise ValueError("eight distinct registered training focus cells required")
    return set(selected.values())


def training_row(case):
    variant, source = case["variants"]["legacy"], case["row"]
    return dict(id=case["id"], group_id=case["root_id"], split="train", family="maze",
                domain="structured", prompt_ids=variant["prompt_ids"], answer_ids=variant["answer_ids"],
                source_id=source["id"], evaluation_row=source, difficulty=case["difficulty"], cap=case["cap"])


def dense_schedule(corpus, previous, pairs, tokenizer, budget):
    focal = focus_pairs(pairs)
    overlay = [training_row(case) for pair in pairs if pair["witness"][5] == "train" for case in pair["cases"]]
    if len(overlay) != 384 or len(previous) != 1000:
        raise ValueError("the dense overlay requires 384 rows and the full crossed schedule")
    for row in overlay:
        layout = token_layout(row, tokenizer, budget)
        if len(layout) != len(row["answer_ids"]) - 1:
            raise ValueError("each goal-route move must occupy one actual token")
    records = [*corpus["records"], *overlay]
    lookup = {row["id"]: row for row in overlay}
    templates = {(view["id"], view["start"]): view for view in all_views(overlay)}
    units = []
    for pair in pairs:
        if pair["witness"][5] != "train":
            continue
        a, b = [lookup[case["id"]] for case in pair["cases"]]
        for offset in range(0, len(a["answer_ids"]), 8):
            for copy in range(2 if pair["root"] in focal else 1):
                units.append((pair["witness"], offset, copy,
                              [templates[a["id"], offset], templates[b["id"], offset]]))
    if len(units) != 500 or len(templates) != 960:
        raise ValueError("registered complete-route unit census differs")
    schedule = []
    for epoch in range(4):
        ordered = sorted(units, key=lambda item: canonical([SEED, "unit", epoch, *item[:3]]))
        cursor = 0
        for index in range(epoch * 250, (epoch + 1) * 250, 2):
            old = [*previous[index], *previous[index + 1]]
            for left, right, count in ((0, 6, 1), (6, 12, 1), (12, 16, 2)):
                added = [view for unit in ordered[cursor:cursor + count] for view in unit[3]]
                schedule.append([*old[left:right], *added])
                cursor += count
        if cursor != len(ordered):
            raise ValueError("paired epoch units were omitted or repeated")
    audit = measure_schedule(records, schedule, tokenizer.eos_ids)
    expected = (1500, 12000, 79669, 3889, 4484832)
    actual = (audit["updates"], sum(audit["views"].values()), sum(audit["supervised_positions"].values()),
              sum(audit["eos_by_slot"].values()), sum(audit["source_positions"].values()))
    if actual != expected:
        raise ValueError("actual dense schedule costs differ from the registered census")
    panels = [dict(case, role="solve" if pair["witness"][5] == "dev" else "fit_solve")
              for pair in pairs if pair["witness"][5] == "dev" or pair["root"] in focal for case in pair["cases"]]
    if len(panels) != 144:
        raise ValueError("goal evaluation requires 128 unseen and 16 exposed questions")
    contract = dict(pairs=[dict(root=pair["root"], members=[case["id"] for case in pair["cases"]],
                               size=pair["witness"][0], distance=pair["witness"][2],
                               pivot=pair["witness"][3], detour=pair["witness"][4],
                               split=pair["witness"][5], focal=pair["root"] in focal) for pair in pairs],
                    focus_roots=sorted(focal), expected_census=expected)
    return dict(corpus, records=records), overlay, schedule, audit, dict(cases=panels, **contract)
