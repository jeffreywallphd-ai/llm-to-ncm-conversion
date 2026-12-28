"""Deterministic room trees and certified nonlocal branch exchanges."""

from collections import defaultdict
import json

from .maze_orientation_data import certify_route, topology
from .spatial_input_serialization import geometry
from .structured_eval.runtime import canonical
from .structured_eval.scoring import MOVES


SEED = 20261228
SIZES = (9, 13)
DISTANCES = (10, 12)
MASK = 2**32 - 1


def priority(value):
    return canonical(value), json.dumps(value, sort_keys=True, separators=(",", ":"))


def lattice_edges(size):
    if size not in SIZES:
        raise ValueError("short-goal mazes require a nine- or thirteen-cell lattice")
    width = (size - 1) // 2
    edges = []
    for room in range(width**2):
        row, column = divmod(room, width)
        if row + 1 < width:
            edges.append((room, room + width))
        if column + 1 < width:
            edges.append((room, room + 1))
    return edges


def room_coordinate(room, width):
    row, column = divmod(room, width)
    return [2 * row + 1, 2 * column + 1]


def spanning_tree(size, index, budget):
    """Use the registered uint32 shuffle followed by Kruskal's algorithm."""
    if type(index) is not int or not 0 <= index < 20000:
        raise ValueError("the registered candidate index is outside its finite range")
    edges = lattice_edges(size)
    width = (size - 1) // 2
    budget.charge(trees=1)
    state = (((index + 1) * 2654435761) ^ (width * 2246822519) ^ SEED) & MASK
    if not state:
        state = 1
    for position in range(len(edges) - 1, 0, -1):
        state = (state ^ (state << 13)) & MASK
        state = (state ^ (state >> 17)) & MASK
        state = (state ^ (state << 5)) & MASK
        other = state % (position + 1)
        edges[position], edges[other] = edges[other], edges[position]
    parents = list(range(width**2))

    def representative(room):
        while parents[room] != room:
            budget.charge(solver_nodes=1)
            room = parents[room]
        return room

    tree, rejected = [], []
    for edge in edges:
        budget.charge(solver_nodes=1)
        left, right = map(representative, edge)
        if left == right:
            rejected.append(edge)
        else:
            parents[right] = left
            tree.append(edge)
    if len(tree) != width**2 - 1:
        raise ValueError("the procedural lattice did not produce a spanning tree")
    return tree, rejected


def room_path(edges, start, goal, budget):
    adjacent = defaultdict(list)
    for left, right in edges:
        adjacent[left].append(right)
        adjacent[right].append(left)
    parents, queue = {start: None}, [start]
    for room in queue:
        for neighbor in adjacent[room]:
            budget.charge(solver_nodes=1)
            if neighbor not in parents:
                parents[neighbor] = room
                queue.append(neighbor)
    if goal not in parents:
        raise ValueError("the certified tree path is disconnected")
    path, cursor = [], goal
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    return tuple(reversed(path))


def cell_board(size, edges):
    width = (size - 1) // 2
    valid = set(lattice_edges(size))
    normalized = [tuple(sorted(edge)) for edge in edges]
    if len(normalized) != len(set(normalized)) or not set(normalized) <= valid:
        raise ValueError("room edges must be unique adjacent lattice links")
    board = [["#"] * size for _ in range(size)]
    for room in range(width**2):
        row, column = room_coordinate(room, width)
        board[row][column] = "."
    for left, right in normalized:
        a, b = room_coordinate(left, width), room_coordinate(right, width)
        board[(a[0] + b[0]) // 2][(a[1] + b[1]) // 2] = "."
    return board


def cell_actions(vertices, width):
    directions = {offset: name for name, offset in MOVES.items()}
    path = []
    for left, right in zip(vertices, vertices[1:]):
        a, b = divmod(left, width), divmod(right, width)
        offset = b[0] - a[0], b[1] - a[1]
        if offset not in directions:
            raise ValueError("a room path contains a nonadjacent move")
        path.append(directions[offset] * 2)
    return "".join(path)


def configuration(size, index, tree, closing, cycle, offset, cuts, budget):
    """Cut opposite arcs while preserving both endpoints and their ports."""
    width, distance = (size - 1) // 2, len(cycle)
    half = distance // 2
    if (distance not in DISTANCES or len(set(cycle)) != distance
            or offset not in range(distance) or len(cuts) != 2
            or any(cut not in range(1, half - 1) for cut in cuts)):
        raise ValueError("the registered cycle, offset and interior cuts are required")
    budget.charge(candidates=1)
    arcs = [tuple(cycle[(offset + sign * step) % distance] for step in range(half + 1))
            for sign in (1, -1)]
    removed = [tuple(sorted((arc[cut], arc[cut + 1]))) for arc, cut in zip(arcs, cuts, strict=True)]
    parent = set(tree) | {tuple(sorted(closing))}
    if not set(removed) <= parent:
        raise ValueError("a cycle cut is absent from its parent")
    start, goal = room_coordinate(arcs[0][0], width), room_coordinate(arcs[0][-1], width)
    edges = [sorted(parent - {removed[1]}), sorted(parent - {removed[0]})]
    boards = [cell_board(size, value) for value in edges]
    paths = [cell_actions(arc, width) for arc in arcs]
    for board, path in zip(boards, paths, strict=True):
        geometry(board, start, goal)
        if certify_route(board, start, goal, budget) != path or len(path) != distance:
            raise ValueError("independent room and cell route certificates disagree")
    for endpoint in (start, goal):
        ports = [[board[endpoint[0] + dr][endpoint[1] + dc] for dr, dc in MOVES.values()]
                 for board in boards]
        if ports[0] != ports[1]:
            raise ValueError("the nonlocal edit changed an endpoint port")
    if paths[0][0] == paths[1][0] or len(set(edges[0]) ^ set(edges[1])) != 2:
        raise ValueError("the sibling edit must reverse the opening through two corridors")
    delta = goal[0] - start[0], goal[1] - start[1]
    non_toward = any(sum(a * b for a, b in zip(delta, MOVES[path[0]], strict=True)) <= 0 for path in paths)
    flip = int(canonical([SEED, "member", width, index, *closing, offset, *cuts]), 16) & 1
    members = [dict(board=board, edges=value, path=path) for board, value, path in zip(boards, edges, paths, strict=True)]
    if flip:
        members.reverse()
    return dict(size=size, distance=distance, start=start, goal=goal, non_toward=non_toward,
        members=members, tree=sorted(tree), parent=sorted(parent), changed_edges=removed,
        candidate=index, closing=list(closing), offset=offset, cuts=list(cuts))


def configurations(size, index, tree, rejected, distance, budget):
    width = (size - 1) // 2
    cycles = []
    for edge in rejected:
        cycle = room_path(tree, *edge, budget)
        if len(cycle) == distance:
            cycles.append((edge, cycle))
    cycles.sort(key=lambda value: priority([SEED, "cycle", width, index, *value[0]]))
    for closing, cycle in cycles:
        offsets = sorted(range(distance), key=lambda value:
            priority([SEED, "offset", width, index, *closing, value]))[:4]
        for offset in offsets:
            cuts = [(a, b) for a in range(1, distance // 2 - 1) for b in range(1, distance // 2 - 1)]
            cuts.sort(key=lambda value: priority([SEED, "cut", width, index, *closing, offset, *value]))
            for selected in cuts[:4]:
                yield configuration(size, index, tree, closing, cycle, offset, selected, budget)


def neutral_variant(family, member, blocked, budget):
    """Exchange two off-route corridors and certify the identical answer."""
    size, index = family["size"], family["candidate"]
    width = (size - 1) // 2
    source = family["members"][member]
    edges = set(map(tuple, source["edges"]))
    ordered = lattice_edges(size)
    edge_indices = {edge: i for i, edge in enumerate(ordered)}
    start = (family["start"][0] // 2) * width + family["start"][1] // 2
    goal = (family["goal"][0] // 2) * width + family["goal"][1] // 2
    vertices = room_path(edges, start, goal, budget)
    route_edges = {tuple(sorted(pair)) for pair in zip(vertices, vertices[1:])}
    forbidden = set(map(tuple, family["changed_edges"]))
    candidates = []
    for addition in ordered:
        if addition in edges or addition in forbidden or start in addition or goal in addition:
            continue
        cycle = room_path(edges, *addition, budget)
        for pair in zip(cycle, cycle[1:]):
            deletion = tuple(sorted(pair))
            if (deletion in route_edges or deletion in forbidden
                    or start in deletion or goal in deletion):
                continue
            key = [SEED, "neutral", width, index, edge_indices[addition], edge_indices[deletion]]
            candidates.append((priority(key), addition, deletion))
    for _, addition, deletion in sorted(candidates):
        budget.charge(candidates=1)
        changed = (edges | {addition}) - {deletion}
        board = cell_board(size, changed)
        root = topology(board)
        if root in blocked:
            continue
        if certify_route(board, family["start"], family["goal"], budget) != source["path"]:
            raise ValueError("the neutral edit changed its certified optimal answer")
        return dict(board=board, edges=sorted(changed), path=source["path"], member=member,
                    added=list(addition), removed=list(deletion), topology=root)
    return None
