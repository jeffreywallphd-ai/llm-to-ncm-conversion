from collections import Counter

import pytest

from ncm_lab.block8.maze_orientation_data import certify_route, topology
from ncm_lab.block8.short_goal_graph import (
    cell_board,
    configurations,
    lattice_edges,
    neutral_variant,
    spanning_tree,
)
from ncm_lab.block8.structured_eval.scoring import MOVES


class Budget:
    def __init__(self):
        self.used = Counter()
        self.caps = dict(trees=4096, solver_nodes=40000000, candidates=10000)

    def charge(self, **amounts):
        for name, amount in amounts.items():
            assert name in self.caps and type(amount) is int and amount >= 0
            self.used[name] += amount
            assert self.used[name] <= self.caps[name]


def first_pair(budget):
    for index in range(32):
        tree, rejected = spanning_tree(9, index, budget)
        for value in configurations(9, index, tree, rejected, 10, budget):
            yield value


def test_lattice_order_and_invalid_edges():
    assert lattice_edges(9)[:4] == [(0, 4), (0, 1), (1, 5), (1, 2)]
    assert len(lattice_edges(9)) == 24
    assert len(lattice_edges(13)) == 60
    with pytest.raises(ValueError, match="lattice"):
        lattice_edges(11)
    with pytest.raises(ValueError, match="unique adjacent"):
        cell_board(9, [(0, 5)])
    with pytest.raises(ValueError, match="unique adjacent"):
        cell_board(9, [(0, 1), (1, 0)])


def test_tree_shuffle_is_reproducible_and_bounded():
    first, second = Budget(), Budget()
    assert spanning_tree(13, 17, first) == spanning_tree(13, 17, second)
    assert first.used == second.used
    tree, rejected = spanning_tree(9, 0, first)
    assert len(tree) == 15 and len(rejected) == 9
    assert set(tree).isdisjoint(rejected)
    assert set(tree) | set(rejected) == set(lattice_edges(9))
    for index in (-1, 20000):
        with pytest.raises(ValueError, match="finite range"):
            spanning_tree(9, index, first)


def test_counterfactual_endpoints_ports_lengths_and_certificates():
    budget = Budget()
    family = next(first_pair(budget))
    start, goal = family["start"], family["goal"]
    left, right = family["members"]
    assert len(left["path"]) == len(right["path"]) == 10
    assert left["path"][0] != right["path"][0]
    assert len(set(left["edges"]) ^ set(right["edges"])) == 2
    for member in (left, right):
        assert len(member["edges"]) == 15
        assert certify_route(member["board"], start, goal, budget) == member["path"]
    for endpoint in (start, goal):
        ports = [[member["board"][endpoint[0] + dr][endpoint[1] + dc]
                  for dr, dc in MOVES.values()] for member in (left, right)]
        assert ports[0] == ports[1]


def test_neutral_edit_keeps_the_complete_route_and_avoids_changed_corridors():
    budget = Budget()
    for family in first_pair(budget):
        blocked = {topology(member["board"]) for member in family["members"]}
        neutral = neutral_variant(family, 0, blocked, budget)
        if neutral is not None:
            break
    else:
        pytest.fail("bounded software fixture has no neutral edit")
    source = family["members"][0]
    assert neutral["topology"] not in blocked
    assert len(set(neutral["edges"]) ^ set(source["edges"])) == 2
    changed = set(map(tuple, family["changed_edges"]))
    assert tuple(neutral["added"]) not in changed
    assert tuple(neutral["removed"]) not in changed
    assert neutral["path"] == source["path"]
    assert certify_route(neutral["board"], family["start"], family["goal"], budget) == source["path"]


@pytest.mark.parametrize("size,expected", [(9, (527, 211, 131)), (13, (923, 803, 723))])
def test_registered_cycle_supply_witness(size, expected):
    from ncm_lab.block8.short_goal_graph import room_path

    budget = Budget()
    counts = Counter()
    for index in range(1024):
        tree, rejected = spanning_tree(size, index, budget)
        lengths = {len(room_path(tree, *edge, budget)) for edge in rejected}
        counts[10] += 10 in lengths
        counts[12] += 12 in lengths
        counts["both"] += {10, 12} <= lengths
    assert (counts[10], counts[12], counts["both"]) == expected
