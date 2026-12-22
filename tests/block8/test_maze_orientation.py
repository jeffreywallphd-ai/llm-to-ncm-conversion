"""Exercise held-out wall swaps and the distinction between response and traversal."""

from collections import Counter

from ncm_lab.block8.maze_orientation_data import certify_route, maze_prompt, topology, transposed, wall_edits
from ncm_lab.block8.maze_orientation_evaluation import paired_response


class Work:
    def __init__(self):
        self.used = Counter()

    def charge(self, **amounts):
        self.used.update(amounts)
        assert self.used["solver_nodes"] < 10_000


def maze_source():
    grid = [list(row) for row in ("#####", "#...#", "###.#", "#...#", "#####")]
    start, goal = [1, 1], [3, 3]
    return dict(id="fixture-maze", root_id=topology(grid), suite="maze", difficulty="size5",
                prompt=maze_prompt(grid, start, goal), reference="E,E,S,S", lineage={},
                truth=dict(maze=grid, start=start, goal=goal, distance=4))


def test_wall_swap_changes_forced_opening_at_same_distance():
    source = maze_source()
    budget = Work()
    twin, = wall_edits(source, 0, budget)
    assert twin["reference"] == "S,S,E,E" and twin["truth"]["distance"] == source["truth"]["distance"]
    old, new = source["truth"]["maze"], twin["truth"]["maze"]
    assert [(r, c) for r in range(5) for c in range(5) if old[r][c] != new[r][c]] == [(1, 2), (2, 1)]
    assert certify_route(old, [1, 1], [3, 3], budget) == "EESS"
    assert certify_route(new, [1, 1], [3, 3], budget) == "SSEE"
    new[1][2] = "."
    assert certify_route(new, [1, 1], [3, 3], budget) is None


def test_diagonal_transform_preserves_d4_and_recovers_exact_legacy_prompt():
    original = maze_source()
    budget = Work()
    turned = transposed(original, budget)
    restored = transposed(turned, budget)
    assert turned["reference"] == "S,S,E,E"
    assert turned["root_id"] == original["root_id"] == restored["root_id"]
    assert restored["prompt"] == original["prompt"] and restored["truth"] == original["truth"]


def test_paired_response_uses_both_members_and_requires_admission():
    first = maze_source()
    second, = wall_edits(first, 0, Work())
    ids = ["first", "second"]
    labels = [[11, 12, 13, 14, 1], [21, 22, 23, 24, 1]]
    cases = {key: dict(row=row, variants={"legacy": {"answer_ids": values}})
             for key, row, values in zip(ids, (first, second), labels, strict=True)}
    free = {key: dict(encoding="legacy", text=case["row"]["reference"],
                      generation={"token_ids": values[:]}, score={"admitted": True, "complete": True})
            for key, case, values in zip(ids, cases.values(), labels, strict=True)}
    pair = dict(members=ids, pivot=2, size=5)
    assert paired_response(pair, free, {}, cases)["through"]
    free["second"]["generation"]["token_ids"][0] = 88
    result = paired_response(pair, free, {}, cases)
    assert result["raw"] and result["response"] and not result["through"]
    free["second"]["score"]["admitted"] = False
    result = paired_response(pair, free, {}, cases)
    assert result["raw"] and not result["response"] and not result["through"]
