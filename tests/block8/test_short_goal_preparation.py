import pytest
import hashlib
import json

from ncm_lab.block8 import short_goal_preparation as preparation
from ncm_lab.block8.maze_orientation_data import topology
from ncm_lab.block8.structured_eval.runtime import canonical


def test_exclusions_cover_nested_rows_normalized_boards_and_prompts():
    board = ["#####", "#...#", "#####", "#...#", "#####"]
    item = dict(case=dict(root_id="maze:old-owner", suite="maze", split="dev",
        variants=dict(legacy=dict(prompt_ids=[10, 11])),
        row=dict(suite="maze", root_id="maze:old-owner", truth=dict(maze=board))))
    roots, prompts, declared = set(), set(), set()
    preparation.exclusion_rows(item, roots, prompts, declared)
    assert roots == {"maze:old-owner", topology([list(row) for row in board])}
    assert prompts == {canonical([10, 11])} and declared == {"maze:old-owner"}


def test_locked_answers_and_unbounded_wrappers_are_rejected():
    with pytest.raises(ValueError, match="locked"):
        preparation.exclusion_rows(dict(evaluation_row=dict(split="test")), set(), set())
    item = {}
    for _ in range(8):
        item = dict(row=item)
    with pytest.raises(ValueError, match="approved"):
        preparation.exclusion_rows(item, set(), set())


def test_registry_requires_declared_families_and_never_follows_arbitrary_refs(monkeypatch):
    rows = [dict(family="maze", group_id="maze:" + str(index), split="train") for index in range(487)]
    values = dict(prep=dict(exclusions="registry"), registry=dict(sources=["source"],
        prompt_hashes=[], locked_test_answers_read=False), source=dict(records=rows),
        assay=dict(predecessor="previous"), previous=dict(input_plan="original"),
        original=dict(prepared="prepared"), prepared=dict(dataset="public", audit=dict(suite_roots=dict(maze=1))))
    monkeypatch.setattr(preparation, "bounded_input", lambda ref, budget: values[ref])
    monkeypatch.setattr(preparation, "project_maze_roots", lambda ref, expected, budget: {"maze:0"})
    parent = dict(baseline_plan="assay", spatial_input=dict(switches="source"),
                  goal_state=dict(panel="source", probes="source"))
    prefix = dict(prefix_scan=dict(preparation="prep"), corpus="source")

    class Budget:
        def charge(self, **amounts):
            assert amounts == dict(check_operations=16 * len(rows))

    result = preparation.exclusions(prefix, parent, Budget())
    assert len(result["declared_roots"]) == 487 and result["sources"] == ["source"]
    assert result["locked_test_answers_read"] is False
    rows.pop()
    with pytest.raises(ValueError):
        preparation.exclusions(prefix, parent, Budget())


def test_alignment_binds_each_full_distance_and_ordinary_near_goal():
    rows = [dict(id=f"{size}-{role}-{distance}", operation=dict(size=size, role=role, distance=distance))
            for size in (9, 13) for role, distance in (
                ("full", 10), ("full", 12), ("near2", 10), ("near4", 10),
                ("near6", 12), ("near8", 12))]
    result = preparation.alignment(rows)
    assert set(result) == {"9", "13"}
    assert all(len(set(group)) == 6 for group in result.values())


class FileBudget:
    def charge(self, **amounts):
        assert all(type(value) is int and 0 <= value <= 1024**2 for value in amounts.values())


def test_public_root_projection_decodes_no_answers(tmp_path, monkeypatch):
    root = "maze:" + "a" * 64
    hidden = "maze:" + "b" * 64
    value = dict(records=[dict(root_id=root, split="test", reference=hidden,
                              truth=dict(output=[12, 34]), prompt='"root_id": "' + hidden + '"')])
    payload = (json.dumps(value, indent=2) + "\n").encode()
    path = tmp_path / "dataset.json"
    path.write_bytes(payload)
    ref = dict(schema="native_reference_v1", manifest=str(path), sha256=hashlib.sha256(payload).hexdigest())

    def reject_decode(*_args, **_kwargs):
        pytest.fail("answer-bearing JSON rows must never be decoded for exclusion")

    monkeypatch.setattr(json, "loads", reject_decode)
    assert preparation.project_maze_roots(ref, 1, FileBudget()) == {root}
    with pytest.raises(ValueError, match="inventory"):
        preparation.project_maze_roots(dict(ref, sha256="0" * 64), 1, FileBudget())
    with pytest.raises(ValueError, match="inventory"):
        preparation.project_maze_roots(ref, 2, FileBudget())


def test_preparation_preserves_and_rechecks_its_executor(tmp_path):
    name = "block8/short_goal_io.py"
    path = preparation.Path(preparation.__file__).resolve().parents[1] / name
    identities = {name: hashlib.sha256(path.read_bytes()).hexdigest()}
    ref = preparation.preserve_source(tmp_path, identities, FileBudget())
    assert preparation.preserve_source(tmp_path, identities, FileBudget()) == ref
    with pytest.raises(ValueError, match="changed"):
        preparation.preserve_source(tmp_path, {name: "0" * 64}, FileBudget())
