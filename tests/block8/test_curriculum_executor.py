"""Operational source transitions must preserve the immutable science contract."""

from pathlib import Path

import pytest

from ncm_lab.block8 import curriculum as study
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json


def snapshot(root, *, revised=False, changed=None):
    files = {
        "ncm_lab/block8/panel_evaluation.py": "import os\n\ndef tree_bytes(folder):\n    return 0\n\ndef score(x):\n    return x\n",
        "ncm_lab/block8/curriculum.py": "POLICY = 400\n\ndef execute_job():\n    return 0\n\ndef main():\n    return 0\n",
        "ncm_lab/block8/curriculum_training.py": "def loss(x):\n    return x\n",
    }
    if revised:
        files["ncm_lab/block8/panel_evaluation.py"] = files["ncm_lab/block8/panel_evaluation.py"].replace("import os", "import os\nimport stat").replace("return 0", "return 1")
        files["ncm_lab/block8/curriculum.py"] += "\ndef selected_executor():\n    return 1\n"
    if changed:
        name, old, new = changed
        files[name] = files[name].replace(old, new)
    identities = {}
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        identities[name] = digest(path)
    path = root / "manifest.json"
    write_json(path, dict(source_root=str(root.resolve()), files=identities, sha256=canonical_hash(identities)))
    return reference(path)


def test_reviewed_recovery_keeps_plan_and_saved_artifacts_immutable(tmp_path, monkeypatch):
    before = snapshot(tmp_path / "old")
    after = snapshot(tmp_path / "new", revised=True)
    root = tmp_path / "experiment"
    plan_path = root / "plan.json"
    plan = dict(initial_executor=before)
    write_json(plan_path, plan)
    for name in ("resolved_config.json", "results-targets.json", "recovery-gate.json", "failed-receipt.json"):
        write_json(root / name, dict(preserved=name))
    original = {p: digest(p) for p in root.iterdir()}
    monkeypatch.setattr(study, "load_plan", lambda output: (plan_path, plan, None))
    monkeypatch.setattr(study.runtime, "snapshot", lambda output: after)
    revision = study.update_executor(root, "Fix the live storage scan race; resume the saved optimizer state")
    assert study.selected_executor(root, plan) == after
    assert read(revision["manifest"])["previous"] == before
    assert all(digest(p) == sha for p, sha in original.items())
    assert study.update_executor(root, "Idempotent operational review") == after
    with pytest.raises(ValueError, match="frozen curriculum executor"):
        study.execute_job(root, "targets")  # Current code is not this fixture's selected source.


@pytest.mark.parametrize("changed,match", [
    (("ncm_lab/block8/curriculum_training.py", "return x", "return x + 1"), "outside the reviewed"),
    (("ncm_lab/block8/curriculum.py", "POLICY = 400", "POLICY = 399"), "scientific configuration"),
    (("ncm_lab/block8/panel_evaluation.py", "return x", "return x + 1"), "scientific configuration"),
])
def test_recovery_rejects_scientific_code_changes(tmp_path, changed, match):
    before = snapshot(tmp_path / "old")
    after = snapshot(tmp_path / "new", revised=True, changed=changed)
    with pytest.raises(ValueError, match=match):
        study._executor_changes(before, after)


def test_recovery_rejects_tampered_source_and_empty_reason(tmp_path):
    before = snapshot(tmp_path / "old")
    after = snapshot(tmp_path / "new", revised=True)
    source = Path(read(after["manifest"])["source_root"]) / "ncm_lab/block8/panel_evaluation.py"
    source.write_text(source.read_text() + "\n# unregistered change\n")
    with pytest.raises(ValueError, match="source changed"):
        study._executor_changes(before, after)
    with pytest.raises(ValueError, match="specific operational"):
        study.update_executor(tmp_path / "unused", " ")
