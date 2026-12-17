"""Live filesystem races and storage bounds; no model or research claims."""

from pathlib import Path
import threading

import pytest

from ncm_lab.block8 import panel_evaluation as panel
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, read


def test_atomic_rename_after_file_probe_does_not_break_storage_scan(tmp_path, monkeypatch):
    (tmp_path / "weights.pt").write_bytes(b"w" * 4096)
    pending = tmp_path / "all-writes.json.pending"
    pending.write_bytes(b"{}")
    original = Path.is_file

    def renamed_after_probe(path):
        exists = original(path)
        if path == pending and exists:
            path.replace(tmp_path / "all-writes.json")
        return exists

    # The previous is_file()/stat() sequence fails at this exact rename boundary.
    monkeypatch.setattr(Path, "is_file", renamed_after_probe)
    assert panel.tree_bytes(tmp_path) == 4098


def test_name_removed_after_enumeration_is_skipped(tmp_path, monkeypatch):
    (tmp_path / "weights.pt").write_bytes(b"w" * 4096)
    pending = tmp_path / "all-writes.json.pending"
    pending.write_bytes(b"{}")
    original = Path.stat

    def vanished(path, *args, **kwargs):
        if path == pending:
            pending.unlink(missing_ok=True)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", vanished)
    assert panel.tree_bytes(tmp_path) == 4096


def test_other_io_errors_are_not_hidden(tmp_path, monkeypatch):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"w" * 4096)
    original = Path.stat

    def denied(path, *args, **kwargs):
        if path == weights:
            raise PermissionError("unreadable checkpoint")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(PermissionError, match="checkpoint"):
        panel.tree_bytes(tmp_path)


def test_live_atomic_updates_keep_retained_file_count_and_caps(tmp_path):
    (tmp_path / "weights.pt").write_bytes(b"w" * 1048576)
    errors = []

    def writer():
        try:
            for step in range(200):
                atomic_json(tmp_path / "all-writes.json", dict(step=step))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        for _ in range(500):
            assert panel.tree_bytes(tmp_path) >= 1048576
    finally:
        thread.join(timeout=10)
    assert not thread.is_alive() and not errors
    assert read(tmp_path / "all-writes.json")["step"] == 199
    run = panel.PanelRun(tmp_path, "gate", dict(limits=dict(per_model_storage=2000000, aggregate_storage=100000)))
    with pytest.raises(BudgetStop, match="retained storage"):
        run.storage(0)
