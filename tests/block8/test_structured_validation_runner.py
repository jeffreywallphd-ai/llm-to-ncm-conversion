"""Operational validation races and immutable driver correction contracts."""

import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from ncm_lab.block8.structured_eval.runtime import read, reference, write


@pytest.fixture
def driver():
    path = Path(__file__).resolve().parents[2] / "scripts/validate_block8_structured_eval.py"
    spec = importlib.util.spec_from_file_location("structured_validation_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_storage_scan_survives_atomic_rename_and_counts_dangling_link(tmp_path, monkeypatch, driver):
    temporary, stable, dangling = (tmp_path / name for name in ("pending", "stable", "link"))
    temporary.write_bytes(b"temporary")
    stable.write_bytes(b"retained")
    dangling.symlink_to("missing-target")
    original = Path.lstat

    def raced(path, *args, **kwargs):
        if path == temporary:
            path.rename(tmp_path / "completed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", raced)
    directory = SimpleNamespace(rglob=lambda _: iter((temporary, stable, dangling)))
    assert driver.storage(directory) == (2, len(b"retained") + len("missing-target"))
    assert (tmp_path / "completed").read_bytes() == b"temporary"


def test_storage_scan_does_not_hide_permission_failure(tmp_path, monkeypatch, driver):
    stable = tmp_path / "stable"
    stable.write_bytes(b"retained")

    def denied(*args, **kwargs):
        raise PermissionError("storage cannot be observed")

    monkeypatch.setattr(Path, "lstat", denied)
    with pytest.raises(PermissionError, match="cannot be observed"):
        driver.storage(SimpleNamespace(rglob=lambda _: iter((stable,))))


def test_driver_revision_binds_original_policy_and_source_without_reset(tmp_path, driver):
    previous = tmp_path / "previous-driver.py"
    previous.write_text("# preserved previous driver\n")
    policy = dict(driver_sha256=reference(previous)["sha256"], caps=driver.CAPS)
    write(tmp_path / "policy.json", policy)
    failed = dict(kind="full_pytest", status="failed", elapsed_seconds=10.113)
    write(tmp_path / "failed-attempt.json", failed)
    assert not driver.driver_matches(policy, tmp_path)
    correction = dict(schema="ncm_validation_driver_correction_v1",
                      policy=reference(tmp_path / "policy.json"), previous_driver=reference(previous),
                      replacement_sha256=hashlib.sha256(Path(driver.__file__).read_bytes()).hexdigest(),
                      reason="Ignore only a temporary file disappearing during storage accounting")
    write(tmp_path / "driver-correction.json", correction)
    assert driver.driver_matches(policy, tmp_path)
    assert read(tmp_path / "failed-attempt.json") == failed
    assert driver.spent_seconds(failed) == 10.113
    previous.write_text("# changed history\n")
    assert not driver.driver_matches(policy, tmp_path)
