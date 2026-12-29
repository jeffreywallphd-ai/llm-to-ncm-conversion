"""Exact serializer compatibility and interruptions for bounded closed reuse."""

from collections import Counter
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import read, reference
from ncm_lab.stage1.io import WriteMeter
from ncm_lab.training import checkpoints, closed_shards
from ncm_lab.training.checkpoints import CheckpointReader, INFERENCE, save_checkpoint
from ncm_lab.training.closed_shards import ClosedShardReuse


def payload(value=0):
    return dict(identity="software-fixture", metadata=dict(fixture=True), model=dict(
        first=torch.arange(2048, dtype=torch.float32),
        second=torch.arange(2048, dtype=torch.float32) + value))


def source_export(root):
    saved = save_checkpoint(root / "source", payload(), kind=INFERENCE, shard_bytes=4096)
    return reference(saved["manifest"])


def capability(source, max_new_bytes=1024**2, reserve_space=None):
    work = Counter()

    def reserve(name, amount):
        work[name] += amount
        assert work["read_bytes"] <= 32*1024**2
        assert work["entries"] <= 128

    reuse = ClosedShardReuse(source, max_new_bytes=max_new_bytes, check=lambda: None,
        reserve_read=lambda count: reserve("read_bytes", count),
        reserve_entries=lambda count: reserve("entries", count),
        reserve_space=reserve_space or (lambda count: reserve("space_requests", count)))
    return reuse, work


def test_closed_writer_matches_normal_layout_bytes_values_and_logical_charges(tmp_path):
    source = source_export(tmp_path)
    original = read(source["manifest"])
    source_files = {name: (Path(source["manifest"]).parent / name).stat()
                    for name in original["files"]}
    reuse, work = capability(source)
    writer = WriteMeter(dict(ledger=str(tmp_path / "writes.json"), max_run_bytes=1024**2,
                             max_phase_bytes=2*1024**2), "fixture")
    requests = []
    meter = SimpleNamespace(check=lambda: None, check_disk=lambda additional=0: requests.append(additional),
                            write_meter=writer)
    candidate = save_checkpoint(tmp_path / "candidate", payload(1), kind=INFERENCE,
                                shard_bytes=4096, meter=meter, closed_shards=reuse)
    normal = save_checkpoint(tmp_path / "normal", payload(1), kind=INFERENCE, shard_bytes=4096)
    current = read(candidate["manifest"])
    assert current == read(normal["manifest"])
    for name in current["files"]:
        actual = Path(candidate["manifest"]).parent / name
        assert actual.read_bytes() == (Path(normal["manifest"]).parent / name).read_bytes()
        same = current["files"][name] == original["files"][name]
        assert os.path.samestat(actual.stat(), source_files[name]) == same
    result = reuse.receipt()
    assert result["true_byte_equality_verified"]
    assert 0 < result["new_bytes"] < 1024**2 and result["shared_bytes"] > 0
    assert result["new_bytes"] + result["shared_bytes"] == sum(item["bytes"] for item in current["files"].values())
    assert result["temporary_peak_bytes"] <= 4096 + 65536
    logical = read(tmp_path / "writes.json")["written_bytes"]
    assert logical == sum(item["bytes"] for item in current["files"].values()) + Path(candidate["manifest"]).stat().st_size
    assert work["read_bytes"] > 3*sum(item["bytes"] for item in current["files"].values())
    reader = CheckpointReader(candidate["manifest"], expected_kind=INFERENCE)
    loaded = reader.materialize(reader.field("model"))
    assert all(torch.equal(value, payload(1)["model"][name]) for name, value in loaded.items())
    assert reference(source["manifest"]) == source
    with pytest.raises(ValueError, match="one bounded"):
        save_checkpoint(tmp_path / "duplicate", payload(), kind=INFERENCE, shard_bytes=4096, closed_shards=reuse)


@pytest.mark.parametrize("where", ["candidate_written", "before_manifest", "manifest_written", "before_commit",
                                   "after_commit", "before_pointer", "after_pointer",
                                   "before_link", "after_link", "before_replace", "after_replace"])
@pytest.mark.parametrize("previous", [False, True])
def test_interruptions_preserve_previous_or_complete_pointer_and_closed_source(tmp_path, monkeypatch, where, previous):
    source = source_export(tmp_path)
    target = tmp_path / "candidate"
    if previous:
        save_checkpoint(target, payload(2), kind=INFERENCE, shard_bytes=4096)
    reuse, _ = capability(source)

    def interrupt(stage):
        if stage == where:
            raise RuntimeError("injected closed-writer interruption")

    monkeypatch.setattr(checkpoints, "boundary", interrupt)
    monkeypatch.setattr(closed_shards, "boundary", interrupt)
    with pytest.raises(RuntimeError, match="injected"):
        save_checkpoint(target, payload(1), kind=INFERENCE, shard_bytes=4096, closed_shards=reuse)
    pointer = target / "current.json"
    if previous or where == "after_pointer":
        reader = CheckpointReader(pointer, expected_kind=INFERENCE)
        actual = reader.materialize(reader.field("model"))["second"]
        assert torch.equal(actual, payload(1 if where == "after_pointer" else 2)["model"]["second"])
    else:
        assert not pointer.exists()
    assert not list(target.rglob("*.link-*"))
    CheckpointReader(source["manifest"], expected_kind=INFERENCE)
    assert reference(source["manifest"]) == source


def test_recovery_and_cross_device_reuse_are_rejected(tmp_path, monkeypatch):
    source = source_export(tmp_path)
    reuse, _ = capability(source)
    with pytest.raises(ValueError, match="restricted"):
        save_checkpoint(tmp_path / "recovery", payload(), closed_shards=reuse)
    folder = tmp_path / "other-device"
    folder.mkdir()
    real_stat = Path.stat

    def device_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == folder:
            values = list(result)
            values[2] += 1
            return os.stat_result(values)
        return result

    monkeypatch.setattr(Path, "stat", device_stat)
    with pytest.raises(ValueError, match="same-filesystem"):
        reuse.begin(folder, 4096)


def test_changed_source_and_source_symlink_fail_closed(tmp_path):
    source = source_export(tmp_path)
    reuse, _ = capability(source)
    name = next(iter(read(source["manifest"])["files"]))
    shard = Path(source["manifest"]).parent / name
    with shard.open("r+b") as stream:
        stream.seek(100)
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="identity"):
        save_checkpoint(tmp_path / "candidate", payload(), kind=INFERENCE, shard_bytes=4096, closed_shards=reuse)
    assert not (tmp_path / "candidate/current.json").exists()
    alias = tmp_path / "alias"
    alias.symlink_to(Path(source["manifest"]).parent, target_is_directory=True)
    ref = dict(source, manifest=str(alias / "manifest.json"))
    with pytest.raises(ValueError, match="regular"):
        capability(ref)


def test_equal_digest_still_requires_actual_byte_equality(tmp_path, monkeypatch):
    source = source_export(tmp_path)
    reuse, _ = capability(source)
    original_digest = next(iter(read(source["manifest"])["files"].values()))["sha256"]
    original_hash = closed_shards.sha256

    class Collision:
        def __init__(self):
            self.actual = original_hash()

        def update(self, data):
            self.actual.update(data)

        def hexdigest(self):
            return original_digest

    monkeypatch.setattr(closed_shards, "sha256", Collision)
    changed = payload()
    changed["model"]["first"].add_(1)
    with pytest.raises(ValueError, match="byte comparison"):
        save_checkpoint(tmp_path / "candidate", changed, kind=INFERENCE, shard_bytes=4096, closed_shards=reuse)
    assert not (tmp_path / "candidate/current.json").exists()


def test_disk_reservation_precedes_writes_and_unmatched_cap_is_finite(tmp_path):
    source = source_export(tmp_path)
    calls = []

    def refuse(count):
        calls.append(count)
        raise BudgetStop("injected physical reserve")

    reuse, _ = capability(source, reserve_space=refuse)
    with pytest.raises(BudgetStop, match="physical"):
        save_checkpoint(tmp_path / "no-space", payload(), kind=INFERENCE, shard_bytes=4096, closed_shards=reuse)
    assert calls and not list((tmp_path / "no-space").rglob("*.pt"))
    limited, _ = capability(source, max_new_bytes=1)
    with pytest.raises(BudgetStop, match="unmatched"):
        save_checkpoint(tmp_path / "limited", payload(1), kind=INFERENCE, shard_bytes=4096, closed_shards=limited)
    assert not (tmp_path / "limited/current.json").exists()
