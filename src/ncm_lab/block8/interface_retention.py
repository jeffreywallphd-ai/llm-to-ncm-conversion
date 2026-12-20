"""Retire only a verified completed interface recovery after its durable witness."""

import os
from pathlib import Path
import re

from ncm_lab.runtime.io import digest
from ncm_lab.training.checkpoints import RECOVERY

from .structured_eval.runtime import checked, reference, write


def retire_checkpoint(root, stage, checkpoint, witness, check, reserve):
    """Keep both the checkpoint manifest and a resumable retirement receipt."""
    root = Path(root).resolve()
    path = Path(checkpoint["manifest"])
    directory = path.parent
    attempt = directory.parent.parent
    if (path != path.resolve() or path.name != "manifest.json" or attempt.parent != root/"attempts"/stage
            or directory.parent.name != "checkpoints" or not re.fullmatch(r"version-[0-9a-f]{32}", directory.name)):
        raise ValueError("recovery retirement must name an exact owned checkpoint")
    plan_ref = reference(root/"plan.json")
    publication = reference(root/f"results-{stage}.json")
    owner_ref = reference(attempt/"receipt.json")
    owner = checked(owner_ref)
    published = checked(publication)["result"]
    if (owner["status"] != "completed" or owner["plan"] != plan_ref or owner["result"] != publication
            or published["attempt"] != attempt.name or checkpoint not in
            (published.get("checkpoint"), published.get("recovery"))):
        raise ValueError("cannot retire a recovery without its completed attempt owner")
    saved = checked(checkpoint)
    files = saved["files"]
    if (saved["schema"] != RECOVERY or not 0 < len(files) <= 10_000
            or not 0 < sum(rec["bytes"] for rec in files.values()) < 25_000_000_000):
        raise ValueError("bounded selective recovery file inventory required")
    shards = []
    for name, item in files.items():
        shard = directory/name
        if (not re.fullmatch(r"shard-\d+\.pt", name) or shard.is_symlink()
                or shard.resolve() != shard or not 0 < item["bytes"] or len(item["sha256"]) != 64):
            raise ValueError("invalid selective recovery shard receipt")
        shards.append((shard, item))
    intent = dict(checkpoint=checkpoint, publication=publication, owner=owner_ref, witness=witness,
                  verified_files=len(files), verified_bytes=sum(rec["bytes"] for rec in files.values()))
    pending = directory/"retirement-verified.json"
    completed = directory/"retirement-completed.json"
    if completed.exists():
        if checked(reference(completed)) != dict(intent, status="completed") or any(s.exists() for s, _ in shards):
            raise ValueError("preserved recovery retirement differs from its original result")
        return reference(completed)
    if pending.exists():
        if checked(reference(pending)) != intent:
            raise ValueError("preserved recovery retirement intent differs")
    else:
        reserve(intent["verified_bytes"])
        for shard, item in shards:
            if (not shard.is_file() or shard.stat().st_size != item["bytes"]
                    or digest(shard, check) != item["sha256"]):
                raise ValueError("recovery retirement requires intact verified shards")
        write(pending, intent)
    for shard, _ in shards:
        check()
        shard.unlink(missing_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return write(completed, dict(intent, status="completed"))
