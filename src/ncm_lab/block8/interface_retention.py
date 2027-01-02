"""Retire only a verified completed interface recovery after its durable witness."""

import os
from pathlib import Path
import re

from ncm_lab.runtime.io import digest
from ncm_lab.training.checkpoints import RECOVERY

from .structured_eval.runtime import checked, reference, write


def verify_retirement(root, budget, stages, kind, arm):
    """Verify completed ownership and payload absence without changing a file."""
    legacy = ("direct", "short_goal", "causal", "interpolation", "spatial", "slotlate", "slotearly")
    if kind not in ("gate", "train") or arm not in (*legacy, "trajavg", "trajctx"):
        raise ValueError("a registered completed training or continuation owner is required")
    root = Path(root).resolve()
    plan = checked(reference(root/"plan.json", budget), budget)
    if "predictive_state" in plan or plan.get("schema") == "block8_predictive_state_study_v1":
        from .slot_query_training import registered_arms

        allowed = registered_arms(plan)
    else:
        allowed = legacy
    if arm not in allowed:
        raise ValueError("a registered completed role under its own study schema is required")
    stage = kind + "_" + arm
    source = stages[stage]
    checkpoint = source["checkpoint" if kind == "gate" else "recovery"]
    path = Path(checkpoint["manifest"])
    directory, attempt = path.parent, path.parent.parent.parent
    if (path != path.resolve() or path.name != "manifest.json" or directory.parent.name != "checkpoints"
            or attempt.parent != root / "attempts" / stage or attempt.name != source["attempt"]
            or not re.fullmatch(r"version-[0-9a-f]{32}", directory.name)):
        raise ValueError("the exact owned retirement directory is required")
    saved = checked(checkpoint, budget)
    files = saved["files"]
    if (saved["schema"] != RECOVERY or not 0 < len(files) <= 10000
            or not 0 < sum(item["bytes"] for item in files.values()) < 25000000000):
        raise ValueError("the bounded native recovery inventory is required")
    for name, item in files.items():
        payload = directory / name
        if (not re.fullmatch(r"shard-\d+\.pt", name) or payload.resolve() != payload
                or payload.exists() or payload.is_symlink() or not 0 < item["bytes"] or len(item["sha256"]) != 64):
            raise ValueError("a declared hot recovery payload remains or its inventory is invalid")
    if list(directory.glob("*.pt")):
        raise ValueError("an undeclared hot recovery payload remains")
    publication = reference(root / ("results-" + stage + ".json"), budget)
    owner_ref = reference(attempt / "receipt.json", budget)
    owner = checked(owner_ref, budget)
    if (owner["status"] != "completed" or owner["plan"] != reference(root / "plan.json", budget)
            or owner["result"] != publication or checked(publication, budget)["result"] != source):
        raise ValueError("the completed source owner and publication must match")
    witness = (reference(root / ("results-restore_" + arm + ".json"), budget) if kind == "gate" else
               dict(export=source["export"], verification=source["export_verification"]))
    if kind=="train" and arm in ("interpolation","spatial","slotlate","slotearly","trajavg","trajctx"):
        reloaded = stages.get("reload_"+arm)
        if (reloaded is None or not reloaded["normal_loader_verified"]
                or reloaded["export"] != source["export"]
                or reloaded["weights_sha256"] != source["weights_sha256"]):
            raise ValueError("the completed normal loader must verify the same final model")
        witness["normal_reload"] = reference(root/("results-reload_"+arm+".json"),budget)
    intent = dict(checkpoint=checkpoint, publication=publication, owner=owner_ref, witness=witness,
                  verified_files=len(files), verified_bytes=sum(item["bytes"] for item in files.values()))
    retirement = reference(directory / "retirement-completed.json", budget)
    if (stages["retire_" + stage]["retirement"] != retirement
            or checked(retirement, budget) != dict(intent, status="completed")
            or checked(reference(directory / "retirement-verified.json", budget), budget) != intent):
        raise ValueError("the immutable verified intent and completed retirement proof must match")
    return retirement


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
