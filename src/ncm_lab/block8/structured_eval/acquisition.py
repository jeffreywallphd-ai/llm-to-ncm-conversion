"""Pinned, byte-bounded official ConceptARC acquisition; never used in plan-only."""

import hashlib
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

from .runtime import Phase, canonical, confine, raw, read, reference, write

REPOSITORY = "victorvikram/ConceptARC"
REVISION = "0e67da6af879e4bad3d7cd3c196e8d551b445725"


def fetch(url, maximum, budget):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc not in ("api.github.com", "raw.githubusercontent.com"):
        raise ValueError("only pinned public GitHub source is allowed")
    budget.charge(downloads=1)
    request = urllib.request.Request(url, headers={"User-Agent": "ncm-lab-structured-eval/1"})
    with urllib.request.urlopen(request, timeout=15) as response:
        if urllib.parse.urlparse(response.url).netloc != parsed.netloc:
            raise ValueError("unexpected acquisition redirect")
        value = response.read(maximum + 1)
    if len(value) > maximum:
        raise ValueError("finite acquisition response allowance exceeded")
    budget.charge(read_bytes=len(value))
    budget.durable()
    return value


def pin_index(budget):
    """One explicit metadata acquisition, binding every blob to a fixed commit."""
    commit_url = f"https://api.github.com/repos/{REPOSITORY}/git/commits/{REVISION}"
    commit = json.loads(fetch(commit_url, 1024**2, budget))
    if commit.get("sha") != REVISION:
        raise ValueError("pinned commit differs")
    tree_sha = commit["tree"]["sha"]
    url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{tree_sha}?recursive=1"
    value = json.loads(fetch(url, 4 * 1024**2, budget))
    if value.get("truncated") or value.get("sha") != tree_sha:
        raise ValueError("complete pinned tree required")
    files = {r["path"]: dict(git_blob_sha1=r["sha"], bytes=r["size"])
             for r in value["tree"] if r["type"] == "blob"
             and (r["path"] == "LICENSE" or r["path"].startswith("corpus/") and r["path"].endswith(".json"))}
    if len(files) != 161 or "LICENSE" not in files:
        raise ValueError("official160 tasks plus license required")
    if sum(r["bytes"] for r in files.values()) > 8 * 1024**2:
        raise ValueError("bounded official corpus required")
    return dict(schema="ncm_structured_conceptarc_pin_v1", repository=REPOSITORY,
                revision=REVISION, tree_git_sha1=tree_sha,
                tree_response_sha256=hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest(),
                files=files, license="MIT", source_url=f"https://github.com/{REPOSITORY}/tree/{REVISION}")


def validate_pin(pin):
    if (pin.get("schema") != "ncm_structured_conceptarc_pin_v1" or pin.get("repository") != REPOSITORY
            or pin.get("revision") != REVISION or pin.get("license") != "MIT"
            or len(pin.get("files", {})) != 161 or "LICENSE" not in pin["files"]):
        raise ValueError("known complete official ConceptARC pin required")
    for path, meta in pin["files"].items():
        if path != "LICENSE" and not re.fullmatch(r"corpus/[A-Za-z0-9_ -]+/[A-Za-z0-9_ -]+\.json", path):
            raise ValueError("unexpected upstream path")
        if not re.fullmatch(r"[a-f0-9]{40}", meta["git_blob_sha1"]) or not 1 <= meta["bytes"] <= 1024**2:
            raise ValueError("invalid pinned blob metadata")


def verify_blob(value, expected):
    git = hashlib.sha1(b"blob " + str(len(value)).encode() + b"\0" + value).hexdigest()
    if len(value) != expected["bytes"] or git != expected["git_blob_sha1"]:
        raise ValueError("pinned Git blob differs")
    return hashlib.sha256(value).hexdigest()


def acquire(pin_path, output, limits, *, downloader=fetch):
    pin = read(pin_path)
    validate_pin(pin)
    output = Path(output).resolve()
    identity = canonical([reference(pin_path), str(output)])
    phase = Phase(output, "acquire", identity, limits)
    with phase.open() as budget:
        files = {}
        for name, expected in sorted(pin["files"].items()):
            target = confine(output / "source", name)
            if target.exists():
                value = raw(target, budget=budget)
            else:
                url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{urllib.parse.quote(name)}"
                value = downloader(url, min(expected["bytes"] + 1, 1024**2), budget)
                verify_blob(value, expected)
                budget.charge(write_bytes=len(value), retained_bytes=len(value))
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(value)
                budget.durable()
            files[name] = dict(path=str(target), sha256=verify_blob(value, expected), bytes=len(value))
        license_text = raw(output / "source/LICENSE", budget=budget).decode()
        if "MIT License" not in license_text or "Permission is hereby granted" not in license_text:
            raise ValueError("official MIT notice missing")
        result = dict(schema="ncm_structured_conceptarc_cache_v1", fixture=False,
                      pin=reference(pin_path, budget), files=files,
                      license_notice=str(output / "source/LICENSE"), public_pretraining_overlap_unknown=True)
        manifest = write(output / "manifest.json", result, budget=budget)
        budget.durable()
        return manifest


def load_tasks(ref, budget):
    from .runtime import checked

    cache = checked(ref, budget)
    if cache.get("schema") != "ncm_structured_conceptarc_cache_v1" or cache.get("fixture") is not False:
        raise ValueError("real pinned official ConceptARC cache required; no fixture substitution")
    directory = Path(ref["manifest"]).resolve().parent
    expected_owner_identity = canonical([cache["pin"], str(directory)])
    receipts = list((directory / "ledgers/acquire").glob("attempt-*.json"))
    if not 1 <= len(receipts) <= 2:
        raise ValueError("bounded closed ConceptARC acquisition ownership required")
    closed = [read(p, budget) for p in receipts]
    owners = [v for v in closed if v.get("status") == "completed" and v.get("identity") == expected_owner_identity]
    if not owners:
        raise ValueError("ConceptARC acquisition has no matching completed owner")
    for owner in owners:
        checked(owner["source"], budget)
    pin = checked(cache["pin"], budget)
    validate_pin(pin)
    if set(cache["files"]) != set(pin["files"]):
        raise ValueError("cached source inventory differs")
    tasks = {}
    for name, item in cache["files"].items():
        source = raw(item["path"], budget=budget)
        if hashlib.sha256(source).hexdigest() != item["sha256"]:
            raise ValueError("cached ConceptARC source changed")
        verify_blob(source, pin["files"][name])
        if name.endswith(".json"):
            tasks[name] = json.loads(source)
    return tasks, pin["revision"]
