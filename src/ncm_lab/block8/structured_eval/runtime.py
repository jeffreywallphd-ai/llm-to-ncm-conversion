"""Small immutable artifacts and persistent finite budgets; no tensor imports."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


class BudgetStop(RuntimeError):
    pass


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def raw(path, limit=16 * 1024**2, budget=None):
    path = Path(path)
    size = path.stat().st_size
    if not path.is_file() or size > limit:
        raise ValueError("bounded regular metadata file required: " + str(path))
    if budget:
        budget.charge(read_bytes=size, files=1)
    value = path.read_bytes()
    if len(value) != size:
        raise ValueError("metadata changed during read")
    return value


def read(path, budget=None):
    return json.loads(raw(path, budget=budget))


def reference(path, budget=None):
    path = Path(path).resolve()
    return dict(schema="native_reference_v1", manifest=str(path),
                sha256=hashlib.sha256(raw(path, budget=budget)).hexdigest())


def checked(ref, budget=None):
    if set(ref) != {"schema", "manifest", "sha256"} or ref["schema"] != "native_reference_v1":
        raise ValueError("explicit immutable native reference required")
    value = raw(ref["manifest"], budget=budget)
    if hashlib.sha256(value).hexdigest() != ref["sha256"]:
        raise ValueError("referenced metadata changed: " + ref["manifest"])
    return json.loads(value)


def write(path, value, *, immutable=True, budget=None, return_ref=True):
    path = Path(path)
    encoded = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if len(encoded) > 16 * 1024**2:
        raise BudgetStop("single metadata output cap")
    if path.exists() and immutable:
        if raw(path, budget=budget) != encoded:
            raise ValueError("immutable artifact differs: " + str(path))
        return reference(path, budget) if return_ref else None
    if budget:
        budget.charge(write_bytes=len(encoded), retained_bytes=len(encoded))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return reference(path, budget) if return_ref else None


def confine(root, name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("relative confined path required")
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()) or Path(name).is_absolute():
        raise ValueError("path escapes owned directory")
    return path


def admit_cpu(required_bytes=192 * 1024**2, reserve_bytes=256 * 1024**2):
    values = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line}
    available = values["MemAvailable"]
    if available < required_bytes + reserve_bytes:
        raise BudgetStop("CPU memory admission: requested allowance plus reserve unavailable")
    return dict(available_bytes=available, allowance_bytes=required_bytes, reserve_bytes=reserve_bytes)


def source_identity():
    directory = Path(__file__).resolve().parents[2]
    paths = sorted(directory.rglob("*.py"))
    if len(paths) > 1024 or sum(p.stat().st_size for p in paths) > 8 * 1024**2:
        raise BudgetStop("bounded scientific source inventory exhausted")
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class Phase:
    """Persist before work; interrupted/failed attempts consume the same enclosing caps.

    Ledger/receipt housekeeping reserves2MiB per attempt in addition to metered
    payload writes. Retained bytes conservatively count cumulative writes.
    """

    def __init__(self, root, kind, identity, limits, *, carry_receipts=()):
        self.root = Path(root).resolve() / "ledgers" / kind
        self.kind, self.identity, self.limits = kind, identity, limits
        self.carry_receipts = list(carry_receipts)
        if (len(self.carry_receipts) > 16
                or len({canonical(r) for r in self.carry_receipts}) != len(self.carry_receipts)):
            raise ValueError("bounded distinct replacement-phase receipts required")
        if set(limits) != {"attempts", "per_attempt", "aggregate", "wall_seconds", "stall_seconds"}:
            raise ValueError("complete finite phase limits required")
        if not 1 <= limits["attempts"] <= 16:
            raise ValueError("finite attempt cap required")
        if set(limits["per_attempt"]) != set(limits["aggregate"]):
            raise ValueError("per-attempt/enclosing dimensions differ")
        for key, cap in limits["per_attempt"].items():
            if type(cap) is not int or cap < 1 or cap > limits["aggregate"][key]:
                raise ValueError("positive finite budget required: " + key)
        if limits["wall_seconds"] is not None and not 1 <= limits["wall_seconds"] <= 3600:
            raise ValueError("bounded default wall limit required")
        if limits["wall_seconds"] is None and limits["stall_seconds"] != 14400:
            raise ValueError("full evaluation requires four-hour inactivity policy")
        self.used = {k: 0 for k in limits["per_attempt"]}
        self.start = self.progress = time.monotonic()

    def persist(self, *, final=False):
        self.record.update(used=self.used, elapsed_seconds=time.monotonic() - self.start)
        # Persist each reservation before work. Charge journal payload writes
        # without recursively journaling that charge; closing metadata uses the
        # separately reserved2MiB allowance, even after a work cap is exhausted.
        if not final:
            allowance = len(json.dumps(self.record, indent=2).encode()) + 256
            if (self.used["write_bytes"] + allowance > self.limits["per_attempt"]["write_bytes"]
                    or self.prior["write_bytes"] + self.used["write_bytes"] + allowance
                    > self.limits["aggregate"]["write_bytes"]):
                raise BudgetStop("persistent journal write budget exhausted")
            self.used["write_bytes"] += allowance
        write(self.path, self.record, immutable=False, return_ref=False)
        # Receipts/ledger bookkeeping cannot recursively meter its own journal.
        if self.path.stat().st_size > 32768:
            raise BudgetStop("attempt journal metadata cap")

    def check(self):
        now = time.monotonic()
        if self.limits["wall_seconds"] is not None and now - self.start > self.limits["wall_seconds"]:
            raise BudgetStop("phase wall budget exhausted")
        if now - self.progress > self.limits["stall_seconds"]:
            raise BudgetStop("four-hour durable-progress inactivity exhausted")

    def charge(self, **amounts):
        self.check()
        for key, amount in amounts.items():
            if key not in self.used or type(amount) is not int or amount < 0:
                raise ValueError("invalid budget dimension/amount: " + key)
            if self.used[key] + amount > self.limits["per_attempt"][key]:
                raise BudgetStop("per-attempt " + key + " exhausted")
            if self.prior[key] + self.used[key] + amount > self.limits["aggregate"][key]:
                raise BudgetStop("aggregate " + key + " exhausted")
        for key, amount in amounts.items():
            self.used[key] += amount
        self.persist()

    def durable(self):
        self.progress = time.monotonic()

    @contextmanager
    def open(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "writer.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("phase writer is live; resume after it closes") from exc
            policy = dict(kind=self.kind, identity=self.identity, limits=self.limits)
            if self.carry_receipts:
                policy["carry_receipts"] = self.carry_receipts
            write(self.root / "policy.json", policy)
            carried = [checked(ref) for ref in self.carry_receipts]
            if any(v.get("status") != "failed" or set(v.get("used", {})) != set(self.used)
                   or any(type(n) is not int or n < 0 for n in v["used"].values()) for v in carried):
                raise ValueError("failed prior attempts with complete usage required")
            old = carried + [read(p) for p in sorted(self.root.glob("attempt-*.json"))]
            if len(old) >= self.limits["attempts"]:
                raise BudgetStop("finite enclosing attempts exhausted")
            self.prior = {k: sum(v.get("used", {}).get(k, 0) for v in old) for k in self.used}
            self.path = self.root / f"attempt-{len(old) + 1:02d}.json"
            source_ref = write(self.root / f"source-{len(old)+1:02d}.json", source_identity())
            self.record = dict(status="running", started=utc(), source=source_ref,
                               prior_attempts=len(old), prior_used=self.prior, identity=self.identity)
            if self.carry_receipts:
                self.record["carry_receipts"] = self.carry_receipts
            self.persist()
            try:
                self.charge(write_bytes=2 * 1024**2, retained_bytes=2 * 1024**2)
                self.charge(read_bytes=8 * 1024**2, files=1024)
                yield self
            except BaseException as exc:
                self.record.update(status="failed", error=f"{type(exc).__name__}: {exc}", closed=utc())
                self.persist(final=True)
                raise
            else:
                self.record.update(status="completed", closed=utc())
                self.persist(final=True)


class WorkLease:
    """Persist CPU-work reservations in chunks before using them; never refund.

    This bounds interrupted solver work without fsyncing every recursion node.
    Unused final credits remain charged, so failures cannot buy free retries.
    """

    def __init__(self, budget):
        self.budget, self.credit, self.actual = budget, {}, {}

    def charge(self, **amounts):
        for key, amount in amounts.items():
            if key not in ("solver_nodes", "candidates"):
                self.budget.charge(**{key: amount})
                continue
            if type(amount) is not int or amount < 0:
                raise ValueError("nonnegative CPU work required")
            credit = self.credit.get(key, 0)
            if amount > credit:
                batch = 256 if key == "solver_nodes" else 32
                reserve = ((amount-credit+batch-1)//batch)*batch
                self.budget.charge(**{key: reserve})
                credit += reserve
            self.credit[key] = credit-amount
            self.actual[key] = self.actual.get(key, 0)+amount


class InferenceLease:
    """Reserve a whole case's finite worst-case work before its first traversal.

    No per-token fsync is needed; interrupted/early-EOS cases retain their full
    reservation. Actual observed calls/positions are reported independently.
    """

    def __init__(self, budget, prompt_tokens, cap, commit):
        count = cap//commit
        self.budget = budget
        self.remaining = dict(model_calls=count,
            source_positions=count*(prompt_tokens+(8 if commit == 8 else 0))+commit*count*(count-1)//2,
            answer_positions=cap, canvas_positions=cap if commit == 8 else 0)
        budget.charge(**self.remaining)

    def charge(self, source=0, answer=0, canvas=0, steps=0):
        self.budget.check()
        values = dict(source_positions=source, answer_positions=answer,
                      canvas_positions=canvas, model_calls=steps)
        if any(type(v) is not int or v < 0 or v > self.remaining[k] for k, v in values.items()):
            raise BudgetStop("actual inference exceeds its precharged case reservation")
        for k, v in values.items():
            self.remaining[k] -= v
