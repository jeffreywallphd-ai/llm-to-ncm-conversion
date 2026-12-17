"""Independent, bounded Linux memory guard for one owned user-service experiment.

Run outside the worker's cgroup. Bind the worker to this service with BindsTo so
an observer failure cannot leave an unguarded worker. CUDA allocations need their
own allocator ceiling: cgroup accounting alone misses some unified GPU memory.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from ncm_lab.runtime.host_memory import parse_meminfo

GIB = 1024**3


@dataclass(frozen=True)
class Thresholds:
    available_floor_bytes: int = 12 * GIB
    emergency_floor_bytes: int = 8 * GIB
    warning_floor_bytes: int = 16 * GIB
    consecutive_low_samples: int = 2

    def __post_init__(self):
        if not (0 < self.emergency_floor_bytes < self.available_floor_bytes < self.warning_floor_bytes
                and 1 <= self.consecutive_low_samples <= 3):
            raise ValueError("ordered positive memory thresholds and bounded debounce required")


def memory_decision(available, low_samples, thresholds):
    if type(available) is not int or available < 0:
        raise ValueError("valid host MemAvailable required; swap and cache are not extra capacity")
    low_samples = low_samples + 1 if available < thresholds.available_floor_bytes else 0
    stop = available < thresholds.emergency_floor_bytes or low_samples >= thresholds.consecutive_low_samples
    action = "stop" if stop else "warning" if available < thresholds.warning_floor_bytes else "healthy"
    return action, low_samples


def available_memory():
    with open("/proc/meminfo", encoding="utf-8") as stream:
        text = stream.read(65537)
    if len(text) > 65536:
        raise ValueError("bounded memory snapshot exceeded")
    value = parse_meminfo(text)["values"].get("host_available_bytes")
    if value is None:
        raise ValueError("host MemAvailable missing or invalid")
    return value


class UserService:
    def __init__(self, name):
        if not re.fullmatch(r"ncm-[A-Za-z0-9_.-]{1,160}\.service", name):
            raise ValueError("an explicit owned ncm user-service name is required")
        self.name = name
        self.group = None

    def status(self):
        result = subprocess.run(["systemctl", "--user", "show", self.name, "--no-pager",
            "--property=LoadState,ActiveState,SubState,Result,MainPID,ControlGroup,MemoryCurrent,MemoryPeak"],
            capture_output=True, text=True, timeout=5)
        if len(result.stdout.encode()) > 16384 or result.returncode:
            raise RuntimeError("bounded user-service status failed: " + result.stderr[:512])
        status = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        group = status.get("ControlGroup")
        if group:
            if (not group.startswith("/user.slice/") or "/user-" + str(os.getuid()) + ".slice/" not in group
                    or not group.endswith("/" + self.name) or ".." in group.split("/")):
                raise ValueError("user service cgroup ownership differs")
            self.group = group
        return status

    @staticmethod
    def running(status):
        return status.get("ActiveState") in {"active", "activating", "deactivating"}

    def signal(self, name):
        if name not in {"SIGTERM", "SIGKILL"}:
            raise ValueError("bounded termination signals only")
        if self.group is None:
            self.status()
        if self.group is None:
            return  # Target has not started; BindsTo prevents starting without its guard.
        try:
            text = (Path("/sys/fs/cgroup") / self.group.lstrip("/") / "cgroup.procs").read_text()
        except FileNotFoundError:
            return
        if len(text) > 16384 or len(text.split()) > 512:
            raise ValueError("bounded guarded cgroup process roster exceeded")
        for raw in text.split():
            pid = int(raw)
            try:
                descriptor = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                proc = Path(f"/proc/{pid}")
                if proc.stat().st_uid != os.getuid():
                    raise ValueError("guard refuses a process owned by another user")
                if "0::" + self.group not in (proc / "cgroup").read_text().splitlines():
                    raise ValueError("guard refuses a process outside its bound cgroup")
                signal.pidfd_send_signal(descriptor, getattr(signal, name))
            except (FileNotFoundError, ProcessLookupError):
                pass
            finally:
                os.close(descriptor)


def atomic(path, value, limit=65536):
    data = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > limit:
        raise ValueError("guard metadata limit exceeded")
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    return len(data)


def run_guard(policy, folder, *, sample=available_memory, unit=None, pause=time.sleep):
    """Fail closed on low RAM, invalid observations, or exhausted finite work.

    Injected sample/unit functions are for software tests; the CLI always uses
    the actual kernel memory snapshot and an owned systemd user service.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    unit = unit or UserService(policy["unit"])
    thresholds = Thresholds(**policy["thresholds"])
    caps = policy["caps"]
    if not (1 <= caps["polls"] <= 2_000_000 and 1 <= caps["startup_polls"] <= 120
            and 0.05 <= policy["poll_seconds"] <= 2 and caps["metadata_write_bytes"] >= 65536):
        raise ValueError("finite guard work/write limits required")
    reservation = folder / "reserved.json"
    with reservation.open("x") as stream:
        json.dump(dict(policy=policy, started=time.time(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), stream)
    used = reservation.stat().st_size
    armed = False
    terminated = False
    last_state = {}
    low = 0
    polls = 0
    outcome = dict(status="failed", reason="guard_unexpected_exit", unit=policy["unit"])

    def save(name, value):
        nonlocal used
        used += len(json.dumps(value).encode()) + 1024
        if used + 8192 > caps["metadata_write_bytes"]:
            raise RuntimeError("finite guard metadata allowance exhausted")
        atomic(folder / name, value)

    def terminate():
        nonlocal terminated
        unit.signal("SIGTERM")
        pause(3)
        unit.signal("SIGKILL")
        terminated = True

    try:
        save("ready.json", dict(status="ready", unit=policy["unit"], time=time.time(), thresholds=policy["thresholds"]))
        for polls in range(1, caps["polls"] + 1):
            value = sample()
            action, low = memory_decision(value, low, thresholds)
            if action == "stop":
                outcome = dict(status="terminated", reason="host_memory_floor", available_bytes=value,
                    consecutive_low_samples=low, unit=policy["unit"], unit_status=last_state, time=time.time())
                save("trigger.json", outcome)
                terminate()
                return outcome
            state = unit.status()
            last_state = state
            alive = unit.running(state)
            armed |= alive
            if armed and not alive:
                outcome = dict(status="completed", reason="worker_stopped", unit=policy["unit"], unit_status=state)
                return outcome
            if not armed and polls >= caps["startup_polls"]:
                raise RuntimeError("guarded worker did not start within finite startup observations")
            if polls == 1 or polls % 60 == 0:
                save("latest.json", dict(status="guarding" if armed else "awaiting_worker", polls=polls,
                    available_bytes=value, action=action, unit_status=state, time=time.time()))
            pause(policy["poll_seconds"])
        raise RuntimeError("finite guard observations exhausted; worker may not run unguarded")
    except BaseException as error:
        outcome = dict(status="failed", reason=f"{type(error).__name__}: {error}", unit=policy["unit"])
        raise
    finally:
        # The worker's BindsTo dependency supplies a second stop path if this
        # service itself is killed before it can perform cleanup.
        try:
            if not terminated and outcome["status"] != "completed":
                terminate()
        finally:
            atomic(folder / "completed.json", dict(outcome, polls=polls,
                   metadata_bytes_reserved=used + 8192, stopped=time.time()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.policy.is_symlink() or args.policy.stat().st_size > 65536:
        raise ValueError("bounded regular guard policy required")
    policy = json.loads(args.policy.read_text())
    outcome = run_guard(policy, args.policy.parent / "guard")
    print(json.dumps(outcome), flush=True)
    return 0 if outcome["status"] == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
