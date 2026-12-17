#!/usr/bin/env python3
"""Prospectively budgeted adoption checks. Run actual checks only after GPU work is idle."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ncm_lab.block8.structured_eval.runtime import (  # noqa: E402 - local checkout entry point
    admit_cpu, read, reference, source_identity, write,
)

CAPS = dict(attempts_per_component=2, aggregate_attempts=6, aggregate_seconds=24000,
            aggregate_retained_bytes=20*1024**3, attempt_retained_bytes=8*1024**3,
            attempt_files=200000, log_bytes=2*1024**2, virtual_bytes=16*1024**3,
            full_pytest_seconds=10800, ruff_seconds=120, tensor_integration_seconds=600)


def storage(directory):
    count = total = 0
    for path in directory.rglob("*"):
        if not (path.is_file() or path.is_symlink()):
            continue
        try:
            size = path.lstat().st_size
        except FileNotFoundError:
            # Children atomically rename/remove temporary files during a scan.
            # Only disappearance is benign; permission/I/O errors still fail.
            continue
        count += 1
        total += size
    return count, total


def driver_matches(policy, output):
    actual = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if policy["driver_sha256"] == actual:
        return True
    correction = output / "driver-correction.json"
    if not correction.exists():
        return False
    revision = read(correction)
    # An explicit operational correction retains the original policy, attempts
    # and historical consumption. It cannot authorize a changed model source.
    return (revision.get("schema") == "ncm_validation_driver_correction_v1"
            and revision.get("policy") == reference(output / "policy.json")
            and revision.get("replacement_sha256") == actual
            and revision.get("previous_driver", {}).get("sha256") == policy["driver_sha256"]
            and reference(revision["previous_driver"]["manifest"]) == revision["previous_driver"]
            and bool(revision.get("reason")))


def spent_seconds(value):
    # An interrupted child can have consumed its entire reservation before its
    # last receipt update. Do not buy a free retry from an absent final duration.
    return (CAPS[value["kind"]+"_seconds"] if value["status"] == "running"
            else value.get("elapsed_seconds", 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("full_pytest", "ruff", "tensor_integration"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-phase", type=Path,
        default=ROOT / "runs/block8_structured_eval/validation-20261210")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status="planned", component=args.component, caps=CAPS, model_work=False)))
        return 0
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = source_identity()
        policy_path = output / "policy.json"
        if policy_path.exists():
            policy = read(policy_path)
            if (policy["source"] != source or policy["caps"] != CAPS
                    or not driver_matches(policy, output)):
                raise ValueError("validation source/policy changed; preserve this phase")
        else:
            prior = sorted(args.prior_phase.glob("attempt-*.json"))
            if not prior:
                raise ValueError("prior lightweight validation receipts must be carried, not reset")
            policy = dict(source=source, caps=CAPS, prior_receipts=[reference(p) for p in prior],
                          driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          prior_used_seconds=sum(read(p).get("elapsed_seconds", 0) for p in prior),
                          older_phase_carry=reference(args.prior_phase / "prior-carry.json"))
            write(policy_path, policy)
        old = []
        for receipt_path in sorted(output.glob("attempt-*/receipt.json")):
            previous = read(receipt_path)
            count, actual = storage(receipt_path.parent)
            if count > CAPS["attempt_files"]:
                raise RuntimeError("prior validation file allowance exhausted")
            previous["retained_bytes"] = max(previous.get("retained_bytes", 0), actual)
            old.append(previous)
        for previous in old:
            if previous.get("status") == "running" and previous.get("child_pid"):
                status = Path("/proc") / str(previous["child_pid"]) / "stat"
                if status.exists() and status.read_text().split()[21] == previous.get("child_start_ticks"):
                    raise RuntimeError("previous validation child is still live; do not duplicate it")
        kind = args.component
        maximum = CAPS[kind+"_seconds"]
        if (len(old) >= CAPS["aggregate_attempts"]
                or sum(v["kind"] == kind for v in old) >= CAPS["attempts_per_component"]
                or sum(spent_seconds(v) for v in old)+maximum > CAPS["aggregate_seconds"]
                or sum(v["retained_bytes"] for v in old) >= CAPS["aggregate_retained_bytes"]):
            raise RuntimeError("finite adoption validation allowance exhausted")
        attempt = output / f"attempt-{len(old)+1:02d}-{kind}"
        attempt.mkdir()
        command = ([sys.executable, "-m", "pytest"] if kind == "full_pytest" else
                   [str(Path(sys.executable).parent / "ruff"), "check", "."] if kind == "ruff" else
                   [sys.executable, "-m", "pytest", "tests/block8/test_structured_eval_tensors.py", "-q"])
        value = dict(schema="ncm_structured_validation_component_v1", kind=kind, status="running",
                     source=source, command=command, policy=reference(policy_path), exit_code=None,
                     actual_tensor_tests_executed=False, prior_attempts=len(old),
                     driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        receipt = attempt / "receipt.json"
        write(receipt, value)
        started, retained, child = time.monotonic(), 0, None
        stream_path = attempt / "stdout.txt"
        try:
            value["cpu_admission"] = admit_cpu(required_bytes=6*1024**3, reserve_bytes=4*1024**3)
            temporary = attempt / "tmp"
            temporary.mkdir()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", PYTHONPATH=str(ROOT / "src"),
                TMPDIR=str(temporary), NCM_STRUCTURED_TENSOR_TESTS="1" if kind == "tensor_integration" else "0")
            config = read(ROOT / "configs/evaluation/block8_structured_next.json")
            env["NCM_REPO_ROOT"] = config["asset_root"]

            def restrict():
                resource.setrlimit(resource.RLIMIT_AS, (CAPS["virtual_bytes"],)*2)
                resource.setrlimit(resource.RLIMIT_CPU, (maximum,)*2)
                resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024**2,)*2)
                if kind == "ruff":
                    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

            with stream_path.open("wb") as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, preexec_fn=restrict)
                value.update(child_pid=child.pid,
                             child_start_ticks=(Path("/proc")/str(child.pid)/"stat").read_text().split()[21])
                write(receipt, value, immutable=False)
                scan_at = 0.0
                while child.poll() is None:
                    elapsed = time.monotonic()-started
                    if elapsed > maximum or stream_path.stat().st_size > CAPS["log_bytes"]:
                        raise RuntimeError("validation wall/log allowance exhausted")
                    if elapsed >= scan_at:
                        count, retained = storage(attempt)
                        if (count > CAPS["attempt_files"] or retained > CAPS["attempt_retained_bytes"]
                                or retained+sum(v.get("retained_bytes", 0) for v in old) > CAPS["aggregate_retained_bytes"]):
                            raise RuntimeError("validation retained storage/file allowance exhausted")
                        scan_at = elapsed+5
                    time.sleep(.2)
            value.update(exit_code=child.returncode,
                         status="completed" if child.returncode == 0 else "failed")
        except BaseException as exc:
            value.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        text = stream_path.read_text(errors="replace") if stream_path.exists() else ""
        count, retained = storage(attempt)
        if (count > CAPS["attempt_files"] or retained > CAPS["attempt_retained_bytes"]
                or retained+sum(v.get("retained_bytes", 0) for v in old) > CAPS["aggregate_retained_bytes"]):
            value.update(status="failed", error="final validation storage cap exceeded")
        if kind == "tensor_integration":
            matches = re.findall(r"\b(\d+) passed\b", text)
            value["actual_tensor_tests_executed"] = (value["exit_code"] == 0 and bool(matches)
                and int(matches[-1]) > 0 and not re.search(r"\b\d+ skipped\b", text))
            if not value["actual_tensor_tests_executed"]:
                value["status"] = "failed"
        log_ref = write(attempt / "log.json", dict(stdout=text))
        value.update(log=log_ref, elapsed_seconds=time.monotonic()-started, retained_bytes=retained)
        write(receipt, value, immutable=False)
        print(json.dumps(dict(status=value["status"], receipt=reference(receipt))))
        return 0 if value["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
