"""Finite paired training-order/rounding replications of a completed coverage study."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.coverage_data import audit_draws
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, digest, implementation_hash, read, reference

MODULE = "ncm_lab.block8.coverage_seed_study"
SCHEMA = "block8_coverage_seed_program_v1"
CHILD = "block8_coverage_seed_child_v1"
SEEDS = ((20261207, 1730), (20261208, 1731))
META_BYTES = 256 * 1024**2
LOG_BYTES = 64 * 1024**2
PREP_BYTES = 32 * 1024**2
MAX_CONTROLLERS = 8


@dataclass(frozen=True)
class Policy(coverage.Policy):
    seed: int = 20261207
    data_seed: int = 20261206
    rounding_seed: int = 1730

    @property
    def bootstrap_seed(self):
        return self.data_seed

    def optimization(self):
        return replace(super().optimization(), optimizer_seed=self.rounding_seed)


def utc():
    return datetime.now(timezone.utc).isoformat()


def seal(path, value):
    coverage.seal(path, value)


def parent_inputs(parent):
    path, plan, policy = coverage.load_plan(parent)
    state = runtime.small_json(path.parent / "status.json")
    comparison = coverage.result(path.parent, "compare", plan)
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    fixture = bool(settings["model"].get("fixture"))
    if (state.get("status") != "completed" or not comparison
            or any(not coverage.result(path.parent, job, plan) for job in coverage.JOBS)):
        raise ValueError("completed full coverage study required before seed replication")
    if not fixture and (state.get("completed") != list(coverage.JOBS)
            or not comparison["promising_for_seed_replication"] or policy != coverage.Policy()):
        raise ValueError("registered successful real coverage comparison required")
    return path, plan, policy, fixture


def seed_policy(original, seed, rounding):
    if (seed, rounding) not in SEEDS:
        raise ValueError("only the two preregistered seed pairs are allowed")
    return Policy(**(asdict(original) | dict(seed=seed, data_seed=original.seed, rounding_seed=rounding)))


def shuffled_draws(parent, policy):
    order = list(range(policy.steps))
    random.Random(policy.seed).shuffle(order)
    draws = {arm: [deepcopy(parent["draws"][arm][i]) for i in order] for arm in coverage.ARMS}
    data = read(runtime.checked(parent["corpus"]))
    audit = audit_draws(data, draws, policy)
    if audit != parent["draw_audit"]:
        raise ValueError("replication changed complete label/EOS/view/position exposure")
    return draws, audit, order


def aggregate_limits():
    base = coverage.limits()
    return dict(children=2, max_controller_invocations=MAX_CONTROLLERS,
        work=2 * base["aggregate_calls"], source_positions=2 * base["aggregate_source_positions"],
        answer_positions=2 * base["aggregate_answer_canvas"], canvas_positions=2 * base["aggregate_answer_canvas"],
        child_storage_bytes=2 * base["aggregate_storage"], child_write_bytes=2 * base["aggregate_writes"],
        controller_metadata_bytes=META_BYTES, controller_log_bytes=LOG_BYTES)


def child_core(parent_path, parent, policy, spec_ref, executor):
    core = deepcopy({k: v for k, v in parent.items() if k not in ("schema", "identity", "resolved_config")})
    draws, audit, order = shuffled_draws(parent, policy)
    core.update(policy=asdict(policy), draws=draws, draw_audit=audit, initial_executor=executor,
        origin="software_fixture" if parent["origin"] == "software_fixture" else "controlled_coverage_seed_replication",
        replication=dict(specification=spec_ref, parent=reference(parent_path),
            parent_completion=reference(parent_path.parent / "results-compare.json"),
            data_seed=policy.data_seed, order_seed=policy.seed, rounding_seed=policy.rounding_seed,
            bootstrap_seed=policy.bootstrap_seed, permutation=order,
            source_draw_bank_sha256=canonical_hash(parent["draws"]),
            scope="Conditional on fixed corpus/draw-bank/initialization; previously observed frozen replication test"))
    core["design"].update(selection="Fixed endpoint; no seed or development-checkpoint selection",
        primary="Expanded minus replay on the already observed frozen replication test",
        uncertainty="Report each seed pair and mean/range; repeated conversations are not independent new cases")
    return core


def writer(root, kind, attempt):
    maximum = META_BYTES if kind == "metadata" else LOG_BYTES
    return runtime.KernelWrites(dict(ledger=str(Path(root) / "ledgers" / ("controller-" + kind + ".json")),
        max_run_bytes=maximum, max_phase_bytes=maximum), attempt)


def save_metadata(root, path, value, attempt):
    size = len(json.dumps(value, indent=2).encode()) + 4096
    runtime.logical_write(writer(root, "metadata", attempt), size)
    atomic_json(path, value)


def verified_executor(root, ref):
    value = read(runtime.checked(ref))
    directory = Path(value["source_root"]).resolve()
    if (value["schema"] != "block8_panel_executor_v1" or len(value["sha256"]) != 64
            or directory.name != value["sha256"]
            or not directory.is_relative_to(Path(root).resolve() / "executors")
            or Path(ref["manifest"]).resolve() != directory / "manifest.json"
            or not 1 <= len(value["files"]) <= 2000):
        raise ValueError("seed-program sealed source identity changed")
    size = 0
    for name, expected in value["files"].items():
        source = (directory / name).resolve()
        if not source.is_relative_to(directory):
            raise ValueError("seed-program source path escaped its snapshot")
        size += source.stat().st_size
        if size > 16 * 1024**2 or digest(source) != expected:
            raise ValueError("seed-program sealed source changed")
    package = directory / "ncm_lab"
    actual = {p.relative_to(package).as_posix() for p in package.rglob("*.py")}
    declared = sorted((name.removeprefix("ncm_lab/"), sha) for name, sha in value["files"].items()
                      if name.startswith("ncm_lab/") and name.endswith(".py"))
    if actual != {name for name, _ in declared} or canonical_hash(declared) != value["sha256"]:
        raise ValueError("seed-program sealed source footprint changed")
    return value


def process_identity():
    result = dict(pid=os.getpid(), observed_utc=utc())
    proc, boot = Path("/proc/self/stat"), Path("/proc/sys/kernel/random/boot_id")
    if proc.exists() and boot.exists():
        result.update(boot_id=boot.read_text().strip(), start_ticks=int(proc.read_text().rsplit(") ", 1)[1].split()[19]))
    return result


def make_plan(parent, output):
    output = Path(output).resolve()
    parent_path, parent_plan, original, fixture = parent_inputs(parent)
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, plan = load_program(output)
            if plan["parent"] != reference(parent_path):
                raise ValueError("existing seed program parent changed")
            return path
        runtime.logical_write(writer(output, "metadata", "preparation"), PREP_BYTES)
        executor = runtime.snapshot(output)
        spec = dict(schema=SCHEMA + "_specification", parent=reference(parent_path),
            parent_comparison=reference(parent_path.parent / "results-compare.json"),
            original_policy=asdict(original), seed_pairs=[list(pair) for pair in SEEDS],
            initial_executor=executor, limits=aggregate_limits(),
            origin="software_fixture" if fixture else "real_seed_replication")
        seal(output / "replication_spec.json", spec)
        spec_ref = reference(output / "replication_spec.json")
        children = []
        for seed, rounding in SEEDS:
            folder = output / ("seed-" + str(seed))
            policy = seed_policy(original, seed, rounding)
            core = child_core(parent_path, parent_plan, policy, spec_ref, executor)
            seal(folder / "resolved_config.json", dict(schema=CHILD + "_resolved", **core))
            plan = dict(schema=CHILD, **core, resolved_config=reference(folder / "resolved_config.json"))
            plan["identity"] = canonical_hash(plan)
            seal(folder / "plan.json", plan)
            children.append(reference(folder / "plan.json"))
        core = dict(specification=spec_ref, parent=reference(parent_path), children=children,
            initial_executor=executor, limits=aggregate_limits(), model_work_started=False)
        seal(output / "resolved_config.json", dict(schema=SCHEMA + "_resolved", **core))
        program = dict(schema=SCHEMA, **core, resolved_config=reference(output / "resolved_config.json"))
        program["identity"] = canonical_hash(program)
        seal(output / "plan.json", program)
        if runtime.tree_bytes(output) > PREP_BYTES:
            raise BudgetStop("finite seed-program preparation storage allowance exhausted")
        return output / "plan.json"


def load_child(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != CHILD or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed seed child plan changed")
    spec_ref = plan["replication"]["specification"]
    spec = read(runtime.checked(spec_ref))
    parent_path, parent, original, fixture = parent_inputs(Path(runtime.checked(spec["parent"])).parent)
    policy = Policy(**plan["policy"])
    expected = seed_policy(original, policy.seed, policy.rounding_seed)
    if policy != expected or spec["seed_pairs"] != [list(pair) for pair in SEEDS]:
        raise ValueError("replication data/order/rounding/optimization policy changed")
    if (spec["schema"] != SCHEMA + "_specification" or spec["original_policy"] != asdict(original)
            or spec["limits"] != aggregate_limits()
            or spec["parent_comparison"] != reference(parent_path.parent / "results-compare.json")
            or spec["origin"] != ("software_fixture" if fixture else "real_seed_replication")):
        raise ValueError("replication parent/completion/aggregate contract changed")
    core = child_core(parent_path, parent, expected, spec_ref, spec["initial_executor"])
    resolved = dict(schema=CHILD + "_resolved", **core)
    if (read(runtime.checked(plan["resolved_config"])) != resolved
            or raw != dict(schema=CHILD, **core, resolved_config=plan["resolved_config"])):
        raise ValueError("seed child exposure/source/resolved settings changed")
    runtime.checked(plan["initial_executor"])
    return path, plan, policy


def load_program(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed seed program changed")
    core = {k: v for k, v in raw.items() if k not in ("schema", "resolved_config")}
    if read(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA + "_resolved", **core):
        raise ValueError("seed program resolved settings changed")
    spec = read(runtime.checked(plan["specification"]))
    if (plan["limits"] != aggregate_limits() or len(plan["children"]) != 2
            or plan["parent"] != spec["parent"] or plan["initial_executor"] != spec["initial_executor"]
            or plan["model_work_started"] is not False):
        raise ValueError("finite seed program child/source/budget contract changed")
    for ref, (seed, rounding) in zip(plan["children"], SEEDS, strict=True):
        child_path, child, policy = load_child(Path(runtime.checked(ref)).parent)
        if (reference(child_path) != ref or child["replication"]["specification"] != plan["specification"]
                or (policy.seed, policy.rounding_seed) != (seed, rounding)
                or child_path.parent != path.parent / ("seed-" + str(seed))):
            raise ValueError("ordered seed children changed")
    return path, plan


def aggregate_state(root, plan):
    totals = dict(work=0, source_positions=0, answer_positions=0, canvas_positions=0,
        child_write_bytes=0, child_storage_bytes=0)
    for ref in plan["children"]:
        folder = Path(ref["manifest"]).parent
        paths = list((folder / "ledgers" / "all").glob("*.json"))
        if len(paths) > 1:
            raise ValueError("one aggregate work ledger per seed child required")
        if paths:
            charges = read(paths[0])["charges"]
            for key, name in (("work", "steps"), ("source_positions", "source_tokens"),
                              ("answer_positions", "answer_positions"), ("canvas_positions", "canvas_positions")):
                totals[key] += charges[name]
        writes = folder / "ledgers" / "all-writes.json"
        if writes.exists():
            state = read(writes)
            totals["child_write_bytes"] += state["written_bytes"] + sum(r["bytes"] for r in state["reservations"].values())
        totals["child_storage_bytes"] += runtime.tree_bytes(folder)
    if any(value > plan["limits"][key] for key, value in totals.items()):
        raise BudgetStop("finite enclosing seed-program aggregate allowance exhausted")
    return totals


class ControllerLog:
    def __init__(self, root, attempt, target):
        self.root, self.attempt, self.target = root, attempt, target
        self.stream = (root / "controller.log").open("a", encoding="utf-8")

    def write(self, text):
        runtime.logical_write(writer(self.root, "log", self.attempt), len(text.encode()))
        self.stream.write(text)
        self.stream.flush()
        self.target.write(text)
        self.target.flush()
        return len(text)

    def flush(self):
        self.stream.flush()

    def close(self):
        self.stream.close()


def summarize(root, plan):
    source = read(runtime.checked(plan["parent"]))
    entries = [dict(order_seed=source["policy"]["seed"], rounding_seed=1729,
        comparison=reference(Path(plan["parent"]["manifest"]).parent / "results-compare.json"))]
    for ref in plan["children"]:
        folder = Path(ref["manifest"]).parent
        _, child, policy = load_child(folder)
        if runtime.small_json(folder / "status.json")["status"] != "completed":
            raise ValueError("both complete fixed seed studies required before summary")
        entries.append(dict(order_seed=policy.seed, rounding_seed=policy.rounding_seed,
            comparison=reference(folder / "results-compare.json")))
    comparisons = [read(runtime.checked(item["comparison"]))["result"] for item in entries]
    effects = [item["primary_expanded_minus_replay_confirmation"]["difference"] for item in comparisons]
    retention = [item["short_retention_from_initial"]["expanded"]["interval"][0] >= -.05 for item in comparisons]
    return dict(seed_pairs=entries, effects=effects, mean_effect=sum(effects) / len(effects),
        minimum_effect=min(effects), maximum_effect=max(effects),
        repeatability_gate=all(value > 0 for value in effects[1:]) and sum(effects) / len(effects) >= .05 and all(retention),
        pooled_conversation_sample=False, seed_confidence_interval=None, automatic_winner=None,
        aggregate=aggregate_state(root, plan),
        scope="Three seed pairs conditional on one initialization/corpus/draw bank; former confirmation is an observed frozen replication test")


def execute(output, *, supervisor=None):
    root = Path(output).resolve()
    with runtime.kernel_lock(root / "writer.lock"):
        path, plan = load_program(root)
        executor = verified_executor(root, plan["initial_executor"])
        if implementation_hash() != executor["sha256"]:
            raise ValueError("use the sealed seed-program executor to resume")
        ledger_path = root / "controller-invocations.json"
        ledger = runtime.small_json(ledger_path) if ledger_path.exists() else dict(plan=reference(path), invocations=[])
        if ledger["plan"] != reference(path) or len(ledger["invocations"]) > MAX_CONTROLLERS:
            raise ValueError("seed controller invocation ledger changed")
        if (root / "status.json").exists():
            saved = runtime.small_json(root / "status.json")
            if saved["status"] == "completed":
                result = runtime.small_json(root / "results.json")
                if result["plan"] != reference(path) or canonical_hash(result["result"]) != result["sha256"]:
                    raise ValueError("completed seed summary changed")
                for item in result["result"]["seed_pairs"]:
                    runtime.checked(item["comparison"])
                return saved
        owner = process_identity()
        for item in ledger["invocations"]:
            if item["status"] == "running":
                item.update(status="interrupted_parent_observed", observed_utc=utc())
        state = dict(status="running", plan=reference(path), completed=[], model_work_started=True, owner=owner)
        for child_ref in plan["children"]:
            folder = Path(child_ref["manifest"]).parent
            status = runtime.small_json(folder / "status.json") if (folder / "status.json").exists() else {}
            if status.get("status") == "completed":
                state["completed"].append(folder.name)
                continue
            if len(ledger["invocations"]) >= MAX_CONTROLLERS:
                raise BudgetStop("finite enclosing controller invocation allowance exhausted")
            aggregate_state(root, plan)
            attempt = uuid.uuid4().hex
            ledger["invocations"].append(dict(id=attempt, child=child_ref, started_utc=utc(), owner=owner, status="running"))
            save_metadata(root, ledger_path, ledger, attempt)
            state.update(stage=folder.name, child=str(folder), aggregate=aggregate_state(root, plan))
            save_metadata(root, root / "status.json", state, attempt)
            log = ControllerLog(root, attempt, sys.stdout)
            try:
                with redirect_stdout(log):
                    child_status = (supervisor or runtime.supervise)(folder, loader=load_child,
                        jobs=coverage.JOBS, worker_module=MODULE)
                ledger["invocations"][-1].update(status=child_status["status"], finished_utc=utc())
                save_metadata(root, ledger_path, ledger, attempt)
                if child_status["status"] != "completed":
                    state.update(status=child_status["status"], error="preserved seed child failed; resume uses its saved stage/checkpoint")
                    save_metadata(root, root / "status.json", state, attempt)
                    return state
                state["completed"].append(folder.name)
                aggregate_state(root, plan)
            except BaseException as exc:
                ledger["invocations"][-1].update(status="interrupted", finished_utc=utc(), error=str(exc)[:2048])
                save_metadata(root, ledger_path, ledger, attempt)
                state.update(status="budget_stopped" if isinstance(exc, BudgetStop) else "failed", error=f"{type(exc).__name__}: {exc}"[:4096])
                save_metadata(root, root / "status.json", state, attempt)
                raise
            finally:
                log.close()
        attempt = "summary"
        result = summarize(root, plan)
        save_metadata(root, root / "results.json", dict(plan=reference(path), result=result, sha256=canonical_hash(result)), attempt)
        state.update(status="completed", aggregate=result["aggregate"], automatic_winner=None)
        save_metadata(root, root / "status.json", state, attempt)
        return state


def monitor(output, max_polls=100000, report_every=50):
    from ncm_lab.monitoring.step_progress import format_step
    if type(report_every) is not int or not 1 <= report_every <= 1000:
        raise ValueError("finite positive step-report interval required")
    if type(max_polls) is not int or not 1 <= max_polls <= 100000:
        raise ValueError("finite monitor poll allowance required")
    root = Path(output).resolve()
    plan_path, plan = load_program(root)
    plan_ref = reference(plan_path)
    allowed = {str(Path(ref["manifest"]).parent) for ref in plan["children"]}
    marker, used, printed, buckets = None, 0, 0, {}

    def small(path):
        nonlocal used
        if not path.exists():
            return {}
        used += path.stat().st_size
        if used > 1024**3:
            raise BudgetStop("finite seed monitor read allowance exhausted")
        return runtime.small_json(path)

    def emit(text):
        nonlocal printed
        printed += len(text.encode())
        if printed > 16 * 1024**2:
            raise BudgetStop("finite seed monitor output allowance exhausted")
        print(text, flush=True)

    targets = {str(Path(ref["manifest"]).parent): small(runtime.checked(ref))["policy"]["steps"]
               for ref in plan["children"]}
    for _ in range(max_polls):
        state = small(root / "status.json") or dict(status="planned")
        if "plan" in state and state["plan"] != plan_ref:
            raise ValueError("seed monitor program identity changed")
        current = {key: state[key] for key in ("status", "stage", "error") if key in state}
        if "child" in state:
            if state["child"] not in allowed:
                raise ValueError("seed monitor child changed")
            folder = Path(state["child"])
            child = small(folder / "status.json")
            stage = child.get("stage")
            progress = small(folder / f"progress-{stage}.json")
            current.update(child_status=child.get("status"), child_stage=stage)
            event = progress.get("event")
            if event != "optimizer_step":
                current.update({key: progress[key] for key in ("event", "step", "summary") if key in progress})
            step = progress.get("step", 0)
            key = (folder.name, stage, progress.get("attempt"))
            if stage in coverage.ARMS and step // report_every > buckets.get(key, 0):
                path = folder / "attempts" / stage / progress["attempt"] / "metrics.jsonl"
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 65536))
                    tail = stream.read()
                used += len(tail)
                lines = tail.splitlines(keepends=True)
                if lines and not lines[-1].endswith(b"\n"):
                    lines.pop()
                if lines:
                    metric = json.loads(lines[-1])
                    buckets[key] = metric["step"] // report_every
                    target = targets[str(folder)]
                    emit(format_step(folder.name + ":" + stage, metric, target, attempt=progress["attempt"]))
        if canonical_hash(current) != marker:
            marker = canonical_hash(current)
            emit(json.dumps(current))
        if state["status"] in ("completed", "failed", "budget_stopped"):
            return state
        time.sleep(5)
    raise BudgetStop("finite seed monitor poll allowance exhausted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--report-every", type=int, default=50)
    parser.add_argument("--worker", choices=coverage.JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.resume or args.output
    if output is None or (args.resume and args.output):
        parser.error("one --output or --resume directory is required")
    if args.resume and output.name == "plan.json":
        output = output.parent
    try:
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return coverage.execute_job(output, args.worker, loader=load_child)
        if args.monitor:
            state = monitor(output, report_every=args.report_every)
            return 0 if state["status"] == "completed" else 2
        existing = Path(output) / "plan.json"
        if args.execute and existing.exists():
            raw = runtime.small_json(existing)
            if raw["schema"] != SCHEMA or canonical_hash({k: v for k, v in raw.items() if k != "identity"}) != raw["identity"]:
                raise ValueError("sealed seed program changed before dispatch")
            source = verified_executor(Path(output), raw["initial_executor"])
            if args.parent and raw["parent"] != reference(Path(args.parent).resolve() / "plan.json"):
                raise ValueError("existing seed program parent changed")
            if implementation_hash() != source["sha256"]:
                env = dict(os.environ, PYTHONPATH=source["source_root"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                os.execve(sys.executable, [sys.executable, "-u", "-m", MODULE, "--output", str(Path(output).resolve()), "--execute"], env)
        if args.parent:
            make_plan(args.parent, output)
        _, plan = load_program(output)
        if not args.execute:
            print(json.dumps(dict(status="planned", model_work_started=False, children=plan["children"])))
            return 0
        state = execute(output)
        print(json.dumps(state), flush=True)
        return 0 if state["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
