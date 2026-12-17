"""Overfit-gated, source-sealed offline versus refreshed on-policy hierarchy pilot."""

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid

from ncm_lab.block8.config import Training
from ncm_lab.block8.opd_data import open_data, make_views, collect, label
from ncm_lab.block8.opd_training import train
from ncm_lab.block8.pilot import PilotRun, snapshot_source, writer_lock, selected_executor, published_result
from ncm_lab.block8.runtime import checked
from ncm_lab.runtime.budget import Budget, Meter, BudgetStop
from ncm_lab.runtime.io import (
    read,
    reference,
    canonical_hash,
    implementation_hash,
    digest,
    write_json,
    atomic_json,
)
from ncm_lab.stage1.io import WriteMeter


@dataclass(frozen=True)
class OPDPolicy:
    steps: int = 500
    accumulation: int = 16
    refresh_steps: int = 25
    overfit_views: int = 32
    overfit_steps: int = 400
    overfit_accumulation: int = 4
    overfit_eval_interval: int = 25
    gate_token_accuracy: float = 0.95
    gate_exact_accuracy: float = 0.80
    gate_eos_accuracy: float = 0.90
    gate_slot_accuracy: float = 0.90
    gate_max_ce: float = 0.20
    gate_consecutive: int = 2
    learning_rate: float = 0.000002
    new_learning_rate: float = 0.00002
    overfit_learning_rate: float = 0.00001
    overfit_new_learning_rate: float = 0.0001
    warmup_steps: int = 50
    overfit_warmup_steps: int = 20
    validation_interval: int = 100
    short_eval_tokens: int = 256
    full_eval_tokens: int = 1024
    dev_examples: int = 64
    rollout_blocks: tuple = (1, 2, 4)
    curriculum_first: int = 100
    curriculum_second: int = 250
    seed: int = 17
    selection_seed: int = 20261130
    shard_bytes: int = 67108864
    max_attempts: int = 3
    max_stall_seconds: int = 14400

    def __post_init__(self):
        object.__setattr__(self, "rollout_blocks", tuple(self.rollout_blocks))
        floats = {k for k in asdict(self) if "accuracy" in k or "learning_rate" in k or k == "gate_max_ce"}
        for key, value in asdict(self).items():
            if key == "rollout_blocks":
                continue
            if key in floats:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("finite OPD policy required: " + key)
            elif type(value) is not int or value <= 0:
                raise ValueError("positive OPD allowance required: " + key)
        if (
            self.steps > 500
            or self.overfit_steps > 400
            or not 2 <= self.overfit_views <= 64
            or self.overfit_views % 2
            or self.accumulation % 4
            or self.accumulation > 16
            or self.overfit_accumulation > 16
            or self.steps % self.refresh_steps
            or self.validation_interval % self.refresh_steps
            or self.curriculum_first % self.refresh_steps
            or self.curriculum_second % self.refresh_steps
            or self.curriculum_first > self.curriculum_second
            or self.curriculum_second > self.steps
            or len(self.rollout_blocks) != 3
            or sorted(self.rollout_blocks) != list(self.rollout_blocks)
            or any(type(v) is not int or not 1 <= v <= 4 for v in self.rollout_blocks)
            or self.dev_examples > 128
            or not 0 < self.short_eval_tokens <= self.full_eval_tokens <= 1024
            or self.short_eval_tokens % 8
            or self.full_eval_tokens % 8
            or self.max_attempts > 3
            or any(getattr(self, k) > 1 for k in floats if "accuracy" in k)
            or self.gate_max_ce <= 0
        ):
            raise ValueError("invalid finite overfit/OPD experiment policy")
        self.optimization()
        self.optimization(True)

    def optimization(self, overfit=False):
        return Training(
            steps=self.overfit_steps if overfit else self.steps,
            accumulation=self.overfit_accumulation if overfit else self.accumulation,
            learning_rate=self.overfit_learning_rate if overfit else self.learning_rate,
            new_learning_rate=self.overfit_new_learning_rate if overfit else self.new_learning_rate,
            warmup_steps=self.overfit_warmup_steps if overfit else self.warmup_steps,
            validation_interval=self.overfit_eval_interval if overfit else self.validation_interval,
            checkpoint_interval=100 if overfit else self.refresh_steps,
            shard_bytes=self.shard_bytes,
        )


def jobs(policy):
    result = [
        dict(name="overfit", kind="overfit", arm="overfit", start=0, end=policy.overfit_steps),
        dict(name="baseline", kind="baseline", arm="setup", start=0, end=0),
    ]
    for arm in ("offline", "onpolicy"):
        for end in range(policy.refresh_steps, policy.steps + 1, policy.refresh_steps):
            for kind in ("collect", "label", "train"):
                result.append(
                    dict(
                        name=f"{arm}-{kind}-{end:06d}",
                        kind=kind,
                        arm=arm,
                        start=end - policy.refresh_steps,
                        end=end,
                    )
                )
    result.append(dict(name="compare", kind="compare", arm="compare", start=0, end=0))
    return result


def make_plan(pool_plan, output, policy=OPDPolicy()):
    source = read(pool_plan)
    if source["schema"] != "block8_two_arm_pilot_plan_v1":
        raise ValueError("sealed previous two-arm pool required")
    root = Path(pool_plan).resolve().parent
    prepared = read(root / "results-prepare.json")["prepared"]
    checked(prepared)
    baseline = read(root / "results-baseline.json")["evaluation"]
    baseline_value = read(checked(baseline))
    plan = {
        k: source[k]
        for k in (
            "parent",
            "parent_settings",
            "checkpoint",
            "dataset",
            "targets",
            "codec",
            "teacher",
            "eos_ids",
            "asset_root",
            "base_completed_steps",
            "origin",
            "dev_cases",
            "hierarchy_evaluation",
        )
    }
    plan.update(
        schema="block8_hierarchy_opd_plan_v1",
        pool_plan=reference(pool_plan),
        prepared=prepared,
        pool_data=reference(root / "prepared/control.json"),
        pool_examples=len(read(checked(prepared))["pairs"]),
        baseline=baseline,
        policy=asdict(policy),
        optimization=asdict(policy.optimization()),
        overfit_optimization=asdict(policy.optimization(True)),
        supervision=dict(
            anchor_fraction=0.5,
            genuine_terminal_anchor_fraction=0.25,
            distill_fraction=0.5,
            teacher_target="full_vocabulary_forward_KL_T1",
            latent="original_frozen_FP32_codec_codes_at_P_minus_one_plus_sampled_token_index",
            causal_preservation="reference_CE_for_anchors_and_teacher_KL_for_distillation_views",
            rollout="greedy_native_all32_updates; no verifier, drafter or AR correction",
            policy_refresh_updates=policy.refresh_steps,
            maximum_update_lag=policy.refresh_steps,
            curriculum="1 then 2 then 4 native blocks from matched clean-prefix anchors",
            eos_matching="identical genuine terminal reference anchors; rollout EOS and valid lengths are measured outcomes",
            limitations="refreshed rollout batches approximate on-policy training; no diffusion remasking or paper reproduction",
        ),
    )
    settings = read(checked(plan["parent_settings"]))
    if not settings["model"].get("fixture"):
        if read(checked(plan["checkpoint"]))["selected_step"] != 20000:
            raise ValueError("original step20000 required")
        if (
            policy.gate_token_accuracy < 0.95
            or policy.gate_exact_accuracy < 0.8
            or policy.gate_eos_accuracy < 0.9
            or policy.gate_slot_accuracy < 0.9
            or policy.gate_max_ce > 0.2
            or policy.gate_consecutive < 2
        ):
            raise ValueError("real overfit gate cannot be weakened")
    if (
        len(plan["dev_cases"]) != policy.dev_examples
        or baseline_value["weights"] != plan["checkpoint"]
        or baseline_value["cap"] != policy.full_eval_tokens
        or [read(checked(x))["row"]["parent"] for x in baseline_value["raw_cases"]]
        != [c["parent"] for c in plan["dev_cases"]]
    ):
        raise ValueError("reused baseline does not match exact weights/cohort/cap")
    base, targets, data = open_data(plan, settings)
    try:
        views, draws = make_views(data, policy)
        groups = {data.parent(k).group_id for k in data.ids["train"]}
        if groups.intersection(c["group_id"] for c in plan["dev_cases"]):
            raise ValueError("training/dev group overlap")
    finally:
        targets.close()
        base.close()
    plan.update(
        overfit_views=views,
        draws=draws,
        jobs=jobs(policy),
        initial_executor=snapshot_source(output),
        gate=dict(
            min_token_accuracy=policy.gate_token_accuracy,
            min_exact_block_accuracy=policy.gate_exact_accuracy,
            min_eos_accuracy=policy.gate_eos_accuracy,
            min_slot_accuracy=policy.gate_slot_accuracy,
            maximum_ce=policy.gate_max_ce,
            consecutive_evaluations=policy.gate_consecutive,
        ),
        arm_initialization="Both arms start independently from original step20000; overfit weights are discarded.",
    )
    plan = json.loads(json.dumps(plan))
    plan["identity"] = canonical_hash(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("OPD plan is immutable")
    else:
        write_json(path, plan, exclusive=True)
    return path


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = read(path)
    raw = dict(plan)
    identity = raw.pop("identity")
    if plan["schema"] != "block8_hierarchy_opd_plan_v1" or canonical_hash(raw) != identity:
        raise ValueError("OPD plan changed")
    for key in (
        "parent",
        "parent_settings",
        "checkpoint",
        "dataset",
        "targets",
        "codec",
        "prepared",
        "pool_plan",
        "pool_data",
        "baseline",
        "initial_executor",
    ):
        checked(plan[key])
    policy = OPDPolicy(**plan["policy"])
    if (
        plan["jobs"] != jobs(policy)
        or plan["optimization"] != asdict(policy.optimization())
        or plan["overfit_optimization"] != asdict(policy.optimization(True))
    ):
        raise ValueError("OPD semantic recipe changed")
    return path, plan, policy


def budget(plan, job):
    category = job["arm"]
    storage = 400000000000 if category in {"overfit", "offline", "onpolicy"} else 128000000
    return Budget(
        phase_id="opd-" + plan["identity"][:20] + "-" + category,
        enforce_wall_time_limits=False,
        max_wall_seconds=43200,
        max_phase_wall_seconds=129600,
        max_steps=30000,
        max_phase_steps=300000,
        max_source_tokens=100000000,
        max_phase_source_tokens=1000000000,
        max_answer_positions=2000000,
        max_phase_answer_positions=20000000,
        max_canvas_positions=2000000,
        max_phase_canvas_positions=20000000,
        max_storage_bytes=storage,
        max_phase_storage_bytes=2 * storage,
    )


class OPDRun(PilotRun):
    def __init__(self, root, job, plan, policy):
        self.root, self.stage, self.plan, self.policy = Path(root), job["name"], plan, policy
        self.plan_ref = reference(self.root / "plan.json")
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        self.path = self.root / "attempts" / self.stage / self.id
        self.path.mkdir(parents=True)
        self.meter = Meter(budget(plan, job), self.path, self.root / "ledgers")
        self.meter.write_meter = WriteMeter(
            dict(
                ledger=str(self.root / "ledgers" / f"{job['arm']}-writes.json"),
                max_run_bytes=2000000000000 if job["kind"] == "overfit" else 500000000000,
                max_phase_bytes=6000000000000,
            ),
            self.id,
        )
        self.progress_path = self.root / f"progress-{self.stage}.json"
        self.sequence = 0
        self.weights = plan["checkpoint"]
        original_check = self.meter.check_disk

        def check_disk(additional=0):
            original_check(additional)
            roots = [p for p in (self.root / "attempts").glob(job["arm"] + "*")]
            roots += [self.root / "cache" / job["arm"]]
            roots += [p for p in (self.root / "evaluations").glob(job["arm"] + "*")]
            if job["arm"] == "overfit":
                roots += [self.root / "overfit"]
            retained = sum(
                p.stat().st_size
                for folder in roots
                if folder.exists()
                for p in folder.rglob("*")
                if p.is_file()
            )
            if retained + additional > self.meter.budget.max_phase_storage_bytes:
                raise BudgetStop("OPD aggregate retained storage exhausted")
            reserve = 1 if plan["origin"] == "software_fixture" else 50000000000
            if shutil.disk_usage(self.root).free < reserve + additional:
                raise BudgetStop("OPD free-disk reserve exhausted")

        self.meter.check_disk = check_disk
        self.save_json(
            self.path / "resolved_config.json",
            dict(
                plan=self.plan_ref,
                job=job,
                executor_sha256=implementation_hash(),
                budget=asdict(self.meter.budget),
                write_caps=self.meter.write_meter.settings,
            ),
        )


def compare_results(run, inputs, plan):
    reports = {name: read(checked(value["evaluation"])) for name, value in inputs.items()}
    cases = {
        name: {
            value["row"]["parent"]: value["row"]
            for ref in report["raw_cases"]
            if (value := read(checked(ref)))
        }
        for name, report in reports.items()
    }
    if any(set(rows) != set(cases["baseline"]) for rows in cases.values()):
        raise ValueError("OPD comparison cohorts differ")
    value = dict(
        schema="block8_hierarchy_opd_comparison_v1",
        plan=run.plan_ref,
        evaluations={name: value["evaluation"] for name, value in inputs.items()},
        summaries={name: report["summary"] for name, report in reports.items()},
        reference_ce={name: report["mean_reference_ce"] for name, report in reports.items()},
        hierarchy_contributions={
            name: report.get("hierarchy_contributions") for name, report in reports.items()
        },
        paired_cases=[
            dict(
                parent=key,
                **{
                    name: dict(
                        reference_agreement=rows[key]["reference_agreement"],
                        python_syntax=rows[key]["python_syntax"],
                        longest_identical_run=rows[key]["longest_identical_run"],
                        stop_reason=rows[key]["stop_reason"],
                    )
                    for name, rows in cases.items()
                },
            )
            for key in cases["baseline"]
        ],
        optimizer_steps_per_arm=run.policy.steps,
        training_parents=plan["pool_examples"],
        matched_genuine_terminal_anchors={
            name: inputs[name]["terminal_anchors"] for name in ("offline", "onpolicy")
        },
        supervised_positions={
            name: dict(anchors=inputs[name]["anchor_positions"], distill=inputs[name]["distill_positions"])
            for name in ("offline", "onpolicy")
        },
        scope=plan["supervision"],
        limitations=reports["baseline"]["limitations"],
        automatic_winner=None,
    )
    if (
        value["matched_genuine_terminal_anchors"]["offline"]
        != value["matched_genuine_terminal_anchors"]["onpolicy"]
    ):
        raise ValueError("genuine terminal anchor exposure differs")
    path = run.path / "comparison.json"
    run.save_json(path, value)
    return dict(comparison=reference(path))


def execute_job(output, name):
    with writer_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        root = path.parent
        if read(checked(selected_executor(root, plan)))["sha256"] != implementation_hash():
            raise ValueError("use registered source snapshot")
        if published_result(root, name):
            return 0
        job = next(j for j in plan["jobs"] if j["name"] == name)
        if len(list((root / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("OPD finite retries exhausted")
        if job["kind"] in {"collect", "label", "train"}:
            gate_ref = published_result(root, "overfit")
            if not gate_ref or not read(checked(gate_ref))["gate_passed"]:
                raise ValueError("overfit gate has not passed; arm model work is prohibited")
        run = OPDRun(root, job, plan, policy)
        settings = read(checked(plan["parent_settings"]))
        status = "failed"
        result = None
        try:
            if job["kind"] == "overfit":
                result = train(run, plan, settings, policy, "overfit", 0, policy.overfit_steps)
            elif job["kind"] == "baseline":
                result = dict(evaluation=plan["baseline"], reused_identical_initial_evaluation=True)
            elif job["kind"] == "collect":
                result = collect(run, plan, settings, policy, job["arm"], job["start"], job["end"])
            elif job["kind"] == "label":
                result = label(run, plan, settings, policy, job["arm"], job["start"], job["end"])
            elif job["kind"] == "train":
                result = train(run, plan, settings, policy, job["arm"], job["start"], job["end"])
            elif job["kind"] == "compare":
                inputs = {
                    name: read(root / f"results-{name}.json") for name in ("baseline", "offline", "onpolicy")
                }
                result = compare_results(run, inputs, plan)
            else:
                raise ValueError("unknown OPD job")
            run.save_json(root / f"results-{name}.json", result)
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            result = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        finally:
            run.meter.close()
            value = dict(
                schema="block8_opd_attempt_v1",
                stage=name,
                job=job,
                status=status,
                result=result,
                executor_sha256=implementation_hash(),
                plan=run.plan_ref,
                charged_work=run.meter.used,
                elapsed_seconds=run.meter.elapsed_seconds(),
                wall_policy=run.meter.wall_report(),
            )
            if status == "completed":
                value["published_result"] = reference(root / f"results-{name}.json")
            write_json(run.path / "receipt.json", value, exclusive=True)
        print(json.dumps(dict(stage=name, status=status, result=result), indent=2), flush=True)
        return 0 if status == "completed" else 2


def prune(root, arm):
    candidates = []
    for receipt in (root / "attempts").glob(arm + "*/*/receipt.json"):
        if read(receipt)["status"] == "completed":
            candidates += list((receipt.parent / "checkpoints").glob("version-*/manifest.json"))
    candidates.sort(key=lambda p: p.stat().st_mtime_ns)
    for old in candidates[:-2]:
        shutil.rmtree(old.parent)


def supervise(output):
    with writer_lock(Path(output) / "writer.lock"):
        path, plan, policy = load_plan(output)
        root = path.parent
        with writer_lock(root / "worker.lock"):
            pass  # Wait for a surviving worker before deciding which jobs need recovery.
        executor = read(checked(selected_executor(root, plan)))
        for name, sha in executor["files"].items():
            if digest(Path(executor["source_root"]) / name) != sha:
                raise ValueError("OPD executor file changed")
        state = (
            read(root / "status.json")
            if (root / "status.json").exists()
            else dict(status="running", stages={})
        )
        if state.get("error"):
            state.setdefault("failure_history", []).append(state.pop("error"))
        for job in plan["jobs"]:
            name = job["name"]
            if not published_result(root, name):
                if len(list((root / "attempts" / name).glob("*"))) >= policy.max_attempts:
                    state.update(status="failed", error="OPD finite job retries exhausted", stage=name)
                    atomic_json(root / "status.json", state)
                    return state
                state.update(status="running", stage=name, arm=job["arm"], target_step=job["end"])
                state["stages"][name] = "running"
                atomic_json(root / "status.json", state)
                env = dict(
                    os.environ,
                    PYTHONPATH=executor["source_root"],
                    NCM_REPO_ROOT=plan["asset_root"],
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                )
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "ncm_lab.block8.opd",
                    "--output",
                    str(root),
                    "--worker",
                    name,
                ]
                with (root / (name + ".log")).open("a") as log:
                    child = subprocess.Popen(
                        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                    )
                    print(json.dumps(dict(stage=name, pid=child.pid)), flush=True)
                    marker = None
                    changed = time.monotonic()
                    try:
                        while child.poll() is None:
                            files = [root / f"progress-{name}.json", *list((root / "ledgers").glob("*.json"))]
                            now = [
                                (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.exists()
                            ]
                            if now != marker:
                                marker, changed = now, time.monotonic()
                            if time.monotonic() - changed >= policy.max_stall_seconds:
                                raise BudgetStop("OPD four-hour inactivity guard")
                            time.sleep(5)
                    finally:
                        if child.poll() is None:
                            os.killpg(child.pid, signal.SIGINT)
                            try:
                                child.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait()
                if child.returncode != 0 or not published_result(root, name):
                    state["stages"][name] = "failed"
                    state.update(status="failed", error="worker failed; inspect preserved job log/receipt")
                    atomic_json(root / "status.json", state)
                    return state
            state["stages"][name] = "completed"
            atomic_json(root / "status.json", state)
            result = read(root / f"results-{name}.json")
            if job["kind"] == "overfit" and not result["gate_passed"]:
                state.update(
                    status="gate_failed",
                    stage=name,
                    reason="Held-in overfit criteria not met within the fixed budget; arms not launched.",
                )
                atomic_json(root / "status.json", state)
                return state
            if job["kind"] in {"overfit", "train"}:
                prune(root, job["arm"])
            if job["kind"] == "train" and job["end"] == policy.steps:
                target = root / f"results-{job['arm']}.json"
                if not target.exists():
                    write_json(target, result, exclusive=True)
        state.update(
            status="completed", stage="compare", comparison=read(root / "results-compare.json")["comparison"]
        )
        atomic_json(root / "status.json", state)
        return state


def revise(output, reason):
    with writer_lock(Path(output) / "writer.lock"):
        path, plan, _ = load_plan(output)
        executor = snapshot_source(path.parent)
        p = path.parent / "executor-revisions" / (read(checked(executor))["sha256"] + ".json")
        write_json(
            p,
            dict(
                schema="block8_opd_executor_revision_v1",
                plan=reference(path),
                previous=selected_executor(path.parent, plan),
                executor=executor,
                reason=reason,
                unchanged_semantic_contract=canonical_hash([plan["policy"], plan["supervision"]]),
            ),
            exclusive=True,
        )
        atomic_json(path.parent / "executor-current.json", reference(p))
        return reference(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-plan", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--update-executor", metavar="REASON")
    args = parser.parse_args()
    if args.worker:
        return execute_job(args.output, args.worker)
    if args.update_executor:
        print(json.dumps(revise(args.output, args.update_executor), indent=2))
        return 0
    if args.status:
        print(json.dumps(read(args.output / "status.json"), indent=2))
        return 0
    if args.follow:
        return follow(args.output)
    if args.pool_plan and not (args.output / "plan.json").exists():
        make_plan(args.pool_plan, args.output)
    if args.execute:
        finished = threading.Event()
        viewer = threading.Thread(target=follow, args=(args.output, finished), daemon=True)
        viewer.start()
        try:
            result = supervise(args.output)
            return 0 if result["status"] == "completed" else 3 if result["status"] == "gate_failed" else 2
        except BaseException as exc:
            path = args.output / "status.json"
            state = read(path) if path.exists() else dict(stages={})
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            atomic_json(path, state)
            raise
        finally:
            finished.set()
            viewer.join(timeout=3)
    print(json.dumps(dict(status="planned", plan=str(args.output / "plan.json"))))
    return 0


def follow(output, controller_finished=None):
    """Step/event-driven observations; timers only poll and never create output."""
    from ncm_lab.monitoring.step_progress import format_step

    root = Path(output)
    seen = None
    seen_step = None
    seen_detail = None
    while True:
        state = read(root / "status.json") if (root / "status.json").exists() else dict(status="planned")
        stage = state.get("stage", "planned")
        if stage != seen:
            print("OPD stage: " + stage, flush=True)
            seen = stage
        progress = root / f"progress-{stage}.json"
        if progress.exists():
            value = read(progress)
            metrics = root / "attempts" / stage / value["attempt"] / "metrics.jsonl"
            if metrics.exists():
                with metrics.open("rb") as stream:
                    stream.seek(max(0, metrics.stat().st_size - 32768))
                    lines = stream.read().splitlines()
                try:
                    row = json.loads(lines[-1])
                except (IndexError, ValueError):
                    row = None
                marker = (value["attempt"], row["step"]) if row else None
                if row and marker != seen_step:
                    p = read(root / "plan.json")["policy"]
                    total = p["overfit_steps"] if stage == "overfit" else p["steps"]
                    print(format_step(stage, row, total, attempt=value["attempt"]), flush=True)
                    seen_step = marker
            detail = None
            if value["event"] == "checkpoint_writing":
                detail = ("checkpoint_writing", value["step"])
            elif value["event"] == "overfit_evaluation":
                detail = ("gate", value["step"])
            elif "completed" in value:
                detail = (value["event"], value.get("label"), value["completed"] // 16)
            if detail and detail != seen_detail:
                print(json.dumps(value), flush=True)
                seen_detail = detail
        if state["status"] in {"completed", "failed", "gate_failed", "budget_stopped"} and (
            controller_finished is None or controller_finished.is_set()
        ):
            print(json.dumps(state, indent=2), flush=True)
            return
        time.sleep(2)


if __name__ == "__main__":
    raise SystemExit(main())
