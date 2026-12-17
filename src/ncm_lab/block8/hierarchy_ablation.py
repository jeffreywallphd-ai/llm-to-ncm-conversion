"""Paired inference interventions on hierarchy contributions; no weight changes."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import traceback
import uuid

import torch
import torch.nn.functional as F

from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.inference_experiment import Diagnostics, Policy, compare_logits, repetition, score_logits, select_cases
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.training import load_export
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference, write_json


@dataclass(frozen=True)
class Arm:
    name: str
    start: int
    stop: int
    suppress_compact: bool = False
    suppress_bridge: bool = True


ARMS = (
    Arm("intact", 0, 0),
    Arm("late_bridges_off", 16, 32),
    Arm("late_compact_off", 16, 32, True, False),
    Arm("early_bridges_off", 0, 16),
)


@dataclass(frozen=True)
class AblationPolicy:
    examples: int = 48
    candidate_parents: int = 1024
    max_new_tokens: int = 128
    probe_offsets: tuple = (0, 8, 32, 120)
    seed: int = 20261130
    bootstrap_samples: int = 2000

    def __post_init__(self):
        for name in ("examples", "candidate_parents", "max_new_tokens", "seed", "bootstrap_samples"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError("positive finite ablation policy required")
        if (not 1 <= self.examples <= 64 or not self.examples <= self.candidate_parents <= 4096
                or self.max_new_tokens > 256 or self.max_new_tokens % 8
                or not 1 <= self.bootstrap_samples <= 10000
                or len(self.probe_offsets) > 8
                or any(type(x) is not int or x < 0 or x % 8 for x in self.probe_offsets)):
            raise ValueError("invalid bounded ablation policy")


class ContributionMask:
    """Discard selected additions after computing them, preserving physical execution."""

    def __init__(self, model, arm):
        if arm not in ARMS:
            raise ValueError("unregistered hierarchy intervention")
        self.model, self.arm = model, arm
        self.handles, self.trace = [], []

    def __enter__(self):
        if self.model.training or torch.is_grad_enabled():
            raise ValueError("hierarchy ablation is inference-only")
        if len(self.model.refinements) != 16 or len(self.model.architecture.resolutions) != 32:
            raise ValueError("32-update hierarchy required")
        try:
            for group, module in enumerate(self.model.refinements):
                def hook(module, args, output, group=group):
                    level = len(self.trace)
                    if level // 2 != group or level >= 32:
                        raise ValueError("hierarchy update order differs")
                    hidden, compact = args[:2]
                    slots = self.model.architecture.resolutions[level]
                    if hidden.shape[1] != slots or compact.shape[1] != slots:
                        raise ValueError("ablation changed hierarchy position geometry")
                    masked = self.arm.start <= level < self.arm.stop
                    self.trace.append(dict(update=level, slots=slots,
                                           bridge_suppressed=masked and self.arm.suppress_bridge,
                                           compact_suppressed=masked and self.arm.suppress_compact))
                    if not masked:
                        return output
                    # Returning the original inputs avoids subtraction/cancellation artifacts.
                    # Both network and up projection have already run before this hook.
                    return (hidden if self.arm.suppress_bridge else output[0],
                            compact if self.arm.suppress_compact else output[1])

                self.handles.append(module.register_forward_hook(hook))
        except BaseException:
            for handle in self.handles:
                handle.remove()
            raise
        return self

    def __exit__(self, exc_type, exc_value, tb):
        for handle in self.handles:
            handle.remove()
        if exc_type is None and len(self.trace) != 32:
            raise ValueError("not all 32 ablated hierarchy updates executed")


def plan_ablation(parent_plan, output, policy=AblationPolicy(), *, supersedes=None):
    parent_plan, output = Path(parent_plan).resolve(), Path(output).resolve()
    parent = read(parent_plan)
    if parent.get("schema") != "block8_inference_experiment_plan_v1":
        raise ValueError("trained inference diagnostic parent required")
    for field in ("experiment", "settings", "dataset", "checkpoint"):
        checked(parent[field])
    settings = read(checked(parent["settings"]))
    with closing(BlockDataset(checked(parent["dataset"]), settings)) as data:
        cases = select_cases(data, policy)
    phase = "block8-ablation-" + canonical_hash([
        parent["checkpoint"], parent["dataset"], asdict(policy), [asdict(a) for a in ARMS]
    ])[:24]
    budget = asdict(Budget(
        phase_id=phase, max_wall_seconds=7200, max_phase_wall_seconds=21600,
        max_steps=10000, max_phase_steps=30000,
        max_source_tokens=20000000, max_phase_source_tokens=60000000,
        max_answer_positions=200000, max_phase_answer_positions=600000,
        max_canvas_positions=200000, max_phase_canvas_positions=600000,
        max_storage_bytes=128000000, max_phase_storage_bytes=384000000,
    ))
    value = json.loads(json.dumps(dict(
        schema="block8_hierarchy_ablation_plan_v2", parent_plan=reference(parent_plan),
        supersedes=reference(Path(supersedes).resolve()) if supersedes else None,
        **{field: parent[field] for field in ("experiment", "settings", "dataset", "checkpoint")},
        policy=asdict(policy), cases=cases, arms=[asdict(arm) for arm in ARMS],
        budget=budget, max_attempts=3, split="dev", training=False,
        anchor_parent_ids=[c["parent"] for c in parent["cases"] if c["parent"] in {x["parent"] for x in cases}],
        primary_metric="paired change in per-parent token-weighted reference CE; 95% parent bootstrap interval",
        secondary_metrics=["argmax changes", "KL(intact || intervention)", "slot accuracy", "terminal EOS",
                           "matched free-generation repetition, EOS and output caps"],
        origin=parent["origin"],
        limitations=[
            "Development-only causal intervention; not a semantic benchmark or training experiment.",
            "Masking contributions at inference can be out of distribution; effects need not predict retraining outcomes.",
            "All 32 updates and original position geometry remain; suppressed additions are discarded after computation.",
            "Bridge-only interventions retain compact updates; late_compact_off retains bridges while discarding compact additions at updates 17-32.",
            "A 128-token cap censors long answers. EOS or lower repetition alone does not establish correctness.",
            "Bootstrap intervals resample parents, not dependent blocks, and are exploratory across several arms.",
        ],
    )))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("ablation plan is immutable")
    else:
        write_json(path, value, exclusive=True)
    return path


class AblationRunner(Diagnostics):
    def logits(self, context, cache, arm):
        self.meter.charge(source=len(context) + 8, answer=8, canvas=8, steps=1)
        ids = self.ids(context)
        before = cache.get_seq_length()
        with ContributionMask(self.model, arm) as intervention:
            output = self.model.forward_cached_context(ids, torch.ones_like(ids, dtype=torch.bool),
                                                       cache, return_aux=True)
        if cache.get_seq_length() != before or before != len(context):
            raise ValueError("intervention modified committed-text cache")
        if output.answer_states.shape[1] != 8 or len(output.cumulative_codes) != 16:
            raise ValueError("native eight-position/16-code geometry differs")
        if len(output.trace) != self.model.architecture.blocks:
            raise ValueError("original backbone traversal differs")
        for group, code in enumerate(output.cumulative_codes):
            if tuple(code.shape[1:]) != (self.model.architecture.resolutions[2 * group + 1],
                                         self.model.architecture.latent_width):
                raise ValueError("intervention changed latent code geometry")
        logits = self.model.backbone.lm_head(output.answer_states)[0].float()
        if not bool(logits.isfinite().all()):
            raise ValueError("nonfinite ablated logits")
        return logits, intervention.trace

    def run_case(self, parent, case):
        offsets = sorted(set([x for x in self.policy.probe_offsets if x < len(parent.answer_ids)]
                             + [(len(parent.answer_ids) - 1) // 8 * 8]))
        for offset in offsets:
            context = parent.prompt_ids + parent.answer_ids[:offset]
            truth = parent.answer_ids[offset:offset + 8]
            cache = self.cache(context)
            baseline = None
            for arm in ARMS:
                logits, trace = self.logits(context, cache, arm)
                if baseline is None:
                    baseline = logits
                comparison = compare_logits(logits, baseline, Policy())
                logp, base_logp = logits.log_softmax(-1), baseline.log_softmax(-1)
                kl = F.kl_div(logp, base_logp, log_target=True, reduction="none").sum(-1)
                self.emit(dict(kind="probe", parent=case["parent"], arm=arm.name, offset=offset,
                               score=score_logits(logits, truth, self.eos), comparison=comparison,
                               kl_by_position=kl.tolist(), updates=trace))
            del cache, baseline
        for arm in ARMS:
            context, generated = list(parent.prompt_ids), []
            cache = self.cache(context)
            stop = "output_token_cap"
            blocks = 0
            for blocks in range(1, self.policy.max_new_tokens // 8 + 1):
                logits, trace = self.logits(context, cache, arm)
                logits[:, self.suppressed] = -torch.inf
                tokens = logits.argmax(-1).tolist()
                for i, token in enumerate(tokens):
                    if token in self.eos:
                        tokens, stop = tokens[:i + 1], "eos"
                        break
                generated.extend(tokens)
                cache = self.cache(tokens, cache)
                context.extend(tokens)
                self.emit(dict(kind="generation_block", parent=case["parent"], arm=arm.name,
                               block=blocks, token_ids=tokens, executed_updates=len(trace)))
                if stop == "eos":
                    break
            self.emit(dict(kind="arm_completed", **case, arm=arm.name, token_ids=generated,
                           text=self.tokenizer.decode(generated, skip_special_tokens=True),
                           stop_reason=stop, blocks=blocks, executed_updates=32 * blocks,
                           **repetition(generated)))
        self.emit(dict(kind="case_completed", parent=case["parent"]))


def paired_interval(differences, samples, seed):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return dict(mean=statistics.mean(differences), low=means[int(0.025 * (samples - 1))],
                high=means[int(0.975 * (samples - 1))], parents=len(differences), resamples=samples)


def summarize(records, policy, eos):
    probes = [r for r in records if r["kind"] == "probe"]
    parents = defaultdict(dict)
    summaries = {}
    generated = {(r["parent"], r["arm"]): r for r in records if r["kind"] == "arm_completed"}
    for arm in ARMS:
        rows = [r for r in probes if r["arm"] == arm.name]
        by_parent = defaultdict(list)
        for r in rows:
            by_parent[r["parent"]].extend(r["score"]["ce_by_position"])
        for key, values in by_parent.items():
            parents[key][arm.name] = statistics.mean(values)
        cases = [r for (_, name), r in generated.items() if name == arm.name]
        terminal = [r["score"] for r in rows if r["score"]["reference_ids"][-1] in eos]
        complete = [r["score"] for r in rows if len(r["score"]["reference_ids"]) == 8]
        summaries[arm.name] = dict(
            reference_probes=len(rows), complete_blocks=len(complete),
            mean_parent_ce=statistics.mean(parents[key][arm.name] for key in by_parent),
            argmax_changes=sum(r["comparison"]["argmax_disagreements"] for r in rows),
            compared_positions=8 * len(rows),
            mean_kl=statistics.mean(x for r in rows for x in r["kl_by_position"]),
            slot_accuracy=[statistics.mean(r["correct_by_position"][i] for r in complete)
                           if complete else None for i in range(8)],
            terminal_eos_probes=len(terminal),
            terminal_eos_correct=sum(r["predicted_ids"][len(r["reference_ids"]) - 1] in eos for r in terminal),
            generated_cases=len(cases), capped=sum(r["stop_reason"] == "output_token_cap" for r in cases),
            runs_at_least_32=sum(r["longest_identical_run"] >= 32 for r in cases),
            median_longest_run=statistics.median(r["longest_identical_run"] for r in cases),
            identical_to_intact=sum(r["token_ids"] == generated[(r["parent"], "intact")]["token_ids"] for r in cases),
        )
        if arm.name != "intact":
            summaries[arm.name]["paired_ce_change"] = paired_interval(
                [v[arm.name] - v["intact"] for v in parents.values()],
                policy.bootstrap_samples, policy.seed,
            )
    return dict(arms=summaries, physical_updates_verified=all(len(r["updates"]) == 32 for r in probes),
                interpretation="Positive paired CE change means worse reference prediction; causal effects do not establish semantic quality.")


def parameter_versions(model):
    return [(name, id(p), p.data_ptr(), p._version) for name, p in model.named_parameters()]


def execute_ablation(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    if plan.get("schema") != "block8_hierarchy_ablation_plan_v2" or plan["arms"] != [asdict(a) for a in ARMS]:
        raise ValueError("registered ablation plan required")
    for key in ("parent_plan", "experiment", "settings", "dataset", "checkpoint"):
        checked(plan[key])
    if plan.get("supersedes"):
        checked(plan["supersedes"])
    settings, policy = read(checked(plan["settings"])), AblationPolicy(**plan["policy"])
    root = plan_path.parent
    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True)
    lock = root / "writer.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        if len(list(attempts.iterdir())) >= plan["max_attempts"]:
            raise BudgetStop("ablation retry allowance exhausted")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        folder = attempts / stamp
        folder.mkdir()
        write_json(folder / "resolved_config.json", dict(plan=reference(plan_path),
                   executor_sha256=implementation_hash(), **plan), exclusive=True)
        meter = Meter(Budget(**plan["budget"]), folder, root / "ledgers")
        records = []
        status = dict(status="running", attempt=str(folder), completed_cases=0, total_cases=len(plan["cases"]))
        atomic_json(root / "status.json", status)

        def emit(row):
            meter.check_disk(262144)
            records.append(row)
            with (folder / "records.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                if row["kind"] in {"arm_completed", "case_completed"}:
                    os.fsync(stream.fileno())
            status.update(last_event=row["kind"], parent=row.get("parent"), arm=row.get("arm"),
                          block=row.get("block"), elapsed_seconds=meter.elapsed_seconds(), charged_work=meter.used)
            if row["kind"] == "case_completed":
                status["completed_cases"] += 1
            atomic_json(root / "status.json", status)
            message = {k: row[k] for k in ("kind", "parent", "arm", "offset", "block", "stop_reason") if k in row}
            message.update(model_calls=meter.used["steps"], completed_cases=status["completed_cases"],
                           total_cases=status["total_cases"])
            if "comparison" in row:
                message["argmax_changes"] = row["comparison"]["argmax_disagreements"]
            print(json.dumps(message), flush=True)

        try:
            if settings["device"] == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            torch.manual_seed(policy.seed)
            print(json.dumps(dict(stage="load_generator", checkpoint=plan["checkpoint"])), flush=True)
            model, tokenizer, export = load_export(checked(plan["checkpoint"]), settings["device"], check=meter.check)
            model.requires_grad_(False)
            if export["metadata"]["data_sha256"] != plan["dataset"]["sha256"]:
                raise ValueError("checkpoint/dataset identity differs")
            before = parameter_versions(model)
            runner = AblationRunner(model, tokenizer, meter, policy, emit)
            runner.eos = settings["model"]["eos_ids"]
            runner.suppressed = sorted((set(tokenizer.all_special_ids) | set(range(
                len(tokenizer), model.backbone.config.vocab_size
            ))) - set(runner.eos))
            with closing(BlockDataset(checked(plan["dataset"]), settings, meter.check)) as data:
                with torch.inference_mode():
                    for case in plan["cases"]:
                        parent = data.parent(case["parent"])
                        if parent.split != "dev" or parent.identity != case["record_sha256"]:
                            raise ValueError("ablation development case identity differs")
                        runner.run_case(parent, case)
                        if parameter_versions(model) != before:
                            raise ValueError("ablation modified model parameter versions or storage")
            report = dict(schema="block8_hierarchy_ablation_report_v1", plan=reference(plan_path),
                          summary=summarize(records, policy, runner.eos), limitations=plan["limitations"],
                          origin=plan["origin"], research_claims=[],
                          environment=dict(torch=torch.__version__, cuda_build=torch.version.cuda,
                                           device=str(next(model.parameters()).device), dtype=str(next(model.parameters()).dtype)),
                          parameter_versions_unchanged=parameter_versions(model) == before)
            meter.check_disk(262144)
            write_json(folder / "report.json", report, exclusive=True)
            status.update(status="completed", report=reference(folder / "report.json"))
        except BaseException as exc:
            status.update(status="budget_stopped" if isinstance(exc, BudgetStop) else "failed",
                          error=f"{type(exc).__name__}: {exc}")
            write_json(folder / "failure.json", dict(**status, traceback=traceback.format_exc()), exclusive=True)
        finally:
            meter.close()
            status.update(elapsed_seconds=meter.elapsed_seconds(), charged_work=meter.used, wall_policy=meter.wall_report())
            write_json(folder / "receipt.json", status, exclusive=True)
            atomic_json(root / "status.json", status)
        print(json.dumps(status, indent=2), flush=True)
        return status
    finally:
        lock.unlink()
