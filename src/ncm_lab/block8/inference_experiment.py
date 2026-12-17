"""Bounded, read-only diagnostics of a trained eight-token native hierarchy."""

from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import traceback
import uuid

import torch
import torch.nn.functional as F

from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.model import prefill
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.training import load_export
from ncm_lab.embedded.cache import causal_text_states
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import (
    atomic_json, canonical_hash, implementation_hash, read, reference, write_json,
)
from ncm_lab.teacher.model import load_original


@dataclass(frozen=True)
class Policy:
    examples: int = 12
    candidate_parents: int = 1024
    max_new_tokens: int = 128
    probe_offsets: tuple = (0, 8, 32, 120)
    seed: int = 20261130
    # BF16 differences are measured, rather than hidden by a generous allclose.
    parity_absolute_tolerance: float = 0.08
    parity_relative_tolerance: float = 0.02

    def __post_init__(self):
        if (
            not 1 <= self.examples <= 32
            or not self.examples <= self.candidate_parents <= 4096
            or not 8 <= self.max_new_tokens <= 256
            or self.max_new_tokens % 8
            or len(self.probe_offsets) > 8
            or any(type(x) is not int or x < 0 or x % 8 for x in self.probe_offsets)
            or self.parity_absolute_tolerance <= 0
            or self.parity_relative_tolerance <= 0
        ):
            raise ValueError("invalid finite inference diagnostic policy")


def select_cases(data, policy):
    """Round-robin length strata and component sources; development split only."""
    ids = list(data.ids["dev"])
    random.Random(policy.seed).shuffle(ids)
    buckets = defaultdict(lambda: defaultdict(list))
    for key in ids[:policy.candidate_parents]:
        p = data.parent(key)
        length = len(p.answer_ids)
        band = "short" if length <= 128 else "medium" if length <= 384 else "long"
        source = p.provenance.get("component_source", p.source_type)
        buckets[band][source].append(key)
    selected = []
    while len(selected) < policy.examples:
        progressed = False
        for band in ("short", "medium", "long"):
            sources = buckets[band]
            available = [s for s in sorted(sources) if sources[s]]
            if not available:
                continue
            counts = Counter(row["component_source"] for row in selected)
            source = min(available, key=lambda s: (counts[s], s))
            key = sources[source].pop()
            p = data.parent(key)
            selected.append(dict(
                parent=key, original_id=p.original_id, group_id=p.group_id,
                component_source=source, length_band=band,
                prompt_tokens=len(p.prompt_ids), reference_tokens=len(p.answer_ids),
                record_sha256=p.identity,
            ))
            progressed = True
            if len(selected) == policy.examples:
                break
        if not progressed:
            raise ValueError("insufficient development cases")
    return selected


def plan_experiment(experiment, output, policy=Policy()):
    experiment, output = Path(experiment).resolve(), Path(output).resolve()
    state = read(experiment)
    settings = read(checked(state["settings"]))
    prepared = read(checked(state["stages"]["prepare"]["receipt"]))["result"]["dataset"]
    selected = state["selected"]
    checked(selected)
    with closing(BlockDataset(checked(prepared), settings)) as data:
        cases = select_cases(data, policy)
    phase = "block8-inference-" + canonical_hash([str(experiment), selected])[:24]
    budget = asdict(Budget(
        phase_id=phase, max_wall_seconds=7200, max_phase_wall_seconds=21600,
        max_steps=1800, max_phase_steps=5400,
        max_source_tokens=3000000, max_phase_source_tokens=9000000,
        max_answer_positions=30000, max_phase_answer_positions=90000,
        max_canvas_positions=30000, max_phase_canvas_positions=90000,
        max_storage_bytes=32000000, max_phase_storage_bytes=96000000,
    ))
    value = dict(
        schema="block8_inference_experiment_plan_v1", experiment=reference(experiment),
        settings=state["settings"], dataset=prepared, checkpoint=selected,
        policy=asdict(policy), cases=cases, budget=budget, max_attempts=3,
        split="dev", checkpoint_selection=False, training=False,
        origin="software_fixture" if settings["model"].get("fixture") else "real_model",
        questions=[
            "Does cached native inference agree numerically with uncached inference?",
            "Does an incrementally committed cache agree with a rebuilt causal cache?",
            "How do native predictions differ with reference and generated prefixes?",
            "Which output positions repeat, lose accuracy, or fail to predict EOS?",
            "Do the 32 hierarchy updates execute and retain position differences?",
            "How does teacher-forced causal scoring change from original to adapted Qwen?",
        ],
        limitations=[
            "Small stratified development diagnostic; not a benchmark or checkpoint selection.",
            "Reference CE on a generated prefix is a mismatch probe, not semantic correctness.",
            "Causal controls see preceding gold tokens within each block; native inference does not.",
            "A 128-token cap does not establish long-answer stopping quality.",
            "Parity tolerances are diagnostic thresholds; raw errors and argmax changes are retained.",
        ],
    )
    value = json.loads(json.dumps(value))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("existing diagnostic plan is immutable")
    else:
        write_json(path, value, exclusive=True)
    return path


def repetition(tokens):
    longest, run = 0, 0
    previous = None
    for token in tokens:
        run = run + 1 if token == previous else 1
        previous = token
        longest = max(longest, run)
    return dict(
        tokens=len(tokens), longest_identical_run=longest,
        adjacent_duplicate_pairs=sum(a == b for a, b in zip(tokens, tokens[1:])),
        dominant_token_fraction=max(Counter(tokens).values(), default=0) / max(1, len(tokens)),
    )


def score_logits(logits, reference_ids, eos_ids):
    logits = logits.float()
    if logits.shape[0] != 8 or not bool(logits.isfinite().all()):
        raise ValueError("finite eight-position native logits required")
    pred = logits.argmax(-1).tolist()
    probabilities = logits.softmax(-1)
    logp = logits.log_softmax(-1)
    truth = torch.tensor(reference_ids, device=logits.device, dtype=torch.long)
    ce = -logp[:len(truth)].gather(1, truth[:, None]).flatten()
    return dict(
        predicted_ids=pred, reference_ids=reference_ids,
        ce_by_position=ce.tolist(),
        correct_by_position=[a == b for a, b in zip(pred, reference_ids)],
        eos_probability_by_position=probabilities[:, eos_ids].sum(-1).tolist(),
        entropy_by_position=(-(probabilities * logp).sum(-1)).tolist(),
        **repetition(pred),
    )


def compare_logits(cached, full, policy):
    a, b = cached.float(), full.float()
    difference = (a - b).abs()
    margin = b.topk(2, dim=-1).values
    return dict(
        maximum_absolute_error=float(difference.max()),
        rms_error=float(difference.square().mean().sqrt()),
        relative_l2_error=float((a - b).norm() / b.norm().clamp_min(1e-12)),
        outside_tolerance_fraction=float((difference > (
            policy.parity_absolute_tolerance + policy.parity_relative_tolerance * b.abs()
        )).float().mean()),
        argmax_disagreements=int((a.argmax(-1) != b.argmax(-1)).sum()),
        full_top1_margin=(margin[:, 0] - margin[:, 1]).tolist(),
    )


def cache_difference(incremental, rebuilt):
    if incremental.get_seq_length() != rebuilt.get_seq_length():
        raise ValueError("incremental/rebuilt cache length differs")
    result = []
    for a, b in zip(incremental.layers, rebuilt.layers, strict=True):
        result.append(max(float((x.float() - y.float()).abs().max()) for x, y in (
            (a.keys, b.keys), (a.values, b.values),
        )))
    return dict(maximum_absolute_error=max(result), maximum_by_layer=result)


class Diagnostics:
    def __init__(self, model, tokenizer, meter, policy, emit):
        self.model, self.tokenizer, self.meter = model, tokenizer, meter
        self.policy, self.emit = policy, emit
        self.device = next(model.parameters()).device if model is not None else torch.device("cpu")
        self.eos = []
        self.suppressed = []

    def ids(self, tokens):
        return torch.tensor([tokens], device=self.device, dtype=torch.long)

    def cache(self, tokens, previous=None):
        visible = len(tokens) + (previous.get_seq_length() if previous is not None else 0)
        self.meter.charge(source=visible, steps=1)
        return prefill(self.model, self.ids(tokens), previous)

    def native(self, context, cache=None, observe=False):
        self.meter.charge(source=len(context) + 8, answer=8, canvas=8, steps=1)
        ids = self.ids(context)
        mask = torch.ones_like(ids, dtype=torch.bool)
        observed = []

        def observer(update, slots, hidden, compact, residual, bridge, gate):
            observed.append((update, slots, torch.stack((
                hidden.float().square().mean().sqrt(),
                compact.float().square().mean().sqrt(),
                residual.float().square().mean().sqrt(),
                bridge.float().square().mean().sqrt(), gate.float(),
            ))))

        self.model.diagnostic_observer = observer if observe else None
        before = cache.get_seq_length() if cache is not None else None
        try:
            output = (
                self.model(ids, mask, return_aux=True) if cache is None else
                self.model.forward_cached_context(ids, mask, cache, return_aux=True)
            )
        finally:
            self.model.diagnostic_observer = None
        if cache is not None and cache.get_seq_length() != before:
            raise ValueError("native queries modified the committed-text cache")
        if output.answer_states.shape[1] != 8 or len(output.cumulative_codes) != 16:
            raise ValueError("native output geometry differs")
        if observe and [x[0] for x in observed] != list(range(32)):
            raise ValueError("not all 32 native hierarchy updates executed")
        if observe and [x[1] for x in observed] != list(self.model.architecture.resolutions):
            raise ValueError("native hierarchy resolutions differ")
        states = output.answer_states[0].float()
        hierarchy = dict(
            adjacent_answer_cosine=F.cosine_similarity(states[:-1], states[1:], dim=-1).tolist(),
            code_adjacent_cosine=[F.cosine_similarity(
                code[0, :-1].float(), code[0, 1:].float(), dim=-1
            ).tolist() for code in output.cumulative_codes],
            trace=output.trace,
        )
        if observe:
            values = torch.stack([x[2] for x in observed]).tolist()
            hierarchy["updates"] = [dict(update=i, slots=s, **dict(zip(
                ("hidden_rms", "compact_rms", "residual_rms", "bridge_rms", "gate"), row
            ))) for (i, s, _), row in zip(observed, values)]
        return self.model.backbone.lm_head(output.answer_states)[0].float(), hierarchy

    def causal(self, backbone, parent):
        tokens = parent.prompt_ids + parent.answer_ids[:-1]
        self.meter.charge(source=len(tokens), answer=len(parent.answer_ids), steps=1)
        states = causal_text_states(backbone, self.ids(tokens))[:, len(parent.prompt_ids) - 1:]
        # Project eight positions at a time, never a whole long-answer vocabulary tensor.
        ces, correct = [], []
        for start in range(0, len(parent.answer_ids), 8):
            self.meter.check()
            logits = backbone.lm_head(states[:, start:start + 8]).float()[0]
            labels = torch.tensor(parent.answer_ids[start:start + 8], device=self.device)
            ces.extend(F.cross_entropy(logits, labels, reduction="none").tolist())
            correct.extend((logits.argmax(-1) == labels).tolist())
        return dict(mean_ce=sum(ces) / len(ces), token_accuracy=sum(correct) / len(correct),
                    ce_by_position=ces, correct_by_position=correct)

    def case(self, parent, case):
        offsets = sorted(set([x for x in self.policy.probe_offsets if x < len(parent.answer_ids)]
                             + [(len(parent.answer_ids) - 1) // 8 * 8]))
        for offset in offsets:
            context = parent.prompt_ids + parent.answer_ids[:offset]
            cache = self.cache(context)
            cached, _ = self.native(context, cache)
            full, hierarchy = self.native(context, observe=True)
            self.emit(dict(kind="reference_probe", parent=case["parent"], offset=offset,
                           score=score_logits(cached, parent.answer_ids[offset:offset + 8], self.eos),
                           parity=compare_logits(cached, full, self.policy), hierarchy=hierarchy))
            del cache, cached, full
        self.emit(dict(kind="adapted_causal", parent=case["parent"],
                       score=self.causal(self.model.backbone, parent)))
        context, generated = list(parent.prompt_ids), []
        cache = self.cache(context)
        stop = "output_token_cap"
        for offset in range(0, self.policy.max_new_tokens, 8):
            cached, hierarchy = self.native(context, cache)
            if offset in self.policy.probe_offsets:
                full, _ = self.native(context)
                rebuilt = self.cache(context)
                rebuilt_logits, _ = self.native(context, rebuilt)
                block = parent.answer_ids[offset:offset + 8]
                self.emit(dict(
                    kind="generated_prefix_probe", parent=case["parent"], offset=offset,
                    score=score_logits(cached, block, self.eos),
                    parity=compare_logits(cached, full, self.policy),
                    rebuilt_logit_parity=compare_logits(cached, rebuilt_logits, self.policy),
                    cache_parity=cache_difference(cache, rebuilt), hierarchy=hierarchy,
                ))
                del rebuilt, rebuilt_logits, full
            decoded_logits = cached.clone()
            decoded_logits[:, self.suppressed] = -torch.inf
            tokens = decoded_logits.argmax(-1).tolist()
            for i, token in enumerate(tokens):
                if token in self.eos:
                    tokens, stop = tokens[:i + 1], "eos"
                    break
            generated.extend(tokens)
            cache = self.cache(tokens, cache)
            context.extend(tokens)
            self.emit(dict(kind="generation_block", parent=case["parent"], block=offset // 8 + 1,
                           token_ids=tokens, stop_reason=stop if stop == "eos" else None))
            if stop == "eos":
                break
        result = dict(
            kind="case_completed", **case, token_ids=generated,
            text=self.tokenizer.decode(generated, skip_special_tokens=True),
            prompt_text=self.tokenizer.decode(parent.prompt_ids, skip_special_tokens=False),
            reference_text=self.tokenizer.decode(parent.answer_ids, skip_special_tokens=True),
            stop_reason=stop, eos_genuine=stop == "eos", **repetition(generated),
        )
        self.emit(result)
        return result


def summarize(records):
    cases = [r for r in records if r["kind"] == "case_completed"]
    probes = [r for r in records if r["kind"] in {"reference_probe", "generated_prefix_probe"}]
    slots = {}
    for kind in ("reference_probe", "generated_prefix_probe"):
        rows = [r["score"] for r in probes if r["kind"] == kind]
        slots[kind] = [dict(
            position=i + 1, count=sum(i < len(r["ce_by_position"]) for r in rows),
            mean_ce=_mean([r["ce_by_position"][i] for r in rows if i < len(r["ce_by_position"])]),
            accuracy=_mean([r["correct_by_position"][i] for r in rows
                            if i < len(r["correct_by_position"])]),
        ) for i in range(8)]
    paired = {}
    for r in probes:
        paired.setdefault((r["parent"], r["offset"]), {})[r["kind"]] = r["score"]
    pairs = [v for v in paired.values() if len(v) == 2 and v["reference_probe"]["ce_by_position"]]
    by_offset = {}
    for (_, offset), pair in sorted(paired.items()):
        if len(pair) == 2 and pair["reference_probe"]["ce_by_position"]:
            by_offset.setdefault(str(offset), []).append(pair)
    return dict(
        completed_cases=len(cases), eos_cases=sum(r["eos_genuine"] for r in cases),
        capped_cases=sum(not r["eos_genuine"] for r in cases),
        median_longest_identical_run=_median([r["longest_identical_run"] for r in cases]),
        parity_comparisons=len(probes),
        maximum_logit_error=max((r["parity"]["maximum_absolute_error"] for r in probes), default=0),
        argmax_disagreements=sum(r["parity"]["argmax_disagreements"] for r in probes),
        parity_positions=len(probes) * 8,
        maximum_outside_tolerance_fraction=max((
            r["parity"]["outside_tolerance_fraction"] for r in probes
        ), default=0),
        incremental_cache_maximum_error=max((r["cache_parity"]["maximum_absolute_error"]
            for r in probes if "cache_parity" in r), default=0),
        paired_prefix_comparisons=len(pairs),
        paired_reference_prefix_ce=_mean([_mean(v["reference_probe"]["ce_by_position"]) for v in pairs]),
        paired_generated_prefix_ce=_mean([_mean(v["generated_prefix_probe"]["ce_by_position"]) for v in pairs]),
        paired_prefix_by_offset={offset: dict(
            comparisons=len(values),
            reference_ce=_mean([_mean(v["reference_probe"]["ce_by_position"]) for v in values]),
            generated_prefix_ce=_mean([_mean(v["generated_prefix_probe"]["ce_by_position"]) for v in values]),
        ) for offset, values in by_offset.items()},
        slots=slots,
        causal={kind: dict(
            examples=sum(r["kind"] == kind for r in records),
            mean_example_ce=_mean([r["score"]["mean_ce"] for r in records if r["kind"] == kind]),
        ) for kind in ("adapted_causal", "original_causal")},
    )


def _mean(values):
    return sum(values) / len(values) if values else None


def _median(values):
    values = sorted(values)
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else None


def execute(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    for key in ("experiment", "settings", "dataset", "checkpoint"):
        checked(plan[key])
    settings = read(checked(plan["settings"]))
    policy = Policy(**plan["policy"])
    root = plan_path.parent
    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True)
    lock = root / "writer.lock"
    with lock.open("x") as stream:
        import os
        stream.write(str(os.getpid()))
    meter = None
    try:
        if len(list(attempts.iterdir())) >= plan["max_attempts"]:
            raise BudgetStop("diagnostic retry allowance exhausted")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        folder = attempts / stamp
        folder.mkdir()
        write_json(folder / "resolved_config.json", dict(
            plan=reference(plan_path), executor_sha256=implementation_hash(), **plan,
        ), exclusive=True)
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
            if row["kind"] == "case_completed":
                status["completed_cases"] += 1
            status.update(last_event=row["kind"], parent=row.get("parent"),
                          block=row.get("block"), elapsed_seconds=meter.elapsed_seconds(),
                          charged_work=meter.used)
            atomic_json(root / "status.json", status)
            message = {k: v for k, v in row.items() if k in {
                "kind", "parent", "offset", "block", "stop_reason", "longest_identical_run",
            }}
            message.update(model_calls=meter.used["steps"], completed_cases=status["completed_cases"],
                           total_cases=status["total_cases"])
            if "parity" in row:
                message.update(logit_max_error=row["parity"]["maximum_absolute_error"],
                               argmax_changes=row["parity"]["argmax_disagreements"])
            print(json.dumps(message), flush=True)

        try:
            device = settings["device"]
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; run the diagnostic with GPU access")
            torch.manual_seed(policy.seed)
            print(json.dumps(dict(stage="load_generator", checkpoint=plan["checkpoint"])), flush=True)
            model, tokenizer, export = load_export(checked(plan["checkpoint"]), device, check=meter.check)
            model.requires_grad_(False)
            if export["metadata"]["data_sha256"] != plan["dataset"]["sha256"]:
                raise ValueError("checkpoint/dataset binding differs")
            runner = Diagnostics(model, tokenizer, meter, policy, emit)
            runner.eos = settings["model"]["eos_ids"]
            runner.suppressed = sorted((set(tokenizer.all_special_ids) | set(range(
                len(tokenizer), model.backbone.config.vocab_size
            ))) - set(runner.eos))
            with closing(BlockDataset(checked(plan["dataset"]), settings, meter.check)) as data:
                print(json.dumps(dict(stage="native_probes", cases=len(plan["cases"]))), flush=True)
                with torch.inference_mode():
                    for case in plan["cases"]:
                        parent = data.parent(case["parent"])
                        if parent.split != "dev" or parent.identity != case["record_sha256"]:
                            raise ValueError("diagnostic case changed or is outside development split")
                        runner.case(parent, case)
                del runner, model
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(json.dumps(dict(stage="load_original_causal_control")), flush=True)
                original = load_original(settings["model"], device, getattr(torch, settings["dtype"]), frozen=True)
                runner = Diagnostics(None, tokenizer, meter, policy, emit)
                runner.device = next(original.parameters()).device
                with torch.inference_mode():
                    for case in plan["cases"]:
                        emit(dict(kind="original_causal", parent=case["parent"],
                                  score=runner.causal(original, data.parent(case["parent"]))))
                del original, runner
            report = dict(schema="block8_inference_diagnostic_v1", plan=reference(plan_path),
                          summary=summarize(records), limitations=plan["limitations"],
                          origin=plan["origin"], research_claims=[])
            meter.check_disk(262144)
            write_json(folder / "report.json", report, exclusive=True)
            status.update(status="completed", report=reference(folder / "report.json"))
        except BaseException as exc:
            status.update(status="budget_stopped" if isinstance(exc, BudgetStop) else "failed",
                          error=f"{type(exc).__name__}: {exc}")
            write_json(folder / "failure.json", dict(**status, traceback=traceback.format_exc()), exclusive=True)
        finally:
            meter.close()
            status.update(elapsed_seconds=meter.elapsed_seconds(), charged_work=meter.used,
                          wall_policy=meter.wall_report())
            write_json(folder / "receipt.json", status, exclusive=True)
            atomic_json(root / "status.json", status)
        print(json.dumps(status, indent=2), flush=True)
        return status
    finally:
        lock.unlink()
