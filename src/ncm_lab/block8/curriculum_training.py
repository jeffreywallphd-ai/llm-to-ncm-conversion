"""Shared native losses, complete rollouts, sharded recovery and paired analysis."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace

import torch

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.commitment_probe import periodic_span
from ncm_lab.block8.curriculum_data import FAMILIES, committed_width, parts
from ncm_lab.block8.inference_experiment import repetition
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.opd_training import checkpoint_memory, physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.probe_quality import isolated_function_check
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss, load_codec
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.teacher.model import load_original, prediction_states
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW


def corpus(plan, budget=None):
    if "short_goal" in plan:
        from ncm_lab.block8.short_goal_io import read_index

        return read_index(plan["corpus"], budget=budget)
    return read(runtime.checked(plan["corpus"]))


@torch.inference_mode()
def audit_target_alignment(run, teacher, codec, prompt, answer, fitted):
    """Check absolute positions and suffix invariance at the cache's tensor geometry."""
    start = len(prompt) - 1
    device = teacher.get_input_embeddings().weight.device
    tokens = torch.tensor([prompt + answer[:-1]], device=device)

    def hidden(ids, positions):
        run.charge(source=ids.shape[1], answer=positions, steps=1)
        return teacher.model(input_ids=ids, use_cache=False).last_hidden_state[0]

    original = hidden(tokens, len(answer))
    codes = codec.fine_codes(original[start:].float())
    if not torch.equal(codes.cpu(), fitted):
        raise ValueError("cached teacher codes differ at the registered absolute positions")
    checks = []
    for index in sorted({0, len(answer) // 2, len(answer) - 1}):
        position = start + index
        has_suffix = position + 1 < tokens.shape[1]
        if has_suffix:
            perturbed = tokens.clone()
            perturbed[:, position + 1:] = (perturbed[:, position + 1:] + 1) % teacher.config.vocab_size
            other = hidden(perturbed, len(answer))
            other_codes = codec.fine_codes(other[start:].float())
            if (not torch.equal(original[:position + 1], other[:position + 1])
                    or not torch.equal(codes[:index + 1], other_codes[:index + 1])):
                raise ValueError("same-length future tokens changed a causal teacher target")
            prefix = hidden(tokens[:, :position + 1], index + 1)[-1:]
        else:
            prefix = original[position:position + 1]
        short_code = codec.fine_codes(prefix.float())[0]
        if not bool(torch.isfinite(short_code).all()):
            raise ValueError("nonfinite shortened-prefix teacher code")
        checks.append(dict(index=index, position=position, future_suffix_perturbed=has_suffix,
                           short_prefix_max_abs_error=float((short_code - codes[index]).abs().max())))
    return dict(policy="same_geometry_causal_alignment_v1", cache_exact=True, sample_positions=checks)


def targets(run, plan, *, alignment_ids=(), carried_targets=None, alignment_limit=4):
    if type(alignment_limit) is not int or not 1 <= alignment_limit <= 8:
        raise ValueError("target alignment requires a finite limit between one and eight")
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    original = runtime.checked(plan["original_dataset"])
    data = SimpleNamespace(sha256=plan["original_dataset"]["sha256"])
    codec, receipt = load_codec(runtime.checked(plan["codec"]), settings, data, settings["device"], run.meter.check)
    load_options = {}
    if "short_goal" in plan:
        from functools import partial
        from ncm_lab.block8.short_goal_storage import cold_load_admission

        load_options["load_admission"] = partial(cold_load_admission, run, plan)
    teacher = load_original(settings["model"], settings["device"],
                            getattr(torch, settings["features"]["teacher_dtype"]), frozen=True, **load_options)
    teacher_stamp, codec_stamp = parameter_stamp(teacher), parameter_stamp(codec)
    if any(p.requires_grad or p.grad is not None for m in (teacher, codec) for p in m.parameters()):
        raise ValueError("frozen teacher/codec required")
    metadata_budget = None
    if "short_goal" in plan:
        from ncm_lab.block8.interface_evaluation import EvaluationMeter

        metadata_budget = EvaluationMeter(run)
    refs, rows = {}, corpus(plan, metadata_budget)["records"]
    carried_targets = {} if carried_targets is None else carried_targets
    registered_ids = {row["id"] for row in rows}
    audit_ids = set(alignment_ids)
    if len(audit_ids) > alignment_limit or not audit_ids <= registered_ids:
        raise ValueError("bounded target alignment audit requires owned training IDs")
    if len(carried_targets) > len(rows) or carried_targets.keys() - registered_ids:
        raise ValueError("carried codes must belong to the exact target roster")
    alignment = {}
    for row in sorted(rows, key=lambda record: record["id"] not in audit_ids):
        row_id = row["id"]
        path = (runtime.checked(carried_targets[row_id]) if row_id in carried_targets
                else run.root / "targets" / (row_id + ".json"))
        contract = canonical_hash([plan["corpus"], row, plan["codec"], plan["teacher"]])
        if path.exists():
            saved = read(path)
            if saved["contract"] != contract:
                raise ValueError("cached task target changed")
            runtime.checked(saved["tensor"])
        else:
            run.charge(source=len(row["prompt_ids"]) + len(row["answer_ids"]) - 1,
                       answer=len(row["answer_ids"]), canvas=len(row["answer_ids"]), steps=1)
            with torch.inference_mode():
                states = prediction_states(teacher, row["prompt_ids"], row["answer_ids"])
                fine = codec.fine_codes(states.float()).detach().float().cpu()
            if fine.shape != (len(row["answer_ids"]), settings["architecture"]["latent_width"]) or not bool(fine.isfinite().all()):
                raise ValueError("causally aligned finite fine codes required")
            tensor = run.tensor(path.with_suffix(".pt"), dict(fine=fine))
            run.save(path, dict(contract=contract, tensor=tensor, positions=len(row["answer_ids"]),
                alignment="original causal state P-1+j; pointwise encoder; valid for exact gold prefixes at every offset",
                teacher_frozen=True, codec_frozen=True, original_dataset=reference(original)))
        refs[row_id] = reference(path)
        if row_id in audit_ids:
            fitted = torch.load(runtime.checked(read(path)["tensor"]), map_location="cpu", weights_only=True)["fine"]
            alignment[row_id] = audit_target_alignment(
                run, teacher, codec, row["prompt_ids"], row["answer_ids"], fitted
            )
        run.event("target_parent", completed=len(refs), total=len(rows))
    if parameter_stamp(teacher) != teacher_stamp or parameter_stamp(codec) != codec_stamp:
        raise ValueError("teacher/codec target construction changed parameters")
    result = dict(targets=refs, scales=receipt["scales"], teacher_frozen=True, codec_frozen=True,
                  artifacts=list(refs.values()), pointwise_gold_prefix_reuse=True)
    if audit_ids:
        result["independent_prefix_alignment"] = alignment
        result["carried_targets"] = len(carried_targets)
    return result


def model_fingerprint(model, check=lambda: None):
    """Bounded device-to-CPU tiles; records exact parameters without retaining every export."""
    result = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.is_contiguous():
            raise ValueError("contiguous native parameters required")
        result.update(canonical_hash([name, list(p.shape), str(p.dtype)]).encode())
        flat = p.detach().view(-1)
        count = max(1, 4 * 1024**2 // p.element_size())
        for start in range(0, p.numel(), count):
            check()
            value = flat[start:start + count].to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
            result.update(value)
    return result.hexdigest()


def score_answer(text, row, sandbox, charge):
    if row["domain"] != "code":
        return dict(task_correct=text.strip() == row["answer"].strip(), code=None,
                    criterion="exact requested short answer, ignoring edge whitespace")
    result = isolated_function_check(text, sandbox, "solve", row["tests"], charge)
    if result["status"] == "sandbox_failure":
        raise ValueError("isolated evaluator infrastructure failed: " + result.get("stderr", ""))
    format_ok = bool(re.fullmatch(r"\s*```(?:python|py)\s*\n(?:(?!```).)*```\s*", text, re.S))
    return dict(task_correct=result.get("passed") is True and format_ok, code=result,
                criterion="standalone solve(x) passes eight isolated tests and requested code-only format")


def evaluation_rows(plan, count=None, gate=False):
    rows = corpus(plan)["records"]
    if gate:
        return [r for r in rows if r.get("gate")]
    groups = {family: sorted((r for r in rows if r["split"] == "dev" and r["family"] == family),
        key=lambda r: canonical_hash([plan["policy"]["seed"], r["id"]])) for family in FAMILIES}
    values = [groups[f][i] for i in range(max(map(len, groups.values()))) for f in FAMILIES if i < len(groups[f])]
    return values[:count] if count else values


def evaluate(run, model, tokenizer, plan, policy, arm, step, *, gate=False, final=False):
    model.eval()
    stamp = parameter_stamp(model)
    fingerprint = model_fingerprint(model, run.meter.check)
    rows = evaluation_rows(plan, None if final or gate else policy.intermediate_dev, gate)
    label = f"{arm}-step-{step:06d}-{fingerprint[:16]}"
    directory = run.root / "evaluations" / label
    manifest = directory / "manifest.json"
    if manifest.exists():
        value = read(manifest)
        if value["weights_sha256"] != fingerprint:
            raise ValueError("evaluation weights changed")
        for ref in value["cases"]:
            runtime.checked(ref)
        return reference(manifest)
    eos = plan["eos_ids"]
    suppressed = sorted((set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size))) - set(eos))
    refs, summaries = [], {}
    for width in ((2,) if gate else (1, 2, 4, 8)):
        outcomes = []
        for row in rows:
            path = directory / f"width-{width}" / (row["id"] + ".json")
            contract = canonical_hash([run.plan_ref, fingerprint, row, width, policy.generation_cap])
            if path.exists():
                saved = read(path)
                if saved["contract"] != contract or saved["sha256"] != canonical_hash(saved["row"]):
                    raise ValueError("cached evaluation case changed")
                outcome = saved["row"]
            else:
                seen = []
                previous = model.diagnostic_observer
                model.diagnostic_observer = lambda level, slots, *_: seen.append((level, slots))
                try:
                    generated = generate_committing(model, row["prompt_ids"],
                        dict(max_new_tokens=policy.generation_cap, max_blocks=policy.generation_cap // width), eos,
                        commit_tokens=width, max_context_tokens=read(runtime.checked(plan["inputs"]["settings"]))["data"]["max_context_tokens"],
                        suppressed_ids=suppressed, charge=run.charge)
                finally:
                    model.diagnostic_observer = previous
                if seen != list(enumerate(model.architecture.resolutions)) * generated["blocks"]:
                    raise ValueError("all32 updates required for every full-canvas proposal")
                text = tokenizer.decode(generated["token_ids"], skip_special_tokens=True)
                scoring = score_answer(text, row, plan["sandbox"], run.charge)
                outcome = dict(id=row["id"], group_id=row["group_id"], domain=row["domain"], family=row["family"],
                    commit_tokens=width, text=text, generation=generated, **scoring,
                    complete_correct=scoring["task_correct"] and generated["stop_reason"] == "eos",
                    exact_reference_tokens=generated["token_ids"] == row["answer_ids"],
                    periodic_span32=periodic_span(generated["token_ids"]) >= 32, **repetition(generated["token_ids"]))
                run.save(path, dict(contract=contract, row=outcome, sha256=canonical_hash(outcome)))
            outcomes.append(outcome)
            refs.append(reference(path))
            run.event("evaluation_case", arm=arm, step=step, commit_tokens=width, completed=len(outcomes), total=len(rows))
        code = [r for r in outcomes if r["domain"] == "code"]
        summaries[str(width)] = dict(examples=len(outcomes), complete_correct=sum(r["complete_correct"] for r in outcomes),
            task_correct=sum(r["task_correct"] for r in outcomes), eos=sum(r["generation"]["eos_genuine"] for r in outcomes),
            code_cases=len(code), code_pass=sum(r["code"].get("passed") is True for r in code),
            code_unadmitted=sum(not r["code"].get("executed") for r in code),
            runs32=sum(r["longest_identical_run"] >= 32 for r in outcomes),
            periodic32=sum(r["periodic_span32"] for r in outcomes), exact_reference=sum(r["exact_reference_tokens"] for r in outcomes))
    summary = summaries["2"] if gate else None
    passed = (summary["complete_correct"] >= policy.minimum_gate
              and (not policy.require_all_code or summary["code_pass"] == summary["code_cases"] == 4)) if gate else None
    if parameter_stamp(model) != stamp:
        raise ValueError("complete-answer evaluation changed parameters")
    run.save(manifest, dict(weights_sha256=fingerprint, plan=run.plan_ref, arm=arm, step=step,
        cases=refs, summaries=summaries, gate_passes=passed,
        scope="Held-in complete-answer learnability" if gate else "Held-out synthetic instances of shared task families; narrow generalization"))
    return reference(manifest)


def baseline(run, plan, policy):
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings)
    model.requires_grad_(False)
    measured = evaluate(run, model, tokenizer, plan, policy, "baseline", 0, final=True)
    return dict(evaluation=measured, artifacts=[measured], optimizer_updates=0)


def prune_recoveries(run, arm, current=None, retire=False):
    """Only this experiment's successful-stage recovery shards, with retained manifests."""
    for path in (run.root / "attempts" / arm).glob("*/checkpoints/version-*/manifest.json"):
        owner = path.parent.parent.parent
        if owner != run.path:
            receipt = owner / "receipt.json"
            if not receipt.exists() or read(receipt)["status"] != "completed":
                continue  # Failed/interrupted attempt states remain intact.
        if not retire and current and path.resolve() == Path(current["manifest"]).resolve():
            continue
        saved = read(path)
        marker = path.parent / "retired.json"
        if marker.exists():
            continue
        run.save(marker, dict(reason="superseded after verified checkpoint" if not retire else "completed stage exported",
            manifest=reference(path), final_export=retire if isinstance(retire, dict) else None))
        for name in saved["files"]:
            candidate = (path.parent / name).resolve()
            if not candidate.is_relative_to(path.parent.resolve()):
                raise ValueError("recovery shard path escapes stage")
            candidate.unlink(missing_ok=True)


def train(run, plan, policy, arm):
    from ncm_lab.block8.curriculum import result
    from ncm_lab.block8.runtime import admission
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    sidecar = run.root / f"recovery-{arm}.json"
    if sidecar.exists() and read(sidecar).get("retired_after_success"):
        completed = read(sidecar)["completed_result"]
        for ref in completed["artifacts"]:
            runtime.checked(ref)
        prune_recoveries(run, arm, retire=completed["export"])
        return completed
    options = policy.optimization(arm == "gate")
    configured = dict(settings, training=asdict(options), identity=plan["identity"], implementation_sha256=implementation_hash())
    run.charge_logical(65536)
    admission(run, configured, training=True)
    labels = result(run.root, "targets", plan)
    if not labels:
        raise ValueError("sealed frozen targets required")
    records = {r["id"]: r for r in corpus(plan)["records"]}
    torch.manual_seed(policy.seed)
    sampler = random.Random(policy.seed)
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings)
    optimizer = TiledAdamW(model.named_parameters(), lr=options.learning_rate, new_lr=options.new_learning_rate,
        weight_decay=options.weight_decay, tile_elements=options.optimizer_tile_elements, seed=options.optimizer_seed)
    schedule = Schedule(options.steps, options.warmup_steps, options.minimum_lr_ratio)
    peaks = [g["lr"] for g in optimizer.groups]
    metadata = dict(schema="block8_complete_answer_recovery_v1", plan=run.plan_ref, arm=arm,
        initial=plan["checkpoint"], corpus=plan["corpus"], targets=reference(run.root / "results-targets.json"),
        optimization=asdict(options), draws=canonical_hash(plan["gate_draws"] if arm == "gate" else plan["draws"]))
    identity = canonical_hash(metadata)
    state = dict(step=0, supervised_positions=0, terminal_anchors=0, scheduler=schedule.state(peaks, 0),
        consecutive=0, gate_passed=False, last_gate_step=-1, evaluations=[])
    recovery = None
    if sidecar.exists():
        saved = read(sidecar)
        if saved.get("retired_after_success"):
            raise ValueError("completed stage recovery retired; use its preserved export")
        reader = CheckpointReader(runtime.checked(saved["checkpoint"]), identity=identity, check=run.meter.check)
        if reader.materialize(reader.field("metadata")) != metadata:
            raise ValueError("recovery semantic contract differs")
        reader.load_model(model)
        state = reader.materialize(reader.field("training"))
        if state["scheduler"] != schedule.state(peaks, state["step"]):
            raise ValueError("recovery scheduler differs")
        if state["step"]:
            schedule.apply(optimizer, peaks, state["step"])
        reader.load_optimizer(optimizer)
        restore_rng(reader.materialize(reader.field("rng")), sampler)
        recovery = saved["checkpoint"]

    def save():
        nonlocal recovery
        run.event("checkpoint_writing", arm=arm, step=state["step"], allocator=checkpoint_memory(model))
        saved = save_checkpoint(run.path / "checkpoints", recovery_payload(model, optimizer, identity, metadata, state, sampler),
                                meter=run.meter, shard_bytes=options.shard_bytes)
        recovery = reference(saved["manifest"])
        run.save(sidecar, dict(checkpoint=recovery, step=state["step"]), replace=True)
        prune_recoveries(run, arm, recovery)
        run.event("recovery_checkpoint", arm=arm, step=state["step"], checkpoint=recovery)

    def measure(final=False):
        ref = evaluate(run, model, tokenizer, plan, policy, arm, state["step"], gate=arm == "gate", final=final)
        if ref not in state["evaluations"]:
            state["evaluations"].append(ref)
        value = read(runtime.checked(ref))
        if arm == "gate" and state["last_gate_step"] != state["step"]:
            state["consecutive"] = state["consecutive"] + 1 if value["gate_passes"] else 0
            state["gate_passed"] = state["consecutive"] >= policy.consecutive_gate
            state["last_gate_step"] = state["step"]
            run.event("complete_answer_gate", step=state["step"], passed=state["gate_passed"],
                      consecutive=state["consecutive"], summary=value["summaries"]["2"])
        model.train()
        return ref

    if state["step"] == 0:
        measure()
    estimator = StepEstimate(options.steps, state["step"])
    draws = plan["gate_draws"] if arm == "gate" else plan["draws"]
    model.train()
    while state["step"] < options.steps and not state["gate_passed"]:
        step = state["step"] + 1
        width = committed_width(arm, step, policy.curriculum_first, policy.curriculum_second)
        batch = draws[step - 1]
        positions = sum(d["length"] for d in batch)
        optimizer.zero_grad()
        totals, update_counts = Counter(), Counter()
        for draw in batch:
            row = records[draw["id"]]
            target = read(runtime.checked(labels["targets"][row["id"]]))
            fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
            if fine.requires_grad or fine.shape != (len(row["answer_ids"]), model.architecture.latent_width):
                raise ValueError("detached aligned task codes required")
            for start, context, answer in parts(row, draw, width):
                target_values = torch.zeros(1, 8, fine.shape[-1], device=settings["device"], dtype=next(model.parameters()).dtype)
                target_values[0, :len(answer)] = fine[start:start + len(answer)].to(target_values)
                run.charge(source=len(context) + 8, answer=len(answer), canvas=8, steps=1)
                run.charge(source=len(context) + len(answer) - 1, answer=len(answer), steps=1)
                with physical_updates(model):
                    loss, components, counts = example_loss(model, context, answer, target_values, labels["scales"], options)
                if not bool(loss.isfinite()) or len(counts) != 16:
                    raise ValueError("finite all-level native loss required")
                weight = len(answer) / positions
                run.charge(steps=1)  # One bounded backward operation, including native recomputation.
                (loss * weight).backward()
                for key, value in components.items():
                    totals[key] += float(value.detach()) * weight
                totals["objective"] += float(loss.detach()) * weight
                update_counts["native_views"] += 1
            state["terminal_anchors"] += int(row["answer_ids"][draw["start"] + draw["length"] - 1] in plan["eos_ids"])
        gradient = optimizer.check_gradients()
        gate_gradients = model.gates.grad.detach().float().tolist()
        gradient.clip_(options.gradient_clip)
        schedule.apply(optimizer, peaks, step)
        optimizer.step(gradient)
        optimizer.zero_grad()
        state["step"], state["scheduler"] = step, schedule.state(peaks, step)
        state["supervised_positions"] += positions
        metric = dict(step=step, commit_tokens=width, losses=dict(totals), gradient_norm=gradient.norm,
            gate_gradients=gate_gradients, scheduler=state["scheduler"], progress=estimator.advance(step),
            supervised_positions=state["supervised_positions"], terminal_anchors=state["terminal_anchors"],
            draws=batch, native_views=update_counts["native_views"])
        run.charge_logical(16384)
        with (run.path / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metric, allow_nan=False) + "\n")
            stream.flush()
        print(format_step("complete_" + arm, metric, options.steps), flush=True)
        run.event("optimizer_step", arm=arm, step=step, target=options.steps, commit_tokens=width)
        interval = policy.gate_interval if arm == "gate" else policy.validation_interval
        if step % interval == 0 or step == options.steps:
            measure(final=step == options.steps)
        if step == min(10, options.steps) or step % options.checkpoint_interval == 0 or step == options.steps or state["gate_passed"]:
            save()
    if not recovery or read(sidecar)["step"] != state["step"]:
        save()
    if arm == "gate" and not state["gate_passed"]:
        return dict(gate_passed=False, completed_steps=state["step"], recovery=recovery,
                    evaluations=state["evaluations"], artifacts=state["evaluations"], arms_unlaunched=True)
    exported = _save_candidate(model, configured, SimpleNamespace(sha256=plan["corpus"]["sha256"],
        manifest=dict(template_sha256=corpus(plan)["template_sha256"])), run, EXPORT, state["step"],
        0.0, dict(curriculum_plan=run.plan_ref, arm=arm, codec=plan["codec"],
                  selection_rule="fixed terminal step or prespecified held-in gate; no dev selection"))
    # Export and all measurements must be sealed before retiring successful-stage optimizer shards.
    completed = dict(gate_passed=state["gate_passed"] if arm == "gate" else None, completed_steps=state["step"],
        export=exported, evaluations=state["evaluations"], supervised_positions=state["supervised_positions"],
        terminal_anchors=state["terminal_anchors"], artifacts=[exported, *state["evaluations"]],
        initialization=plan["checkpoint"], optimizer_recovery_retired_after_success=True)
    run.save(sidecar, dict(retired_after_success=True, step=state["step"], final_export=exported,
                           recovery_manifest=recovery, completed_result=completed), replace=True)
    prune_recoveries(run, arm, retire=exported)
    return completed


def compare(run, plan, policy):
    from ncm_lab.block8.curriculum import result
    from ncm_lab.block8.panel_statistics import holm, mcnemar, percentile
    values = {arm: result(run.root, arm, plan) for arm in ("baseline", "direct", "curriculum")}
    reports = {arm: read(runtime.checked(value["evaluation"] if arm == "baseline" else value["evaluations"][-1]))
               for arm, value in values.items()}
    cases = {}
    for arm, report in reports.items():
        cases[arm] = [read(runtime.checked(ref))["row"] for ref in report["cases"]]
    primary = {}
    for width in (2, 4, 8):
        rows = {arm: [r for r in cases[arm] if r["commit_tokens"] == width] for arm in cases}
        ids = [r["id"] for r in rows["direct"]]
        if any([r["id"] for r in rows[a]] != ids for a in rows):
            raise ValueError("paired task evaluation roster differs")
        difference = [int(a["complete_correct"]) - int(b["complete_correct"])
                      for a, b in zip(rows["curriculum"], rows["direct"], strict=True)]
        new, lost = difference.count(1), difference.count(-1)
        primary[str(width)] = dict(difference=sum(difference) / len(difference), differences=difference,
            new_correct=new, lost_correct=lost, exact_mcnemar_p=mcnemar(new, lost))
    rng = random.Random(policy.seed)
    lengths = len(primary["8"]["differences"])
    reference_rows = [r for r in cases["direct"] if r["commit_tokens"] == 8]
    strata = {family: [i for i, r in enumerate(reference_rows) if r["family"] == family] for family in FAMILIES}
    draws = {key: [] for key in primary}
    run.charge(steps=policy.bootstrap_resamples)
    for i in range(policy.bootstrap_resamples):
        indices = [rng.choice(group) for group in strata.values() for _ in group]
        for key, value in primary.items():
            draws[key].append(sum(value["differences"][j] for j in indices) / lengths)
        if (i + 1) % 100 == 0:
            run.event("paired_resamples", completed=i + 1, total=policy.bootstrap_resamples)
    adjusted = holm({k: v["exact_mcnemar_p"] for k, v in primary.items()})
    for key, value in primary.items():
        alpha = .05 / 3
        interval = [percentile(draws[key], alpha / 2), percentile(draws[key], 1 - alpha / 2)]
        if not value["new_correct"] + value["lost_correct"]:
            bound = 1 - alpha ** (1 / lengths)
            interval = [-bound, bound]
        value.update(interval=interval, interval_level=1 - alpha, holm_p_three_widths=adjusted[key])
        value.pop("differences")
    if values["direct"]["supervised_positions"] != values["curriculum"]["supervised_positions"] or values["direct"]["terminal_anchors"] != values["curriculum"]["terminal_anchors"]:
        raise ValueError("paired token/EOS budgets differ")
    return dict(primary_curriculum_minus_direct=primary, summaries={k: v["summaries"] for k, v in reports.items()},
        identical_supervised_positions=values["direct"]["supervised_positions"], identical_EOS_anchors=values["direct"]["terminal_anchors"],
        artifacts=[reference(run.root / f"results-{a}.json") for a in values], automatic_winner=None,
        scope="Synthetic shared-family parameter/wording generalization; one training seed per arm; no broad model-quality claim")
