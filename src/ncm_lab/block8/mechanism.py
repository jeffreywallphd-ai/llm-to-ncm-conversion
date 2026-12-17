"""Frozen native hierarchy: causal-target audit and one/eight-token commitment."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import sqlite3
import statistics
import traceback
import uuid

from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.panel_statistics import MODELS, holm, mcnemar, percentile
from ncm_lab.runtime.budget import Budget, BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference, write_json

SCHEMA = "block8_mechanism_plan_v1"
MODULE = "ncm_lab.block8.mechanism"


@dataclass(frozen=True)
class Policy:
    audit_parents: int = 32
    commit_examples: int = 64
    max_new_tokens: int = 256
    samples: int = 8
    seed: int = 20261203
    bootstrap_resamples: int = 10000
    max_attempts: int = 2
    max_stall_seconds: int = 14400
    first_slot_tolerance: float = 0.005
    decomposition_tolerance: float = 0.000005

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key.endswith("tolerance"):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError("finite positive numerical tolerance required")
            elif type(value) is not int or value <= 0:
                raise ValueError("positive finite diagnostic policy required")
        if (self.audit_parents > 32 or self.commit_examples > 64 or self.audit_parents > self.commit_examples
                or self.max_new_tokens > 256 or self.max_new_tokens % 8 or self.samples != 8
                or self.bootstrap_resamples > 10000 or self.max_attempts > 2 or self.max_stall_seconds > 14400):
            raise ValueError("diagnostic policy exceeds reviewed bounds")


def jobs():
    return (*("native-" + m for m in MODELS), "teacher", "audit",
            *(f"commit-{m}-{n}" for m in MODELS for n in (8, 1)), "compare")


def _old_pilot(path):
    value = runtime.small_json(path, 8 * 1024**2)
    content = dict(value)
    identity = content.pop("identity")
    if value["schema"] != "block8_hierarchy_opd_plan_v1" or canonical_hash(content) != identity:
        raise ValueError("unchanged source pilot required")
    return value


def prepare_cohort(pilot, settings, policy, fixture_cohort=None):
    """At most2GiB index plus512MiB bounded metadata; no locked-test payload."""
    from ncm_lab.stage3.source_index import SourceIndex

    dataset = runtime.small_json(runtime.checked(pilot["dataset"]))
    cases = pilot["dev_cases"]
    if len(cases) < policy.commit_examples or len(cases) > 128:
        raise ValueError("bounded original development cohort required")
    selected = cases[:policy.commit_examples]
    if fixture_cohort:
        if not settings["model"].get("fixture"):
            raise ValueError("fixture cohort forbidden for real models")
        records = runtime.small_json(fixture_cohort)["records"]
        parents = {r["parent"]: r["record"] for r in records}
        index_bytes = 0
    else:
        index = (Path(pilot["dataset"]["manifest"]).parent / dataset["parents_file"]).resolve()
        index_bytes = index.stat().st_size
        if (index.parent != Path(pilot["dataset"]["manifest"]).parent.resolve()
                or index_bytes > 2 * 1024**3 or digest(index) != dataset["parents_sha256"]):
            raise ValueError("source parent index changed or exceeds2GiB read admission")
        codec = SourceIndex(max_payload_bytes=min(dataset["policy"]["max_row_bytes"], 1024**2))
        parents = {}
        with sqlite3.connect(index.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            for case in selected:
                row = db.execute("SELECT split,payload,sha FROM parents WHERE id=?", (case["parent"],)).fetchone()
                if not row or row[0] != "dev":
                    raise ValueError("diagnostics require original dev parents only")
                record = codec.decode(row[1])
                if canonical_hash(record) != row[2]:
                    raise ValueError("source parent payload changed")
                parents[case["parent"]] = record
    rows, seen = [], set()
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    for case in selected:
        record = parents[case["parent"]]
        vocabulary = settings["model"]["config"]["vocab_size"] if settings["model"].get("fixture") else 151936
        runtime._tokens(record["prompt_ids"], settings["data"]["max_prompt_tokens"], vocabulary)
        runtime._tokens(record["answer_ids"], settings["data"]["max_answer_tokens"], vocabulary)
        if (record["split"] != "dev" or canonical_hash(record) != case["record_sha256"]
                or record["group_id"] != case["group_id"] or record["group_id"] in seen
                or not record["eos_genuine"] or record["censored"]
                or record["answer_ids"][-1] not in eos or any(t in eos for t in record["answer_ids"][:-1])
                or len(record["prompt_ids"]) + policy.max_new_tokens + 7 > settings["data"]["max_context_tokens"]):
            raise ValueError("cohort identity,group,EOS or fullcanvas headroom differs")
        seen.add(record["group_id"])
        rows.append(dict(case_id="parent-" + str(case["parent"]), parent=case["parent"],
                         group_id=record["group_id"], length_band=case["length_band"], record=record))
    encoded = len(json.dumps(rows).encode())
    if encoded > 8 * 1024**2:
        raise BudgetStop("finite cohort serialization allowance exhausted")
    return dict(schema="block8_mechanism_cohort_v1", cases=rows, index_bytes_hashed=index_bytes,
                preparation_read_bounds=dict(index=2 * 1024**3, metadata=512 * 1024**2),
                preparation_output_bound=32 * 1024**2, locked_test_used=False)


def make_plan(evaluation, pilot, output, policy=Policy(), fixture_cohort=None):
    evaluation, pilot, output = Path(evaluation).resolve(), Path(pilot).resolve(), Path(output).resolve()
    _, prior, _ = runtime.load_plan(evaluation.parent)
    parent = _old_pilot(pilot)
    settings = runtime.small_json(runtime.checked(prior["inputs"]["settings"]))
    if prior["dataset"] != parent["dataset"] or parent["parent_settings"] != prior["inputs"]["settings"]:
        raise ValueError("pilot/evaluation dataset or settings differ")
    if not settings["model"].get("fixture") and policy != Policy():
        raise ValueError("real diagnostic policy is fixed before outputs")
    inputs = dict(evaluation=reference(evaluation), pilot=reference(pilot), settings=prior["inputs"]["settings"])
    if (output / "plan.json").exists():
        _, old, _ = load_plan(output)
        if old["inputs"] != inputs or old["policy"] != asdict(policy):
            raise ValueError("sealed diagnostic inputs/policy changed")
        return output / "plan.json"
    cohort = prepare_cohort(parent, settings, policy, fixture_cohort)
    with runtime.kernel_lock(output / "writer.lock"):
        cohort_path = output / "cohort.json"
        write_json(cohort_path, cohort, exclusive=True)
        candidates = sorted(cohort["cases"], key=lambda c: canonical_hash([policy.seed, c["record"]]))[:policy.audit_parents]
        contexts = [dict(case_id=c["case_id"], start=start, id=c["case_id"] + "-" + str(start))
                    for c in candidates for start in sorted({0, ((len(c["record"]["answer_ids"]) - 1) // 16) * 8})]
        core = dict(inputs=inputs, models=prior["models"], dataset=prior["dataset"], teacher=parent.get("teacher"),
            cohort=reference(cohort_path), contexts=contexts, policy=asdict(policy),
            initial_executor=runtime.snapshot(output), asset_root=prior["asset_root"],
            origin=prior["origin"], jobs=list(jobs()),
            reserve_free_bytes=1 if settings["model"].get("fixture") else 50000000000,
            clock_policy="FullBlock8 fourhour durable-progress inactivity, elapsed observations; absolutehour checks disabled",
            hypotheses=dict(conditioning="conditional target variation is diagnostic, not an architecture floor",
                commitment="all8 positions/all32updates computed; emit1versus8 before native feedback",
                primary="paired run>=32 difference commit1-minus8 permodel;threecontrasts Holm and98.333%intervals",
                secondary="EOS,empty,referenceagreement,syntax,length;not verified semantic correctness",
                precision="raw fullvocabulary KL;inference sampling suppressesspecials;teacher uses original frozen dtype",
                mixture="8 independent-slot T1 counterfactuals,conditionalon surviving genuineEOS;not greedy policy variance"),
            limits=dict(per_attempt_calls=125000, per_model_calls=250000, aggregate_calls=300000,
                per_attempt_source_positions=90000000, per_model_source_positions=180000000,
                aggregate_source_positions=200000000, per_attempt_answer_canvas=500000,
                per_model_answer_canvas=1000000, aggregate_answer_canvas=2000000,
                per_attempt_storage=12 * 1024**3, per_model_storage=24 * 1024**3,
                aggregate_storage=32 * 1024**3, per_attempt_writes=20 * 1024**3,
                per_model_writes=40 * 1024**3, aggregate_writes=60 * 1024**3,
                max_worker_log_bytes=8 * 1024**2))
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema="block8_mechanism_resolved_v1", **core), exclusive=True)
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        plan["identity"] = canonical_hash(plan)
        write_json(output / "plan.json", plan, exclusive=True)
        return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    content = dict(plan)
    identity = content.pop("identity")
    if plan["schema"] != SCHEMA or canonical_hash(content) != identity:
        raise ValueError("immutable mechanism plan changed")
    core = {k: v for k, v in content.items() if k not in {"schema", "resolved_config"}}
    if runtime.small_json(runtime.checked(plan["resolved_config"])) != dict(schema="block8_mechanism_resolved_v1", **core):
        raise ValueError("resolved mechanism configuration changed")
    for ref in [*plan["inputs"].values(), plan["cohort"], plan["initial_executor"]]:
        runtime.checked(ref)
    _, prior, _ = runtime.load_plan(Path(runtime.checked(plan["inputs"]["evaluation"])).parent)
    if prior["models"] != plan["models"] or prior["dataset"] != plan["dataset"] or plan["jobs"] != list(jobs()):
        raise ValueError("diagnostic model/data/jobs changed")
    policy = Policy(**plan["policy"])
    cohort = runtime.small_json(runtime.checked(plan["cohort"]), 8 * 1024**2)
    if len(cohort["cases"]) != policy.commit_examples or cohort["locked_test_used"]:
        raise ValueError("cohort count/scope changed")
    return path, plan, policy


class Run(runtime.PanelRun):
    def storage(self, additional):
        super().storage(additional)
        if shutil.disk_usage(self.root).free < self.plan["reserve_free_bytes"] + additional:
            raise BudgetStop("diagnostic free-disk reserve exhausted")

    def start(self):
        self.path.mkdir(parents=True)
        for model, folder in ((False, "all"), (True, self.name)):
            value = runtime.phase_budget(self.plan, model)
            value = Budget(**dict(asdict(value), phase_id="mechanism-" + value.phase_id))
            self.meters.append(runtime.KernelMeter(value, self.path, self.root / "ledgers" / folder))
        self.writers = runtime.writers(self.root, self.name, self.plan, self.id)
        self.storage(0)
        for writer in self.writers:
            runtime.logical_write(writer, runtime.RECEIPT_BYTES)
        self.receipt_reserved = True
        self.save(self.path / "resolved_config.json", dict(plan=reference(self.root / "plan.json"),
            name=self.name, budgets=[asdict(m.budget) for m in self.meters], source=implementation_hash()))

    def tensor(self, path, tensors):
        import torch
        path = Path(path)
        size = sum(t.numel() * t.element_size() for t in tensors.values()) + 65536
        self.storage(2 * size)
        if sum(self.shared_sizes.values()) + size > self.plan["limits"]["per_attempt_storage"]:
            raise BudgetStop("finite diagnostic tensor allowance exhausted")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            # The caller has no committed JSON item; retain its interrupted tensor
            # instead of replacing a published item or blocking the reviewed retry.
            orphan = self.path / "orphans" / (path.name + "." + uuid.uuid4().hex)
            orphan.parent.mkdir(parents=True, exist_ok=True)
            path.rename(orphan)
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
        with self.writers[0].account(path, size), self.writers[1].account(path, size):
            with temporary.open("xb") as stream:
                torch.save(tensors, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, path)
            temporary.unlink()
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        self.shared_sizes[str(path)] = path.stat().st_size
        return reference(path)


def cohort(plan):
    return runtime.small_json(runtime.checked(plan["cohort"]), 8 * 1024**2)["cases"]


def frozen_model(plan, name):
    from ncm_lab.block8.pilot import warm_model
    settings = runtime.small_json(runtime.checked(plan["inputs"]["settings"]))
    model, tokenizer = warm_model(dict(checkpoint=plan["models"][name], dataset=plan["dataset"]), settings)
    model.requires_grad_(False).eval()
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("frozen parameter-only inference required")
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    suppressed = sorted((set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size))) - set(eos))
    return model, tokenizer, settings, eos, suppressed


def parameter_stamp(model):
    return {name: (p.data_ptr(), p._version, tuple(p.shape)) for name, p in model.named_parameters()}


def contract(plan, name, key):
    return canonical_hash([plan["identity"], name, key])


def saved_item(path, plan, name, key):
    value = runtime.small_json(path)
    if value["contract"] != contract(plan, name, key) or value["sha256"] != canonical_hash(value["row"]):
        raise ValueError("diagnostic committed item changed")
    for ref in value["row"].get("tensor_refs", {}).values():
        runtime.checked(ref)
    return value["row"]


def save_item(run, path, key, row):
    row = dict(row, producer_sha256=implementation_hash())
    run.save(path, dict(contract=contract(run.plan, run.name, key), row=row, sha256=canonical_hash(row)))


def truncate(tokens, eos):
    return tokens[:next((i + 1 for i, t in enumerate(tokens) if t in eos), len(tokens))]


def native_collection(run, plan, policy, name):
    import torch
    rows = []
    parents = {c["case_id"]: c for c in cohort(plan)}
    model = None
    try:
        for context in plan["contexts"]:
            key = context["id"]
            path = run.root / "cases" / run.name / (key + ".json")
            if path.exists():
                row = saved_item(path, plan, run.name, key)
            else:
                if model is None:
                    run.event("loading_model")
                    model, _, settings, eos, suppressed = frozen_model(plan, name)
                    stamp = parameter_stamp(model)
                record = parents[context["case_id"]]["record"]
                start = context["start"]
                ids = record["prompt_ids"] + record["answer_ids"][:start]
                truth = record["answer_ids"][start:start + 8]
                observed = []
                model.diagnostic_observer = lambda level, slots, *_: observed.append((level, slots))
                tokens = torch.tensor([ids], device=next(model.parameters()).device)
                run.charge(source=len(ids) + 8, answer=8, canvas=8, steps=1)
                with torch.inference_mode():
                    output = model(tokens, torch.ones_like(tokens, dtype=torch.bool))
                    logits = model.backbone.lm_head(output.answer_states)[0].float()
                    if logits.shape != (8, model.backbone.config.vocab_size) or not bool(logits.isfinite().all()):
                        raise ValueError("finite full8slot vocabulary required")
                    logp = logits.log_softmax(-1).cpu()
                    masked = logits.clone()
                    masked[:, suppressed] = -torch.inf
                    predictions = masked.argmax(-1).tolist()
                    probabilities = masked.double().softmax(-1).cpu()
                    generator = torch.Generator().manual_seed(int(canonical_hash([policy.seed, name, key])[:15], 16))
                    samples = torch.multinomial(probabilities, policy.samples, replacement=True, generator=generator).T.tolist()
                if observed != list(enumerate(model.architecture.resolutions)) or len(output.trace) != 36:
                    raise ValueError("all32 physical refinements and36layers required")
                tensor = run.tensor(path.with_suffix(".pt"), dict(log_probs=logp))
                row = dict(context=context, model=name, context_ids=ids, reference_ids=truth,
                    policy_predictions=predictions, greedy=truncate(predictions, eos),
                    samples=[truncate(t, eos) for t in samples], tensor_refs=dict(native=tensor),
                    physical_updates=observed, teacher_or_codec_in_native_forward=False,
                    probability_scope="rawfullvocab;counterfactual samplerusespolicy-suppressedT1independent slots")
                save_item(run, path, key, row)
            rows.append(reference(path))
            run.event("native_context", completed=len(rows), total=len(plan["contexts"]))
        return dict(model=plan["models"][name], contexts=rows, frozen=True, optimizer_updates=0)
    finally:
        if model is not None:
            model.diagnostic_observer = None
            if parameter_stamp(model) != stamp or any(p.grad is not None for p in model.parameters()):
                raise ValueError("native inference changed parameters/gradients")


def score_teacher(run, plan, policy):
    import torch
    from ncm_lab.block8.mechanism_math import ConditionalAccumulator
    from ncm_lab.teacher.model import load_original, prediction_states

    settings = runtime.small_json(runtime.checked(plan["inputs"]["settings"]))
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    native = {name: result(run.root, "native-" + name, plan)["contexts"] for name in MODELS}
    teacher = None
    refs = []
    try:
        for index, context in enumerate(plan["contexts"]):
            key = context["id"]
            path = run.root / "cases" / run.name / (key + ".json")
            if path.exists():
                row = saved_item(path, plan, run.name, key)
            else:
                if teacher is None:
                    run.event("loading_original_teacher")
                    teacher = load_original(settings["model"], settings["device"],
                        getattr(torch, settings["features"]["teacher_dtype"]), frozen=True)
                    if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
                        raise ValueError("original teacher must be frozen")
                    stamp = parameter_stamp(teacher)

                def score(ids, tokens):
                    if not tokens or tokens != truncate(tokens, eos):
                        raise ValueError("no postEOS teacher queries permitted")
                    run.charge(source=len(ids) + len(tokens) - 1, answer=len(tokens), canvas=len(tokens), steps=1)
                    with torch.inference_mode():
                        states = prediction_states(teacher, ids, tokens)
                        q = teacher.lm_head(states).float().log_softmax(-1).cpu()
                    if q.shape != (len(tokens), teacher.config.vocab_size) or not bool(q.isfinite().all()):
                        raise ValueError("P_minus_one_plus_j teacher geometry/finitevalues required")
                    return q

                measures, tensors = {}, {}
                first = read(runtime.checked(native[MODELS[0]][index]))["row"]
                if first["context"] != context:
                    raise ValueError("native context order differs from frozen plan")
                reference_q = score(first["context_ids"], first["reference_ids"])
                tensors["reference"] = run.tensor(path.with_name(key + "-reference.pt"), dict(log_probs=reference_q))
                for name in MODELS:
                    query = read(runtime.checked(native[name][index]))["row"]
                    if query["context_ids"] != first["context_ids"] or query["reference_ids"] != first["reference_ids"]:
                        raise ValueError("matched native context identity differs")
                    logp = torch.load(runtime.checked(query["tensor_refs"]["native"]), map_location="cpu", weights_only=True)["log_probs"]
                    accumulator = ConditionalAccumulator(logp.detach(), query["policy_predictions"], len(query["greedy"]), eos,
                                                         tolerance=policy.decomposition_tolerance)
                    accumulator.add(reference_q, query["reference_ids"], "reference")
                    accumulator.add(score(query["context_ids"], query["greedy"]), query["greedy"], "greedy")
                    for sampled in query["samples"]:
                        accumulator.add(score(query["context_ids"], sampled), sampled, "sample")
                    summary, qbar = accumulator.finish()
                    if summary["slots"][0]["target_variation"] > policy.first_slot_tolerance:
                        raise ValueError("teacher first-slot variation exceeds declared numerical tolerance")
                    summary["workflow_first_slot_tolerance"] = policy.first_slot_tolerance
                    measures[name] = summary
                    tensors[name] = run.tensor(path.with_name(key + "-" + name + ".pt"), dict(qbar=qbar))
                row = dict(context=context, measurements=measures, tensor_refs=tensors,
                    teacher_frozen=True, teacher_dtype=settings["features"]["teacher_dtype"],
                    alignment="stateP-1+j predicts validtokenj;no padding/postEOS targets",
                    mixture="8counterfactual independentlysampled slot-prefixes,conditionedon survival;notgreedypolicyvariance")
                save_item(run, path, key, row)
            refs.append(reference(path))
            run.event("teacher_context", completed=len(refs), total=len(plan["contexts"]))
        return dict(contexts=refs, original_teacher_frozen=True, teacher_student_process_separation=True,
                    optimizer_updates=0, dependencies={"native-" + m: reference(run.root / f"results-native-{m}.json")
                                                       for m in MODELS})
    finally:
        if teacher is not None and (parameter_stamp(teacher) != stamp or any(p.grad is not None for p in teacher.parameters())):
            raise ValueError("teacher inference changed parameters/gradients")
        teacher = None


def commitment(run, plan, policy, name, width):
    from ncm_lab.block8.commitment import generate_committing
    from ncm_lab.block8.inference_experiment import repetition
    from ncm_lab.block8.pilot_eval import objective_score
    from ncm_lab.data.records import Example
    import torch
    import time

    cases = cohort(plan)
    refs = []
    model = None
    try:
        for case in cases:
            key = case["case_id"]
            path = run.root / "cases" / run.name / (key + ".json")
            if path.exists():
                row = saved_item(path, plan, run.name, key)
            else:
                if model is None:
                    run.event("loading_model")
                    model, tokenizer, settings, eos, suppressed = frozen_model(plan, name)
                    stamp = parameter_stamp(model)
                observed = []
                model.diagnostic_observer = lambda level, slots, *_: observed.append((level, slots))
                if settings["device"].startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                generated = generate_committing(model, case["record"]["prompt_ids"],
                    dict(max_new_tokens=policy.max_new_tokens, max_blocks=policy.max_new_tokens // width,
                         max_evaluation_examples=len(cases)), eos, commit_tokens=width,
                    max_context_tokens=settings["data"]["max_context_tokens"], suppressed_ids=suppressed,
                    charge=run.charge)
                if settings["device"].startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if observed != list(enumerate(model.architecture.resolutions)) * generated["blocks"]:
                    raise ValueError("all32 physical native refinements perproposal required")
                text = tokenizer.decode(generated["token_ids"], skip_special_tokens=True)
                row = dict(case_id=key, group_id=case["group_id"], model=name, commit_tokens=width,
                    text=text, token_ids=generated["token_ids"], stop_reason=generated["stop_reason"],
                    generation=generated, generation_seconds=elapsed, cap=policy.max_new_tokens,
                    hierarchy_physical_updates=len(observed),
                    peak_memory_bytes=torch.cuda.max_memory_allocated() if settings["device"].startswith("cuda") else None,
                    **repetition(generated["token_ids"]), **objective_score(Example(**case["record"]), text))
                save_item(run, path, key, row)
            refs.append(reference(path))
            run.event("commitment_case", model_alias=name, commit_tokens=width, completed=len(refs), total=len(cases))
        return dict(model=plan["models"][name], commit_tokens=width, cases=refs, optimizer_updates=0,
                    policy="computefull8canvas;commitprefixonly;noARcorrection/teacher/drafter")
    finally:
        if model is not None:
            model.diagnostic_observer = None
            if parameter_stamp(model) != stamp or any(p.grad is not None for p in model.parameters()):
                raise ValueError("commitment inference changed parameters/gradients")


def result(root, name, plan, ancestors=()):
    if name in ancestors or name not in jobs():
        raise ValueError("invalid diagnostic dependency cycle")
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    saved = runtime.small_json(path)
    if saved["plan_identity"] != plan["identity"] or canonical_hash(saved["result"]) != saved["sha256"]:
        raise ValueError("diagnostic result changed")
    value = saved["result"]
    for dependency, ref in value.get("dependencies", {}).items():
        if Path(ref["manifest"]).resolve() != (Path(root) / f"results-{dependency}.json").resolve():
            raise ValueError("diagnostic dependency path differs")
        runtime.checked(ref)
        if not result(root, dependency, plan, (*ancestors, name)):
            raise ValueError("diagnostic dependency incomplete")
    for key in ("cases", "contexts"):
        if name == "compare" and key == "cases":
            continue
        for ref in value.get(key, []):
            path = runtime.checked(ref)
            saved_item(path, plan, name, path.stem)
    for ref in value.get("raw_contexts", []):
        path = runtime.checked(ref)
        saved_item(path, plan, "teacher", path.stem)
    return value


def compare_commitment(run, plan, policy):
    cases = cohort(plan)
    from ncm_lab.block8.pilot_eval import rollout_summary
    values, comparisons = {}, {}
    for model in MODELS:
        values[model] = {}
        for width in (8, 1):
            saved = result(run.root, f"commit-{model}-{width}", plan)
            if not saved:
                raise ValueError("all6commitment conditions must complete before analysis")
            rows = [read(runtime.checked(ref))["row"] for ref in saved["cases"]]
            if [r["case_id"] for r in rows] != [c["case_id"] for c in cases]:
                raise ValueError("paired commitment roster differs")
            values[model][width] = rows
        base, new = values[model][8], values[model][1]
        difference = [int(n["longest_identical_run"] >= 32) - int(b["longest_identical_run"] >= 32)
                      for b, n in zip(base, new, strict=True)]
        introduced, removed = difference.count(1), difference.count(-1)
        comparisons[model] = dict(commit8=rollout_summary(base), commit1=rollout_summary(new),
            run32_difference=statistics.mean(difference), new_runs=introduced, removed_runs=removed,
            exact_mcnemar_p=mcnemar(introduced, removed), differences=difference)
    rng = random.Random(policy.seed)
    strata = {band: [i for i, c in enumerate(cases) if c["length_band"] == band]
              for band in sorted({c["length_band"] for c in cases})}
    samples = {m: [] for m in MODELS}
    run.charge(steps=policy.bootstrap_resamples)
    for index in range(policy.bootstrap_resamples):
        draw = [rng.choice(group) for group in strata.values() for _ in group]
        for model in MODELS:
            samples[model].append(statistics.mean(comparisons[model]["differences"][i] for i in draw))
        if (index + 1) % 100 == 0:
            run.event("paired_resamples", completed=index + 1, total=policy.bootstrap_resamples)
    adjusted = holm({m: comparisons[m]["exact_mcnemar_p"] for m in MODELS})
    alpha = 0.05 / 3
    for model in MODELS:
        entry = comparisons[model]
        interval = [percentile(samples[model], alpha / 2), percentile(samples[model], 1 - alpha / 2)]
        if not entry["new_runs"] + entry["removed_runs"]:
            bound = sum(len(group) / len(cases) * (1 - (alpha / len(strata)) ** (1 / len(group)))
                        for group in strata.values())
            interval = [-bound, bound]
        entry.update(interval=interval, interval_level=1 - alpha, holm_p_three_contrasts=adjusted[model])
        entry.pop("differences")
    return dict(comparisons=comparisons, cases=len(cases), resamples=policy.bootstrap_resamples,
        dependencies={job: reference(run.root / f"results-{job}.json") for job in
                      ("audit", *(f"commit-{m}-{w}" for m in MODELS for w in (8, 1)))},
        shared_length_stratified_conversation_resamples=True, automatic_winner=None,
        limitations=["Old development panel,repeatedlyinspected;one trainedmodel perrecipe.",
            "Differentcommitment policies have differentcompute/censoring;notarchitecture speedclaim.",
            "Referenceagreement/syntaxarelimited proxies;sourcebucketsarenotverifiedtasktypes.",
            "Compute8slotsinbothconditions;commit1isadiagnosticnotanexternalARbaseline."])


def summarize_audit(run, plan, policy):
    target = result(run.root, "teacher", plan)
    if not target:
        raise ValueError("complete teacher audit required")
    rows = [read(runtime.checked(ref))["row"] for ref in target["contexts"]]
    groups = sorted({r["context"]["case_id"] for r in rows})
    keys = ("mean_forward_kl", "target_variation", "marginal_fit")
    values, samples, output = {}, {}, {}
    for model in MODELS:
        values[model], samples[model], output[model] = {}, {}, {}
        for slot in range(8):
            entries = {}
            for group in groups:
                present = [r["measurements"][model]["slots"][slot] for r in rows
                           if r["context"]["case_id"] == group and r["measurements"][model]["slots"][slot]["sample_count"]]
                if present:
                    entries[group] = {k: statistics.mean(p[k] for p in present) for k in keys}
            values[model][slot] = entries
            samples[model][slot] = {k: [] for k in keys}
    run.charge(steps=policy.bootstrap_resamples)
    rng = random.Random(policy.seed)
    for index in range(policy.bootstrap_resamples):
        draw = rng.choices(groups, k=len(groups))
        for model in MODELS:
            for slot in range(8):
                available = [values[model][slot][g] for g in draw if g in values[model][slot]]
                if available:
                    for key in keys:
                        samples[model][slot][key].append(statistics.mean(v[key] for v in available))
        if (index + 1) % 100 == 0:
            run.event("audit_resamples", completed=index + 1, total=policy.bootstrap_resamples)
    for model in MODELS:
        slot_means = []
        for slot in range(8):
            available = values[model][slot]
            greedy_groups = []
            for group in groups:
                positions = [t["positions"][slot] for r in rows if r["context"]["case_id"] == group
                    for t in r["measurements"][model]["trajectories"]
                    if t["kind"] == "greedy" and len(t["positions"]) > slot]
                if positions:
                    greedy_groups.append({key: statistics.mean(p[key] for p in positions)
                        for key in ("q_h", "p_h", "p_minus_q", "q_eos", "p_eos", "q_entropy", "p_entropy")}
                        | dict(fraction_q_exceeds_p=statistics.mean(p["q_h"] > p["p_h"] for p in positions)))
            slot_means.append(dict(position=slot + 1, conversation_groups=len(available),
                greedy_emitted_groups=len(greedy_groups),
                greedy_support_descriptive={key: statistics.mean(g[key] for g in greedy_groups)
                    for key in greedy_groups[0]} if greedy_groups else None,
                **{key: dict(mean=statistics.mean(v[key] for v in available.values()) if available else None,
                    exploratory_interval95=[percentile(samples[model][slot][key], 0.025),
                                            percentile(samples[model][slot][key], 0.975)]) for key in keys}))
        output[model] = dict(contexts=len(rows), slot_means=slot_means,
            max_decomposition_residual=max(abs(s["residual"]) for r in rows
                for s in r["measurements"][model]["slots"] if s["sample_count"]),
            max_first_slot_variation=max(r["measurements"][model]["slots"][0]["target_variation"] for r in rows))
    return dict(models=output, raw_contexts=target["contexts"], optimizer_updates=0,
        dependencies=dict(teacher=reference(run.root / "results-teacher.json")),
        bootstrap_resamples=policy.bootstrap_resamples, shared_conversation_resampling=True,
        numerical_tolerances=dict(first_slot=policy.first_slot_tolerance, decomposition=policy.decomposition_tolerance),
        scope="counterfactual context audit;notgreedypolicyvariance,semanticqualityorarchitecturefloor")


def execute_job(output, name):
    if name not in jobs():
        raise ValueError("known bounded diagnostic job required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        executor = runtime.small_json(runtime.checked(selected_executor(path.parent, plan)))
        if implementation_hash() != executor["sha256"]:
            raise ValueError("use sealed diagnostic executor")
        if result(path.parent, name, plan):
            return 0
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("diagnostic reviewed retry allowance exhausted")
        run = Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            if name.startswith("native-"):
                value = native_collection(run, plan, policy, name.removeprefix("native-"))
            elif name == "teacher":
                value = score_teacher(run, plan, policy)
            elif name == "audit":
                value = summarize_audit(run, plan, policy)
            elif name == "compare":
                value = compare_commitment(run, plan, policy)
            else:
                _, model, width = name.split("-")
                value = commitment(run, plan, policy, model, int(width))
            run.save(path.parent / f"results-{name}.json", dict(plan_identity=plan["identity"], result=value,
                                                              sha256=canonical_hash(value)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def semantic_contract(plan):
    return canonical_hash({k: plan[k] for k in ("inputs", "models", "dataset", "teacher", "cohort",
                                               "contexts", "policy", "hypotheses", "limits", "jobs", "reserve_free_bytes")})


def selected_executor(root, plan):
    pointer = Path(root) / "executor-current.json"
    if not pointer.exists():
        return plan["initial_executor"]
    value = runtime.small_json(runtime.checked(read(pointer)))
    if (value["plan"] != reference(Path(root) / "plan.json")
            or value["semantic_contract"] != semantic_contract(plan) or not value["reason"].strip()):
        raise ValueError("reviewed executor transition changed the scientific contract")
    runtime.checked(value["previous"])
    runtime.checked(value["executor"])
    return value["executor"]


def update_executor(output, reason):
    if not reason.strip():
        raise ValueError("specific reviewed implementation-only reason required")
    with runtime.kernel_lock(Path(output) / "writer.lock"):
        path, plan, _ = load_plan(output)
        executor = runtime.snapshot(path.parent)
        sha = read(runtime.checked(executor))["sha256"]
        target = path.parent / "executor-revisions" / (sha + ".json")
        target.parent.mkdir(exist_ok=True)
        write_json(target, dict(schema="block8_mechanism_executor_transition_v1", plan=reference(path),
            previous=selected_executor(path.parent, plan), executor=executor, reason=reason,
            semantic_contract=semantic_contract(plan)), exclusive=True)
        from ncm_lab.runtime.io import atomic_json
        atomic_json(path.parent / "executor-current.json", reference(target))
        return reference(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-plan", type=Path)
    parser.add_argument("--pilot-plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=jobs(), help=argparse.SUPPRESS)
    parser.add_argument("--fixture-policy", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-cohort", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--update-executor", help="Register a reviewed operational correction; keep scientific settings unchanged")
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if not (args.output / "plan.json").exists() or any((args.evaluation_plan, args.pilot_plan, args.fixture_policy, args.fixture_cohort)):
            if not args.evaluation_plan or not args.pilot_plan:
                raise ValueError("new experiment requires frozen evaluation and pilot plans")
            policy = Policy(**runtime.small_json(args.fixture_policy)) if args.fixture_policy else Policy()
            make_plan(args.evaluation_plan, args.pilot_plan, args.output, policy, args.fixture_cohort)
        else:
            load_plan(args.output)
        if args.update_executor:
            print(json.dumps(dict(executor_revision=update_executor(args.output, args.update_executor))))
        if not args.execute:
            print(json.dumps(dict(status="planned", plan=str(args.output / "plan.json"), model_work_started=False)))
            return 0
        value = runtime.supervise(args.output, loader=load_plan, jobs=jobs(), worker_module=MODULE,
                                  executor_selector=selected_executor)
        return 0 if value["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
