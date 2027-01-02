"""Frozen G causal predictive vectors for the fixed training-only draw stream."""

from collections import Counter, defaultdict
from functools import partial
import hashlib

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .commitment_inference import backbone_calls
from .curriculum_data import parts
from .curriculum_training import model_fingerprint
from .interface_evaluation import EvaluationMeter
from .mechanism import parameter_stamp
from .pilot import warm_model
from .predictive_state_cache import SCHEMA, read_rows, save_rows, verify_training_payloads
from .predictive_state_data import training_views, validate_cache_joins
from .predictive_state_cpu import preparation_scope
from .predictive_state_targets import CATEGORIES, channel_statistics, normalize, prototype_means
from .short_goal_io import read_index
from .spatial_input_plan import bounded_input
from .spatial_state_storage import cold_load_admission
from .structured_eval.runtime import checked, reference, source_identity
from ncm_lab.embedded.cache import causal_text_states


def raw_hash(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_teacher(run, plan):
    run.reserve("predictive_teacher_model_loads", 1)
    run.reserve("asset_read_bytes", 128*1024**3)
    settings = bounded_input(plan["inputs"]["settings"], EvaluationMeter(run))
    model, tokenizer = warm_model(dict(checkpoint=plan["checkpoint"], dataset=plan["original_dataset"]), settings,
        load_admission=partial(cold_load_admission, run, plan))
    model.requires_grad_(False).eval()
    if (model.slot_queries is not None or model_fingerprint(model, run.meter.check) != plan["expected_initial_fingerprint"]
            or model.backbone.config.hidden_size != 4096 or len(model.backbone.model.layers) != 36):
        raise ValueError("the additional teacher must be the immutable frozen full-size G initialization")
    return model, tokenizer


def predictive_states(run, model, tokenizer, prefix, answer, *, source_ids=None, witness=False):
    """Index len(prefix)-1+i after final RMSNorm, before predicting label i."""
    clean = prefix+answer[:-1]
    source_ids = clean if source_ids is None else source_ids
    if (not prefix or not 1 <= len(answer) <= 8 or len(clean) > 218 or len(source_ids) != len(clean)
            or source_ids[:len(prefix)] != prefix or model.training
            or any(value.requires_grad for value in model.parameters())):
        raise ValueError("frozen causal predictive calls require a complete same-length training window")
    run.reserve("predictive_teacher_calls", 1)
    run.reserve("predictive_teacher_source_positions", len(clean))
    run.reserve("predictive_teacher_supported_rows", len(answer))
    run.reserve("predictive_teacher_state_elements", len(answer)*model.backbone.config.hidden_size)
    run.reserve("predictive_vector_elements", len(answer)*model.backbone.config.hidden_size*24)
    run.reserve("predictive_scalar_operations", len(answer)*model.backbone.config.hidden_size*96)
    run.reserve("predictive_teacher_head_applications", 1)
    run.reserve("predictive_teacher_layer_calls", len(model.backbone.model.layers))
    run.reserve("predictive_teacher_attention_cells", len(model.backbone.model.layers)*len(clean)**2)
    run.charge(source=len(clean), answer=len(answer), steps=1)
    ids = torch.tensor([source_ids], device=next(model.parameters()).device)
    layers, handles = [], []

    def observe(index):
        def before(_module, _args, kwargs):
            if (not torch.equal(kwargs["attention_mask"], expected_mask)
                    or not torch.equal(kwargs["position_ids"], expected_positions)
                    or kwargs["use_cache"] or kwargs["is_causal"]):
                raise ValueError("a causal predictive layer changed its complete mask or natural positions")
            layers.append(index)
        return before

    if witness:
        expected_positions = torch.arange(len(clean), device=ids.device)[None]
        expected_mask = torch.zeros(1, 1, len(clean), len(clean), device=ids.device,
                                    dtype=next(model.parameters()).dtype)
        upper = torch.ones(len(clean), len(clean), device=ids.device, dtype=torch.bool).triu(1)
        expected_mask.masked_fill_(upper, -torch.inf)
        handles = [layer.register_forward_pre_hook(observe(index), with_kwargs=True)
                   for index, layer in enumerate(model.backbone.model.layers)]
    stamp = parameter_stamp(model)
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), backbone_calls(model) as calls:
            states = causal_text_states(model.backbone, ids)[:, len(prefix)-1:]
            logits = model.backbone.lm_head(states)[0].float()
            blocked = sorted((set(tokenizer.all_special_ids)
                | set(range(len(tokenizer), model.backbone.config.vocab_size)))-set(run.plan["eos_ids"]))
            logits[:, blocked] = -torch.inf
            predictions = logits.argmax(-1).cpu().tolist()
            raw = states[0].to(dtype=torch.bfloat16, device="cpu").contiguous()
    finally:
        for handle in handles:
            handle.remove()
    if (raw.shape != (len(answer), model.backbone.config.hidden_size) or not bool(torch.isfinite(raw).all())
            or calls != dict(calls=1, first_layer_query_positions=len(clean)) or parameter_stamp(model) != stamp
            or witness and layers != list(range(len(model.backbone.model.layers)))):
        raise ValueError("the frozen teacher changed its predictive geometry, traversal or parameter bytes")
    return raw, predictions, dict(calls=calls, layer_witnesses=layers,
        source_positions=len(clean), supported=len(answer), indexing="prefix_length_minus_one_plus_label_index")


def execute(run, plan):
    torch.set_num_threads(1)
    budget = EvaluationMeter(run)
    records = read_index(plan["corpus"], budget=budget)["records"]
    draws = bounded_input(plan["draws"], budget)
    joins = training_views(records, draws, plan["eos_ids"])
    if joins["census"] != plan["predictive_state"]["teacher_census"]:
        raise ValueError("the ordered causal teacher training census differs from its frozen preparation")
    model, tokenizer = load_teacher(run, plan)
    initial = model_fingerprint(model, run.meter.check)
    rows = {row["id"]: row for row in records}
    chunks, pending, pending_entries, completed = [], [], [], []
    pending_count = 0
    correct, supported, slot_correct, slot_total = Counter(), Counter(), Counter(), Counter()
    duplicate_hashes = {}
    run.event("predictive_teacher_stage", stage="building_frozen_causal_training_states")

    def flush():
        nonlocal pending_count
        if not pending:
            return
        info = save_rows(run, run.path/"predictive-cache"/f"rows-{len(chunks):03d}.pt", torch.cat(pending))
        chunk = len(chunks)
        chunks.append(info)
        offset = 0
        for entry, tensor in zip(pending_entries, pending, strict=True):
            completed.append(dict(entry, chunk=chunk, offset=offset, raw_sha256=raw_hash(tensor)))
            offset += tensor.shape[0]
        run.save(run.root/"teacher-cache-status.json", dict(stage="building_frozen_causal_training_states",
            completed_windows=len(completed), total_windows=4608), replace=True)
        run.event("predictive_teacher_windows", completed=len(completed), total=4608)
        pending.clear()
        pending_entries.clear()
        pending_count = 0

    for entry in joins["entries"]:
        row = rows[entry["id"]]
        draw = draws[entry["update"]][entry["microview"]]
        [(_, prefix, answer)] = parts(row, draw, 8)
        raw, predictions, work = predictive_states(run, model, tokenizer, prefix, answer)
        identity, digest = (entry["id"], entry["start"], len(answer)), raw_hash(raw)
        if identity in duplicate_hashes and duplicate_hashes[identity] != digest:
            raise ValueError("a repeated fixed teacher window changed its exact BF16 predictive bytes")
        duplicate_hashes[identity] = digest
        pending.append(raw)
        pending_entries.append(dict(entry, predictions=predictions, work=work))
        pending_count += len(answer)
        for slot, (actual, token) in enumerate(zip(predictions, answer, strict=True)):
            correct[entry["category"]] += actual == token
            supported[entry["category"]] += 1
            slot_correct[(entry["category"], slot)] += actual == token
            slot_total[(entry["category"], slot)] += 1
        if pending_count >= 512:
            flush()
        run.meter.check()
    flush()
    if len(completed) != 4608 or sum(info["shape"][0] for info in chunks) != 33011:
        raise ValueError("the additional teacher must retain every supported ordered training occurrence")
    with preparation_scope(run) as budget:
        run.event("predictive_teacher_stage", stage="normalizing_training_only_states")
        budget.charge(predictive_cpu_vector_elements=33011*4096*16,
                      predictive_cpu_scalar_operations=33011*4096*64)
        mean, scale = channel_statistics((read_rows(info, budget) for info in chunks), 33011, 4096)
        prototypes, counts, root_counts = prototype_means((read_rows(info, budget) for info in chunks),
            joins["keys"], joins["roots"], joins["groups"], mean, scale)
        group_indices = {key: index for index, key in enumerate(joins["groups"])}
        residual, residual_count = defaultdict(float), Counter()
        cursor = 0
        for info in chunks:
            unit = normalize(read_rows(info, budget), mean, scale, require_nonzero=True)
            for index in range(unit.shape[0]):
                key = joins["keys"][cursor+index]
                residual[key[0]] += float((unit[index]-prototypes[group_indices[key]]).square().sum())
                residual_count[key[0]] += 1
            cursor += unit.shape[0]
        quality = {name: dict(correct=correct[name], supported=supported[name],
            accuracy=correct[name]/supported[name], contextual_residual=residual[name]/residual_count[name])
                   for name in CATEGORIES}
        qualified = (all(quality[name]["accuracy"] >= (.95 if name in ("move_copy", "sort16") else .85)
                         for name in CATEGORIES)
                     and all(quality[name]["contextual_residual"] >= .01 for name in ("move_copy", "sort16")))
        statistics_ref = save_rows(run, run.path/"predictive-cache"/"statistics.pt", torch.stack([mean, scale]))
        prototypes_ref = save_rows(run, run.path/"predictive-cache"/"prototypes.pt", prototypes)
        final = model_fingerprint(model, run.meter.check)
        if final != initial:
            raise ValueError("the additional frozen causal teacher changed its model fingerprint")
        value = dict(schema=SCHEMA, plan=run.plan_ref, source=source_identity(), teacher=plan["checkpoint"],
            teacher_fingerprint=initial, draws=plan["draws"], corpus=plan["corpus"], census=joins["census"],
            entries=completed, supported_rows=33011, chunks=chunks, statistics=statistics_ref, prototypes=prototypes_ref,
            groups=joins["groups"], group_counts=counts, group_distinct_roots=root_counts,
            physical_slot_origin=0, duplicate_views_identical=True, teacher_frozen=True, quality=quality,
            quality_passed=qualified, native_forward_inputs_changed=False,
            per_category_slot=[dict(category=name, slot=slot, correct=slot_correct[(name, slot)],
                supported=slot_total[(name, slot)]) for name in CATEGORIES for slot in range(8)],
            normalization="ordered_cpu_fp64_population_then_fp32_whitened_unit_rows",
            prototype="unnormalized_occurrence_weighted_mean_of_reloaded_unit_teacher_rows")
        run.save(run.path/"predictive-cache"/"manifest.json", value)
        if not qualified:
            raise ValueError("the frozen causal teacher failed its predeclared accuracy or contextual-residual gate")
        ref = reference(run.path/"predictive-cache"/"manifest.json", budget)
        del model
        torch.cuda.empty_cache()
        return dict(cache=ref, teacher_frozen=True, supported_rows=33011, windows=4608,
                    quality=quality, artifacts=[ref], teacher_fingerprint=final)


def witness(run, plan):
    """Cold replay, same-length causal suffix isolation and regrouped cache checks."""
    torch.set_num_threads(1)
    with preparation_scope(run) as budget:
        return _witness(run, plan, budget)


def _witness(run, plan, budget):
    from .prefix_study import publication
    built = publication(run.root, "teacher_cache", plan, budget)
    cache = checked(built["cache"], budget)
    records = read_index(plan["corpus"], budget=budget)["records"]
    draws = bounded_input(plan["draws"], budget)
    joins = training_views(records, draws, plan["eos_ids"])
    if cache["census"] != joins["census"] or cache["plan"] != run.plan_ref or not cache["quality_passed"]:
        raise ValueError("cold teacher witnesses require the unchanged qualified training-only cache")
    budget.charge(predictive_cpu_vector_elements=33011*4096*16,
                  predictive_cpu_scalar_operations=33011*4096*64)
    validate_cache_joins(cache, joins)
    payload_proof = verify_training_payloads(cache, joins, budget)
    rows = {row["id"]: row for row in records}
    selected = [entry for name in CATEGORIES
                for entry in [item for item in cache["entries"] if item["category"] == name][:8]]
    suffixes = [entry for name in CATEGORIES
                for entry in [item for item in cache["entries"]
                              if item["category"] == name and len(item["answer_ids"]) >= 2][:8]]
    if len(selected) != 32 or len(suffixes) != 32:
        raise ValueError("all four categories require eight preselected cold and mutable-suffix witnesses")
    model, tokenizer = load_teacher(run, plan)
    initial = model_fingerprint(model, run.meter.check)
    evidence = []
    for kind, requests in (("exact_replay", selected), ("same_length_future_suffix", suffixes)):
        for entry in requests:
            row = rows[entry["id"]]
            draw = draws[entry["update"]][entry["microview"]]
            [(_, prefix, answer)] = parts(row, draw, 8)
            cached = read_rows(cache["chunks"][entry["chunk"]], budget)
            cached = cached[entry["offset"]:entry["offset"]+len(answer)]
            source, stop = prefix+answer[:-1], len(answer)
            if kind == "same_length_future_suffix":
                target = (len(answer)-2)//2
                stop = target+1
                for index in range(len(prefix)+target, len(source)):
                    source[index] = (source[index]+1) % model.backbone.config.vocab_size
            raw, predictions, work = predictive_states(run, model, tokenizer, prefix, answer,
                                                       source_ids=source, witness=True)
            if (not torch.equal(raw[:stop], cached[:stop])
                    or predictions[:stop] != entry["predictions"][:stop]):
                raise ValueError("a cold teacher or future suffix changed the protected predictive prefix")
            evidence.append(dict(kind=kind, id=entry["id"], start=entry["start"], category=entry["category"],
                protected_rows=stop, original_source_length=entry["source_positions"],
                actual_source_length=len(source), protected_raw_sha256=raw_hash(raw[:stop]), work=work))

    def regrouped():
        for start in range(0, len(cache["chunks"]), 2):
            yield torch.cat([read_rows(info, budget) for info in cache["chunks"][start:start+2]])

    mean, scale = channel_statistics(regrouped(), 33011, 4096)
    prototypes, counts, roots = prototype_means(regrouped(), joins["keys"], joins["roots"], joins["groups"], mean, scale)
    original_stats = read_rows(cache["statistics"], budget)
    original_means = read_rows(cache["prototypes"], budget)
    stats_drift = float((torch.stack([mean, scale])-original_stats).abs().max())
    prototype_drift = float((prototypes-original_means).abs().max())
    if (stats_drift > 2e-6 or prototype_drift > 2e-6
            or counts != cache["group_counts"] or roots != cache["group_distinct_roots"]
            or initial != model_fingerprint(model, run.meter.check)):
        raise ValueError("cold witness regrouping changed frozen teacher bytes or train-only prototypes")
    result = dict(status="passed", cache=built["cache"], plan=run.plan_ref, source=source_identity(),
        teacher_fingerprint=initial, exact_replays=32, suffix_witnesses=32, evidence=evidence,
        statistics_max_absolute_drift=stats_drift, prototype_max_absolute_drift=prototype_drift,
        supported_training_occurrences=33011, normalization_is_training_only=True,
        independently_regrouped=True, whole_source_length_preserved=True, teacher_frozen=True)
    result["all_training_payloads"] = payload_proof
    run.save(run.path/"cold-teacher-witness.json", result)
    proof = reference(run.path/"cold-teacher-witness.json", budget)
    del model
    torch.cuda.empty_cache()
    return dict(status="passed", cache=built["cache"], verification=proof, artifacts=[proof])
