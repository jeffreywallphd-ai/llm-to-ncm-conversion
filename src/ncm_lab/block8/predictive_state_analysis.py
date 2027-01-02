"""Stream raw teacher and held-out vectors into fixed-order residual witnesses."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

import torch

from .predictive_state_cache import read_rows, verify_training_payloads
from .predictive_state_data import training_views, validate_cache_joins
from .predictive_state_diagnostics import CONTRACT, profile_for_job, validate_record
from .predictive_state_plan import FORCED
from .predictive_state_statistics import alignment_contrast, residual_components, sum_alignment
from .predictive_state_targets import CATEGORIES, channel_statistics, group_key, normalize, prototype_means
from .prefix_diagnostics import condition_record
from .prefix_study import publication
from .short_goal_io import read_index
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import canonical, checked, raw as read_metadata_bytes


RECOUNT_CHANNELS = 376385536


def training_summary(run, plan, arm, budget):
    """Keep category losses and local probes beside whole-update clipping and changes."""
    rows, refs = {}, []
    budget.charge(scalar_reductions=12*63224)
    for path in sorted((run.root/"attempts"/("train_"+arm)).glob("*/metrics.jsonl")):
        data = read_metadata_bytes(path, limit=48*1024**2, budget=budget)
        refs.append(dict(schema="native_reference_v1", manifest=str(path.resolve()), sha256=sha256(data).hexdigest()))
        for line in data.splitlines():
            value = json.loads(line)
            step = value["step"]
            if step in rows and {key: item for key, item in value.items() if key != "progress"} != {
                    key: item for key, item in rows[step].items() if key != "progress"}:
                raise ValueError("a replayed predictive update changed its exact scientific trace")
            rows[step] = value
    if set(rows) != set(range(1, 1281)):
        raise ValueError("all fixed completed updates are required for predictive training diagnostics")
    grouped, probes = defaultdict(list), {}
    for step, value in sorted(rows.items()):
        quarter = (step-1)//320
        for view in value["spatial_state_training"]["views"]:
            item = view.get("predictive_state")
            if item is None:
                continue
            key = item["category"], quarter
            if (item["role"] != arm or item["category"] not in CATEGORIES
                    or len(item["contextual"]) != len(item["average"]) or len(item["contextual"]) != item["supported"]):
                raise ValueError("predictive training diagnostics changed their assigned role or true support")
            grouped[key].append((step, item))
            if "gradient_probe" in item:
                if key in probes or item["gradient_probe"]["quarter"] != quarter:
                    raise ValueError("a category/quarter repeated or moved its preselected local gradient probe")
                probes[key] = item["gradient_probe"]
    if set(grouped) != {(name, quarter) for name in CATEGORIES for quarter in range(4)} or set(probes) != set(grouped):
        raise ValueError("each of four categories and quarters requires its fixed local gradient observation")
    output, totals = [], Counter()
    for (category, quarter), entries in sorted(grouped.items()):
        updates = [rows[step] for step in sorted({step for step, _ in entries})]
        labels = sum(item["supported"] for _, item in entries)
        totals[category] += labels
        output.append(dict(category=category, quarter=quarter, views=len(entries), labels=labels,
            mean_supported_context_loss=math.fsum(value for _, item in entries for value in item["contextual"])/labels,
            mean_supported_average_loss=math.fsum(value for _, item in entries for value in item["average"])/labels,
            updates_containing_category=len(updates), clipped_updates=sum(value["gradient_clip_factor"] < 1 for value in updates),
            mean_whole_update_preclip_norm=math.fsum(value["gradient_norm"] for value in updates)/len(updates),
            mean_whole_update_changes={group: {field: math.fsum(value["spatial_state_training"]["parameter_update"]["by_group"][group][field]
                    for value in updates)/len(updates) for field in ("intended_fp32_l2", "stored_parameter_l2")}
                for group in updates[0]["spatial_state_training"]["parameter_update"]["by_group"]},
            gradient_probe=probes[category, quarter]))
    expected = plan["predictive_state"]["teacher_census"]["by_category"]
    if any(totals[name] != expected[name]["labels"] for name in CATEGORIES):
        raise ValueError("predictive logging omitted or repeated an eligible training occurrence")
    return dict(role=arm, categories_and_quarters=output, labels_by_category=dict(totals), raw_metrics=refs,
        local_gradient_probes=16, gradient_interface="post_final_norm_pre_head",
        update_attribution="Clipping and parameter-change summaries cover the whole mixed update containing this category")


def teacher_tables(run, plan, budget):
    built = publication(run.root, "teacher_cache", plan, budget)
    witnessed = publication(run.root, "teacher_witness", plan, budget)
    cache = checked(built["cache"], budget)
    witness = checked(witnessed["verification"], budget)
    if (cache["plan"] != run.plan_ref or cache["teacher"] != plan["checkpoint"]
            or cache["teacher_fingerprint"] != plan["expected_initial_fingerprint"]
            or not cache["teacher_frozen"] or not cache["quality_passed"]
            or witness["status"] != "passed" or witness["cache"] != built["cache"]
            or witnessed["cache"] != built["cache"] or witness["plan"] != run.plan_ref
            or witness["exact_replays"] != 32 or witness["suffix_witnesses"] != 32):
        raise ValueError("raw alignment requires the complete frozen and cold-witnessed training cache")
    records = read_index(plan["corpus"], budget=budget)["records"]
    joins = training_views(records, bounded_input(plan["draws"], budget), plan["eos_ids"])
    validate_cache_joins(cache, joins)
    if joins["census"] != plan["predictive_state"]["teacher_census"]:
        raise ValueError("raw reconstruction changed its training-only occurrence support")
    payload_proof = verify_training_payloads(cache, joins, budget)

    def chunks():
        for info in cache["chunks"]:
            yield read_rows(info, budget)

    mean, scale = channel_statistics(chunks(), 33011, 4096)
    prototypes, counts, roots = prototype_means(chunks(), joins["keys"], joins["roots"], joins["groups"], mean, scale)
    if (not torch.equal(torch.stack([mean, scale]), read_rows(cache["statistics"], budget))
            or not torch.equal(prototypes, read_rows(cache["prototypes"], budget))
            or counts != cache["group_counts"] or roots != cache["group_distinct_roots"]):
        raise ValueError("fixed-order reconstruction changed any train-only statistics or token means")
    groups = {key: index for index, key in enumerate(joins["groups"])}
    norms = prototypes.norm(dim=-1).tolist()
    residuals, supported, correct = defaultdict(float), Counter(), Counter()
    cursor = 0
    for raw in chunks():
        unit = normalize(raw, mean, scale, require_nonzero=True)
        for offset in range(unit.shape[0]):
            key = joins["keys"][cursor+offset]
            residuals[key[0]] += float((unit[offset]-prototypes[groups[key]]).square().sum())
            supported[key[0]] += 1
        cursor += unit.shape[0]
    for entry in cache["entries"]:
        correct[entry["category"]] += sum(left == right for left, right in zip(
            entry["predictions"], entry["answer_ids"], strict=True))
    quality = {name: dict(correct=correct[name], supported=supported[name],
        accuracy=correct[name]/supported[name], contextual_residual=residuals[name]/supported[name])
        for name in CATEGORIES}
    if (quality != cache["quality"]
            or any(quality[name]["accuracy"] < (.95 if name in ("move_copy", "sort16") else .85) for name in CATEGORIES)
            or any(quality[name]["contextual_residual"] < .01 for name in ("move_copy", "sort16"))):
        raise ValueError("raw teacher quality or the occurrence-weighted contextual-residual gate differs")
    return dict(cache=cache, cache_ref=built["cache"], witness=witnessed["verification"],
        mean=mean, scale=scale, prototypes=prototypes, group_indices=groups,
        summary=dict(census=joins["census"], group_counts=counts, group_distinct_roots=roots,
            raw_training_payloads=payload_proof,
            teacher_quality=quality,
            groups=[list(key) for key in joins["groups"]], prototype_norms=norms,
            expected_within_group_squared_residual=[max(0., 1.-value*value) for value in norms],
            singleton_short_occurrences=sum(count for key, count, root_count in zip(
                joins["groups"], counts, roots, strict=True) if key[0] == "short" and root_count == 1),
            cache=built["cache"], cold_witness=witnessed["verification"], independent_reconstruction=True))


def row_cohorts(case, start, slot, truth, eos_ids):
    result = ["all", "slot/"+str(slot+1), "bank/"+case["bank"]]
    if truth[slot] in eos_ids:
        return [*result, "eos"]
    if case["bank"] == "sort":
        place = ("tens", "units", "punctuation")[(start+slot) % 3]
        return [*result, "sorting/"+place]
    pattern = case["row"]["metadata"]["pattern"]
    result.append("movement/"+pattern)
    if pattern == "independent" and start in (8, 16, 24, 32) and slot >= 6 and len(truth) == 8:
        result.extend(("principal_independent_later_78",
                       "principal_independent_later_78/"+("equal" if truth[6] == truth[7] else "unequal")))
    return result


def forced_records(run, plan, context, budget):
    cases = [case for case in context.sequences["cases"] if case["role"] == "heldout_sequence"]
    if len(cases) != 256:
        raise ValueError("the forced-state reconstruction requires all held-out sequence siblings")
    profiles, owners, streams = {}, {}, {}
    for job in FORCED:
        profile, owner, _ = profile_for_job(run, plan, job, budget)
        result = publication(run.root, job, plan, budget)
        if (result["raw_passes"] != 1536 or result["supported_rows"] != 11776
                or result["profile"] != profile["id"] or len(result["cases"]) != 1536
                or not result["raw_bf16_vectors_retained"] or result["ordinary_results_pooled"]):
            raise ValueError("each forced profile must retain its complete independent raw vector stream")
        streams[profile["id"]], profiles[profile["id"]], owners[profile["id"]] = result["cases"], profile, owner
    output = []
    for index, (case, start) in enumerate((case, start) for case in cases for start in range(0, 48, 8)):
        packet = {}
        for job, name in FORCED.items():
            ref = streams[name][index]
            contract = canonical([run.plan_ref, profiles[name], case, start, CONTRACT])
            body = condition_record(ref, budget, contract=contract)
            validate_record(run, plan, job, case, start, profiles[name], owners[name], body, budget)
            packet[name] = body
        output.append((case, start, packet))
    return output, streams


def forced_summary(run, plan, context, budget):
    """Every score is reconstructed from five checked raw state streams."""
    budget.charge(predictive_recount_vector_elements=24*RECOUNT_CHANNELS,
                  predictive_recount_scalar_operations=96*RECOUNT_CHANNELS)
    tables = teacher_tables(run, plan, budget)
    packets, streams = forced_records(run, plan, context, budget)
    cohorts = {name: defaultdict(list) for name in FORCED.values()}
    family_rows = {name: defaultdict(lambda: defaultdict(list)) for name in FORCED.values()}
    components, row_keys = {name: [] for name in FORCED.values()}, {name: set() for name in FORCED.values()}
    native_replay = {name: {body["record_id"]: body for body in context.rows[name] if body["kind"] == "gold_prefix"}
                     for name in FORCED.values() if name.endswith("-native")}
    for case, start, packet in packets:
        truth = case["row"]["answer_ids"][start:start+8]
        keys = [group_key(case["row"]["family"], slot, token) for slot, token in enumerate(truth)]
        if any(key not in tables["group_indices"] for key in keys):
            raise ValueError("a held-out predictive token has no training-only group support")
        means = tables["prototypes"][[tables["group_indices"][key] for key in keys]]
        teacher = read_rows(packet["spatial-causal"]["vectors"], budget)
        for name, body in packet.items():
            raw = teacher if name == "spatial-causal" else read_rows(body["vectors"], budget)
            numerators, denominators = residual_components(raw, teacher, means, tables["mean"], tables["scale"])
            if name in native_replay and body["predictions"] != native_replay[name][case["id"]]["views"][start//8]["predictions"]:
                raise ValueError("retained native states changed their exact ordinary R predictions")
            for slot, (numerator, denominator) in enumerate(zip(numerators, denominators, strict=True)):
                row_key = [case["id"], start, slot]
                key = canonical(row_key)
                if key in row_keys[name]:
                    raise ValueError("a forced state duplicated a supported physical row")
                row_keys[name].add(key)
                record = dict(row_key=row_key, root=case["root_id"], group=list(keys[slot]),
                    numerator=numerator, denominator=denominator,
                    correct=body["predictions"][slot] == truth[slot],
                    ce=body["ce_by_slot"][slot], margin=body["label_margins"][slot])
                components[name].append(record)
                for cohort in row_cohorts(case, start, slot, truth, plan["eos_ids"]):
                    cohorts[name][cohort].append(record)
                    family_rows[name][cohort][case["root_id"]].append([numerator, denominator])
        budget.check()
    sets = list(row_keys.values())
    if any(len(value) != 11776 or value != sets[0] for value in sets):
        raise ValueError("every profile requires the same 11776 unique supported row keys")
    summaries = {}
    for name in FORCED.values():
        summaries[name] = {}
        for cohort, rows in sorted(cohorts[name].items()):
            score = sum_alignment([[row["numerator"], row["denominator"]] for row in rows])
            summaries[name][cohort] = dict(score, correct=sum(row["correct"] for row in rows),
                mean_ce=math.fsum(row["ce"] for row in rows)/len(rows),
                mean_margin=math.fsum(row["margin"] for row in rows)/len(rows),
                families=len(family_rows[name][cohort]),
                conditioning="gold_within_window_history" if name.endswith("-causal") else "gold_earlier_blocks_only")
        principal = summaries[name]["principal_independent_later_78"]
        if (principal["rows"] != 512 or principal["families"] != 32
                or summaries[name]["principal_independent_later_78/equal"]["rows"] != 116
                or summaries[name]["principal_independent_later_78/unequal"]["rows"] != 396
                or name == "spatial-causal" and any(row["value"] != 1. for row in summaries[name].values())):
            raise ValueError("principal complete-pair support or causal self-alignment changed")
    principal = "principal_independent_later_78"
    families = {row["id"]: row for row in context.sequences["families"]}
    principal_keys = family_rows["trajctx-native"][principal]
    metadata = {key: families[key]["length"] for key in principal_keys}

    def sums(name):
        return {key: [math.fsum(row[0] for row in rows), math.fsum(row[1] for row in rows)]
                for key, rows in family_rows[name][principal].items()}

    contrasts = {name: alignment_contrast(sums("trajctx-native"), sums(other), metadata, budget.resampling)
                 for name, other in (("CTX_minus_AVG", "trajavg-native"), ("CTX_minus_Y", "slotlate-native"))}
    return dict(training=tables["summary"], profiles=summaries, contrasts=contrasts,
        per_token_components=components, raw_streams=streams,
        unique_row_keys_per_profile=11776, five_way_key_equality=True,
        principal_rows=512, principal_complete_adjacent_pairs=256,
        conditioning_is_diagnostic=True, ordinary_outcomes_pooled=False,
        normalization_reconstructed_from_training_only=True, vector_row_channels=RECOUNT_CHANNELS,
        arithmetic="FP32 whitening and unit rows, FP64 residual subtraction and fixed-order row reductions")
