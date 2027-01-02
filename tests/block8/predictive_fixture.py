"""Synthetic predictive-cache tensors used only for software verification."""

from collections import Counter
from hashlib import sha256
from copy import deepcopy
import os
from types import SimpleNamespace

import torch

from ncm_lab.block8.predictive_state_cache import SCHEMA, read_rows, save_rows
from ncm_lab.block8.predictive_state_data import training_views
from ncm_lab.block8.predictive_state_targets import CATEGORIES, channel_statistics, normalize, prototype_means
from ncm_lab.block8.predictive_state_diagnostics import CONTRACT
from ncm_lab.block8.predictive_state_plan import FORCED
from ncm_lab.block8.slot_query_audit import physical_native
from ncm_lab.block8.structured_eval.runtime import canonical, write


def complete_training_cache(root):
    """Retain real 4096-channel BF16 fixtures with every production join shape."""
    used = Counter()
    teacher_id, witness_id = "20270101T000000Z-00000001", "20270101T000000Z-00000002"
    run = SimpleNamespace(root=root, path=root/"attempts/teacher_cache"/teacher_id, id=teacher_id, name="teacher_cache",
        meter=SimpleNamespace(check=lambda: None), reserve=lambda key, amount: used.update({key: amount}),
        charge=lambda **amounts: used.update(amounts), storage=lambda amount: None,
        charge_logical=lambda amount: used.update(write_bytes=amount))
    budget = SimpleNamespace(charge=lambda **amounts: used.update(amounts), check=lambda: None)
    rows, draws = [], []
    for index in range(4346):
        category = CATEGORIES[index//8] if index < 32 else CATEGORIES[(index-32) % 4]
        length = index % 8+1 if index < 32 else 1 if index < 566 else 5 if index == 566 else 8
        partial = index >= 567 and index//64 % 2 == 0
        token = 8+(index//4) % 16
        answer = [token]*length+[2] if partial else [token]*(length-1)+[2]
        row = dict(id="fixture-"+str(index), group_id="fixture-root-"+str(index), split="train",
            family=category if category in ("move_copy", "sort16") else "fixture-language",
            prompt_ids=[1, 4, 7], answer_ids=answer)
        rows.append(row)
        draws.append([dict(id=row["id"], start=0, length=length,
            pool="copy" if category in ("move_copy", "sort16") else category, record_sha256=canonical(row))])
    draws.extend(draws[567:829])
    joins = training_views(rows, draws, [2])
    assert joins["census"]["labels"] == 33011 and joins["census"]["views"] == 4608
    assert joins["census"]["groups"] == 544 and joins["census"]["distinct_views"] == 4346
    corpus_ref = write(root/"corpus.json", dict(records=rows))
    draws_ref = write(root/"draws.json", draws)
    checkpoint_ref = write(root/"teacher-checkpoint.json", dict(software_fixture=True))
    plan = dict(identity=canonical("software-fixture"), corpus=corpus_ref, draws=draws_ref,
        tokenizer=dict(software_fixture=True), initial_executor=dict(software_fixture="source"),
        checkpoint=checkpoint_ref, expected_initial_fingerprint="a"*64, eos_ids=[2],
        predictive_state=dict(teacher_census=joins["census"]))
    run.plan, run.plan_ref = plan, write(root/"plan.json", plan)
    chunks, entries, pending, pending_rows = [], [], [], 0
    column = (torch.arange(4096) % 31).float()

    def flush():
        nonlocal pending_rows
        tensor = torch.cat([value for _, value in pending])
        info = save_rows(run, run.path/"cache"/f"rows-{len(chunks):03d}.pt", tensor)
        offset = 0
        for entry, raw in pending:
            entries.append(dict(entry, chunk=len(chunks), offset=offset, predictions=entry["answer_ids"],
                raw_sha256=sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()))
            offset += raw.shape[0]
        chunks.append(info)
        pending.clear()
        pending_rows = 0

    for entry in joins["entries"]:
        index = int(entry["id"].split("-")[-1])
        raw = torch.stack([column+index % 13+slot for slot in range(len(entry["answer_ids"]))]).to(torch.bfloat16)
        pending.append((entry, raw))
        pending_rows += len(entry["answer_ids"])
        if pending_rows >= 512:
            flush()
    if pending:
        flush()
    mean, scale = channel_statistics((read_rows(info, budget) for info in chunks), 33011, 4096)
    prototypes, counts, roots = prototype_means((read_rows(info, budget) for info in chunks),
        joins["keys"], joins["roots"], joins["groups"], mean, scale)
    group_indices = {key: index for index, key in enumerate(joins["groups"])}
    residual, supported, cursor = Counter(), Counter(), 0
    for info in chunks:
        unit = normalize(read_rows(info, budget), mean, scale, require_nonzero=True)
        for index in range(unit.shape[0]):
            key = joins["keys"][cursor+index]
            residual[key[0]] += float((unit[index]-prototypes[group_indices[key]]).square().sum())
            supported[key[0]] += 1
        cursor += unit.shape[0]
    quality = {name: dict(correct=supported[name], supported=supported[name], accuracy=1.,
                          contextual_residual=residual[name]/supported[name]) for name in CATEGORIES}
    assert all(quality[name]["contextual_residual"] > .01 for name in CATEGORIES)
    statistics = save_rows(run, run.path/"cache/statistics.pt", torch.stack([mean, scale]))
    prototype_ref = save_rows(run, run.path/"cache/prototypes.pt", prototypes)
    cache = dict(schema=SCHEMA, plan=run.plan_ref, source=dict(software_fixture=True), teacher=checkpoint_ref,
        teacher_fingerprint="a"*64, draws=draws_ref, corpus=corpus_ref, census=joins["census"],
        entries=entries, supported_rows=33011, chunks=chunks, statistics=statistics, prototypes=prototype_ref,
        groups=[list(key) for key in joins["groups"]], group_counts=counts, group_distinct_roots=roots,
        duplicate_views_identical=True, teacher_frozen=True, quality_passed=True, quality=quality)
    cache_ref = write(run.path/"cache/manifest.json", cache)
    verification = dict(status="passed", cache=cache_ref, plan=run.plan_ref, source=cache["source"],
        teacher_fingerprint="a"*64, exact_replays=32, suffix_witnesses=32,
        statistics_max_absolute_drift=0., prototype_max_absolute_drift=0., independently_regrouped=True,
        all_training_payloads=dict(ordered_views=4608, distinct_views=4346,
            all_view_hashes_verified=True, repeated_predictive_bytes_and_labels_exact=True))
    witness_ref = write(root/"attempts/teacher_witness"/witness_id/"verification.json", verification)
    for stage, attempt, result in (("teacher_cache", teacher_id, dict(cache=cache_ref)),
                          ("teacher_witness", witness_id, dict(status="passed", cache=cache_ref, verification=witness_ref))):
        result["attempt"] = attempt
        result_ref = write(root/("results-"+stage+".json"),
            dict(plan_identity=plan["identity"], result=result, sha256=canonical(result)))
        write(root/"attempts"/stage/attempt/"receipt.json", dict(status="completed", plan=run.plan_ref, result=result_ref))
    return run, plan, budget, cache, joins, rows, draws


def generic_work(prompt):
    counts = dict(slot_attention_mask_elements=36*(prompt+8)**2, slot_geometry_elements=148*8*4096,
        slot_port_calls=2, slot_port_gradient_calls=0, state_observation_elements=0)
    read = dict(kind="other", offset=0, public_identity=None, condition="intact",
        used_read=[[0.]*7 for _ in range(8)], used_read_sha256=sha256(bytes(224)).hexdigest(), predicted_distance=None)
    return dict(native=physical_native(prompt, 1), slot=dict(actual=counts, reserved=deepcopy(counts),
        ports=[dict(site=site, mode="late", condition="intact", gate=int(site == "late"), relative_offset_norm=None)
               for site in ("entry", "late")]),
        spatial=dict(actual=dict(processor_calls=1, node_rounds=0, dense_incidence_terms=0, location_scores=0,
            coordinate_products=0, projection_calls=1, projection_products=21504,
            trace_values=56, observation_elements=45056), observations=[dict(reads=[read],
                fp32_state_projection_norm=0., cast_state_projection_norm=0., projection_to_original_norm=0.)]))


def complete_forced_panel(run, plan):
    """Five synthetic raw streams exercise 7680 records and all 11776 row keys."""
    cases, families, principal_pair = [], [], 0
    for bank, pattern, count in (("sort", "distinct16", 64), ("move", "independent", 32), ("move", "doubled", 32)):
        for index in range(count):
            length = 47 if bank == "sort" else (40, 42, 44, 46)[index % 4]
            root = "fixture-forced/"+pattern+"/"+str(index)
            members = []
            for sibling in range(2):
                key = root+"/"+str(sibling)
                tokens = ([8, 9, 10]*16)[:47] if bank == "sort" else [8]*length
                if pattern == "independent":
                    for start in (8, 16, 24, 32):
                        tokens[start+7] = 8 if principal_pair < 58 else 9
                        principal_pair += 1
                tokens = [*tokens, 2]
                cases.append(dict(id=key, root_id=root, role="heldout_sequence", bank=bank,
                    variants=dict(legacy=dict(prompt_ids=[1, 4, 7])),
                    row=dict(family="sort16" if bank == "sort" else "move_copy", answer_ids=tokens,
                             metadata=dict(pattern=pattern, length=length))))
                members.append(key)
            families.append(dict(id=root, members=members, bank=bank, pattern=pattern, length=length))
    assert principal_pair == 256 and sum(len(case["row"]["answer_ids"]) for case in cases) == 11776
    context = SimpleNamespace(sequences=dict(cases=cases, families=families), rows={})
    profiles = {}
    for number, (job, name) in enumerate(FORCED.items(), 10):
        native = name.endswith("-native")
        profile = dict(id=name, mode="native" if native else "causal", fingerprint=format(number, "064x"))
        profiles[job] = profile
        attempt = "20270101T000000Z-"+format(number, "08x")
        folder = run.root/"attempts"/job/attempt
        owner = SimpleNamespace(path=folder, storage=run.storage, charge_logical=run.charge_logical, reserve=run.reserve)
        resource = write(folder/"resource-policy.json", dict(software_fixture=True))
        write(folder/"resolved_config.json", dict(name=job, plan=run.plan_ref))
        phase = 15 if name in ("trajavg-native", "slotlate-native") else 1
        raw = torch.stack([(torch.arange(4096) % 31).float()+phase+slot for slot in range(8)]).to(torch.bfloat16)
        templates = {length: save_rows(owner, folder/"forced-states"/("template-"+str(length)+".pt"), raw[:length])
                     for length in (1, 3, 5, 7, 8)}
        refs, replays = [], []
        for case in cases:
            views = []
            answer = case["row"]["answer_ids"]
            for start in range(0, 48, 8):
                truth = answer[start:start+8]
                prefix = case["variants"]["legacy"]["prompt_ids"]+answer[:start]
                contract = canonical([run.plan_ref, profile, case, start, CONTRACT])
                info = deepcopy(templates[len(truth)])
                path = folder/"forced-states"/(contract+".pt")
                os.link(info["tensor"]["manifest"], path)
                info["tensor"]["manifest"] = str(path)
                predictions = truth+[8]*(8-len(truth)) if native else truth
                absolute = len(prefix) if native else len(prefix)-1
                body = dict(contract=contract, profile=name, weights_sha256=profile["fingerprint"],
                    record_id=case["id"], root_id=case["root_id"], bank=case["bank"], case_sha256=canonical(case),
                    checkpoint_owner=run.plan_ref, tokenizer=plan["tokenizer"], executor=plan["initial_executor"],
                    start=start, reference_ids=truth, valid_positions=len(truth), prefix_sha256=canonical(prefix),
                    answer_indices=list(range(start, start+len(truth))),
                    absolute_prediction_indices=list(range(absolute, absolute+len(truth))),
                    within_window_gold_history=not native, correct_earlier_blocks=True,
                    state_location="post_final_norm_pre_head", true_support_selected_after_native_forward=native,
                    groups=[[case["row"]["family"], slot, token] for slot, token in enumerate(truth)],
                    vectors=info, predictions=predictions, ce_by_slot=[.2]*len(truth), label_margins=[.5]*len(truth),
                    margin_contract="allowed_vocabulary_label_minus_best_other",
                    execution_owner=dict(stage=job, attempt=attempt, plan=run.plan_ref, resource_receipt=resource),
                    work=dict(backbone_calls=1, source_positions=len(prefix)+(8 if native else len(truth)-1),
                        hierarchy_updates=32 if native else 0, physical=generic_work(len(prefix)) if native else None))
                refs.append(write(run.root/"diagnostics"/job/(contract+".json"),
                    dict(contract=contract, body=body, sha256=canonical(body))))
                views.append(dict(predictions=predictions))
            if native:
                replays.append(dict(record_id=case["id"], kind="gold_prefix", views=views))
        if native:
            context.rows[name] = replays
        result = dict(cases=refs, raw_passes=1536, supported_rows=11776, profile=name,
                      raw_bf16_vectors_retained=True, ordinary_results_pooled=False, attempt=attempt)
        result_ref = write(run.root/("results-"+job+".json"),
            dict(plan_identity=plan["identity"], result=result, sha256=canonical(result)))
        write(folder/"receipt.json", dict(status="completed", plan=run.plan_ref, result=result_ref))
    return context, profiles
