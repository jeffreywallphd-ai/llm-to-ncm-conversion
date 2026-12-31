"""Fixed EOS-inclusive and directed practice from the certified cached corpus."""

from collections import Counter
from copy import deepcopy

from .curriculum_data import parts
from .interface_data import measure_schedule
from .structured_eval.runtime import canonical


SEED = 20261231
ORDERED_DIGEST = "40596cdfefee85c7fe4a71ed8c3e22dae012bbb61f8af2a29bffe8f26c1008e4"
LABELS_BY_SLOT = [10240, 9574, 9433, 8113, 7433, 6369, 6320, 5742]
EOS_BY_SLOT = [666, 141, 1320, 680, 1064, 49, 578, 302]


def directed_banks(records, certificate):
    rows = {row["id"]: row for row in records}
    banks = [[], []]
    for item in certificate["cases"]:
        graph = item["graph"]
        if graph["kind"] != "graph":
            continue
        row = rows[item["id"]]
        if (row["split"] not in ("train", "shared", "long_train")
                or canonical(row) != item["training_row_sha256"]):
            raise ValueError("directed practice requires its exact certified training row")
        options = [graph["vertices"][index] for index in graph["anchors"]]
        answer = row["evaluation_row"]["reference"]
        if len(options) != 2 or options[0] == options[1] or answer not in options:
            raise ValueError("the certified directed label must choose one of two distinct options")
        banks[options.index(answer)].append(row["id"])
    if [len(bank) for bank in banks] != [29, 29] or len(set(banks[0]+banks[1])) != 58:
        raise ValueError("the sealed directed practice bank requires twenty-nine rows per side")
    for bank in banks:
        bank.sort(key=lambda identifier: canonical([SEED, "graph", identifier]))
    return banks


def transform(records, original, banks, eos_ids):
    rows = {row["id"]: row for row in records}
    result, directed = [], 0
    for batch in original:
        updated = []
        if len(batch) != 8:
            raise ValueError("each original update must retain eight ordered views")
        for source in batch:
            draw = deepcopy(source)
            code = draw.get("operation", {}).get("code")
            if code == "full1-first":
                bank = banks[directed % 2]
                identifier = bank[(directed//2) % len(bank)]
                row = rows[identifier]
                operation = dict(draw["operation"], family=row["group_id"], code="directed_aug", sampled_prefix=False,
                                 true_parent_length=len(row["answer_ids"]), public_goal="directed")
                draw.update(id=identifier, record_sha256=canonical(row), start=0,
                            length=len(row["answer_ids"]), operation=operation)
                directed += 1
            elif code == "full1-terminal":
                identifier = draw["id"].removesuffix("-full")+"-near8"
                row = rows[identifier]
                draw.update(id=identifier, record_sha256=canonical(row), start=8, length=1)
                draw["operation"].update(code="near8_eos", sampled_prefix=False,
                    true_parent_length=len(row["answer_ids"]), public_goal="near", includes_true_eos=True)
            elif code in ("prefix2", "prefix4", "prefix6"):
                draw["length"] += 1
                draw["operation"].update(sampled_prefix=False, includes_true_eos=True)
            row = rows[draw["id"]]
            [(_, _, answer)] = parts(row, draw, 8)
            if row["split"] not in ("train", "shared", "long_train"):
                raise ValueError("every selected view must retain its original training split")
            if code in ("full1-first", "full1-terminal", "prefix2", "prefix4", "prefix6"):
                if answer[-1] not in eos_ids or draw["start"]+draw["length"] != len(row["answer_ids"]):
                    raise ValueError("an EOS-inclusive view must use the genuine whole-answer endpoint")
            updated.append(draw)
        result.append(updated)
    return result


def census(records, draws, eos_ids):
    rows = {row["id"]: row for row in records}
    counts, labels, terminals, distinct = Counter(), Counter(), Counter(), set()
    ordered, native, causal, maximum = [], 0, 0, 0
    for batch_index, batch in enumerate(draws):
        for view_index, draw in enumerate(batch):
            row = rows[draw["id"]]
            [(start, prompt, answer)] = parts(row, draw, 8)
            category = draw.get("operation", {}).get("code") or (
                row["family"] if draw["pool"] == "copy" else draw["pool"])
            counts[category] += 1
            labels[category] += len(answer)
            terminals[category] += sum(token in eos_ids for token in answer)
            ordered.append([batch_index, view_index, row["id"], start, len(answer)])
            native += len(prompt)+8
            causal += len(prompt)+len(answer)-1
            maximum = max(maximum, len(prompt)+8)
            distinct.add(row["id"])
    audit = measure_schedule(records, draws, eos_ids)
    return dict(ordered_sha256=canonical(ordered), n_graph=[29, 29], counts=dict(counts),
        labels=dict(labels), terminals=dict(terminals),
        by_slot=[audit["labels_by_slot"].get(str(slot), 0) for slot in range(1, 9)],
        by_eos=[audit["eos_by_slot"].get(str(slot), 0) for slot in range(1, 9)],
        native=native, causal=causal, max_native=maximum, distinct=len(distinct),
        views=len(ordered), nlabels=sum(labels.values()), neos=sum(terminals.values())), audit


def build(records, original, certificate, eos_ids, expected):
    if len(records) != 4759 or len(original) != 1280:
        raise ValueError("the complete certified corpus and fixed ordered H stream are required")
    draws = transform(records, original, directed_banks(records, certificate), eos_ids)
    measured, audit = census(records, draws, eos_ids)
    if (measured != expected or measured["ordered_sha256"] != ORDERED_DIGEST
            or measured["by_slot"] != LABELS_BY_SLOT or measured["by_eos"] != EOS_BY_SLOT
            or measured["views"] != 10240 or measured["nlabels"] != 63224 or measured["neos"] != 4800):
        raise ValueError("the complete EOS and directed exposure differs from the accepted prospective census")
    return draws, audit, measured
