"""Deterministic complete-sequence exposure and grouped position-seven edits."""

from collections import Counter, defaultdict
import random
import re

from .curriculum_data import parts
from .interface_data import measure_schedule
from .structured_eval.runtime import canonical
from .structured_eval.serialization_data import OUTPUT_CLAUSES
from .transfer_data import exclusion_key


SEED = 20261226
QUOTAS = dict(graph=256, maze=512, sudoku=384, conceptarc=384, short=768, long=768)
EXPECTED_REHEARSAL = "6980b2f3f87f9213cf93d91f3d81d769bc96801cce66f63938b1aa4abe4c32d0"
MAX_CANDIDATES = 16384
LENGTHS = (40, 42, 44, 46)
PATTERNS = ("doubled", "independent")


def move_key(moves):
    """Group all square symmetries and reversed, direction-inverted walks."""
    if not moves or set(moves) - set("NESW"):
        raise ValueError("a nonempty cardinal move sequence is required")
    vectors = dict(N=(0, -1), E=(1, 0), S=(0, 1), W=(-1, 0))
    labels = {value: key for key, value in vectors.items()}
    forms = []
    for swap in (False, True):
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            transformed = []
            for letter in moves:
                x, y = vectors[letter]
                if swap:
                    x, y = y, x
                transformed.append(labels[sx * x, sy * y])
            value = "".join(transformed)
            forms.extend((value, value[::-1].translate(str.maketrans("NESW", "SWNE"))))
    return "moves:" + canonical(min(forms))


def sort_key(values):
    return "sort:" + canonical(sorted(values))


def exclusion_keys(row):
    family = row.get("family", row.get("suite"))
    if family in ("sort", "sort16"):
        text = row.get("answer", row.get("reference", ""))
        if re.fullmatch(r"\d+(?:,\d+)+", text):
            return {sort_key([int(value) for value in text.split(",")])}
    if family == "maze" or family == "move_copy":
        text = row.get("answer", row.get("reference", ""))
        if not text and "evaluation_row" in row:
            text = row["evaluation_row"]["reference"]
        if re.fullmatch(r"[NESW](?:,[NESW])*", text):
            return {move_key(text.replace(",", ""))}
    return set()


def make_sequence(bank, stratum, index):
    rng = random.Random(canonical([SEED, bank, stratum, index]))
    if bank == "sort_train":
        values = rng.sample(range(10, 100), 16)
        return [values], dict(pattern="distinct16", edit="unpaired")
    if bank == "sort_pairs":
        values = sorted(rng.sample(range(10, 100), 17))
        a, b = values[2:4]
        if a // 10 == b // 10 or ((a % 10 == b % 10) != (stratum == "stable")):
            return None
        common = values[:2] + values[4:]
        rng.shuffle(common)
        position = rng.randrange(16)
        siblings = [common[:position] + [v] + common[position:] for v in (a, b)]
        if rng.randrange(2):
            siblings.reverse()
        return siblings, dict(pattern="distinct16", edit=stratum, alternatives=[a, b],
                              gaps=[values[i + 1] - values[i] for i in range(16)])
    length_text, pattern = stratum.split("-")
    length = int(length_text)
    moves = [rng.choice("NESW") for _ in range(length // 2 if pattern == "doubled" else length)]
    first = [move for move in moves for _ in range(2)] if pattern == "doubled" else moves
    if bank == "move_train":
        return [first], dict(pattern=pattern, length=length, edit="unpaired")
    if bank != "move_pairs":
        raise ValueError("a registered sequence bank is required")
    second = first.copy()
    letter = rng.choice([move for move in "NESW" if move != first[6]])
    second[6] = letter
    if pattern == "doubled":
        second[7] = letter
    siblings = [first, second]
    if rng.randrange(2):
        siblings.reverse()
    return siblings, dict(pattern=pattern, length=length,
                          edit="changed" if pattern == "doubled" else "stable")


def materialize(values, bank, stratum, index, metadata, tokenizer, budget):
    sorting = bank.startswith("sort")
    answer = ",".join(map(str, sorted(values) if sorting else values))
    if sorting:
        prompt = ("Sort these integers ascending: " + ",".join(map(str, values))
                  + ". Use commas with no spaces and no explanation.")
        semantic = sort_key(values)
    else:
        prompt = ("Copy this sequence of moves in the stated output format.\n"
                  + " ".join(values) + "\n" + OUTPUT_CLAUSES["maze"][0])
        semantic = move_key("".join(values))
    ids, labels = tokenizer.prompt(prompt), tokenizer.answer(answer)
    budget.charge(tokenizer_positions=len(ids) + len(labels))
    expected = (75, 48) if sorting else (len(values) + 35, len(values) + 1)
    if (len(ids), len(labels)) != expected or labels[-1] not in tokenizer.eos_ids or any(
            token in tokenizer.eos_ids for token in labels[:-1]):
        raise ValueError("the actual pinned-tokenizer sequence geometry differs from the accepted forecast")
    key = canonical([bank, stratum, index, semantic])
    return dict(id=f"prefix-{bank}-{stratum}-{index}-{key[:16]}", group_id=semantic,
                split="train" if bank.endswith("train") else "dev", family="sort16" if sorting else "move_copy",
                domain="sequence", prompt=prompt, answer=answer, prompt_ids=ids, answer_ids=labels,
                source_values=values, semantic_key=semantic, bank=bank, stratum=stratum,
                candidate_index=index, metadata=metadata)


def generate(tokenizer, budget, excluded_keys, excluded_prompts, prior_exclusion_hashes=()):
    seen, prompts = set(excluded_keys), set(excluded_prompts)
    prior = set(prior_exclusion_hashes)
    rows, families, rejected = [], [], Counter()
    jobs = [("sort_train", "distinct16", 256),
            *( ("move_train", f"{length}-{pattern}", 32) for length in LENGTHS for pattern in PATTERNS),
            ("sort_pairs", "changed", 32), ("sort_pairs", "stable", 32),
            *( ("move_pairs", f"{length}-{pattern}", 8) for length in LENGTHS for pattern in PATTERNS)]
    for bank, stratum, quota in jobs:
        selected = 0
        for index in range(MAX_CANDIDATES):
            budget.charge(candidates=1)
            budget.charge(check_operations=256)
            result = make_sequence(bank, stratum, index)
            if result is None:
                rejected["edit_stratum"] += 1
                continue
            values, metadata = result
            candidates = [materialize(value, bank, stratum, index, metadata, tokenizer, budget) for value in values]
            keys = [row["semantic_key"] for row in candidates]
            hashes = [canonical(row["prompt_ids"]) for row in candidates]
            aliases = {key for row in candidates if row["family"] == "sort16" for key in (
                exclusion_key(row), canonical(["sort16", sorted(row["source_values"])]))}
            if aliases & prior:
                rejected["prior_exclusion_registry"] += 1
                continue
            if len(set(keys)) != len(keys) or set(keys) & seen:
                rejected["semantic_collision"] += 1
                continue
            if len(set(hashes)) != len(hashes) or set(hashes) & prompts:
                rejected["prompt_collision"] += 1
                continue
            seen.update(keys)
            prompts.update(hashes)
            if bank.endswith("pairs"):
                family = "prefix-pair:" + canonical([bank, stratum, index, keys])
                for member, row in enumerate(candidates):
                    row.update(group_id=family, member=member)
                left, right = candidates
                a, b = left["answer_ids"], right["answer_ids"]
                if (a[:6] != b[:6] or a[6] == b[6] or a[8:] != b[8:]
                        or (a[7] == b[7]) != (metadata["edit"] == "stable")):
                    raise ValueError("the exact token-seven/eight sibling edit contract differs")
                families.append(dict(id=family, bank="sort" if bank.startswith("sort") else "move",
                                     members=[row["id"] for row in candidates], **metadata))
            rows.extend(candidates)
            selected += 1
            if selected == quota:
                break
        if selected != quota:
            raise ValueError("the finite sequence-generation stratum allowance is exhausted")
    if len(rows) != 768 or len(families) != 128 or sum(row["split"] == "train" for row in rows) != 512:
        raise ValueError("the complete accepted sequence bank is required")
    return rows, families, dict(rejected)


def rehearsal(records, draws):
    by_id = {row["id"]: row for row in records}
    pools = defaultdict(list)
    flattened = [draw for batch in draws for draw in batch]
    if len(flattened) != 12000:
        raise ValueError("the complete predecessor occurrence schedule is required")
    for index, draw in enumerate(flattened):
        group = by_id[draw["id"]]["family"] if draw["pool"] == "copy" else draw["pool"]
        pools[group].append(index)
    chosen = []
    for group, quota in QUOTAS.items():
        selected = sorted(pools[group], key=lambda i: (canonical([SEED, "old", group, i]), i))[:quota]
        if len(selected) != quota:
            raise ValueError("the stratified occurrence rehearsal quota cannot be filled")
        chosen.extend(selected)
    if canonical(sorted(chosen)) != EXPECTED_REHEARSAL:
        raise ValueError("the independently counted rehearsal occurrence digest differs")
    return [(index, flattened[index]) for index in chosen]


def schedule(original, draws, fresh, eos):
    selected = rehearsal(original, draws)
    pools = defaultdict(list)
    for index, draw in selected:
        pool = draw["pool"] if draw["pool"] != "copy" else "structured"
        pools[pool].append((canonical([SEED, "sequence", pool, index]), index, draw))
    for values in pools.values():
        values.sort()
    new = {}
    for bank in ("sort", "move"):
        views = []
        for row in fresh:
            if row["bank"] != bank + "_train":
                continue
            for start in range(0, 48, 8):
                draw = dict(id=row["id"], record_sha256=canonical(row), start=start,
                            length=min(8, len(row["answer_ids"]) - start), pool="copy")
                if not 1 <= draw["length"] <= 8:
                    raise ValueError("each new sequence must provide its six complete declared views")
                views.append((canonical([SEED, "sequence", bank, row["id"], start]), draw))
        new[bank] = [draw for _, draw in sorted(views, key=lambda pair: (pair[0], pair[1]["id"], pair[1]["start"]))]
    result = []
    for step in range(768):
        entries = []
        for pool, positions in (("structured", (2 * step, 2 * step + 1)),
                                ("short", (step,)), ("long", (step,))):
            for pos in positions:
                _, index, draw = pools[pool][pos]
                entries.append((["old", index], draw))
        for bank in ("sort", "move"):
            for draw in new[bank][2 * step:2 * step + 2]:
                entries.append(([bank, draw["id"], draw["start"]], draw))
        entries.sort(key=lambda pair: (canonical([SEED, "within", step, pair[0]]), pair[0]))
        result.append([draw for _, draw in entries])
    records = [*original, *fresh]
    audit = measure_schedule(records, result, eos)
    by_id = {row["id"]: row for row in records}
    native, causal, maximum = 0, 0, 0
    for batch in result:
        for draw in batch:
            [(start, prefix, answer)] = parts(by_id[draw["id"]], draw, 8)
            native += len(prefix) + 8
            causal += len(prefix) + len(answer) - 1
            maximum = max(maximum, len(prefix) + 8)
    if (sum(audit["supervised_positions"].values()), sum(audit["eos_by_slot"].values()),
            native, causal, maximum) != (42940, 1728, 1321849, 1309493, 2313):
        raise ValueError("actual complete-answer and rehearsal dose differs from the accepted forecast")
    return result, audit, dict(native_source=native, anchor_source=causal, maximum_native_length=maximum,
                               selected_old_occurrences=sorted(index for index, _ in selected))


def evaluation(rows, families):
    exposed = []
    sort = [row for row in rows if row["bank"] == "sort_train"]
    exposed.extend(sorted(sort, key=lambda row: canonical([SEED, "fit-sort", row["id"]]))[:16])
    for length in LENGTHS:
        for pattern in PATTERNS:
            candidates = [row for row in rows if row["bank"] == "move_train"
                          and row["metadata"]["length"] == length and row["metadata"]["pattern"] == pattern]
            exposed.extend(sorted(candidates, key=lambda row: canonical([SEED, "fit-move", row["id"]]))[:2])
    cases = []
    for row in [*(row for row in rows if row["split"] == "dev"), *exposed]:
        cases.append(dict(id=row["id"], root_id=row["group_id"], suite="sequence",
                          role="fit_sequence" if row["split"] == "train" else "heldout_sequence",
                          difficulty=row["stratum"], bank="sort" if row["bank"].startswith("sort") else "move",
                          row=row, cap=64, context=1536,
                          variants=dict(legacy=dict(prompt_ids=row["prompt_ids"], answer_ids=row["answer_ids"]))))
    if len(cases) != 288 or len(exposed) != 32:
        raise ValueError("all held-out pairs and exposed singletons are required")
    return dict(cases=cases, families=families, exposed_training_ids=[row["id"] for row in exposed])
