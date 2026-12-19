"""Prepare matched copy and rehearsal views without using evaluation answers."""

from collections import Counter, defaultdict
import random

from ncm_lab.block8.curriculum_data import parts
from ncm_lab.block8.structured_eval.serialization_data import (
    CAPS, OUTPUT_CLAUSES, SUITES, format_answer, parse_answer, question,
)
from ncm_lab.block8.structured_eval.scoring import validate_truth
from ncm_lab.runtime.io import canonical_hash


SEED = 20261220
UPDATES = 1000
COPY_PER_UPDATE = 5
REHEARSAL_PER_UPDATE = 3
MIN_ARC_ROOTS = 24


def copy_row(source, ordinal, tokenizer, budget):
    row, text = question(source, "copy", ordinal)
    validate_truth(row)
    suite = row["suite"]
    prompt = text + "\n" + OUTPUT_CLAUSES[suite][0]
    target = format_answer(row, parse_answer(row, row["reference"], "legacy"), "legacy")
    ids, answer = tokenizer.prompt(prompt), tokenizer.answer(target)
    budget.charge(tokenizer_positions=len(ids)+len(answer))
    if not ids or not answer or answer[-1] not in tokenizer.eos_ids or any(
        token in tokenizer.eos_ids for token in answer[:-1]
    ):
        raise ValueError("copy labels require a single actual terminal EOS")
    if len(ids)+CAPS[suite] > 4096 or len(answer)+32 > CAPS[suite]:
        return None
    return dict(id=row["id"], group_id=row["root_id"], split="train", family=suite,
                domain="structured", prompt_ids=ids, answer_ids=answer, source_id=source["id"],
                evaluation_row=row, difficulty=row["difficulty"], cap=CAPS[suite])


def build_copy_bank(structured, admitted_ids, evaluation_cases, tokenizer, budget):
    """Deduplicate transformed prompts and retain all admitted queries of each root."""
    heldout_roots = {case["root_id"] for case in evaluation_cases}
    prompts = {canonical_hash(case["variants"]["legacy"]["prompt_ids"]) for case in evaluation_cases
               if "legacy" in case["variants"]}
    train_roots = defaultdict(list)
    for source in structured["records"]:
        if source["id"] in admitted_ids:
            if source["split"] != "train" or source["root_id"] in heldout_roots:
                raise ValueError("copy bank contains a non-training or held-out root")
            train_roots[source["root_id"]].append(source)
    if {row["id"] for group in train_roots.values() for row in group} != admitted_ids:
        raise ValueError("resolved training rows differ from the admitted IDs")
    counts, accepted, excluded = Counter(), [], []
    for root in sorted(train_roots, key=lambda r: canonical_hash([SEED, r])):
        sources = sorted(train_roots[root], key=lambda row: row.get("query_index", 0))
        suite = sources[0]["suite"]
        if len(sources) != (3 if suite == "conceptarc" else 1):
            raise ValueError("training roots must contain all their admitted queries")
        candidates = [copy_row(row, counts[suite], tokenizer, budget) for row in sources]
        counts[suite] += 1
        if any(row is None for row in candidates):
            excluded.append(dict(root=root, reason="copy_token_admission"))
            continue
        hashes = [canonical_hash(row["prompt_ids"]) for row in candidates]
        if set(hashes) & prompts:
            excluded.append(dict(root=root, reason="duplicate_transformed_prompt"))
            continue
        prompts.update(hashes)
        accepted.extend(candidates)
    graph = {option: [row for row in accepted if row["family"] == "graph"
                     and row["evaluation_row"]["truth"]["options"].index(
                         row["evaluation_row"]["truth"]["target"]) == option]
             for option in (0, 1)}
    quota = min(map(len, graph.values()))
    trimmed = {row["group_id"] for values in graph.values() for row in values[quota:]}
    accepted = [row for row in accepted if row["group_id"] not in trimmed]
    excluded.extend(dict(root=root, reason="balanced_graph_choices") for root in sorted(trimmed))
    by_suite = {suite: {r["group_id"] for r in accepted if r["family"] == suite} for suite in SUITES}
    if len(by_suite["conceptarc"]) < MIN_ARC_ROOTS or any(len(group) < 4 for group in by_suite.values()):
        raise ValueError("insufficient admitted whole copy roots for the registered contrast")
    return accepted, excluded


def all_views(rows):
    views = []
    for row in rows:
        answer = row["answer_ids"]
        digest = canonical_hash(row)
        for start in range(0, len(answer), 8):
            views.append(dict(id=row["id"], record_sha256=digest, start=start,
                              length=min(8, len(answer)-start), pool="copy"))
    return views


def copy_schedule(rows, count, rng):
    views = all_views(rows)
    if not views or len(views) > count:
        raise ValueError("complete structural block bank exceeds the fixed exposure")
    lookup = {row["id"]: row for row in rows}
    supplement = {}
    for suite in SUITES:
        first = [v for v in views if lookup[v["id"]]["family"] == suite and v["start"] == 0]
        last = [v for v in views if lookup[v["id"]]["family"] == suite
                and v["start"]+v["length"] == len(lookup[v["id"]]["answer_ids"])]
        supplement[suite] = (first, last)
    original = len(views)
    for i in range(count-original):
        suite = SUITES[(i//2) % len(SUITES)]
        views.append(rng.choice(supplement[suite][i % 2]))
    rng.shuffle(views)
    return views


def rehearsal_schedule(corpus, draws, excluded_roots, count, rng):
    lookup = {row["id"]: row for row in corpus["records"]}
    pools = {"short": [], "long": []}
    allowed = dict(short="shared", long="long_train")
    for batch in draws:
        for draw in batch:
            pool = draw["pool"]
            row = lookup[draw["id"]]
            if pool not in allowed or row["split"] != allowed[pool]:
                raise ValueError("rehearsal draw is not bound to the sealed training split")
            if row["group_id"] not in excluded_roots:
                list(parts(row, draw, 8))
                pools[pool].append(draw)
    if count % 2 or min(map(len, pools.values())) < count//2:
        raise ValueError("not enough eligible sealed short and long rehearsal views")
    mixed, ids = [], set()
    for pool in pools.values():
        rng.shuffle(pool)
        chosen = pool[:count//2]
        ids.update(draw["id"] for draw in chosen)
        mixed.extend(chosen)
    rng.shuffle(mixed)
    return [row for row in corpus["records"] if row["id"] in ids], mixed


def paired_draws(structured, language, previous_draws, evaluation_cases, steps=UPDATES):
    rng = random.Random(SEED)
    copy = copy_schedule(structured, steps*COPY_PER_UPDATE, rng)
    excluded = {case["root_id"] for case in evaluation_cases}
    retained, rehearsal = rehearsal_schedule(language, previous_draws, excluded,
                                              steps*REHEARSAL_PER_UPDATE, rng)
    if {row["id"] for row in structured} & {row["id"] for row in retained}:
        raise ValueError("structured and rehearsal row identities collide")
    schedule = [
        copy[i*COPY_PER_UPDATE:(i+1)*COPY_PER_UPDATE]
        + rehearsal[i*REHEARSAL_PER_UPDATE:(i+1)*REHEARSAL_PER_UPDATE]
        for i in range(steps)
    ]
    for batch in schedule:
        rng.shuffle(batch)
    return structured+retained, schedule


def measure_schedule(records, schedule, eos):
    by_id = {row["id"]: row for row in records}
    views, labels, eos_by_slot, slots = Counter(), Counter(), Counter(), Counter()
    sources = Counter()
    for batch in schedule:
        if len(batch) != COPY_PER_UPDATE+REHEARSAL_PER_UPDATE:
            raise ValueError("matched update must contain exactly eight views")
        for draw in batch:
            [(start, context, answer)] = parts(by_id[draw["id"]], draw, 8)
            pool = draw["pool"]
            views[pool] += 1
            labels[pool] += len(answer)
            sources[pool] += len(context)+8
            for slot, token in enumerate(answer, 1):
                slots[str(slot)] += 1
                if token in eos:
                    if start+len(answer) != len(by_id[draw["id"]]["answer_ids"]) or slot != len(answer):
                        raise ValueError("EOS must be the final valid slot of its whole parent")
                    eos_by_slot[str(slot)] += 1
    return dict(updates=len(schedule), views=dict(views), supervised_positions=dict(labels),
                source_positions=dict(sources), eos_by_slot=dict(eos_by_slot), labels_by_slot=dict(slots),
                schedule_sha256=canonical_hash(schedule))
