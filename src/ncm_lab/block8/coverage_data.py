"""Disjoint parameter coverage and exactly paired Block8 supervision."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
import random

from ncm_lab.block8.transfer_data import LONG_FAMILIES, exclusion_key, long_task
from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.io import canonical_hash

SCHEMA = "block8_parameter_coverage_corpus_v1"
SPLITS = ("shared", "retention", "replay", "expanded", "dev", "confirm")


def borrowed(row, split):
    value = deepcopy(row)
    value.pop("gate", None)
    value.update(split=split, source_record_sha256=canonical_hash(row), origin="previous_training_or_retention")
    return value


def inherited(short, gate):
    return [borrowed(r, "shared" if r["split"] == "train" else "retention") for r in short] + [
        borrowed(r, "replay") for r in gate if r["split"] == "train"
    ]


def length_quotas(gate, policy):
    result = {}
    for family in LONG_FAMILIES:
        lengths = Counter(len(r["answer_ids"]) for r in gate if r["split"] == "train" and r["family"] == family)
        count = sum(lengths.values())
        if not count or policy.train_per_family % count:
            raise ValueError("expanded counts must preserve replay length-stratum proportions")
        result[family] = {n: c * (policy.train_per_family // count) for n, c in lengths.items()}
    return result


def prepare_corpus(tokenizer, eos, short, gate, previous, policy, fixture=False, emit=lambda *a, **k: None):
    rows = inherited(short, gate)
    excluded = {exclusion_key(r) for r in previous}
    seen, groups = set(excluded), {r["group_id"] for r in previous}
    quotas = length_quotas(gate, policy)
    emit("tokenizing_new_long_conversations")
    for family in LONG_FAMILIES:
        counts = Counter()
        lengths = Counter()
        for index in range(10000):
            raw = long_task(family, index, policy.seed)
            key, group = exclusion_key(raw), "algorithmic:" + raw["semantic_key"]
            if key in seen or group in groups:
                continue
            split = "expanded" if counts["expanded"] < policy.train_per_family else "dev" if counts["dev"] < policy.dev_per_family else "confirm"
            if fixture:
                # Explicit tiny CPU fixtures test geometry, never model quality.
                length = next((n for n, q in quotas[family].items() if lengths[n] < q), next(iter(quotas[family])))
                prompt, answer = [1, 4], [8] * (length - 1) + [eos]
            else:
                prompt = prompt_tokens(tokenizer, raw["prompt"])
                answer = tokenizer.encode(raw["answer"], add_special_tokens=False) + [eos]
            if not prompt or len(prompt) > 256 or not 1 <= len(answer) <= 128 or eos in answer[:-1]:
                raise ValueError("bounded complete-answer tokenization required")
            if split == "expanded" and lengths[len(answer)] >= quotas[family].get(len(answer), 0):
                continue
            rows.append(dict(id=f"coverage-{family}-{index}", split=split, group_id=group, exclusion_key=key,
                candidate_index=index, prompt_ids=prompt, answer_ids=answer, origin="new_long_parameters", **raw))
            counts[split] += 1
            if split == "expanded":
                lengths[len(answer)] += 1
            seen.add(key)
            groups.add(group)
            if counts == dict(expanded=policy.train_per_family, dev=policy.dev_per_family, confirm=policy.confirm_per_family):
                break
        else:
            raise ValueError("finite stratified long-conversation preparation allowance exhausted")
    result = dict(schema=SCHEMA, records=rows, fixture=fixture, seed=policy.seed, eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template), excluded_prior_keys=sorted(excluded),
        counts=dict(Counter(r["split"] for r in rows)),
        preparation_limits=dict(candidate_attempts=80000, input_metadata_bytes=128*1024**2, output_bytes=16*1024**2),
        scope="Parameter coverage of shared task templates; confirmation untouched until fixed exports. Fixture IDs are software only.")
    validate_corpus(result, short, gate, previous, policy, fixture)
    if len(json.dumps(result).encode()) > 16*1024**2:
        raise ValueError("finite coverage corpus serialization allowance exhausted")
    emit("tokenization_completed", counts=result["counts"])
    return result


def validate_corpus(value, short, gate, previous, policy, fixture):
    rows = value["records"]
    excluded = {exclusion_key(r) for r in previous}
    old_groups = {r["group_id"] for r in previous}
    expected = inherited(short, gate)
    if (value["schema"] != SCHEMA or bool(value["fixture"]) != bool(fixture) or value["seed"] != policy.seed
            or value["excluded_prior_keys"] != sorted(excluded) or not 1 <= len(rows) <= 1296
            or len({r["id"] for r in rows}) != len(rows) or len({r["group_id"] for r in rows}) != len(rows)):
        raise ValueError("bounded distinct coverage conversations required")
    by_id = {r["id"]: r for r in rows}
    if any(by_id.get(r["id"]) != r for r in expected):
        raise ValueError("original short/replay records or split identities changed")
    if {r["id"] for r in rows if r["split"] in ("shared", "retention", "replay")} != {r["id"] for r in expected}:
        raise ValueError("unexpected borrowed training/retention records")
    seen = set()
    for row in rows:
        if (row["split"] not in SPLITS or not row["prompt_ids"] or len(row["prompt_ids"]) > 256
                or not 1 <= len(row["answer_ids"]) <= 128 or row["answer_ids"][-1] not in value["eos_ids"]
                or any(t in value["eos_ids"] for t in row["answer_ids"][:-1])):
            raise ValueError("coverage split/actual length/genuine EOS contract changed")
        if row["split"] in ("expanded", "dev", "confirm"):
            if (row["family"] not in LONG_FAMILIES or type(row["candidate_index"]) is not int
                    or not 0 <= row["candidate_index"] < 10000):
                raise ValueError("bounded authored candidate identity required")
            key = exclusion_key(row)
            raw = long_task(row["family"], row["candidate_index"], policy.seed)
            if (row["family"] not in LONG_FAMILIES or key in excluded or key in seen
                    or row["exclusion_key"] != key or row["group_id"] in old_groups
                    or row["group_id"] != "algorithmic:" + raw["semantic_key"]
                    or any(row[k] != v for k, v in raw.items())
                    or (not fixture and len(row["answer_ids"]) < 32)):
                raise ValueError("new parameter identity/gold/split exclusion contract changed")
            seen.add(key)
    for family, quotas in length_quotas(gate, policy).items():
        chosen = [r for r in rows if r["family"] == family]
        if Counter(len(r["answer_ids"]) for r in chosen if r["split"] == "expanded") != quotas:
            raise ValueError("matched training answer-length strata changed")
        for split, count in (("expanded", policy.train_per_family), ("dev", policy.dev_per_family), ("confirm", policy.confirm_per_family)):
            if sum(r["split"] == split for r in chosen) != count:
                raise ValueError("balanced new coverage split quota changed")
    counts = dict(Counter(r["split"] for r in rows))
    if value["counts"] != counts:
        raise ValueError("coverage counts changed")
    if not fixture and any(counts[k] != n for k, n in dict(shared=512, retention=128, replay=16, expanded=128, dev=256, confirm=256).items()):
        raise ValueError("real coverage cohort cannot be weakened")


class Cycle:
    """Visit each bounded pool before reshuffling; no hidden unbounded sampling."""
    def __init__(self, values, rng):
        if not values:
            raise ValueError("nonempty paired sampling pool required")
        self.values, self.rng, self.index = list(values), rng, 0
        rng.shuffle(self.values)

    def next(self):
        if self.index == len(self.values):
            self.rng.shuffle(self.values)
            self.index = 0
        result = self.values[self.index]
        self.index += 1
        return result


def paired_draws(value, policy):
    rows = value["records"]
    by_id = {r["id"]: r for r in rows}
    hashes = {r["id"]: canonical_hash(r) for r in rows}
    rng = random.Random(policy.seed)
    short = defaultdict(list)
    long = {a: defaultdict(list) for a in ("replay", "expanded")}
    for row in rows:
        if row["split"] == "shared":
            short[row["family"]].append(row["id"])
        elif row["split"] in long:
            long[row["split"]][row["family"], len(row["answer_ids"])].append(row["id"])
    short_family = [Cycle(sorted(short), rng) for _ in range(2)]
    short_rows = {f: Cycle(ids, rng) for f, ids in sorted(short.items())}
    short_blocks = {f: Cycle([(i, s) for i in ids for s in range(0, len(by_id[i]["answer_ids"]), 8)], rng) for f, ids in sorted(short.items())}
    long_family = [Cycle(LONG_FAMILIES, rng) for _ in range(2)]
    lengths = {(j, f): Cycle(sorted(n for fam, n in long["replay"] if fam == f), rng) for j in range(2) for f in LONG_FAMILIES}
    starts = {(f, n): Cycle(range(0, (n-1)//8*8, 8), rng) for f, n in long["replay"]}
    pools = {}

    def draw(i, start, pool):
        return dict(id=i, start=start, length=min(8, len(by_id[i]["answer_ids"])-start), record_sha256=hashes[i], pool=pool)

    def choose(arm, family, length, start):
        key = arm, family, length, start
        if key not in pools:
            pools[key] = Cycle(long[arm][family, length], rng)
        return draw(pools[key].next(), start, "long")

    result = {a: [] for a in long}
    for _ in range(policy.steps):
        f = short_family[0].next()
        i = short_rows[f].next()
        shared = [draw(i, (len(by_id[i]["answer_ids"])-1)//8*8, "short")]
        for _ in range(3):
            i, start = short_blocks[short_family[1].next()].next()
            shared.append(draw(i, start, "short"))
        batches = {a: list(shared) for a in long}
        for terminal in (True, False, False, False):
            j = 0 if terminal else 1
            f = long_family[j].next()
            n = lengths[j, f].next()
            start = (n-1)//8*8 if terminal else starts[f, n].next()
            for arm in long:
                batches[arm].append(choose(arm, f, n, start))
        for arm in long:
            result[arm].append(batches[arm])
    audit_draws(value, result, policy)
    return result


def audit_draws(value, draws, policy):
    by_id = {r["id"]: r for r in value["records"]}
    positions, anchors, visits = {}, {}, {a: Counter() for a in ("replay", "expanded")}
    if set(draws) != {"replay", "expanded"}:
        raise ValueError("two paired training arms required")
    for arm in draws:
        if len(draws[arm]) != policy.steps:
            raise ValueError("fixed paired update horizon required")
        positions[arm] = anchors[arm] = 0
        for batch in draws[arm]:
            if len(batch) != 8 or [d["pool"] for d in batch] != ["short"]*4+["long"]*4:
                raise ValueError("eight paired mixed block views required")
            for d in batch:
                row = by_id[d["id"]]
                allowed = "shared" if d["pool"] == "short" else arm
                if (row["split"] != allowed or d["record_sha256"] != canonical_hash(row)
                        or d["start"] % 8 or not 0 <= d["start"] < len(row["answer_ids"])
                        or d["length"] != min(8, len(row["answer_ids"])-d["start"])):
                    raise ValueError("paired training draw or split changed")
                positions[arm] += d["length"]
                anchors[arm] += row["answer_ids"][d["start"]+d["length"]-1] in value["eos_ids"]
                for index in range(d["start"], d["start"]+d["length"]):
                    visits[arm][row["id"], index] += 1
    for left, right in zip(draws["replay"], draws["expanded"], strict=True):
        if left[:4] != right[:4]:
            raise ValueError("short rehearsal differs across arms")
        for a, b in zip(left[4:], right[4:], strict=True):
            ra, rb = by_id[a["id"]], by_id[b["id"]]
            if (ra["family"], len(ra["answer_ids"]), a["start"], a["length"]) != (rb["family"], len(rb["answer_ids"]), b["start"], b["length"]):
                raise ValueError("long valid-label/EOS/block pairing changed")
    minimum = min(visits["expanded"][r["id"], j] for r in value["records"] if r["split"] == "expanded" for j in range(len(r["answer_ids"])))
    if not value["fixture"] and minimum < 2:
        raise ValueError("expanded schedule must visit every position twice before launch")
    if positions["replay"] != positions["expanded"] or anchors["replay"] != anchors["expanded"]:
        raise ValueError("paired label/EOS budgets differ")
    return dict(supervised_positions=positions["expanded"], terminal_anchors=anchors["expanded"],
        native_views=policy.steps*8, expanded_minimum_position_visits=minimum,
        expanded_unique_positions=sum(len(r["answer_ids"]) for r in value["records"] if r["split"] == "expanded"))
