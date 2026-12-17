"""New, grouped confirmation/retention data; all fitting rows remain unchanged."""

from collections import Counter
from copy import deepcopy

from ncm_lab.block8.commitment_data import problem_key
from ncm_lab.block8.coverage_scaling_data import encode
from ncm_lab.block8.curriculum_data import FAMILIES, task
from ncm_lab.block8.transfer_data import LONG_FAMILIES, long_task
from ncm_lab.runtime.io import canonical_hash

SCHEMA = "block8_latent_weight_confirmation_v1"
CANDIDATES = 10000
RETENTION_POLICY = "fresh_except_exhausted_code_add_recorded_holdouts_v1"


def reused_code_add(previous, policy):
    """The88-value family is exhausted; reuse declared holdouts, never fitting keys.

    This prospective exception is explicit even when a small fixture has unused
    values. It cannot silently convert other exhausted families into reused data.
    """
    fitting = {
        problem_key(r)
        for r in previous
        if r.get("split") in ("train", "shared", "replay", "expanded", "long_train")
    }
    fitting_groups = {
        r["group_id"]
        for r in previous
        if r.get("split") in ("train", "shared", "replay", "expanded", "long_train")
    }
    candidates = {}
    for row in sorted(previous, key=canonical_hash):
        if (
            row["family"] == "code_add"
            and row.get("split") in ("dev", "retention", "fresh_short", "confirm_retention")
            and problem_key(row) not in fitting
            and row["group_id"] not in fitting_groups
        ):
            candidates.setdefault(problem_key(row), row)
    selected = sorted(candidates, key=lambda key: canonical_hash([policy.seed, key]))
    if len(selected) < policy.retention_per_family:
        raise ValueError("insufficient recorded held-out code_add keys outside every fitting set")
    result = []
    for key in selected[: policy.retention_per_family]:
        source = candidates[key]
        raw = {
            k: deepcopy(source[k]) for k in ("family", "prompt", "answer", "tests", "domain", "semantic_key")
        }
        if "canonical_prompt" in source:
            raw["canonical_prompt"] = source["canonical_prompt"]
        result.append(
            dict(
                id="latent-confirm_retention-code_add-reused-" + key,
                group_id=source["group_id"],
                exclusion_key=key,
                candidate_index=None,
                split="confirm_retention",
                prompt_ids=list(source["prompt_ids"]),
                answer_ids=list(source["answer_ids"]),
                origin="reused_recorded_holdout",
                borrowed_record_sha256=canonical_hash(source),
                borrowed_id=source["id"],
                **raw,
            )
        )
    return result


def prepare(tokenizer, eos, previous, policy, fixture, charge):
    excluded = {problem_key(r) for r in previous}
    seen = set(excluded)
    semantic = {(r["family"], r["semantic_key"]) for r in previous if "semantic_key" in r}
    rows = []
    attempts = 0
    reused = reused_code_add(previous, policy)
    for split, families, count in (
        ("confirm", LONG_FAMILIES, policy.confirm_per_family),
        ("confirm_retention", FAMILIES, policy.retention_per_family),
    ):
        for family in families:
            if split == "confirm_retention" and family == "code_add":
                for row in reused:
                    rows.append(row)
                    attempts += 1
                    charge(source=len(row["prompt_ids"]), answer=len(row["answer_ids"]), steps=2)
                continue
            collected = 0
            for index in range(CANDIDATES):
                attempts += 1
                charge(steps=1)
                raw = (
                    long_task(family, index, policy.seed)
                    if split == "confirm"
                    else dict(family=family, **task(family, index, policy.seed, dev=True))
                )
                key = problem_key(raw)
                if key in seen or (family, raw["semantic_key"]) in semantic:
                    continue
                prompt, answer = encode(raw, tokenizer, eos, policy, fixture)
                row = dict(
                    id=f"latent-{split}-{family}-{index}",
                    group_id="latent:" + key,
                    exclusion_key=key,
                    candidate_index=index,
                    split=split,
                    origin="fresh_parameters",
                    prompt_ids=prompt,
                    answer_ids=answer,
                    **raw,
                )
                rows.append(row)
                seen.add(key)
                semantic.add((family, raw["semantic_key"]))
                collected += 1
                charge(source=len(prompt), answer=len(answer), steps=1)
                if collected == count:
                    break
            else:
                raise ValueError(
                    "finite latent-weight confirmation authoring candidates exhausted: " + family
                )
    value = dict(
        schema=SCHEMA,
        records=rows,
        excluded_prior_keys=sorted(excluded),
        seed=policy.seed,
        fixture=fixture,
        eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template),
        counts=dict(Counter(r["split"] for r in rows)),
        candidate_attempts=attempts,
        retention_policy=RETENTION_POLICY,
        counts_by_origin=dict(Counter(r["origin"] for r in rows)),
    )
    validate(value, previous, policy, fixture, tokenizer)
    return value


def validate(value, previous, policy, fixture, tokenizer=None):
    rows = value["records"]
    excluded = {problem_key(r) for r in previous}
    reused = {r["id"]: r for r in reused_code_add(previous, policy)}
    if (
        value["schema"] != SCHEMA
        or value["fixture"] is not fixture
        or value["seed"] != policy.seed
        or value["excluded_prior_keys"] != sorted(excluded)
        or len(rows) > 768
        or len({r["id"] for r in rows}) != len(rows)
        or len({r["group_id"] for r in rows}) != len(rows)
        or not 1 <= value["candidate_attempts"] <= 24 * CANDIDATES
        or len(value["eos_ids"]) != 1
        or type(value["eos_ids"][0]) is not int
        or value["retention_policy"] != RETENTION_POLICY
    ):
        raise ValueError("sealed bounded latent confirmation corpus required")
    seen = set()
    semantic = {(r["family"], r["semantic_key"]) for r in previous if "semantic_key" in r}
    counts = Counter()
    for row in rows:
        split = row["split"]
        index = row["candidate_index"]
        families = LONG_FAMILIES if split == "confirm" else FAMILIES
        borrowed = row["origin"] == "reused_recorded_holdout"
        if (
            split not in ("confirm", "confirm_retention")
            or row["family"] not in families
            or (not borrowed and (type(index) is not int or not 0 <= index < CANDIDATES))
        ):
            raise ValueError("confirmation split/family/candidate changed")
        raw = (
            row
            if borrowed
            else (
                long_task(row["family"], index, policy.seed)
                if split == "confirm"
                else dict(family=row["family"], **task(row["family"], index, policy.seed, dev=True))
            )
        )
        key = problem_key(row)
        if borrowed:
            if row != reused.get(row["id"]):
                raise ValueError("recorded code_add holdout/provenance/fitting exclusion changed")
        elif row["origin"] != "fresh_parameters":
            raise ValueError("explicit fresh/reused data origin required")
        if (
            key in seen
            or (not borrowed and key in excluded)
            or (not borrowed and (row["family"], row["semantic_key"]) in semantic)
            or row["exclusion_key"] != key
            or (not borrowed and row["group_id"] != "latent:" + key)
            or any(row.get(k) != v for k, v in raw.items())
        ):
            raise ValueError("confirmation identity/gold/exclusion changed")
        if (
            not row["prompt_ids"]
            or len(row["prompt_ids"]) > policy.max_prompt_tokens
            or not 1 <= len(row["answer_ids"]) <= 128
            or row["answer_ids"][-1] not in value["eos_ids"]
            or any(t in value["eos_ids"] for t in row["answer_ids"][:-1])
            or any(type(t) is not int or t < 0 for t in row["prompt_ids"] + row["answer_ids"])
        ):
            raise ValueError("true prompt/reference lengths and genuine EOS required")
        if tokenizer is not None:
            prompt, answer = encode(raw, tokenizer, value["eos_ids"][0], policy, fixture)
            if row["prompt_ids"] != prompt or row["answer_ids"] != answer:
                raise ValueError("authored prompt/reference token alignment changed")
        seen.add(key)
        semantic.add((row["family"], row["semantic_key"]))
        counts[(split, row["family"])] += 1
    expected = {("confirm", f): policy.confirm_per_family for f in LONG_FAMILIES}
    expected.update({("confirm_retention", f): policy.retention_per_family for f in FAMILIES})
    if counts != expected:
        raise ValueError("exact confirmation/retention family counts required")
    if value["counts"] != dict(Counter(r["split"] for r in rows)):
        raise ValueError("confirmation split summary changed")
    expected_origin = dict(
        fresh_parameters=8 * policy.confirm_per_family + 15 * policy.retention_per_family,
        reused_recorded_holdout=policy.retention_per_family,
    )
    if (
        value["counts_by_origin"] != dict(Counter(r["origin"] for r in rows))
        or value["counts_by_origin"] != expected_origin
    ):
        raise ValueError("fresh and explicitly reused retention counts changed")


def paired_draws(parent, steps):
    bank = parent["draws"]["expanded"]
    if len(bank) != steps:
        raise ValueError("complete parent draw bank must match the fixed endpoint")
    rows = {r["id"]: r for r in parent["records"]}
    totals = Counter()
    covered = set()
    ids = set()
    for batch in bank:
        if len(batch) != 8 or Counter(d["pool"] for d in batch) != dict(short=4, long=4):
            raise ValueError("four short/four long views required")
        for d in batch:
            row = rows[d["id"]]
            start = d["start"]
            n = d["length"]
            if (
                canonical_hash(row) != d["record_sha256"]
                or not 1 <= n <= 8
                or not 0 <= start < len(row["answer_ids"])
                or start % 8
                or n != min(8, len(row["answer_ids"]) - start)
                or row["split"] != ("shared" if d["pool"] == "short" else "long_train")
            ):
                raise ValueError("unchanged parent gold-prefix draws required")
            totals["supervised_positions"] += n
            totals[d["pool"] + "_positions"] += n
            totals["terminal_anchors"] += int(start + n == len(row["answer_ids"]))
            if d["pool"] == "long":
                ids.add(row["id"])
                covered.update((row["id"], i) for i in range(start, start + n))
    expected = {(i, p) for i in parent["long_ids"] for p in range(len(rows[i]["answer_ids"]))}
    if ids != set(parent["long_ids"]) or covered != expected:
        raise ValueError("all fitting conversations and canonical positions must be covered")
    return dict(replay=bank, expanded=bank), dict(totals), sorted(ids)
