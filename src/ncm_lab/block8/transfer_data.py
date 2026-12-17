"""New algorithmic instances and explicit longer/compositional transfer tasks."""

import json
import random
import re

from ncm_lab.block8.curriculum_data import FAMILIES, task
from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.io import canonical_hash

LONG_FAMILIES = ("sort16", "copy32", "json16", "fields8", "code_chain", "code_branch", "code_list", "code_clamp")


def exclusion_key(row):
    """Exclude old parameter instances, including commuted arithmetic/list orders."""
    family, prompt = row["family"], row["prompt"]
    numbers = re.findall(r"-?\d+", prompt)
    if family in {"add", "multiply", "area", "select", "sort"}:
        numbers = sorted(map(int, numbers))
    return canonical_hash([family, numbers if numbers else prompt.split(".")[0]])


def long_task(family, index, seed):
    rng = random.Random(canonical_hash([seed, family, index]))
    a, b, c = rng.randrange(2, 90), rng.randrange(2, 90), rng.randrange(100, 900)
    tests = []
    if family == "sort16":
        values = rng.sample(range(10, 100), 16)
        prompt = "Sort these integers ascending: " + ",".join(map(str, values)) + ". Use commas with no spaces and no explanation."
        answer = ",".join(map(str, sorted(values)))
    elif family == "copy32":
        values = rng.sample(range(10, 100), 32)
        answer = ",".join(map(str, values))
        prompt = "Copy this sequence exactly, preserving order and commas, without spaces or explanation: " + answer
    elif family == "json16":
        values = rng.sample(range(10, 100), 16)
        prompt = 'Return compact JSON with the single key "values" containing this integer array in the same order: ' + ",".join(map(str, values)) + ". No spaces or explanation."
        answer = json.dumps(dict(values=values), separators=(",", ":"))
    elif family == "fields8":
        values = rng.sample(range(10, 100), 8)
        answer = ";".join(f"{key}={value}" for key, value in zip("abcdefgh", values, strict=True))
        prompt = "Copy these eight fields in exactly this order and format, with no spaces or explanation: " + answer
    else:
        if family == "code_chain":
            operation = f"first adds {a} to integer x, multiplies the result by {b}, subtracts {c}, and returns the result modulo {a + b}"
            body = f"    y = x + {a}\n    y = y * {b}\n    y = y - {c}\n    return y % {a + b}"
            def expected(x):
                return ((x + a) * b - c) % (a + b)
        elif family == "code_branch":
            operation = f"returns {a} times x plus {c} when integer x is negative, and otherwise returns {b} times x minus {c}"
            body = f"    if x < 0:\n        return {a} * x + {c}\n    return {b} * x - {c}"
            def expected(x):
                return a * x + c if x < 0 else b * x - c
        elif family == "code_list":
            operation = f"returns a list containing, in order, x plus {a}, x plus {b}, x times {a}, x times {b}, x modulo {a}, and x modulo {b}, for integer x"
            body = f"    return [x + {a}, x + {b}, x * {a}, x * {b}, x % {a}, x % {b}]"
            def expected(x):
                return [x + a, x + b, x * a, x * b, x % a, x % b]
        elif family == "code_clamp":
            operation = f"computes {a} times integer x plus {b}, then clamps the result to the inclusive interval from {-c} to {c}"
            body = f"    y = {a} * x + {b}\n    if y < {-c}:\n        return {-c}\n    if y > {c}:\n        return {c}\n    return y"
            def expected(x):
                return min(c, max(-c, a * x + b))
        else:
            raise ValueError("known bounded transfer family required")
        prompt = f"Write a standalone Python function solve(x) that {operation}. Return only one closed Python code block, no examples or explanation."
        answer = "```python\ndef solve(x):\n" + body + "\n```"
        # Extreme inputs exercise both clamp bounds as well as negative modulo.
        tests = [dict(args=[x], expected=expected(x)) for x in (-1000, -101, -1, 0, 1, 7, 101, 1000)]
    return dict(family=family, prompt=prompt, answer=answer, tests=tests,
        domain="code" if family.startswith("code_") else "instruction",
        semantic_key=canonical_hash([family, prompt]))


def build_cohort(tokenizer, eos, previous, *, short_per_family=32, long_per_family=16, seed=20261204, fixture=False):
    if not 1 <= short_per_family <= 32 or not 1 <= long_per_family <= 16:
        raise ValueError("bounded transfer cohort required")
    excluded = {exclusion_key(r) for r in previous["records"]}
    seen, groups, records = set(excluded), {r["group_id"] for r in previous["records"]}, []
    for cohort, families, count in (("new_instances", FAMILIES, short_per_family), ("long_composition", LONG_FAMILIES, long_per_family)):
        for family in families:
            selected = 0
            for index in range(10000):
                raw = (dict(family=family, **task(family, index, seed, dev=True)) if cohort == "new_instances"
                       else long_task(family, index, seed))
                key = exclusion_key(raw)
                group = "algorithmic:" + raw["semantic_key"]
                if key in seen or group in groups:
                    continue
                prompt = prompt_tokens(tokenizer, raw["prompt"])
                answer = tokenizer.encode(raw["answer"], add_special_tokens=False) + [eos]
                if not prompt or len(prompt) > 256 or not answer or len(answer) > 128 or eos in answer[:-1]:
                    raise ValueError("transfer prompt/complete answer exceeds frozen token bounds")
                if not fixture and cohort == "long_composition" and len(answer) < 32:
                    raise ValueError("long-answer reference must span at least four native blocks")
                records.append(dict(id=f"{cohort}-{family}-{index}", cohort=cohort, group_id=group,
                    exclusion_key=key, prompt_ids=prompt, answer_ids=answer, **raw))
                seen.add(key)
                groups.add(group)
                selected += 1
                if selected == count:
                    break
            else:
                raise ValueError("finite unique-instance generation allowance exhausted")
    value = dict(schema="block8_transfer_cohort_v1", records=records, fixture=fixture, seed=seed, eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template), excluded_prior_keys=sorted(excluded),
        counts=dict(new_instances=len(FAMILIES) * short_per_family, long_composition=len(LONG_FAMILIES) * long_per_family),
        scope="New instances of sixteen shared families, plus eight longer/compositional synthetic families; no broad capability or pretraining-contamination exclusion claim.",
        locked_test_used=False, preparation_limits=dict(candidate_attempts=240000, metadata_read_bytes=128*1024**2, output_bytes=16*1024**2))
    validate_cohort(value, previous, fixture=fixture)
    if len(json.dumps(value).encode()) > 16 * 1024**2:
        raise ValueError("finite transfer cohort serialization allowance exhausted")
    return value


def validate_cohort(value, previous, *, fixture):
    rows = value["records"]
    old_groups = {r["group_id"] for r in previous["records"]}
    excluded = {exclusion_key(r) for r in previous["records"]}
    if (value["schema"] != "block8_transfer_cohort_v1" or bool(value["fixture"]) != bool(fixture)
            or value["locked_test_used"] or value["excluded_prior_keys"] != sorted(excluded)
            or not 1 <= len(rows) <= 640 or len({r["id"] for r in rows}) != len(rows)
            or len({r["group_id"] for r in rows}) != len(rows) or len({r["exclusion_key"] for r in rows}) != len(rows)):
        raise ValueError("disjoint bounded transfer instances required")
    for row in rows:
        allowed = FAMILIES if row["cohort"] == "new_instances" else LONG_FAMILIES if row["cohort"] == "long_composition" else ()
        if (row["family"] not in allowed or row["group_id"] in old_groups or row["exclusion_key"] in excluded
                or row["exclusion_key"] != exclusion_key(row) or row["group_id"] != "algorithmic:" + row["semantic_key"]
                or not row["prompt_ids"] or len(row["prompt_ids"]) > 256 or not 1 <= len(row["answer_ids"]) <= 128
                or row["answer_ids"][-1] not in value["eos_ids"] or any(t in value["eos_ids"] for t in row["answer_ids"][:-1])
                or (not fixture and row["cohort"] == "long_composition" and len(row["answer_ids"]) < 32)):
            raise ValueError("transfer family/identity/prefix/EOS contract changed")
    for cohort, families in (("new_instances", FAMILIES), ("long_composition", LONG_FAMILIES)):
        counts = [sum(r["cohort"] == cohort and r["family"] == family for r in rows) for family in families]
        if not counts or not all(c == counts[0] > 0 for c in counts) or sum(counts) != value["counts"][cohort]:
            raise ValueError("balanced frozen task roster required")
