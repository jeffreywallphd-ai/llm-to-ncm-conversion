"""Algorithmic study tasks with explicit gold; distinct from software fixtures."""

import json
import random

from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.io import canonical_hash

FAMILIES = ("add", "subtract", "multiply", "divide", "remainder", "linear", "sum", "area",
            "code_add", "code_multiply", "code_affine", "code_modulo",
            "sort", "reverse", "json", "select")


def task(family, index, seed=20261203, dev=False):
    rng = random.Random(canonical_hash([seed, family, index]))
    a, b = rng.randrange(2, 90), rng.randrange(2, 200)
    style = "Reply with only the answer." if not dev else "Output the requested answer alone, without explanation."
    tests = []
    if family == "add":
        problem, answer = f"Compute {a} + {b}.", str(a + b)
    elif family == "subtract":
        problem, answer = f"Compute {a} - {b}.", str(a - b)
    elif family == "multiply":
        problem, answer = f"Compute {a} times {b}.", str(a * b)
    elif family == "divide":
        problem, answer = f"Compute {a * b} divided by {b}.", str(a)
    elif family == "remainder":
        problem, answer = f"What is the remainder when {a} is divided by {b}?", str(a % b)
    elif family == "linear":
        problem, answer = f"Solve for x: {b}*x + {a} = {b * (a % 11 + 1) + a}.", str(a % 11 + 1)
    elif family == "sum":
        problem, answer = f"Sum the integers from 1 through {b} inclusive.", str(b * (b + 1) // 2)
    elif family == "area":
        problem, answer = f"A rectangle has width {a} and height {b}. Give its area as a number.", str(a * b)
    elif family.startswith("code_"):
        domain = "code"
        if family == "code_add":
            operation, expr = f"adds {a} to integer x", f"x + {a}"
            def fn(x):
                return x + a
        elif family == "code_multiply":
            operation, expr = f"multiplies integer x by {b}", f"x * {b}"
            def fn(x):
                return x * b
        elif family == "code_affine":
            operation, expr = f"computes {b} times integer x, then adds {a}", f"{b} * x + {a}"
            def fn(x):
                return b * x + a
        else:
            operation, expr = f"returns integer x modulo positive integer {b}", f"x % {b}"
            def fn(x):
                return x % b
        problem = f"Write a standalone Python function solve(x) that {operation}. Return only one closed Python code block, no examples or explanation."
        answer = f"```python\ndef solve(x):\n    return {expr}\n```"
        tests = [dict(args=[x], expected=fn(x)) for x in (-101, -9, -1, 0, 1, 7, 31, 100)]
        return dict(prompt=problem, answer=answer, tests=tests, domain=domain,
                    semantic_key=canonical_hash([family, operation]))
    elif family == "sort":
        numbers = rng.sample(range(1, 100), 4)
        problem = f"Sort these integers ascending: {','.join(map(str, numbers))}. Use commas with no spaces."
        answer = ",".join(map(str, sorted(numbers)))
    elif family == "reverse":
        word = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz") for _ in range(7))
        problem, answer = f"Reverse the character sequence {word}.", word[::-1]
    elif family == "json":
        problem = f'Return compact JSON with keys "a" then "b", values {a} and {b}, no spaces.'
        answer = json.dumps(dict(a=a, b=b), separators=(",", ":"))
    else:
        problem, answer = f"Return the larger integer from {a} and {b}.", str(max(a, b))
    domain = "math" if family in FAMILIES[:8] else "instruction"
    return dict(prompt=problem + " " + style, answer=answer, tests=tests, domain=domain,
                semantic_key=canonical_hash([family, problem]))


def build_corpus(tokenizer, eos, *, train_per_family=32, dev_per_family=8, seed=20261203, fixture=False):
    """Disjoint semantic instances; held-out wording differs, task families shared."""
    if not 1 <= train_per_family <= 32 or not 1 <= dev_per_family <= 8:
        raise ValueError("finite corpus bounds required")
    seen, records = set(), []
    for family in FAMILIES:
        selected = []
        for index in range(10000):
            dev = len(selected) >= train_per_family
            raw = task(family, index, seed, dev)
            if raw["semantic_key"] in seen:
                continue
            seen.add(raw["semantic_key"])
            prompt = prompt_tokens(tokenizer, raw["prompt"])
            answer = tokenizer.encode(raw["answer"], add_special_tokens=False) + [eos]
            if not fixture and (not prompt or len(prompt) > 256 or len(answer) > 96
                                or any(t == eos for t in answer[:-1])):
                raise ValueError("complete task exceeds sealed token/EOS bounds")
            record = dict(id=family + "-" + str(index), family=family, split="dev" if dev else "train",
                group_id="algorithmic:" + raw["semantic_key"], prompt_ids=prompt, answer_ids=answer, **raw)
            selected.append(record)
            if len(selected) == train_per_family + dev_per_family:
                break
        else:
            raise ValueError("finite distinct task generation allowance exhausted")
        selected[0]["gate"] = True
        records.extend(selected)
    return dict(schema="block8_complete_answer_algorithmic_tasks_v1", seed=seed, records=records,
        template_sha256=canonical_hash(tokenizer.chat_template), eos_ids=[eos], fixture=fixture,
        scope="Synthetic measured task families, not software-test evidence or broad language-model accuracy.",
        split="Unique semantic instances across splits; dev uses different suffix wording; families shared.",
        counts=dict(train=16 * train_per_family, dev=16 * dev_per_family, gate=16),
        preparation_limits=dict(candidate_attempts=160000, input_metadata_bytes=128 * 1024**2,
                                output_bytes=16 * 1024**2))


def validate_corpus(corpus):
    rows = corpus["records"]
    if len(rows) > 640 or len({r["group_id"] for r in rows}) != len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("bounded disjoint conversation tasks required")
    if sum(bool(r.get("gate")) for r in rows) != 16 or any(r.get("gate") and r["split"] != "train" for r in rows):
        raise ValueError("sixteen held-in gate tasks required")
    for r in rows:
        if r["split"] not in {"train", "dev"} or not r["answer_ids"] or r["answer_ids"][-1] not in corpus["eos_ids"]:
            raise ValueError("task split or genuine EOS differs")
        if any(t in corpus["eos_ids"] for t in r["answer_ids"][:-1]):
            raise ValueError("no post-EOS task labels allowed")


def draw_plan(corpus, steps, seed, gate=False, blocks_per_update=4):
    rows = [r for r in corpus["records"] if r.get("gate")] if gate else [r for r in corpus["records"] if r["split"] == "train"]
    rng = random.Random(seed)
    draws = []
    for step in range(1, steps + 1):
        batch = []
        for i in range(blocks_per_update):
            row = rows[rng.randrange(len(rows))]
            last = (len(row["answer_ids"]) - 1) // 8
            offset = last if i == 0 else rng.randrange(last + 1)
            start = offset * 8
            batch.append(dict(id=row["id"], start=start, length=min(8, len(row["answer_ids"]) - start),
                              record_sha256=canonical_hash(row)))
        draws.append(batch)
    return draws


def committed_width(arm, step, first=200, second=350):
    return 2 if arm == "gate" else 8 if arm == "direct" else 2 if step <= first else 4 if step <= second else 8


def parts(record, draw, width):
    if canonical_hash(record) != draw["record_sha256"] or not 1 <= draw["length"] <= 8 or width not in (2, 4, 8):
        raise ValueError("matched reference draw changed")
    if not 0 <= draw["start"] < len(record["answer_ids"]) or draw["start"] + draw["length"] > len(record["answer_ids"]):
        raise ValueError("actual reference lengths required")
    for offset in range(0, draw["length"], width):
        start = draw["start"] + offset
        length = min(width, draw["length"] - offset)
        yield start, record["prompt_ids"] + record["answer_ids"][:start], record["answer_ids"][start:start + length]
