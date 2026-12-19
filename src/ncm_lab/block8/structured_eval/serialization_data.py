"""Paired development prompts and strict answer codecs for the Block8 assay."""

from collections import defaultdict
from copy import deepcopy
import json
import re

from .runtime import canonical
from .scoring import grid, score, validate_truth


SUITES = ("sudoku", "graph", "maze", "conceptarc")
ENCODINGS = ("legacy", "compact")
CAPS = dict(sudoku=200, graph=40, maze=96, conceptarc=384)
ROOTS_PER_ROLE = dict(sudoku=8, graph=8, maze=8, conceptarc=4)
OUTPUT_CLAUSES = {
    "sudoku": (
        "Return only a JSON 9-by-9 matrix of integers 1 through 9.",
        "Return only nine lines of nine digits each, with no spaces or punctuation.",
    ),
    "graph": (
        "Return only the chosen vertex label.",
        "Return only A for the first listed vertex or B for the second.",
    ),
    "maze": (
        "Return only comma-separated uppercase N,E,S,W moves.",
        "Return only contiguous uppercase N,E,S,W moves, with no separators.",
    ),
    "conceptarc": (
        "Return only a rectangular JSON integer matrix with entries 0 through 9.",
        "Return only a rectangular grid with one line of digits per row, and no spaces or punctuation.",
    ),
}


def parse_answer(row, text, encoding):
    """Decode syntax without using the solution or guessing at malformed output."""
    if encoding not in ENCODINGS or not isinstance(text, str) or len(text) > 32768:
        raise ValueError("bounded answer and registered encoding required")
    suite = row["suite"]
    text = text.strip()
    if suite == "graph":
        options = row["truth"]["options"]
        if encoding == "compact":
            if text not in ("A", "B"):
                raise ValueError("option_letter")
            return options[("A", "B").index(text)]
        if text not in options:
            raise ValueError("vertex_label")
        return text
    if suite == "maze":
        pattern = r"[NESW](?:,[NESW])*" if encoding == "legacy" else r"[NESW]+"
        if not re.fullmatch(pattern, text):
            raise ValueError("action_format")
        return text.split(",") if encoding == "legacy" else list(text)
    if encoding == "legacy":
        value = grid(json.loads(text))
    else:
        if not re.fullmatch(r"[0-9]+(?:\n[0-9]+)*", text):
            raise ValueError("digit_rows")
        value = grid([[int(digit) for digit in line] for line in text.split("\n")])
    if suite == "sudoku":
        grid(value, 9, 9)
        if any(not 1 <= cell <= 9 for line in value for cell in line):
            raise ValueError("digit_range")
    elif suite == "conceptarc":
        if any(not 0 <= cell <= 9 for line in value for cell in line):
            raise ValueError("color_range")
    else:
        raise ValueError("unknown suite")
    return value


def format_answer(row, value, encoding):
    suite = row["suite"]
    if suite == "graph":
        return value if encoding == "legacy" else "AB"[row["truth"]["options"].index(value)]
    if suite == "maze":
        return ("," if encoding == "legacy" else "").join(value)
    if encoding == "legacy":
        return json.dumps(value, separators=(",", ":"))
    return "\n".join("".join(str(digit) for digit in line) for line in value)


def score_output(row, text, eos, encoding):
    try:
        value = parse_answer(row, text, encoding)
    except ValueError:
        return dict(syntax=False, genuine_eos=eos, admitted=False, semantic=False,
                    complete=False, exact=False, errors=["answer_format"] + ([] if eos else ["no_genuine_eos"]))
    decoded = format_answer(row, value, "legacy")
    result = score(row, decoded, eos)
    expected = parse_answer(row, row["reference"], "legacy")
    return dict(syntax=True, genuine_eos=eos, admitted=eos, semantic=result["semantic_correct"],
                complete=result["complete_correct"], exact=value == expected and eos,
                errors=result["errors"])


def question(source, role, ordinal):
    row = deepcopy(source)
    suite, truth = row["suite"], row["truth"]
    if role == "solve":
        stem, separator, tail = row["prompt"].partition("Return only")
        if not separator:
            raise ValueError("expected an explicit output clause in the source question")
        _, newline, content = tail.partition("\n")
        return row, stem.strip() + ("\n" + content if newline else "")
    if suite == "sudoku":
        puzzle = deepcopy(truth["solution"])
        if ordinal % 2:
            puzzle[ordinal % 9][(ordinal * 2) % 9] = 0
        truth.update(puzzle=puzzle, clues=80 if ordinal % 2 else 81)
        return row, "Copy this Sudoku board, replacing the single 0 if present.\n" + json.dumps(puzzle)
    if suite == "graph":
        i = truth["options"].index(truth["target"])
        labels = f"{truth['options'][0]}, {truth['options'][1]}"
        return row, f"The two vertex labels in order are {labels}. Select the {'first' if i == 0 else 'second'}."
    if suite == "maze":
        path = row["reference"].split(",")
        return row, "Copy this sequence of moves in the stated output format.\n" + " ".join(path)
    _, separator, content = row["prompt"].rpartition("\nInput:")
    if not separator:
        raise ValueError("expected a single source query grid")
    given = grid(json.loads(content))
    truth["output"] = given
    row["reference"] = json.dumps(given, separators=(",", ":"))
    return row, "Copy this grid exactly.\n" + json.dumps(given, separators=(",", ":"))


def paired_prompt(source, role, ordinal, tokenizer, budget):
    row, body = question(source, role, ordinal)
    validate_truth(row)
    cap = CAPS[row["suite"]]
    reference_value = parse_answer(row, row["reference"], "legacy")
    variants = {}
    for encoding, clause in zip(ENCODINGS, OUTPUT_CLAUSES[row["suite"]], strict=True):
        prompt = body + "\n" + clause
        answer = format_answer(row, reference_value, encoding)
        prompt_ids, answer_ids = tokenizer.prompt(prompt), tokenizer.answer(answer)
        budget.charge(tokenizer_positions=len(prompt_ids) + len(answer_ids))
        if not prompt_ids or not answer_ids or answer_ids[-1] not in tokenizer.eos_ids:
            raise ValueError("missing prompt or genuine reference EOS")
        if any(token in tokenizer.eos_ids for token in answer_ids[:-1]):
            raise ValueError("reference contains an early EOS")
        if len(prompt_ids) + cap > 4096 or len(answer_ids) + 32 > cap:
            return None
        if parse_answer(row, answer, encoding) != reference_value:
            raise ValueError("answer codec changed the semantics")
        variants[encoding] = dict(prompt_ids=prompt_ids, answer_ids=answer_ids, prompt=prompt)
    return dict(id=row["id"], root_id=row["root_id"], suite=row["suite"], role=role,
                difficulty=row["difficulty"], cap=cap, row=row, variants=variants)


def ranked_roots(groups, seed, suite):
    strata = defaultdict(list)
    for values in groups.values():
        first = values[0]
        stratum = first["difficulty"] if suite != "graph" else first["truth"]["options"].index(first["truth"]["target"])
        strata[stratum].append(values)
    for values in strata.values():
        values.sort(key=lambda rows: canonical([seed, suite, rows[0]["root_id"]]))
    return [strata[key][index] for index in range(max(map(len, strata.values())))
            for key in sorted(strata) if index < len(strata[key])]


def structured_pairs(dataset, admitted, tokenizer, seed, budget):
    pools = {suite: defaultdict(list) for suite in SUITES}
    for row in dataset["records"]:
        if row["split"] == "dev" and "role" not in row and row["id"] in admitted:
            pools[row["suite"]][row["root_id"]].append(row)
    selected, excluded = [], []
    for suite in SUITES:
        needed = ROOTS_PER_ROLE[suite]
        counts = dict(copy=0, solve=0)
        if not pools[suite]:
            raise ValueError("no admitted development roots for " + suite)
        roles = ("copy", "solve")
        if suite == "graph":
            roles = ("copy", "copy", "solve", "solve")
        for members in ranked_roots(pools[suite], seed, suite):
            role = roles[sum(counts.values()) % len(roles)]
            paired = [paired_prompt(row, role, counts[role], tokenizer, budget)
                      for row in sorted(members, key=lambda row: row.get("query_index", 0))]
            if any(row is None for row in paired):
                excluded.append(dict(root_id=members[0]["root_id"], suite=suite, reason="paired_token_admission"))
                continue
            if len(paired) != (3 if suite == "conceptarc" else 1):
                raise ValueError("whole structured root required")
            selected.extend(paired)
            counts[role] += 1
            if counts == dict(copy=needed, solve=needed):
                break
        if counts != dict(copy=needed, solve=needed):
            raise ValueError("structured admission quota exhausted for " + suite)
        if suite == "graph":
            for role in counts:
                first = sum(item["row"]["truth"]["options"][0] == item["row"]["truth"]["target"]
                            for item in selected if item["suite"] == suite and item["role"] == role)
                if first != needed//2:
                    raise ValueError("graph option positions are not balanced")
    return selected, excluded
