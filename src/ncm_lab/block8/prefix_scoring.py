"""Strict raw sequence scoring with independent syntax and content measures."""

from collections import Counter
import re


def score(row, text, token_ids, eos, eos_ids):
    if not isinstance(text, str) or len(text) > 32768 or row["family"] not in ("sort16", "move_copy"):
        raise ValueError("a bounded declared sequence output is required")
    sorting = row["family"] == "sort16"
    syntax = bool(re.fullmatch(r"[0-9]+(?:,[0-9]+)*" if sorting else r"[NESW](?:,[NESW])*", text))
    predicted = text.split(",") if syntax else []
    expected = row["answer"].split(",")
    count = len(predicted) == len(expected)
    equality = syntax and text == row["answer"]
    content_ids = token_ids[:-1] if token_ids and token_ids[-1] in eos_ids else token_ids
    exact_ids = content_ids == row["answer_ids"][:-1]
    multiset = syntax and Counter(predicted) == Counter(expected)
    inversions = (sum(int(a) > int(b) for i, a in enumerate(predicted) for b in predicted[i + 1:])
                  if syntax and sorting else None)
    divergence = next((i for i, (a, b) in enumerate(zip(predicted, expected, strict=False)) if a != b),
                      min(len(predicted), len(expected)))
    return dict(syntax=syntax, admitted=syntax and eos, genuine_eos=eos, semantic=equality and exact_ids,
                complete=equality and exact_ids and eos, correct_length=count, multiset=multiset,
                inversions=inversions, first_symbol_divergence=divergence,
                duplicate_count=sum(max(0, value - 1) for value in Counter(predicted).values()) if syntax else None,
                omitted_symbols=sum((Counter(expected) - Counter(predicted)).values()) if syntax else None,
                unexpected_symbols=sum((Counter(predicted) - Counter(expected)).values()) if syntax else None,
                pair_repeats=[predicted[i] == predicted[i + 1] for i in range(0, len(predicted) - 1, 2)] if syntax else [],
                expected_symbols=len(expected), predicted_symbols=len(predicted),
                exact_content_ids=exact_ids, terminal_id=token_ids[-1] if eos and token_ids else None,
                reference_terminal_id=row["answer_ids"][-1])
