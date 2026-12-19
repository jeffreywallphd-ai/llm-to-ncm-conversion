"""Whole-root admission, task correctness and correct-prefix summaries."""

from collections import Counter, defaultdict

from .execution import paired
from .serialization_data import ENCODINGS, ROOTS_PER_ROLE, SUITES


METRICS = ("syntax", "genuine_eos", "admitted", "semantic", "complete", "exact")


def structured_summary(cases):
    roots = defaultdict(list)
    for result in cases:
        roots[result["root_id"]].append(result["score"])
    measured = {metric: {root: all(value[metric] for value in values)
                        for root, values in roots.items()} for metric in METRICS}
    return dict(roots=len(roots), queries=len(cases),
                root_counts={metric: sum(values.values()) for metric, values in measured.items()},
                errors=dict(Counter(error for result in cases for error in result["score"]["errors"]))), measured


def oracle_summary(cases):
    totals, correct = [0]*8, [0]*8
    exact = 0
    for case in cases:
        first_error = None
        for view in case["views"]:
            for slot, matched in enumerate(view["correct"]):
                totals[slot] += 1
                correct[slot] += matched
                if first_error is None and not matched:
                    first_error = view["start"] + slot
        exact += first_error is None
    return dict(queries=len(cases), positions_by_slot=totals, correct_by_slot=correct,
                exact_reference_queries=exact)


def summarize(plan, all_results, budget):
    profiles = {profile["id"]: dict(structured={}, language={}, oracle={}) for profile in plan["profiles"]}
    for profile_id, summary in profiles.items():
        cases = [case for case in all_results if case["profile"] == profile_id]
        ordinary_deltas = []
        for suite in SUITES:
            summary["structured"][suite] = {}
            for role in ("copy", "solve"):
                results, outcomes = {}, {}
                for encoding in ENCODINGS:
                    chosen = [case for case in cases if (case["suite"], case["role"], case["encoding"], case["kind"])
                              == (suite, role, encoding, "free")]
                    results[encoding], outcomes[encoding] = structured_summary(chosen)
                    if results[encoding]["roots"] != ROOTS_PER_ROLE[suite]:
                        raise ValueError("complete paired scoring requires every assigned root")
                metadata = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="development")
                            for case in cases if case["suite"] == suite and case["role"] == role}
                comparisons = {
                    key: paired(outcomes["compact"][key], outcomes["legacy"][key], metadata,
                                plan["bootstrap_resamples"], plan["seed"], budget)
                    for key in ("admitted", "complete", "exact")
                }
                results["compact_minus_legacy"] = comparisons
                summary["structured"][suite][role] = results
                if role == "solve":
                    ordinary_deltas.append(comparisons["admitted"]["difference"])
        summary["macro_ordinary_admission_delta"] = sum(ordinary_deltas)/len(SUITES)
        summary["compact_admission_signal"] = (
            summary["macro_ordinary_admission_delta"] >= .25
            and all(summary["structured"][suite][role]["compact"]["root_counts"][metric] >= threshold
                    for suite, threshold in (("sudoku", 6), ("graph", 6), ("maze", 6), ("conceptarc", 3))
                    for role, metric in (("copy", "exact"), ("solve", "admitted")))
        )
        for panel in ("confirm", "confirm_retention"):
            values = [case for case in cases if case["suite"] == "language" and case["role"] == panel
                      and case["kind"] == "free"]
            summary["language"][panel] = dict(rows=len(values),
                complete=sum(row["score"]["complete"] for row in values),
                genuine_eos=sum(row["score"]["genuine_eos"] for row in values),
                sorting=sum(row["difficulty"] == "sort16" and row["score"]["complete"] for row in values),
                code_cases=sum(row["score"]["code"] is not None for row in values),
                code_pass=sum((row["score"]["code"] or {}).get("passed") is True for row in values))
        oracle = [case for case in cases if case["kind"] == "gold_prefix"]
        for suite in (*SUITES, "language"):
            for encoding in (*ENCODINGS, "tracking"):
                chosen = [case for case in oracle if case["suite"] == suite and case["encoding"] == encoding]
                if chosen:
                    summary["oracle"][f"{suite}/{encoding}"] = oracle_summary(chosen)
        summary["work"] = dict(
            free_rows=sum(case["kind"] == "free" for case in cases), gold_prefix_rows=len(oracle),
            backbone_calls=sum(case["work"]["backbone_calls"] for case in cases),
            source_positions=sum(case["work"]["source_positions"] for case in cases),
            hierarchy_updates=sum(case["work"]["hierarchy_updates"] for case in cases),
        )
    return profiles
