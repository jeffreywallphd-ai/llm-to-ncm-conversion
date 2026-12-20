"""Admit verified ordinary solutions on the frozen Block8 copy schedule."""

from collections import Counter, defaultdict

from .interface_data import SUITES, measure_schedule
from .structured_eval.data import sudoku_solutions
from .structured_eval.runtime import canonical, checked
from .structured_eval.scoring import validate_truth
from .structured_eval.serialization_data import OUTPUT_CLAUSES, format_answer, parse_answer, question


def ordinary_row(base, source, tokenizer, budget):
    if (source["id"] != base["source_id"] or source["root_id"] != base["group_id"]
            or source["suite"] != base["family"] or source["split"] != "train"):
        raise ValueError("ordinary row must be the exact admitted training source")
    row, stem = question(source, "solve", 0)
    validate_truth(row)
    suite, truth = row["suite"], row["truth"]
    if suite == "sudoku" and sudoku_solutions(truth["puzzle"], budget) != [truth["solution"]]:
        raise ValueError("ordinary Sudoku supervision requires the verified unique solution")
    prompt = tokenizer.prompt(stem + "\n" + OUTPUT_CLAUSES[suite][0])
    solution = parse_answer(row, row["reference"], "legacy")
    answer = tokenizer.answer(format_answer(row, solution, "legacy"))
    budget.charge(tokenizer_positions=len(prompt)+len(answer))
    if (not prompt or not answer or answer[-1] not in tokenizer.eos_ids
            or any(token in tokenizer.eos_ids for token in answer[:-1])
            or len(prompt)+base["cap"] > 4096 or len(answer)+32 > base["cap"]):
        raise ValueError("ordinary supervision failed its tokenizer, context or EOS contract")
    if suite != "conceptarc" and answer != base["answer_ids"]:
        raise ValueError("procedural solutions must preserve the exact supervised tokens")
    return dict(base, prompt_ids=prompt, answer_ids=answer, evaluation_row=row)


def source_inputs(parent, budget):
    assay = checked(parent["baseline_plan"], budget)
    previous = checked(assay["predecessor"], budget)
    source = checked(previous["input_plan"], budget)
    admitted = checked(source["training"], budget)
    dataset = checked(source["dataset"], budget)
    ids = {row["id"] for row in admitted["records"]}
    records = {row["id"]: row for row in dataset["records"] if row["id"] in ids}
    if admitted["fixture"] is not False or len(records) != 327 or records.keys() != ids:
        raise ValueError("the pinned training-only structured admission differs")
    return source["config"], records


def matched_data(parent, corpus, draws, roster, raw, tokenizer, budget):
    cases = roster["cases"]
    heldout = {case["root_id"] for case in cases if case["role"] != "fit"}
    prompts = {canonical(variant["prompt_ids"]) for case in cases
               for variant in case["variants"].values()}
    groups = defaultdict(list)
    for row in corpus["records"]:
        if row["group_id"] in heldout:
            raise ValueError("training and evaluation roots overlap")
        prompts.add(canonical(row["prompt_ids"]))
        if row["domain"] == "structured":
            groups[row["group_id"]].append(row)
    changed, retained = {}, []
    for root, group in groups.items():
        arc = group[0]["family"] == "conceptarc"
        if len(group) != (3 if arc else 1):
            raise ValueError("ordinary replacement requires whole training roots")
        ordinary = [ordinary_row(row, raw[row["source_id"]], tokenizer, budget) for row in group]
        if any(len(row["answer_ids"]) != len(old["answer_ids"])
               for row, old in zip(ordinary, group, strict=True)):
            if not arc:
                raise ValueError("procedural label length differs")
            retained.append(root)
            continue
        hashes = {canonical(row["prompt_ids"]) for row in ordinary}
        if len(hashes) != len(ordinary) or hashes & prompts:
            raise ValueError("ordinary prompt collides with a training or evaluation role")
        prompts.update(hashes)
        changed.update((row["id"], row) for row in ordinary)

    rows = [changed.get(row["id"], row) for row in corpus["records"]]
    digests = {key: canonical(row) for key, row in changed.items()}
    schedule = [[dict(draw, record_sha256=digests[draw["id"]]) if draw["id"] in digests else draw
                 for draw in batch] for batch in draws]
    audit = measure_schedule(rows, schedule, tokenizer.eos_ids)
    for key in ("updates", "views", "supervised_positions", "eos_by_slot", "labels_by_slot"):
        if audit[key] != parent["draw_audit"][key]:
            raise ValueError("ordinary supervision changed the fixed slot exposure: " + key)
    heldin = []
    for case in cases:
        if case["role"] != "fit":
            continue
        row = changed[case["id"]]
        heldin.append(dict(case, id=case["id"]+"-ordinary-heldin", role="fit_solve",
                           row=row["evaluation_row"], variants={"legacy": dict(
                               prompt_ids=row["prompt_ids"], answer_ids=row["answer_ids"])}))
    draw_counts = Counter(changed[draw["id"]]["family"] for batch in draws for draw in batch
                          if draw["id"] in changed)
    by_id = {row["id"]: row for row in rows}
    geometry = max(len(by_id[d["id"]]["prompt_ids"])+d["start"]+8 for batch in schedule for d in batch)
    verified = dict(rows_by_suite={s: sum(r["family"] == s for r in changed.values()) for s in SUITES},
                    draws_by_suite=dict(draw_counts), copy_only_arc_roots=sorted(retained),
                    copy_only_arc_draws=5000-sum(draw_counts.values()), heldin_cases=len(heldin),
                    native_max_geometry=geometry,
                    solve_ids=sorted(changed))
    if (len(rows), len(changed), sum(draw_counts.values()), len(retained), len(cases), len(heldin),
            len({case["root_id"] for case in heldin})) != (1255, 249, 4345, 10, 192, 24, 16):
        raise ValueError("the registered exact-exposure ordinary treatment did not reproduce")
    if (len({case["id"] for case in heldin}) != 24
            or {case["id"] for case in heldin} & {case["id"] for case in cases}
            or verified["rows_by_suite"] != dict(sudoku=64, graph=60, maze=62, conceptarc=63)
            or geometry != 2329):
        raise ValueError("the admitted held-in identities or maximum native geometry differ")
    return dict(corpus, records=rows), schedule, dict(roster, cases=cases+heldin), audit, verified
