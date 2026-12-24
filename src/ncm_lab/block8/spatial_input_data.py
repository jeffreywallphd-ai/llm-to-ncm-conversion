"""Matched semantic views and representation-qualified maze cases."""

from collections import Counter, defaultdict
from copy import deepcopy

from .constraint_data import view_key
from .interface_data import measure_schedule
from .maze_orientation_data import draw_for
from .spatial_input_serialization import FOOTER, parse_table, public_maze, render_table
from .structured_eval.runtime import canonical
from .structured_eval.serialization_data import paired_prompt


SCHEMA = "block8_spatial_input_v1"
TRAIN_PROMPTS = "2fb35af36a52f22183b1742b4e919f1c5d358739027ab4bd32e3ff8750e05ec6"
EVAL_PROMPTS = "c505e3ebbd2466cf1baeaed0fa8ee17fa4a062b65a29011b735ecb969b756525"
EVAL_ANSWERS = "4acae609f1d07b0aa00b253568822858aca2263f017eab891dce2f5170115076"
SEMANTIC_DRAWS = "3d68bdd89814fc72d2081b76003605f5af88b833228363345593a61f8bcc847d"
FIT_IDS = "7c5630ec978ab5d62599d3dfc2d8f0bc5df5d5e8b87751f8404e14e490108352"


def prompt_tokens(source, tokenizer, budget):
    board, start, goal = public_maze(source["prompt"])
    truth = source["truth"]
    if (board, start, goal) != (truth["maze"], truth["start"], truth["goal"]):
        raise ValueError("public maze fields differ from their independently scored truth")
    text = render_table(board, start, goal)
    if parse_table(text) != (board, start, goal):
        raise ValueError("the public room table lost a maze cell or endpoint")
    ids = tokenizer.prompt(text)
    budget.charge(tokenizer_positions=len(ids))
    return ids, text


def verify_original_tokens(source, prompt_ids, answer_ids, tokenizer, budget):
    stem, found, _ = source["prompt"].partition("Return only")
    if not found:
        raise ValueError("the original public solve question lacks its output clause")
    old = tokenizer.prompt(stem.strip() + "\n" + FOOTER)
    answer = tokenizer.answer(source["reference"])
    budget.charge(tokenizer_positions=len(old) + len(answer))
    if old != prompt_ids or answer != answer_ids:
        raise ValueError("a changed maze must reconstruct its exact original prompt and labels")
    if answer[-1] not in tokenizer.eos_ids or any(value in tokenizer.eos_ids for value in answer[:-1]):
        raise ValueError("the unchanged answer must have exactly one genuine terminal EOS")


def semantic_draws(records, draws):
    rows = {row["id"]: row for row in records}
    return [[[draw["id"], draw["start"], draw["length"], draw["pool"],
              rows[draw["id"]]["answer_ids"][draw["start"]:draw["start"] + draw["length"]]]
             for draw in batch] for batch in draws]


def transform_training(corpus, draws, tokenizer, budget):
    revised, changed = [], []
    for original in corpus["records"]:
        if original["family"] != "maze":
            revised.append(original)
            continue
        verify_original_tokens(original["evaluation_row"], original["prompt_ids"],
                               original["answer_ids"], tokenizer, budget)
        ids, _ = prompt_tokens(original["evaluation_row"], tokenizer, budget)
        if ids == original["prompt_ids"]:
            raise ValueError("the proposed input intervention must change every maze prompt")
        row = dict(original, prompt_ids=ids)
        revised.append(row)
        changed.append(row)
    if len(revised) != 1687 or len(changed) != 494:
        raise ValueError("the complete matched corpus requires 494 changed and 1193 unchanged rows")
    lookup = {row["id"]: row for row in revised}
    transformed = [[draw_for(draw, lookup[draw["id"]]) for draw in batch] for batch in draws]
    if canonical(semantic_draws(revised, transformed)) != SEMANTIC_DRAWS:
        raise ValueError("the exact semantic exposure, offsets or answer masks changed")
    witness = canonical([[row["id"], row["prompt_ids"]] for row in sorted(changed, key=lambda row: row["id"])])
    audit = measure_schedule(revised, transformed, tokenizer.eos_ids)
    source = sum(audit["source_positions"].values())
    anchor = sum(len(lookup[draw["id"]]["prompt_ids"]) + draw["start"] + draw["length"] - 1
                 for batch in transformed for draw in batch)
    maximum = max(len(lookup[draw["id"]]["prompt_ids"]) + draw["start"] + 8
                  for batch in transformed for draw in batch)
    if (witness, len(transformed), source, anchor, maximum,
        sum(audit["supervised_positions"].values()), sum(audit["eos_by_slot"].values())) != (
            TRAIN_PROMPTS, 1500, 5347808, 5319477, 2329, 79669, 3889):
        raise ValueError("the independent tokenizer and complete schedule witnesses differ")
    drawn = {draw["id"] for batch in transformed for draw in batch}
    counts = Counter(lookup[draw["id"]]["family"] for batch in transformed for draw in batch)
    if (len(drawn), len(drawn & {row["id"] for row in changed}), counts["maze"]) != (1682, 489, 4547):
        raise ValueError("drawn, dormant or maze-exposure counts differ")
    return dict(corpus, records=revised), dict(corpus, records=changed), transformed, audit


def rebind_states(previous, old_draws, draws, records, corpus_ref, draws_ref):
    """Retain identical verified labels while binding the new prompt-bearing rows."""
    rows = {row["id"]: row for row in records}
    targets = {}
    for old_batch, batch in zip(old_draws, draws, strict=True):
        for old, draw in zip(old_batch, batch, strict=True):
            target = previous["targets"].get(view_key(old))
            if target is None:
                if rows[draw["id"]]["family"] in ("maze", "sudoku"):
                    raise ValueError("a structured scheduled view lost its verified labels")
                continue
            if (target["draw"] != old or {k: v for k, v in old.items() if k != "record_sha256"}
                    != {k: v for k, v in draw.items() if k != "record_sha256"}):
                raise ValueError("state rebinding changed semantic view selection")
            answer = rows[draw["id"]]["answer_ids"][draw["start"]:draw["start"] + draw["length"]]
            if answer != target["answer_ids"]:
                raise ValueError("state rebinding changed valid labels or terminal EOS")
            targets[view_key(draw)] = dict(target, draw=draw)
    if len(targets) != len(previous["targets"]):
        raise ValueError("state rebinding must preserve every unique operation view")
    return dict(previous, corpus=corpus_ref, draws=draws_ref, targets=targets)


def fit_cases(panel, records, tokenizer, budget):
    rows = {row["id"]: row for row in records}
    groups = defaultdict(list)
    for pair in panel["pairs"]:
        if pair["split"] == "train" and not pair["focal"]:
            groups[pair["size"], pair["distance"], pair["pivot"], pair["detour"]].append(pair)
    chosen = [pair for key in sorted(groups)
              for pair in sorted(groups[key], key=lambda pair: canonical([20261224, "fit", pair["root"]]))[:2]]
    ids = [member for pair in chosen for member in pair["members"]]
    if len(groups) != 16 or len(ids) != 64 or canonical(ids) != FIT_IDS:
        raise ValueError("the registered stratified ordinary-fit selection differs")
    cases = []
    for key in ids:
        row = rows[key]
        case = paired_prompt(row["evaluation_row"], "solve", 0, tokenizer, budget)
        if case is None or case["variants"]["legacy"]["prompt_ids"] != row["prompt_ids"]:
            raise ValueError("the fit diagnostic must match an actually trained raster prompt")
        if case["id"] != key or case["variants"]["legacy"]["answer_ids"] != row["answer_ids"]:
            raise ValueError("the fit diagnostic changed its original semantic ID or labels")
        cases.append(dict(case, role="fit_solve", variants=dict(legacy=case["variants"]["legacy"])))
    return cases, chosen


def table_case(case, tokenizer, budget):
    if case["suite"] != "maze" or case["role"] not in ("solve", "fit_solve"):
        raise ValueError("only public maze-solving questions receive an additional table representation")
    original = case["variants"]["legacy"]
    verify_original_tokens(case["row"], original["prompt_ids"], original["answer_ids"], tokenizer, budget)
    ids, text = prompt_tokens(case["row"], tokenizer, budget)
    variant = dict(original, prompt_ids=ids, prompt=text)
    return dict(case, id="table:" + case["id"], variants=dict(legacy=variant),
                spatial_input=dict(representation="table", semantic_id=case["id"]))


def original_case(case):
    result = deepcopy(case)
    result["spatial_input"] = dict(representation="raster", semantic_id=case["id"])
    if result["variants"].keys() != {"legacy"}:
        raise ValueError("the original fixed scoring representation is required")
    return result


def verify_evaluation_tables(cases):
    if len(cases) != 216:
        raise ValueError("exactly 216 original public maze questions require table analogues")
    prompts = canonical(sorted([[case["spatial_input"]["semantic_id"],
                                 case["variants"]["legacy"]["prompt_ids"]] for case in cases]))
    answers = canonical(sorted([[case["spatial_input"]["semantic_id"],
                                 case["variants"]["legacy"]["answer_ids"]] for case in cases]))
    if (prompts, answers) != (EVAL_PROMPTS, EVAL_ANSWERS):
        raise ValueError("the independent evaluation prompt or label witness differs")
