"""Immutable task data and grouped training exports; no model/tokenizer loading."""

from copy import deepcopy
import json
from pathlib import Path

from .acquisition import load_tasks
from .data import conceptarc, procedural, sudoku_solutions, validate_dataset
from .runtime import Phase, WorkLease, admit_cpu, canonical, checked, read, reference, source_identity, write


def validate_config(config):
    if config.get("schema") != "ncm_structured_workflow_config_v1":
        raise ValueError("structured workflow config required")
    data = config["data"]
    if (set(data["roots_per_split"]) != {"train", "dev", "test"}
            or any(type(n) is not int or not 2 <= n <= 512 or n % 2 for n in data["roots_per_split"].values())
            or not 8 <= data["candidate_limit"] <= 4096 or type(data["seed"]) is not int):
        raise ValueError("finite even per-split procedural root counts required")
    if set(config["budgets"]) != {"acquire", "prepare", "plan", "evaluate"}:
        raise ValueError("all four separately budgeted phases required")
    policy = config["evaluation"]
    if (policy["commit_tokens"] != 8 or policy["inference_policy"] != "native_and_causal_uncached_math_sdpa_v1"
            or not 32 <= policy["min_generation_tokens"] <= policy["max_generation_tokens"] <= 1024
            or not 128 <= policy["max_context_tokens"] <= 8192
            or not 1 <= policy["bootstrap_resamples"] <= 10000
            or not 8 <= policy["answer_margin_tokens"] <= 128):
        raise ValueError("finite validated physical8 correctness policy required")


def training_export(rows):
    return [dict(id=r["id"], root_id=r["root_id"], suite=r["suite"], split=r["split"],
                 distribution=r["distribution"], prompt=r["prompt"], answer=r["reference"],
                 messages=[dict(role="user", content=r["prompt"]),
                           dict(role="assistant", content=r["reference"])])
            for r in rows if r["split"] == "train"]


def prepare(config_path, cache_ref, output, *, fixture_tasks=None):
    config = read(config_path)
    validate_config(config)
    output = Path(output).resolve()
    fixture = fixture_tasks is not None
    inputs = dict(config=reference(config_path), conceptarc=cache_ref, source=source_identity(),
                  fixture=fixture)
    identity = canonical(inputs)
    if (output / "manifest.json").exists():
        manifest = read(output / "manifest.json")
        if manifest["identity"] != identity:
            raise ValueError("prepared dataset inputs changed")
        owner = checked(manifest["owner"])
        if owner["status"] != "completed" or owner["identity"] != identity or owner["result"] != manifest["dataset"]:
            raise ValueError("prepared data lacks matching completed ownership")
        validate_dataset(checked(manifest["dataset"]), allow_fixture=fixture)
        return reference(output / "manifest.json")
    phase = Phase(output, "prepare", identity, config["budgets"]["prepare"],
                  carry_receipts=config.get("prior_preparation_attempts", ()))
    with phase.open() as budget:
        admission = admit_cpu()
        write(output / "inputs.json", inputs, budget=budget)
        if fixture:
            if checked(cache_ref, budget).get("fixture") is not True:
                raise ValueError("fixture preparation requires explicitly marked software source")
            tasks, revision = fixture_tasks, "software-fixture"
        else:
            tasks, revision = load_tasks(cache_ref, budget)
        work = WorkLease(budget)
        rows, rejected = procedural(config["data"], work)
        rows.extend(conceptarc(tasks, config["data"]["concept_roots_per_split"],
                               config["data"]["seed"], revision,
                               config["data"]["heldout_concept_groups"], fixture=fixture))
        # Copy/format admission uses a development root, never a held-out
        # puzzle's revealed solution, and is excluded from primary task scores.
        parent = next(r for r in rows if r["suite"] == "sudoku" and r["split"] == "dev")
        for query, mode in ((1, "copy_board"), (2, "one_blank")):
            row = deepcopy(parent)
            puzzle = deepcopy(row["truth"]["solution"])
            if mode == "one_blank":
                puzzle[0][0] = 0
            row.update(role="format_admission", query_index=query, admission_kind=mode,
                       prompt="Return only this completed standard9x9 Sudoku as a JSON integer matrix; fill the single0 if present.\n"+json.dumps(puzzle))
            row["truth"].update(puzzle=puzzle, clues=81 if mode == "copy_board" else 80)
            rows.append(row)
        for row in rows:
            budget.charge(cases=1)
            row["id"] = row["suite"] + "-" + canonical([row["root_id"], row.get("query_index", 0)])
            if row["suite"] == "sudoku" and len(sudoku_solutions(row["truth"]["puzzle"], work)) != 1:
                raise ValueError("prepared Sudoku uniqueness check failed")
        rows.sort(key=lambda r: (r["suite"], r["split"], r["id"]))
        dataset = dict(schema="ncm_structured_dataset_v1", fixture=fixture, records=rows,
                       inputs=inputs, rejected_candidates=rejected, actual_cpu_work=work.actual,
                       split_policy="Source roots before descendants; conservative equivalence as recorded per root",
                       scope="Owned procedural tasks plus pinned public ConceptARC; pretraining overlap unknown")
        audit = validate_dataset(dataset, allow_fixture=fixture)
        dataset_ref = write(output / "dataset.json", dataset, budget=budget)
        training = dict(schema="ncm_structured_training_data_v1", fixture=fixture,
                        dataset=dataset_ref, records=training_export(rows),
                        rule="Only training roots; labels remain supervision outside prompt-only forward")
        training_ref = write(output / "training.json", training, budget=budget)
        result = dict(schema="ncm_structured_prepared_manifest_v1", identity=identity, fixture=fixture,
                      dataset=dataset_ref, training=training_ref, inputs=inputs, audit=audit,
                      cpu_admission=admission, conceptarc=cache_ref,
                      evaluation_not_started=True,
                      license_notice=checked(cache_ref, budget).get("license_notice", "SOFTWARE FIXTURE ONLY"))
        budget.record["result"] = dataset_ref
        budget.durable()
    result["owner"] = reference(phase.path)
    return write(output / "manifest.json", result)
