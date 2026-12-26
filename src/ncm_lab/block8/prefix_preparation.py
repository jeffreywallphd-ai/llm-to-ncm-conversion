"""Bounded tokenizer-only preparation for the matched affine-prefix study."""

import argparse
from collections import Counter
from pathlib import Path
import platform

from .concentration_plan import owned
from .prefix_data import evaluation, exclusion_keys, generate, schedule
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, raw, reference, source_identity, write


SCHEMA = "block8_prefix_scan_study_v1"
GIB, MIB = 1024**3, 1024**2
CAPS = dict(read_bytes=2 * GIB, write_bytes=256 * MIB, retained_bytes=256 * MIB,
            files=65536, candidates=131072, tokenizer_positions=10000000, check_operations=100000000)
DATA_SOURCE = ("block8/prefix_data.py", "block8/prefix_preparation.py")


def exclusion_inputs(parent, relation, budget):
    """Read approved training exports and used panels, with locked answers excluded."""
    assay = bounded_input(parent["baseline_plan"], budget)
    final = bounded_input(assay["predecessor"], budget)
    structured_plan = bounded_input(final["input_plan"], budget)
    prepared = bounded_input(structured_plan["prepared"], budget)
    copy = bounded_input(parent["ordinary_supervision"]["copy_plan"], budget)
    refs = [parent["corpus"], copy["corpus"], parent["spatial_input"]["original_corpus"],
            prepared["training"], parent["evaluation_roster"], assay["roster"],
            parent["spatial_input"]["core"], parent["spatial_input"]["added"],
            relation["learned_relations"]["directed_switches"]]
    keys, prompts, prior_keys, sources = set(), set(), set(), []
    unique = {canonical(ref): ref for ref in refs}
    for ref in unique.values():
        value = bounded_input(ref, budget)
        if value.get("fixture"):
            raise ValueError("software fixtures cannot supply real exclusions")
        prior_keys.update(value.get("excluded_prior_keys", []))
        entries = value.get("records", value.get("cases", []))
        if not isinstance(entries, list) or len(entries) > 10000:
            raise ValueError("bounded approved training or used-panel rows are required")
        for item in entries:
            if item.get("split") == "test":
                raise ValueError("locked test answers cannot supply the preparation registry")
            row = item.get("row", item.get("record", item))
            keys.update(exclusion_keys(row))
            if row.get("exclusion_key"):
                prior_keys.add(row["exclusion_key"])
            if item.get("prompt_ids"):
                prompts.add(canonical(item["prompt_ids"]))
            prompts.update(canonical(variant["prompt_ids"]) for variant in item.get("variants", {}).values())
        sources.append(ref)
    return dict(semantic_keys=sorted(keys), prompt_hashes=sorted(prompts),
                prior_exclusion_hashes=sorted(prior_keys), sources=sources,
                locked_test_answers_read=False, structured_training_only=prepared["training"])


def reserve_census(cases, commits):
    calls = source = answer = canvas = 0
    for case in cases:
        for variant in case["variants"].values():
            n, cap = len(variant["prompt_ids"]), case["cap"]
            for commit in commits:
                if cap % commit:
                    raise ValueError("each declared cap must divide its commitment")
                count = cap // commit
                calls += count
                source += count * (n + (8 if commit == 8 else 0)) + commit * count * (count - 1) // 2
                answer += cap
                canvas += cap if commit == 8 else 0
    return dict(passes=sum(len(case["variants"]) for case in cases) * len(commits),
                calls=calls, source=source, answer=answer, canvas=canvas)


def prepare(parent_ref, relation_ref, decision_ref, proposal_ref, output):
    output = Path(output).resolve()
    identity = canonical([SCHEMA, parent_ref, relation_ref, decision_ref, proposal_ref])
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(output, "sequence_preparation", identity, policy).open() as budget:
        for ref in (decision_ref, proposal_ref):
            raw(ref["manifest"], limit=128 * 1024, budget=budget)
            if reference(ref["manifest"], budget) != ref:
                raise ValueError("the accepted decision or independent proposal changed")
        parent, relation = bounded_input(parent_ref, budget), bounded_input(relation_ref, budget)
        audit_ref = reference(Path(parent_ref["manifest"]).parent / "evaluation-audit.json", budget)
        relation_audit_ref = reference(Path(relation_ref["manifest"]).parent / "evaluation-audit.json", budget)
        for ref, plan in ((audit_ref, parent_ref), (relation_audit_ref, relation_ref)):
            audit = bounded_input(ref, budget)
            if audit["status"] != "passed" or audit["plan"] != plan:
                raise ValueError("both predecessor studies require complete closed raw audits")
        parent_folder = Path(parent_ref["manifest"]).parent
        endpoint_ref = reference(parent_folder / "results-train_exposure.json", budget)
        endpoint = owned(parent_ref, parent, "train_exposure", endpoint_ref, budget)
        if (parent["schema"] != "block8_spatial_input_v1" or endpoint["completed_steps"] != 1500
                or endpoint["weights_sha256"] != "6497c28361ca3e794818090e7d5b09dd1966b80ddc5638733ea654f3e9de43d7"):
            raise ValueError("the exact closed P endpoint is the independent start for both arms")
        tokenizer = RealTokenizer(dict(asset_root=parent["asset_root"], settings=parent["inputs"]["settings"]))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the exact original tokenizer is required")
        exclusions = exclusion_inputs(parent, relation, budget)
        registry = write(output / "exclusions.json", exclusions, budget=budget)
        work = WorkLease(budget)
        rows, families, rejected = generate(tokenizer, work, exclusions["semantic_keys"], exclusions["prompt_hashes"],
                                            exclusions["prior_exclusion_hashes"])
        original = bounded_input(parent["corpus"], budget)
        old_draws = bounded_input(parent["draws"], budget)
        fresh = [row for row in rows if row["split"] == "train"]
        draws, audit, census = schedule(original["records"], old_draws, fresh, tokenizer.eos_ids)
        roster = evaluation(rows, families)
        overlay = write(output / "training-overlay.json", dict(records=fresh, template_sha256=original["template_sha256"],
                                                               fixture=False), budget=budget)
        corpus = write(output / "corpus.json", dict(original, records=[*original["records"], *fresh]), budget=budget)
        draw_ref = write(output / "draws.json", draws, budget=budget)
        roster_ref = write(output / "sequence-roster.json", roster, budget=budget)
        censuses = dict(new_adapted=reserve_census(roster["cases"], (8, 8, 1)),
                        new_qwen=reserve_census(roster["cases"], (1,)))
        if censuses["new_adapted"] != dict(passes=864, calls=23040, source=2509056, answer=55296, canvas=36864):
            raise ValueError("the new full-cap free and replay reservation forecast differs")
        if censuses["new_qwen"] != dict(passes=288, calls=18432, source=1990656, answer=18432, canvas=0):
            raise ValueError("the new original-Qwen reservation forecast differs")
        align_sort = sorted((row for row in fresh if row["family"] == "sort16"),
                            key=lambda row: canonical([20261226, "align", row["id"]]))[:4]
        align_move = [min((row for row in fresh if row["family"] == "move_copy" and row["metadata"]["length"] == length),
                          key=lambda row: canonical([20261226, "align", row["id"]])) for length in (40, 42, 44, 46)]
        alphabet = sorted(set([*tokenizer.eos_ids, *tokenizer.inner.encode("0123456789,N,E,S,W", add_special_tokens=False),
                               *(tokenizer.inner.encode(letter, add_special_tokens=False)[0] for letter in "NESW")]))
        counts = Counter(row["family"] for row in fresh)
        result = dict(schema=SCHEMA, parent=parent_ref, parent_audit=audit_ref, relation_parent=relation_ref,
                      relation_audit=relation_audit_ref, endpoint_publication=endpoint_ref, endpoint=endpoint["export"],
                      expected_initial_fingerprint=endpoint["weights_sha256"], decision=decision_ref, proposal=proposal_ref,
                      corpus=corpus, overlay=overlay, draws=draw_ref, roster=roster_ref, exclusions=registry,
                      draw_audit=audit, census=census, reservations=censuses, alignment=[row["id"] for row in [*align_sort, *align_move]],
                      diagnostic_alphabet=alphabet, new_training_counts=dict(counts), rejection_counts=rejected,
                      python=platform.python_version(), tokenizer=tokenizer.identity(), model_calls=0, optimizer_updates=0,
                      data_source={name: source_identity()[name] for name in DATA_SOURCE})
        result_ref = write(output / "sequence-preparation.json", result, budget=budget)
        budget.record.update(result=result_ref, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result_ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--relation-parent", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.execute:
        print(prepare(reference(args.parent), reference(args.relation_parent), reference(args.decision),
                      reference(args.proposal), args.output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
