"""Finite tokenizer-only preparation for paired distant and nearer-goal practice."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import platform
import re

from .maze_orientation_data import topology
from .prefix_preparation import reserve_census
from .short_goal_data import evaluation, generate
from .short_goal_graph import SEED, SIZES, priority
from .short_goal_io import join_index, read_index, write_index
from .short_goal_schedule import build
from .spatial_input_plan import bounded_input
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, raw, reference, source_identity, write


SCHEMA = "block8_short_goal_study_v1"
GIB, MIB = 1024**3, 1024**2
CAPS = dict(read_bytes=8 * GIB, write_bytes=512 * MIB, retained_bytes=192 * MIB,
            files=131072, trees=40000, candidates=2000000, solver_nodes=400000000,
            tokenizer_positions=100000000, check_operations=500000000)
DATA_SOURCE = tuple("block8/" + name + ".py" for name in (
    "short_goal_graph", "short_goal_data", "short_goal_schedule", "short_goal_io", "short_goal_preparation"))


def preserve_source(output, identities, budget):
    target = Path(output) / "preparation-executors" / canonical(identities)
    origin = Path(__file__).resolve().parents[1]
    for name, expected in identities.items():
        data = raw(origin / name, budget=budget)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("the preparation implementation changed before preservation")
        path = target / "ncm_lab" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if raw(path, budget=budget) != data:
                raise ValueError("the immutable preparation executor changed")
        else:
            budget.charge(write_bytes=len(data), retained_bytes=len(data), files=1)
            with path.open("xb") as stream:
                stream.write(data)
    for name in ("LICENSE", "NOTICE"):
        path = origin.parents[1] / name
        if path.exists():
            data = raw(path, limit=MIB, budget=budget)
            destination = target / name
            if destination.exists():
                if raw(destination, budget=budget) != data:
                    raise ValueError("a preserved source notice changed")
            else:
                budget.charge(write_bytes=len(data), retained_bytes=len(data), files=1)
                with destination.open("xb") as stream:
                    stream.write(data)
    return write(target / "source.json", identities, budget=budget)


def exclusion_rows(item, roots, prompts, declared=None, depth=0):
    """Visit approved row wrappers without following artifact references."""
    if not isinstance(item, dict) or depth > 6:
        raise ValueError("an approved exclusion row must be an object")
    if item.get("split") == "test":
        raise ValueError("locked test answers cannot supply the preparation registry")
    family = item.get("family", item.get("suite"))
    if family == "maze":
        for key in ("root_id", "group_id"):
            if key in item:
                roots.add(item[key])
                if declared is not None:
                    declared.add(item[key])
        board = item.get("truth", {}).get("maze")
        if board is not None:
            roots.add(topology([list(row) for row in board]))
    if item.get("prompt_ids"):
        prompts.add(canonical(item["prompt_ids"]))
    for variant in item.get("variants", {}).values():
        prompts.add(canonical(variant["prompt_ids"]))
    for key in ("row", "record", "evaluation_row", "case", "raster", "table"):
        if key in item:
            exclusion_rows(item[key], roots, prompts, declared, depth + 1)


def project_maze_roots(ref, expected, budget):
    """Project only public root identifiers, without decoding any answer-bearing row."""
    path = Path(ref["manifest"])
    size = path.stat().st_size
    if (ref.get("schema") != "native_reference_v1" or not path.is_file()
            or not 1 <= size <= 16 * MIB or type(expected) is not int or not 1 <= expected <= 1536):
        raise ValueError("a bounded pinned public-root source is required")
    budget.charge(read_bytes=size, files=1, check_operations=size)
    pattern = re.compile(rb'\s*"root_id": "(maze:[0-9a-f]{64})",?\s*')
    digest, roots, scanned = hashlib.sha256(), set(), 0
    with path.open("rb") as stream:
        for line in stream:
            if len(line) > 65536:
                raise ValueError("public-root projection exceeded its finite line allowance")
            scanned += len(line)
            digest.update(line)
            match = pattern.fullmatch(line)
            if match:
                roots.add(match[1].decode("ascii"))
    if scanned != size or digest.hexdigest() != ref["sha256"] or len(roots) != expected:
        raise ValueError("the pinned public-root inventory or payload identity changed")
    return roots


def exclusions(prefix, parent, budget):
    data = bounded_input(prefix["prefix_scan"]["preparation"], budget)
    registry = bounded_input(data["exclusions"], budget)
    if registry["locked_test_answers_read"] is not False:
        raise ValueError("the approved predecessor registry must exclude locked answers")
    refs = [*registry["sources"], prefix["corpus"],
            parent["spatial_input"]["switches"], parent["goal_state"]["panel"],
            parent["goal_state"]["probes"]]
    if len(refs) > 16:
        raise ValueError("the approved source inventory exceeds its finite bound")
    roots, declared, prompts, sources = set(), set(), set(registry["prompt_hashes"]), []
    for ref in {canonical(value): value for value in refs}.values():
        value = bounded_input(ref, budget)
        if value.get("fixture"):
            raise ValueError("software fixtures cannot supply scientific exclusions")
        entries = value.get("records", value.get("cases", []))
        if not isinstance(entries, list) or len(entries) > 10000:
            raise ValueError("bounded approved training or previously used rows are required")
        budget.charge(check_operations=16 * len(entries))
        for entry in entries:
            exclusion_rows(entry, roots, prompts, declared)
        sources.append(ref)
    assay = bounded_input(parent["baseline_plan"], budget)
    previous = bounded_input(assay["predecessor"], budget)
    original = bounded_input(previous["input_plan"], budget)
    prepared = bounded_input(original["prepared"], budget)
    public_roots = project_maze_roots(prepared["dataset"], prepared["audit"]["suite_roots"]["maze"], budget)
    roots.update(public_roots)
    declared.update(public_roots)
    if len(declared) < 487:
        raise ValueError("the registry must cover all 448 prior maze families and 39 wall edits")
    return dict(roots=sorted(roots), declared_roots=sorted(declared), prompt_hashes=sorted(prompts), sources=sources,
                predecessor_registry=data["exclusions"], locked_test_answers_read=False,
                public_root_projection=dict(source=prepared["dataset"], fields=["root_id"],
                    answer_rows_decoded=0, root_count=len(public_roots), method="bounded_binary_line_projection_v1"))


def alignment(rows):
    selected = []
    for size in SIZES:
        group = [row for row in rows if row["operation"]["size"] == size]
        witnesses = []
        for distance in (10, 12):
            witnesses.append(min((row for row in group if row["operation"]["role"] == "full"
                                 and row["operation"]["distance"] == distance),
                                key=lambda row: priority([SEED, "alignment", row["id"]])))
        for horizon in (2, 4, 6, 8):
            witnesses.append(min((row for row in group if row["operation"]["role"] == "near" + str(horizon)),
                                key=lambda row: priority([SEED, "alignment", row["id"]])))
        if len({row["id"] for row in witnesses}) != 6:
            raise ValueError("six distinct contextual-target alignment witnesses are required per size")
        selected.append([row["id"] for row in witnesses])
    return dict(zip(map(str, SIZES), selected, strict=True))


def prepare(acceptance_ref, output, *, carry=()):
    output = Path(output).resolve()
    source = source_identity()
    data_source = {name: source[name] for name in DATA_SOURCE}
    identity = canonical([SCHEMA, acceptance_ref, data_source])
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    if len(carry) > 1:
        raise ValueError("only one diagnosed preparation retry is available")
    for ref in carry:
        expected_path = output / "ledgers/operation_preparation/attempt-01.json"
        if Path(ref["manifest"]) != expected_path or bounded_input(ref)["status"] != "failed":
            raise ValueError("the complete failed original preparation charge is required")
    kind = "operation_preparation_recovery" if carry else "operation_preparation"
    with Phase(output, kind, identity, policy, carry_receipts=carry).open() as budget:
        executor = preserve_source(output, source, budget)
        # Reserve tokenizer-library and pinned tokenizer-file reads before their loader runs.
        budget.charge(read_bytes=GIB, files=32768, check_operations=32000000)
        acceptance = bounded_input(acceptance_ref, budget)
        if (acceptance["status"] != "accepted_for_implementation_and_data_qualification"
                or Path(acceptance_ref["manifest"]).parent != output):
            raise ValueError("the owned accepted independent proposal is required")
        for key in ("decision", "proposal"):
            ref = acceptance[key]
            raw(ref["manifest"], limit=128 * 1024, budget=budget)
            if reference(ref["manifest"], budget) != ref:
                raise ValueError("the accepted decision or independent proposal changed")
        predecessor = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        if audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]:
            raise ValueError("the complete predecessor raw audit is required")
        prefix_ref = predecessor["early_separation"]["parent"]
        prefix = bounded_input(prefix_ref, budget)
        parent_ref = prefix["prefix_scan"]["parent"]
        parent = bounded_input(parent_ref, budget)
        if (acceptance["initial_fingerprint"] != prefix["expected_initial_fingerprint"]
                or predecessor["checkpoint"] != prefix["checkpoint"]):
            raise ValueError("all three roles require the same original-geometry P checkpoint")
        tokenizer = RealTokenizer(dict(asset_root=parent["asset_root"], settings=parent["inputs"]["settings"]))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the exact original pinned tokenizer is required")
        registry = exclusions(prefix, parent, budget)
        registry_ref = write(output / "operation-exclusions.json", registry, budget=budget)
        work = WorkLease(budget)
        families, rejected, witness = generate(tokenizer, work, registry["roots"], registry["prompt_hashes"])
        original = read_index(prefix["corpus"], budget=budget)
        records, new, streams, census = build(original["records"], bounded_input(prefix["draws"], budget),
                                             families, tokenizer.eos_ids)
        # Keep contextual row identity alongside its unmodified training representation.
        operations = {case["id"]: case["operation"] for family in families if family["split"] == "train"
                      for member in family["cases"] for case in (member["full"], *member["near"].values())}
        annotated = [dict(row, operation=operations[row["id"]]) for row in new]
        witnesses = alignment(annotated)
        metadata = {key: value for key, value in original.items() if key != "records"}
        overlays = {str(size): write_index(output, "operation-targets-" + str(size),
            [row for row in new if operations[row["id"]]["size"] == size], "training", metadata, budget)
            for size in SIZES}
        corpus_ref = join_index(output, "corpus", [prefix["corpus"], *overlays.values()],
                                "training", metadata, budget)
        if canonical(read_index(corpus_ref, budget=budget)["records"]) != canonical(records):
            raise ValueError("the complete joined training corpus changed its census")
        family_ref = write_index(output, "operation-families", families, "families",
            dict(seed=SEED, fixture=False), budget, chunk_size=8)
        draws = {arm: write(output / ("draws-" + arm + ".json"), batches, budget=budget)
                 for arm, batches in streams.items()}
        roster = evaluation(families)
        roster_ref = write(output / "operation-roster.json", roster, budget=budget)
        census_ref = write(output / "operation-census.json", census, budget=budget)
        reservations = dict(adapted=reserve_census(roster["cases"], (8, 8, 1)),
                            qwen=reserve_census(roster["cases"], (1,)))
        counts = Counter((family["split"], family["size"], family["distance"], family["non_toward"])
                         for family in families)
        result = dict(schema=SCHEMA, acceptance=acceptance_ref, prefix=prefix_ref, parent=parent_ref,
            checkpoint=prefix["checkpoint"], expected_initial_fingerprint=acceptance["initial_fingerprint"],
            corpus=corpus_ref, overlays=overlays, draws=draws, families=family_ref, roster=roster_ref,
            exclusions=registry_ref, census=census_ref, reservations=reservations, alignment=witnesses,
            family_counts=[dict(split=k[0], size=k[1], distance=k[2], non_toward=k[3], count=v)
                           for k, v in sorted(counts.items())], rejection_counts=rejected, structural_supply=witness,
            tokenizer=tokenizer.identity(), python=platform.python_version(), data_source=data_source,
            producer_source=canonical(source), executor=executor,
            model_calls=0, optimizer_updates=0, fixture=False)
        result_ref = write(output / "operation-preparation.json", result, budget=budget)
        budget.record.update(result=result_ref, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result_ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--carry", type=Path)
    args = parser.parse_args(argv)
    if args.execute:
        carried = () if args.carry is None else (reference(args.carry),)
        print(prepare(reference(args.acceptance), args.output, carry=carried), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
