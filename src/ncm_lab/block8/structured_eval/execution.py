"""Case-atomic resume and root-paired reporting; generated outputs stay data."""

from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import random
import re
import time

from .data import validate_dataset
from .profiles import RealBackend
from .runtime import Phase, canonical, checked, read, reference, source_identity, write
from .scoring import score


def validate_acceptance(ref, source):
    from .acceptance import validate

    validate(checked(ref), source)


def validate_body(body, row, profile, plan, cap, fixture, expected_fingerprint=None):
    if (body["record_id"] != row["id"] or body["root_id"] != row["root_id"]
            or body["profile"] != profile["id"] or body["fixture"] is not fixture):
        raise ValueError("case profile/root/scope/record differs")
    if not re.fullmatch(r"[a-f0-9]{64}", body["weights_sha256"]):
        raise ValueError("measured weights fingerprint required")
    expected = expected_fingerprint or profile.get("fingerprint")
    if expected is not None and body["weights_sha256"] != expected:
        raise ValueError("case weights differ from required fixed endpoint")
    genuine = validate_generation(body["generation"], profile, plan, cap, fixture)
    if score(row, body["text"], genuine) != body["score"]:
        raise ValueError("stored structured score does not recount")
    return body


def validate_generation(generated, profile, plan, cap, fixture):
    tokens, eos = generated["token_ids"], plan["tokenizer"]["eos_ids"]
    if (not isinstance(tokens, list) or not tokens or len(tokens) > cap
            or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("committed token/cap integrity differs")
    genuine = bool(tokens and tokens[-1] in eos and generated["stop_reason"] == "eos")
    if (generated["eos_genuine"] != genuine or generated["censored"] != (not genuine)
            or any(t in eos for t in tokens[:-1])):
        raise ValueError("committed token/EOS record differs")
    simulation = generated.get("software_simulation") is True
    if fixture and simulation:
        if generated["backbone_calls"] != 0 or generated.get("tensor_fixture"):
            raise ValueError("software fixture must not claim real model computation")
    else:
        if simulation or bool(generated.get("tensor_fixture")) != fixture:
            raise ValueError("real/tensor-fixture inference scope differs")
        if (generated["generation_policy"] != plan["inference_policy"]
                or generated["cache_used"] is not False or generated["verification_or_repair"] is not False):
            raise ValueError("committed inference policy differs")
        count = (len(tokens)+7)//8 if profile["mode"] == "native" else len(tokens)
        if generated["backbone_calls"] != count or generated["blocks"] != count:
            raise ValueError("committed actual traversal/token geometry differs")
        if profile["mode"] == "native":
            if (generated["physical_canvas"] != 8 or generated["commit_tokens"] != 8
                    or generated["architecture"] != profile["architecture"]
                    or generated["hierarchy_updates"] != 32*count):
                raise ValueError("committed physical8/all32 geometry differs")
        elif generated["hierarchy_updates"] != 0:
            raise ValueError("causal control cannot claim hierarchy updates")
    for key in ("elapsed_seconds", "backbone_calls", "processed_input_positions", "actual_first_layer_query_positions"):
        if not isinstance(generated[key], (int, float)) or not math.isfinite(generated[key]) or generated[key] < 0:
            raise ValueError("finite nonnegative measured work required")
        if key != "elapsed_seconds" and type(generated[key]) is not int:
            raise ValueError("integral measured work counters required")
    return genuine


def cached(path, contract, row, profile, plan, cap, fixture, budget):
    value = read(path, budget)
    body = value["body"]
    if value.get("contract") != contract or canonical(body) != value.get("sha256"):
        raise ValueError("committed case integrity differs; preserve it, do not overwrite")
    return validate_body(body, row, profile, plan, cap, fixture)


def paired(left, right, rows, resamples, seed, budget):
    shared = getattr(budget, "paired_statistics", None)
    if shared is not None:
        metadata = {key: (row["difficulty"], row["distribution"]) for key, row in rows.items()}
        return shared(left, right, metadata, seed=budget.bootstrap_seed, resamples=resamples)
    keys = sorted(left)
    if set(left) != set(right) or set(keys) != set(rows):
        raise ValueError("identical paired root roster required")
    differences = {k: int(left[k])-int(right[k]) for k in keys}
    strata = defaultdict(list)
    for key in keys:
        strata[(rows[key]["difficulty"], rows[key]["distribution"])].append(key)
    budget.charge(bootstrap_draws=resamples*len(keys))
    rng = random.Random(seed)
    samples = sorted(sum(differences[rng.choice(group)] for group in strata.values()
                         for _ in group)/len(keys) for _ in range(resamples))
    gains, losses = sum(v == 1 for v in differences.values()), sum(v == -1 for v in differences.values())
    interval = [samples[int(.025*(resamples-1))], samples[int(.975*(resamples-1))]]
    if not gains+losses:
        bound = 1-.05**(1/len(keys))
        interval = [-bound, bound]
    return dict(roots=len(keys), difference=sum(differences.values())/len(keys), gains=gains, losses=losses,
                interval=interval, interval_level=.95, resamples=resamples,
                method="Difficulty/distribution-stratified paired root bootstrap; conservative zero-discordance bound",
                training_seed_variance_measured=False, nominal_multiple_comparisons_unadjusted=True)


def summarize(plan, rows, outcomes, budget):
    roots = defaultdict(list)
    for row in rows:
        if row.get("role") != "format_admission":
            roots[row["root_id"]].append(row)
    summaries, decisions = {}, {}
    for profile in plan["profiles"]:
        pid = profile["id"]
        values = outcomes[pid]
        if set(values) != {r["id"] for r in rows}:
            raise ValueError("complete frozen per-profile roster required")
        fingerprints = {b["weights_sha256"] for b in values.values()}
        if len(fingerprints) != 1:
            raise ValueError("profile weights changed across resumed cases")
        decisions[pid] = {}
        summaries[pid] = dict(weights_sha256=next(iter(fingerprints)), suites={},
                              historical_continuity=profile.get("continuity"))
        admissions = [values[r["id"]] for r in rows if r.get("role") == "format_admission"]
        summaries[pid]["format_admission"] = dict(cases=len(admissions),
            complete=sum(b["score"]["complete_correct"] for b in admissions),
            errors=dict(Counter(e for b in admissions for e in b["score"]["errors"])),
            scope="Development-root copying/one-blank controls, excluded from primary puzzle scores")
        for suite in ("sudoku", "graph", "maze", "conceptarc"):
            selected = {key: rs for key, rs in roots.items() if rs[0]["suite"] == suite}
            complete = {key: all(values[r["id"]]["score"]["complete_correct"] for r in rs)
                        for key, rs in selected.items()}
            semantic = {key: all(values[r["id"]]["score"]["semantic_correct"] for r in rs)
                        for key, rs in selected.items()}
            decisions[pid][suite] = complete
            queries = [values[r["id"]] for rs in selected.values() for r in rs]
            by_stratum = {}
            for key, rs in selected.items():
                label = rs[0]["difficulty"]+":"+rs[0]["distribution"]
                bucket = by_stratum.setdefault(label, dict(roots=0, complete=0))
                bucket["roots"] += 1
                bucket["complete"] += int(complete[key])
            summaries[pid]["suites"][suite] = dict(
                roots=len(selected), complete_roots=sum(complete.values()), semantic_roots=sum(semantic.values()),
                queries=len(queries), eos_queries=sum(b["generation"]["eos_genuine"] for b in queries),
                errors=dict(Counter(e for b in queries for e in b["score"]["errors"])), strata=by_stratum,
                backbone_calls=sum(b["generation"]["backbone_calls"] for b in queries),
                visible_processed_positions=sum(b["generation"]["processed_input_positions"] for b in queries),
                actual_first_layer_query_positions=sum(b["generation"]["actual_first_layer_query_positions"] for b in queries),
                generated_tokens=sum(len(b["generation"]["token_ids"]) for b in queries),
                hierarchy_updates=sum(b["generation"].get("hierarchy_updates", 0) for b in queries),
                inference_seconds=sum(b["generation"]["elapsed_seconds"] for b in queries),
                maze_optimal_queries=sum(b["score"].get("optimal", False) for b in queries),
                unknown_sudoku_cells=sum(b["score"].get("unknown_cells", 0) for b in queries),
                correct_unknown_sudoku_cells=sum(b["score"].get("unknown_cells_correct", 0) for b in queries))
    baseline = plan["policy"]["original_profile"]
    if baseline not in decisions:
        raise ValueError("explicit original AR baseline missing")
    contrasts = [(pid, baseline) for pid in decisions if pid != baseline]
    by_name = defaultdict(dict)
    for profile in plan["profiles"]:
        by_name[profile["name"]][profile["mode"]] = profile["id"]
    contrasts += [(v["native"], v["causal"]) for v in by_name.values() if "native" in v and "causal" in v]
    comparisons = {}
    for left, right in contrasts:
        comparisons[left+"_minus_"+right] = {}
        for suite in ("sudoku", "graph", "maze", "conceptarc"):
            metadata = {key: rs[0] for key, rs in roots.items() if rs[0]["suite"] == suite}
            comparisons[left+"_minus_"+right][suite] = paired(decisions[left][suite], decisions[right][suite],
                metadata, plan["policy"]["bootstrap_resamples"], plan["policy"]["seed"], budget)
    return dict(schema="ncm_structured_comparison_report_v1", fixture=plan["fixture"],
                plan_identity=plan["identity"], summaries=summaries, paired_root_comparisons=comparisons,
                automatic_winner=None, language_noninferiority_established=False,
                scope=plan["scope"],
                caveats=["Native versus causal does not isolate the hierarchy's causal contribution.",
                         "Three ConceptARC queries are one task/root, not three independent cases.",
                         "Public ConceptARC pretraining overlap is unknown; context exclusions define an explicit subset.",
                         "Historical synthetic continuity is not broad LLM equivalence; no new language guard was run.",
                         "Per-root intervals do not estimate training-seed variance.",
                         "Direct-answer correctness cohort; no CoT, search, repair or KV cache.",
                         "Model-call counts/positions are distinct from embedded hierarchy updates and latency."])


def markdown(report):
    lines = ["# Separate structured-reasoning evaluation", "", report["scope"], "",
             "Strict entire-root success, including genuine EOS. ConceptARC requires all three test outputs.", "",
             "| Profile | Sudoku | Graph search | Maze | ConceptARC |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, value in report["summaries"].items():
        entries = [f"{value['suites'][s]['complete_roots']}/{value['suites'][s]['roots']}"
                   for s in ("sudoku", "graph", "maze", "conceptarc")]
        lines.append("| " + " | ".join([name]+entries) + " |")
    lines += ["", *["- " + c for c in report["caveats"]], ""]
    return "\n".join(lines)


def verify_completed(plan_ref, plan, output):
    done = read(output / "completed.json")
    if done["plan"] != plan_ref:
        raise ValueError("completed evaluation belongs to another plan")
    if not Path(done["owner"]["manifest"]).resolve().is_relative_to(output / "ledgers/evaluate"):
        raise ValueError("completed owner escapes evaluation phase")
    with Phase(output, "verify", plan["identity"], plan["limits"]).open() as budget:
        owner = checked(done["owner"], budget)
        if (owner["status"] != "completed" or owner["identity"] != plan["identity"]
                or owner.get("result") != done["report"] or checked(owner["source"], budget) != plan["source"]):
            raise ValueError("evaluation completion lacks matching closed ownership")
        report = checked(done["report"], budget)
        if (report.get("plan") != plan_ref or report.get("plan_identity") != plan["identity"]
                or report.get("fixture") is not plan["fixture"]):
            raise ValueError("completed report plan/scope differs")
        dataset = checked(plan["dataset"], budget)
        encoded = checked(plan["tokenization"], budget)
        admitted = set(encoded["admitted_ids"])
        rows = [r for r in dataset["records"] if r["id"] in admitted
                and (r["split"] == "test" or r.get("role") == "format_admission")]
        originals = {r["id"]: r for r in rows}
        profiles = {p["id"]: p for p in plan["profiles"]}
        outcomes = {pid: {} for pid in profiles}
        if len(report["cases"]) != len(rows)*len(profiles):
            raise ValueError("completed report roster count differs")
        for ref in report["cases"]:
            saved = checked(ref, budget)
            body = saved["body"]
            profile, row = profiles[body["profile"]], originals[body["record_id"]]
            expected_path = output / "cases" / profile["id"] / (row["id"]+".json")
            if Path(ref["manifest"]).resolve() != expected_path or row["id"] in outcomes[profile["id"]]:
                raise ValueError("completed case ownership/duplicate differs")
            contract = canonical([plan_ref, profile, canonical(row)])
            outcomes[profile["id"]][row["id"]] = cached(expected_path, contract, row, profile, plan,
                encoded["suite_generation_caps"][row["suite"]], plan["fixture"], budget)
        recount = summarize(plan, rows, outcomes, budget)
        for key in ("summaries", "paired_root_comparisons", "scope", "automatic_winner",
                    "language_noninferiority_established"):
            if report[key] != recount[key]:
                raise ValueError("completed report recount differs: " + key)
        expected_admission = dict(excluded_roots=encoded["excluded_roots"], counts=encoded["admitted_suite_split"])
        if report["context_admission"] != expected_admission:
            raise ValueError("completed context-admitted subset differs")
    return done


def execute(plan_ref, output, *, validation_ref=None, backend_factory=RealBackend, allow_fixture=False):
    plan = checked(plan_ref)
    if (plan.get("schema") != "ncm_structured_comparison_plan_v1"
            or canonical({k: v for k, v in plan.items() if k != "identity"}) != plan["identity"]
            or bool(plan["fixture"]) != bool(allow_fixture) or source_identity() != plan["source"]):
        raise ValueError("immutable same-source plan and explicit real/fixture scope required")
    if not allow_fixture:
        if validation_ref is None:
            raise ValueError("full-suite/tensor acceptance is pending; no real model may load")
        validate_acceptance(validation_ref, plan["source"])
    output = Path(output).resolve()
    if (output / "completed.json").exists():
        return verify_completed(plan_ref, plan, output)
    os.environ["NCM_REPO_ROOT"] = plan["asset_root"]
    phase = Phase(output, "evaluate", plan["identity"], plan["limits"])
    with phase.open() as budget:
        dataset = checked(plan["dataset"], budget)
        validate_dataset(dataset, allow_fixture=allow_fixture)
        encoded = checked(plan["tokenization"], budget)
        admitted = set(encoded["admitted_ids"])
        rows = [r for r in dataset["records"] if r["id"] in admitted
                and (r["split"] == "test" or r.get("role") == "format_admission")]
        outcomes, refs, initialization = {}, [], {}
        write(output / "status.json", dict(status="running", plan=plan_ref), immutable=False, budget=budget)
        for profile_index, profile in enumerate(plan["profiles"], 1):
            pid, values, missing = profile["id"], {}, []
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", pid):
                raise ValueError("safe profile ID required")
            for row in rows:
                contract = canonical([plan_ref, profile, canonical(row)])
                path = output / "cases" / pid / (row["id"] + ".json")
                if path.exists():
                    values[row["id"]] = cached(path, contract, row, profile, plan,
                        encoded["suite_generation_caps"][row["suite"]], allow_fixture, budget)
                    refs.append(reference(path, budget))
                else:
                    missing.append((row, contract, path))
            if missing:
                write(output / "status.json", dict(status="running", plan=plan_ref,
                      stage="profile_loading", profile=pid, profile_number=profile_index,
                      profiles_total=len(plan["profiles"]), completed=len(values), total=len(rows)),
                      immutable=False, budget=budget)
                backend = backend_factory(profile, plan, budget)
                try:
                    if bool(backend.fixture) != bool(allow_fixture):
                        raise ValueError("fixture backend cannot produce real evidence")
                    write(output / "initializations" / f"{phase.path.stem}-{pid}.json",
                          dict(profile=pid, load_seconds=backend.load_seconds,
                               weights_sha256=backend.fingerprint, fixture=allow_fixture), budget=budget)
                    for row, contract, path in missing:
                        budget.charge(cases=1)
                        # Truth/reference IDs never enter this API. Cap is common
                        # to the whole suite and frozen before any model outcome.
                        generation = backend.generate(encoded["records"][row["id"]]["prompt_ids"],
                                                       encoded["suite_generation_caps"][row["suite"]])
                        tokens = generation["token_ids"]
                        genuine = bool(tokens and tokens[-1] in plan["tokenizer"]["eos_ids"]
                                       and generation["stop_reason"] == "eos")
                        if (generation["eos_genuine"] != genuine
                                or any(t in plan["tokenizer"]["eos_ids"] for t in tokens[:-1])
                                or len(tokens) > encoded["suite_generation_caps"][row["suite"]]
                                or any(type(t) is not int or t < 0 for t in tokens)):
                            raise ValueError("actual token/EOS/cap integrity differs")
                        if not math.isfinite(generation["elapsed_seconds"]):
                            raise ValueError("finite elapsed observations required")
                        text = backend.decode(tokens)
                        body = dict(record_id=row["id"], root_id=row["root_id"], fixture=allow_fixture,
                                    profile=pid, weights_sha256=backend.fingerprint,
                                    text=text, generation=generation, score=score(row, text, genuine))
                        previous_fingerprint = next(iter(values.values()))["weights_sha256"] if values else None
                        validate_body(body, row, profile, plan,
                                      encoded["suite_generation_caps"][row["suite"]], allow_fixture,
                                      previous_fingerprint)
                        saved = write(path, dict(contract=contract, body=body, sha256=canonical(body)), budget=budget)
                        refs.append(saved)
                        values[row["id"]] = body
                        budget.durable()
                        if len(values) % 50 == 0 or len(values) == len(rows):
                            write(output / "status.json", dict(status="running", plan=plan_ref,
                                  stage="profile_evaluation", profile=pid, profile_number=profile_index,
                                  profiles_total=len(plan["profiles"]), completed=len(values), total=len(rows)),
                                  immutable=False, budget=budget)
                            print(dict(event="structured_case", profile=pid,
                                       completed=len(values), total=len(rows)), flush=True)
                finally:
                    backend.close()
            outcomes[pid] = values
            write(output / "status.json", dict(status="running", plan=plan_ref,
                  stage="profile_completed", profile=pid, profile_number=profile_index,
                  profiles_total=len(plan["profiles"]), completed=len(values), total=len(rows)),
                  immutable=False, budget=budget)
        for path in sorted((output / "initializations").glob("*.json")):
            value = read(path, budget)
            initialization.setdefault(value["profile"], []).append(value)
        refs.sort(key=lambda r: r["manifest"])
        report = summarize(plan, rows, outcomes, budget)
        report.update(plan=plan_ref, cases=refs, model_initializations=initialization,
                      context_admission=dict(excluded_roots=encoded["excluded_roots"],
                                             counts=encoded["admitted_suite_split"]),
                      elapsed_seconds=time.monotonic()-budget.start)
        report_path = output / "report.json"
        if report_path.exists():
            previous = read(report_path, budget)
            # A crash after immutable report publication but before completion
            # must be recoverable without changing the scientific result.
            if ({k: v for k, v in report.items() if k != "elapsed_seconds"}
                    != {k: v for k, v in previous.items() if k != "elapsed_seconds"}):
                raise ValueError("recount differs from preserved report")
            report = previous
        report_ref = write(report_path, report, budget=budget)
        budget.record["result"] = report_ref
        text = markdown(report).encode()
        budget.charge(write_bytes=len(text), retained_bytes=len(text))
        target = output / "report.md"
        if target.exists():
            if target.read_bytes() != text:
                raise ValueError("immutable report Markdown differs")
        else:
            target.write_bytes(text)
        budget.durable()
    # Final publication follows the terminal owning receipt. Small completion
    # metadata is covered by the phase's conservative housekeeping reservation.
    result = dict(status="completed", plan=plan_ref, report=report_ref,
                  owner=reference(phase.path), scope=plan["scope"])
    try:
        write(output / "completed.json", result)
        write(output / "status.json", result, immutable=False)
    except BaseException as exc:
        write(output / "publication-failures" / (phase.path.stem+".json"),
              dict(status="failed", owner=result["owner"], report=report_ref,
                   error=f"{type(exc).__name__}: {exc}"))
        raise
    return result
