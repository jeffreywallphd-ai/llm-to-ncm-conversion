"""Complete provenance-bound comparison of F, H, A and unchanged controls."""

from copy import copy
import json
from types import SimpleNamespace

from .prefix_comparison import legacy, sidecar
from .prefix_statistics import sequence_summary
from .short_goal_analysis import AnalysisMeter, task_cells, training_trace
from .short_goal_decisions import decisions
from .short_goal_evaluation import assemble
from .short_goal_replay import summary as replay_summary
from .short_goal_statistics import operation_summary
from .structured_eval.runtime import Phase, canonical, reference


CAPS = dict(read_bytes=16 * 1024**3, write_bytes=384 * 1024**2,
            retained_bytes=128 * 1024**2, files=262144, solver_nodes=80000000,
            bootstrap_draws=400000000, scalar_reductions=2000000000)
ENDPOINTS = dict(direct="F", short_goal="H", causal="A", spatial_input="P",
                 local="D", prefix="S", tied="T", early="E", original="Qwen")


def legacy_view(context, arm, plan, budget):
    view = copy(context)
    view.rows = {key: rows for key, rows in context.rows.items() if key in context.matched_report["profiles"]}
    for mode in ("native", "causal"):
        view.rows["prefix-" + mode] = context.rows[arm + "-" + mode]
    return legacy(view, "prefix", plan, budget)


def save_parts(run, budget, name, value):
    """Split complete mappings at deterministic boundaries below reader limits."""
    if len(json.dumps(value, allow_nan=False).encode()) < 4 * 1024**2:
        return sidecar(run, budget, name, value)
    if not isinstance(value, (dict, list)):
        raise ValueError("an oversized result must have a bounded structured representation")
    entries = list(value.items()) if isinstance(value, dict) else value
    width = min(256, max(1, len(entries) // 2))
    refs = []
    if isinstance(value, dict) and len(entries) == 1:
        key, body = entries[0]
        ref = save_parts(run, budget, name + "-value", body)
        return sidecar(run, budget, name + "-index", dict(schema="block8_result_parts_v1",
            kind="mapping_value", key=key, entries=1, content_sha256=canonical(value), parts=[ref]))
    if isinstance(value, list) and len(entries) == 1:
        ref = save_parts(run, budget, name + "-value", entries[0])
        return sidecar(run, budget, name + "-index", dict(schema="block8_result_parts_v1",
            kind="list_value", entries=1, content_sha256=canonical(value), parts=[ref]))
    for index in range(0, len(entries), width):
        selected = entries[index:index + width]
        part = dict(selected) if isinstance(value, dict) else selected
        refs.append(save_parts(run, budget, name + "-part-" + str(index // width), part))
    return sidecar(run, budget, name + "-index", dict(schema="block8_result_parts_v1",
        kind="mapping" if isinstance(value, dict) else "list", entries=len(entries),
        content_sha256=canonical(value), parts=refs))


def comparison(run, plan, budget):
    context = assemble(run, plan, budget)
    names = [arm + "-" + mode for arm in ENDPOINTS
             for mode in (("causal",) if arm == "original" else ("native", "causal"))]
    sequence_ids = {case["id"] for case in context.sequences["cases"]}
    sequences, replay, cells = {}, {}, {}
    for name in names:
        values = context.rows[name]
        sequences[name] = sequence_summary([row for row in values if row["record_id"] in sequence_ids],
                                           context.sequences, plan["eos_ids"])
        ids = {body["record_id"] for body in values}
        cases = [context.all_cases[key] for key in sorted(ids)]
        replay[name] = replay_summary(values, cases, plan["eos_ids"], native=name.endswith("-native"))
        cells[name] = task_cells(values, context.all_cases)
    operation_profiles = [arm + "-" + mode for arm in ("direct", "short_goal", "causal", "spatial_input")
                          for mode in ("native", "causal")] + ["original-causal"]
    operations = {name: operation_summary(context.rows[name], context.operation, plan["eos_ids"],
                                          native=name.endswith("-native")) for name in operation_profiles}
    results = {arm: legacy_view(context, arm, plan, budget) for arm in ("direct", "short_goal", "causal")}
    for alias, profile in (("D", "local"), ("S", "prefix"), ("T", "tied"), ("E", "early"),
                           ("prior_L", "learned_relations")):
        results[alias] = legacy_view(context, profile, plan, budget)
    verdict = decisions(operations, sequences, replay, results, budget)
    # Attempt-local paths preserve partial comparison evidence on a diagnosed retry.
    destination = SimpleNamespace(root=run.root / "comparison-attempts" / run.id, save=run.save)
    artifacts = {}
    for category, values in (("sequences", sequences), ("operations", operations), ("task_cells", cells)):
        for name, value in values.items():
            artifacts[category + "/" + name] = save_parts(destination, budget, category + "-" + name, value)
    for name, value in replay.items():
        artifacts["replay/" + name] = {field: save_parts(destination, budget, "replay-" + name + "-" + field, body)
                                      for field, body in value.items()}
    for name, value in results.items():
        artifacts["legacy/" + name] = {field: save_parts(destination, budget, "legacy-" + name + "-" + field, body)
                                      for field, body in vars(value).items()}
    table = []
    for profile in names:
        arm, mode = profile.rsplit("-", 1)
        if arm in results:
            value = results[arm].profiles["L/table/" + mode]
        elif arm in ("spatial_input", "original"):
            value = results["direct"].profiles[f"{ENDPOINTS[arm]}/table/{mode}"]
        else:
            value = results[ENDPOINTS[arm]].profiles["L/table/" + mode]
        operation = operations.get(profile)
        table.append(dict(model=ENDPOINTS[arm], profile=profile, mode=mode,
            training_role=arm if arm in ("direct", "short_goal", "causal") else "unchanged_control",
            native_is_diagnostic=arm == "causal" and mode == "native",
            legacy_status="fresh" if arm in ("direct", "short_goal", "causal") else "reused_identical_contract",
            operation_status="fresh" if operation else "outside_registered_new_operation_matrix",
            language=value["language"], arithmetic=value["arithmetic"],
            puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                     for suite in ("sudoku", "graph", "maze", "conceptarc")},
            sequences={bank: sequences[profile]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")},
            operation=operation["totals"] if operation else None))
    report = dict(schema="block8_short_goal_report_v1", plan=run.plan_ref, core_table=table,
        new_passes=context.fresh_passes, exact_current_control_reuses=context.reused_current_passes,
        historical_context_reuses=context.historical_context_reuses,
        raw_passes=sum(map(len, context.rows.values())), actual_new_model_calls=context.realized_model_calls,
        leased_outcomes=plan["short_goal"]["reservations"], decisions=verdict, summaries=artifacts,
        training={arm: training_trace(run, arm, budget) for arm in ("direct", "short_goal", "causal")},
        base_qwen=dict(reused_passes=1194, fresh_passes=448, profile="original-causal",
                       old_inference_contract=context.reuse_contract),
        resampling=budget.resampling.inventory(),
        actual_profile_rows={name: len(rows) for name, rows in context.rows.items()},
        analysis_aliases=dict(L="Checkpoint named in each legacy sidecar", P="spatial_input",
                              prior_L="Closed learned_relations checkpoint", Qwen="original"),
        scope="One matched training seed with repeated whole-family development tracking panels",
        independent_confirmation=False, architecture_attribution=False)
    report_ref = sidecar(destination, budget, "summary", report)
    # A canonical convenience pointer is published only after the immutable report exists.
    run.save(run.root / "report.json", report, replace=(run.root / "report.json").exists())
    return dict(report=report_ref, canonical_report=reference(run.root / "report.json", budget),
                artifacts=[report_ref, *[ref for value in artifacts.values()
                                        for ref in (value.values() if "manifest" not in value else [value])]])


def compare(run, plan):
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(run.root, "comparison", canonical(run.plan_ref), policy).open() as phase:
        result = comparison(run, plan, AnalysisMeter(run, phase))
        phase.record.update(model_calls=0, generated_code_executions=0, new_passes=16570, result=result["report"])
        phase.durable()
    return result
