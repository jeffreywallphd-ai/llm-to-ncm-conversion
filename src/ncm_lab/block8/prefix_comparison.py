"""Sharded complete tracking report and prospective routing decisions."""

from copy import copy
import json
from types import SimpleNamespace

from .goal_state_statistics import goal_scores
from .maze_orientation_evaluation import novel_scores
from .prefix_evaluation import assemble, profiles as route_profiles
from .prefix_diagnostics import CONDITIONS, condition_record, tensor_read
from .prefix_plan import ARMS
from .prefix_statistics import binary_contrast, sequence_summary, source_exchange, training_trace
from .relation_comparison import decisions as solver_decisions
from .relation_comparison import graph_scores, legacy_profiles, within_block
from .spatial_input_comparison import AnalysisMeter
from .spatial_input_evaluation import cohort
from .spatial_input_plan import bounded_input
from .spatial_input_statistics import coordination, correct_history, local_summary, pair_scores, switch_scores
from .structured_eval.runtime import Phase, canonical, checked, raw, reference


CAPS = dict(read_bytes=4 * 1024**3, write_bytes=256 * 1024**2, retained_bytes=128 * 1024**2,
            files=131072, solver_nodes=40000000, bootstrap_draws=200000000)


def legacy(context, arm, plan, budget):
    view = copy(context)
    view.rows = {key: values for key, values in context.rows.items()
                 if key.split("-")[0] not in ARMS and not key.startswith("learned_relations-")}
    for mode in ("native", "causal"):
        view.rows["learned_relations-" + mode] = context.rows[arm + "-" + mode]
    profiles, retention, roots = legacy_profiles(view, plan, budget)
    panel = view.panel
    dev_pairs = [pair for pair in panel["pairs"] if pair["split"] == "dev"]
    fit_panel = bounded_input(plan["spatial_input"]["fit_pairs"], budget)
    switch_panel = bounded_input(plan["spatial_input"]["switches"], budget)
    wanted = dict(goals=[case["id"] for case in panel["cases"]], fits=[case["id"] for case in fit_panel["cases"]],
                  switches=[row["raster"]["id"] for row in switch_panel["records"]],
                  walls=[case["id"] for case in view.edits["cases"]], legacy=[case["id"] for case in view.legacy])
    goals, routes, fits, walls, switches, local, history, graphs, block = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for endpoint, prefix in (("L", "learned_relations"), ("P", "spatial_input"), ("Qwen", "original")):
        for mode in (("causal",) if endpoint == "Qwen" else ("native", "causal")):
            profile = prefix + "-" + mode
            graphs[profile] = graph_scores([row for row in view.rows[profile]
                                           if row["record_id"].startswith("rail-")], view.graph_panel)
            for representation in ("raster", "table"):
                name = f"{endpoint}/{representation}/{mode}"
                rows, cases = cohort(view, profile, wanted["goals"], representation)
                goals[name] = goal_scores(rows, panel, cases, plan["eos_ids"])
                ids = {key for pair in dev_pairs for key in pair["members"]}
                routes[name] = pair_scores([row for row in rows if row["record_id"] in ids], dev_pairs,
                                           {key: case for key, case in cases.items() if key in ids})
                block[name], local[name] = within_block(routes[name], cases), local_summary(routes[name])
                history[name] = dict(heldout=correct_history([row for row in rows if row["record_id"] in ids],
                    {key: case for key, case in cases.items() if key in ids}, plan["eos_ids"]))
                rows, cases = cohort(view, profile, wanted["fits"], representation)
                fits[name] = pair_scores(rows, fit_panel["pairs"], cases)
                history[name]["ordinary_fit"] = correct_history(rows, cases, plan["eos_ids"])
                rows, cases = cohort(view, profile, wanted["switches"], representation)
                switches[name] = switch_scores(rows, switch_panel, cases, routes[name])
                rows, cases = cohort(view, profile, wanted["walls"], representation)
                legacy_rows, legacy_cases = cohort(view, profile, wanted["legacy"], representation)
                walls[name] = novel_scores(rows, legacy_rows, view.edits, {**legacy_cases, **cases})
    unused_operation = dict(usable_maze=False, usable_graph=False, bridge_sensitive=False)
    gates = solver_decisions(profiles, retention, routes, fits, switches, walls, local, graphs,
                             unused_operation, roots, budget,
                             seed=plan.get("early_separation", {}).get("bootstrap_seed", 20261225))
    for key in ("operation_mechanism_supported", "shared_operation_supported"):
        gates.pop(key)
    return SimpleNamespace(profiles=profiles, retention=retention, roots=roots,
                           goal_pairs=goals, heldout_routes=routes, ordinary_fit=fits,
                           remote_switches=switches, wall_pairs=walls, local_binding=local,
                           correct_history=history, directed_switches=graphs, within_block=block,
                           coordination={representation: coordination(routes[f"L/{representation}/native"],
                                                                     routes[f"L/{representation}/causal"])
                                         for representation in ("raster", "table")}, gates=gates)


def sidecar(run, budget, name, value):
    encoded = json.dumps(value, indent=2, allow_nan=False).encode()
    if len(encoded) >= 8 * 1024**2:
        raise ValueError("new result sidecars must remain below the admitted eight-MiB boundary")
    path = run.root / "reports" / (name + ".json")
    if path.exists():
        if checked(reference(path, budget), budget) != json.loads(encoded):
            raise ValueError("the existing immutable result differs from the independent recount")
    else:
        budget.budget.charge(write_bytes=len(encoded) + 1, retained_bytes=len(encoded) + 1)
        run.save(path, value)
    return reference(path, budget)


def primary_decisions(sequences, interventions, legacy_results, budget):
    own, control, parent = (sequences[name] for name in ("prefix-native", "local-native", "spatial_input-native"))
    comparisons = {name: binary_contrast(own, control, budget, bank=bank, edit=edit)
                   for name, bank, edit in (("all", None, None), ("sort", "sort", None),
                                           ("move", "move", None), ("changed", None, "changed"), ("stable", None, "stable"))}
    all_effect = comparisons["all"]
    routing = (all_effect["net"] >= 12 and all_effect["interval"][0] > 0
               and comparisons["sort"]["net"] >= 6 and comparisons["move"]["net"] >= 4
               and comparisons["changed"]["net"] > 0 and comparisons["stable"]["net"] > 0
               and own["banks"]["sort"]["exact_pairs"] >= 24 and own["banks"]["move"]["exact_pairs"] >= 32
               and all(own["banks"][bank]["admitted"] >= 120 and own["banks"][bank]["admitted"]
                       >= control["banks"][bank]["admitted"] - 2 for bank in ("sort", "move")))
    own_errors, previous_errors = (value["banks"]["sort"]["replay"] for value in (own, control))
    own_late, prior_late = own_errors.get("late_digit_errors", 0), previous_errors.get("late_digit_errors", 0)
    late = (prior_late > 0 and own_late <= 0.75 * prior_late and prior_late - own_late >= 8
            and own_errors.get("early_digit_errors", 0) <= previous_errors.get("early_digit_errors", 0) + 4)
    shared = {bank: dict(local=control["banks"][bank]["exact_pairs"] - parent["banks"][bank]["exact_pairs"],
                         prefix=own["banks"][bank]["exact_pairs"] - parent["banks"][bank]["exact_pairs"])
              for bank in ("sort", "move")}
    s, d = legacy_results["prefix"], legacy_results["local"]
    same_mode = {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            left = f"L/{representation}/{mode}"
            # Reconstruct paired root outcomes from the complete raw legacy projection.
            same_mode[left] = s.profiles[left]["language"], d.profiles[left]["language"]
    retention = all(min(left[key][0] / left[key][1] - right[key][0] / right[key][1]
                        for key in left) >= -0.050000001 for left, right in same_mode.values())
    late_s = s.profiles["L/table/native"]["late_slot_language"]
    late_d = d.profiles["L/table/native"]["late_slot_language"]
    retention = retention and late_s[0] / late_s[1] - late_d[0] / late_d[1] >= -0.010000001
    retention = retention and all(s.profiles[f"L/table/{mode}"]["arithmetic"]["correct"]
                                  >= d.profiles[f"L/table/{mode}"]["arithmetic"]["correct"] - 1
                                  for mode in ("native", "causal"))
    old_sort = s.profiles["L/table/native"]["language"]["sorting"][0]
    old_copy = s.profiles["L/table/native"]["structured"]["maze"]["copy"]["root_counts"]["exact"]
    prior_sort = s.profiles["P/table/native"]["language"]["sorting"][0]
    prior_copy = s.profiles["P/table/native"]["structured"]["maze"]["copy"]["root_counts"]["exact"]
    legacy_transfer = old_sort >= 18 and old_sort - prior_sort >= 6 and old_copy >= 4 and old_copy - prior_copy >= 4
    local = s.local_binding["L/table/native"]
    route = s.heldout_routes["L/table/native"]
    coordination_gate = (local["correct_first"] >= 94 and route["totals"]["exact_queries"]["2"] >= 88
                         and local["dropped_firsts"] <= 5 and s.coordination["table"]["common_causal_conversions"] <= 4)
    acquisition = all(own["banks"][bank]["fit"]["reliable_acquisition"] for bank in ("sort", "move"))
    protection = s.gates["protected"] and retention
    return dict(routing_benefit=routing, late_slot_gain=late,
                signed_and_intact_use=interventions["prefix"]["intervention_gate"],
                reliable_acquisition=acquisition, legacy_transfer=legacy_transfer, goal_coordination=coordination_gate,
                protected=protection, candidate_component=routing and late and acquisition and legacy_transfer and protection
                    and interventions["prefix"]["intervention_gate"],
                comparisons=comparisons, shared_gain_vs_P=shared,
                both_arms_shared_material_gain=all(min(value.values()) >= 8 for value in shared.values()),
                local_control_headroom={bank: 64 - control["banks"][bank]["exact_pairs"] for bank in ("sort", "move")},
                no_route_headroom={bank: control["banks"][bank]["exact_pairs"] > 56 for bank in ("sort", "move")},
                late_sorting_digit_errors=dict(prefix=own_late, local=prior_late),
                same_mode_retention=retention, scaling_authorized=False)


def comparison(run, plan, budget):
    from .prefix_study import publication

    context = assemble(run, plan, budget)
    sequence_profiles = ("local-native", "local-causal", "prefix-native", "prefix-causal",
                         "spatial_input-native", "spatial_input-causal", "original-causal")
    sequences = {name: sequence_summary([value for value in context.rows[name] if value["suite"] == "sequence"],
                                        context.sequences, plan["eos_ids"]) for name in sequence_profiles}
    interventions = {}
    diagnostic_refs = {}
    for arm in ARMS:
        result = publication(run.root, "diagnostics_" + arm, plan, budget)
        if result["raw_canvases"] != 1280:
            raise ValueError("the complete diagnostic endpoint is required")
        records = [condition_record(ref, budget) for ref in result["canvases"]]
        profile = route_profiles(plan, arm, publication(run.root, "train_" + arm, plan, budget), budget)[0]
        by_id = {case["id"]: case for case in context.sequences["cases"] if case["role"] == "heldout_sequence"}
        for body in records:
            if body["record_id"] not in by_id or body["condition"] not in CONDITIONS:
                raise ValueError("the owned diagnostic contains an unregistered case or condition")
            expected = canonical([run.plan_ref, profile, by_id[body["record_id"]], body["condition"], "physical_source_seven_v1"])
            if (body["contract"] != expected or body["profile"] != profile["id"]
                    or body["weights_sha256"] != profile["fingerprint"]
                    or body["alphabet"] != plan["prefix_scan"]["diagnostic_alphabet"]
                    or body["backbone_calls"] != 1 or body["hierarchy_updates"] != 32
                    or body["observed_actual_shape"] != [1, 8, 4096]):
                raise ValueError("the diagnostic's checkpoint, input, physical geometry or inference contract differs")
            if body["condition"] == "intact":
                tensor_read(body["source_tensor"], run)
        interventions[arm] = source_exchange(records, context.sequences, budget)
        diagnostic_refs[arm] = reference(run.root / ("results-diagnostics_" + arm + ".json"), budget)
    legacy_results = {arm: legacy(context, arm, plan, budget) for arm in ARMS}
    decisions = primary_decisions(sequences, interventions, legacy_results, budget)
    artifacts = {}
    for name, value in sequences.items():
        artifacts["sequences/" + name] = sidecar(run, budget, "sequences-" + name, value)
    for arm in ARMS:
        artifacts["interventions/" + arm] = sidecar(run, budget, "interventions-" + arm, interventions[arm])
        for field, value in vars(legacy_results[arm]).items():
            artifacts[arm + "/" + field] = sidecar(run, budget, arm + "-" + field, value)
    traces = {}
    for arm in ARMS:
        refs = [reference(path, budget) for path in sorted((run.root / "attempts" / ("train_" + arm)).glob("*/metrics.jsonl"))]

        def read_trace(ref):
            value = raw(ref["manifest"], limit=16 * 1024**2, budget=budget)
            if reference(ref["manifest"], budget) != ref:
                raise ValueError("an owned fitting trace changed")
            return [json.loads(line) for line in value.splitlines()]

        traces[arm] = training_trace(refs, read_trace)
    table = []
    for arm, alias in (("local", "D"), ("prefix", "S")):
        for mode in ("native", "causal"):
            value = legacy_results[arm].profiles["L/table/" + mode]
            table.append(dict(model=alias, mode=mode, status="fresh", language=value["language"],
                              puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                                       for suite in ("sudoku", "graph", "maze", "conceptarc")},
                              new_sequences={bank: sequences[arm + "-" + mode]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")}))
    for name, profile, modes in (("P", "spatial_input", ("native", "causal")), ("Qwen", "original", ("causal",))):
        for mode in modes:
            key = "P/table/" + mode if name == "P" else "Qwen/table/causal"
            value = legacy_results["prefix"].profiles[key]
            table.append(dict(model=name, mode=mode, status="906 old contracts reused, new sequences fresh",
                              language=value["language"], puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                                for suite in ("sudoku", "graph", "maze", "conceptarc")},
                              new_sequences={bank: sequences[profile + "-" + mode]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")}))
    report = dict(schema="block8_prefix_scan_report_v1", plan=run.plan_ref, core_table=table,
                  new_passes=8316, exact_current_control_reuses=3624, historical_context_reuses=16284,
                  actual_new_model_calls=context.realized_model_calls, leased_outcomes=plan["prefix_scan"]["reservations"],
                  diagnostic_canvases=2560, diagnostic_publications=diagnostic_refs, decisions=decisions,
                  summaries=artifacts, training=traces, base_qwen=dict(reused_passes=906, fresh_passes=288),
                  analysis_aliases=dict(L="The current candidate named in each local or prefix sidecar", P="spatial_input", Qwen="original"),
                  prior_audit=context.prior_relation_audit,
                  scope="One matched training seed and repeated development panels with grouped counterfactuals",
                  independent_confirmation=False, architecture_attribution=False,
                  source_exchange_scope="Incremental earlier-slot access with matched local computation; publication causal-training controls remain outstanding")
    report_ref = sidecar(run, budget, "summary", report)
    path = run.root / "report.json"
    if path.exists():
        if checked(reference(path, budget), budget) != report:
            raise ValueError("the existing immutable summary differs from its recount")
    else:
        run.save(path, report)
    return dict(report=reference(run.root / "report.json", budget), summary=report_ref,
                artifacts=[reference(run.root / "report.json", budget), *artifacts.values()])


def compare(run, plan):
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(run.root, "comparison", canonical(run.plan_ref), policy).open() as phase:
        result = comparison(run, plan, AnalysisMeter(run, phase))
        phase.record.update(model_calls=0, generated_code_executions=0, new_passes=8316, result=result["report"])
        phase.durable()
    return result
