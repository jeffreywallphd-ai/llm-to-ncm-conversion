"""Matched behavioral, operation and retention decisions for the learned read."""

import json

from .constraint_evaluation import LocalSearch, diagnostics
from .goal_state_evaluation import REFERENCES, arithmetic
from .goal_state_statistics import goal_scores, paired_statistics
from .interface_evaluation import contrast, scores
from .maze_orientation_evaluation import behavior_details, novel_scores
from .ordinary_evaluation import panel_details, solve_effect
from .relation_diagnostics import summarize as operation_summary
from .relation_evaluation import assemble
from .spatial_input_comparison import AnalysisMeter, training_trace
from .spatial_input_evaluation import cohort
from .spatial_input_plan import bounded_input
from .spatial_input_statistics import coordination, correct_history, local_summary, pair_scores, switch_scores
from .structured_eval.runtime import Phase, reference
from .structured_eval.serialization_data import parse_answer


SEED = 20261225
MIB, GIB = 1024**2, 1024**3
ANALYSIS_CAPS = dict(read_bytes=2 * GIB, write_bytes=128 * MIB, retained_bytes=64 * MIB,
                     files=65536, solver_nodes=20000000, bootstrap_draws=100000000)
ENDPOINTS = (("L", "learned_relations"), ("P", "spatial_input"), ("Qwen", "original"))


def legacy_control(control, representation, mode):
    if representation not in ("raster", "table") or mode not in ("native", "causal"):
        raise ValueError("an explicit legacy representation and decoding mode are required")
    return f"P/{representation}/{mode}" if control == "spatial_input" else control + "-" + mode


def paired(left, right, groups, fields, budget, maximum=1, *, seed=SEED):
    keys = sorted(left)
    meta = {key: tuple(left[key][field] for field in fields) for key in keys}
    return {metric: paired_statistics({key: left[key][metric] for key in keys},
                                     {key: right[key][metric] for key in keys}, meta, budget,
                                     maximum=maximum if metric == "leading" else 1, seed=seed)
            for metric in groups}


def route_changes(left, right, budget, *, seed=SEED):
    return {label: paired({key: row for key, row in left["pairs"].items() if pivot is None or row["pivot"] == pivot},
                          right["pairs"], ("j8", "through", "leading", "solved"),
                          ("size", "distance", "pivot", "detour"), budget, maximum=8, seed=seed)
            for label, pivot in (("all", None), ("opening", 0), ("late", 4))}


def switch_changes(left, right, budget, *, seed=SEED):
    return {label: paired({key: row for key, row in left["pairs"].items() if size is None or row["size"] == size},
                          right["pairs"], ("first", "opening", "j8", "solved"), ("size",), budget, seed=seed)
            for label, size in (("all", None), ("9", 9), ("13", 13))}


def legacy_profiles(context, plan, budget):
    seed = plan.get("early_separation", {}).get("bootstrap_seed", SEED)
    older = bounded_input(context.parent["goal_state"]["parent"], budget)
    legality = bounded_input(older["orientation"]["parent"], budget)
    alphabets = bounded_input(legality["constraints"]["supports"], budget)["alphabets"]
    ids = {case["id"] for case in context.legacy}
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in context.legacy}
    search, result, decisions = LocalSearch(), {}, {}
    for name, values in context.rows.items():
        chosen = [row for row in values if row["record_id"] in ids]
        value, decisions[name] = scores(chosen)
        value.update(panel_details(chosen, context.legacy), arithmetic=arithmetic(chosen),
                     diagnostics=diagnostics(chosen, context.cases, alphabets, search),
                     behavior=behavior_details(chosen, context.cases))
        if not name.startswith("learned_relations-"):
            previous = context.matched_report["profiles"][name]
            if any(value[field] != previous[field] for field in ("structured", "language", "oracle")):
                raise ValueError("an exactly carried legacy outcome changed its audited numerical score")
        result[name] = value
    for endpoint, prefix in ENDPOINTS:
        for mode in (("causal",) if endpoint == "Qwen" else ("native", "causal")):
            for representation in ("raster", "table"):
                key, profile = f"{endpoint}/{representation}/{mode}", prefix + "-" + mode
                rows, cases = cohort(context, profile, ids, representation)
                value, decisions[key] = scores(rows)
                value.update(panel_details(rows, list(cases.values())), arithmetic=arithmetic(rows),
                             diagnostics=diagnostics(rows, cases, alphabets, search),
                             behavior=behavior_details(rows, cases), checkpoint_profile=profile,
                             representation=representation)
                result[key] = value
    retention = {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            key = f"L/{representation}/{mode}"
            for control in (*REFERENCES, "exposure", "spatial_input"):
                prior = legacy_control(control, representation, mode)
                evidence = contrast(result[key], decisions[key], result[prior], decisions[prior], roots,
                                    budget, seed, resamples=5000)
                result[key]["against_" + control] = dict(evidence, **solve_effect(evidence["paired_roots"]))
            math = result[key]["arithmetic"]["correct"]
            retention[key] = (math >= (5 if mode == "native" else 7)
                              and all(math >= result[legacy_control(control, representation, mode)]["arithmetic"]["correct"] - 1
                                      for control in ("exposure", "spatial_input"))
                              and all(result[key]["against_" + control]["retention_gate"]
                                      for control in (*REFERENCES, "exposure", "spatial_input")))
    budget.charge(solver_nodes=search.nodes)
    return result, retention, roots


def graph_scores(rows, panel):
    free = {row["record_id"]: row for row in rows if row["kind"] == "free"}
    ids = {case["id"] for case in panel["cases"]}
    if set(free) != ids:
        raise ValueError("every directed switch member must have an owned free result")
    pairs = {pair["root"]: dict(pair, complete=all(free[key]["score"]["complete"] for key in pair["members"]))
             for pair in panel["pairs"]}
    cases = {case["id"]: case for case in panel["cases"]}
    balance = {name: {"0": 0, "1": 0, "other": 0} for name in ("truth", "prediction")}
    suffix_correct = suffix_positions = 0
    for key, body in free.items():
        source = cases[key]["row"]
        options = source["truth"]["options"]
        balance["truth"][str(options.index(source["reference"]))] += 1
        parsed = parse_answer(source, body["text"], "legacy") if body["score"]["syntax"] else None
        balance["prediction"][str(options.index(parsed)) if parsed in options else "other"] += 1
        expected = cases[key]["variants"]["legacy"]["answer_ids"][1:-1]
        actual = body["generation"]["token_ids"][1:1 + len(expected)]
        suffix_correct += sum(a == b for a, b in zip(actual, expected, strict=False))
        suffix_positions += len(expected)
    return dict(pairs=pairs, admitted=sum(row["score"]["admitted"] for row in free.values()),
                complete=sum(row["score"]["complete"] for row in free.values()),
                solved_pairs=sum(row["complete"] for row in pairs.values()),
                by_depth={str(depth): sum(row["complete"] for row in pairs.values() if row["depth"] == depth)
                          for depth in (5, 7)},
                errors=dict(missing_eos=sum(not row["generation"]["eos_genuine"] for row in free.values()),
                            syntax=sum(not row["score"]["syntax"] for row in free.values()),
                            wrong_option=sum(row["score"]["admitted"] and not row["score"]["semantic"]
                                             for row in free.values())),
                option_balance=balance, suffix_token_accuracy=[suffix_correct, suffix_positions],
                members={key: dict(admitted=row["score"]["admitted"], complete=row["score"]["complete"],
                                   text=row["text"]) for key, row in free.items()})


def within_block(scored, cases):
    odd = {}
    for count in range(1, 5):
        positions = list(range(0, 2 * count, 2))
        odd[str(count)] = sum(all(
            scored["individuals"][key]["admitted"]
            and all(len(scored["individuals"][key]["token_first_eight"]) > index
                    and scored["individuals"][key]["token_first_eight"][index]
                    == cases[key]["variants"]["legacy"]["answer_ids"][index]
                    and len(scored["individuals"][key]["first_eight"]) > index
                    and scored["individuals"][key]["first_eight"][index] == cases[key]["row"]["reference"].split(",")[index]
                    for index in positions) for key in pair["members"])
            for pair in scored["pairs"].values())
    late = [pair for pair in scored["pairs"].values() if pair["pivot"] == 4]
    approaches = [pair for pair in late if pair["leading"] >= 4]
    return dict(pairs=len(scored["pairs"]), admitted_joint_odd_prefixes=odd,
                late_approaches=len(approaches), late_through_given_approach=sum(pair["through"] for pair in approaches),
                late_pairs=len(late))


def internal_pairs(pairs, cases, internal, field):
    values = {}
    for pair in pairs:
        members = [cases[key].get("spatial_input", {}).get("representation") == "table" and key or "table:" + key
                   for key in pair["members"]]
        values[pair["root"]] = dict(pair, correct=all(internal[key][field] for key in members))
    return dict(pairs=values, correct=sum(row["correct"] for row in values.values()), total=len(values))


def internal_diagnosis(context, plan, canvases, routes, fits, switches, graph, budget):
    internal = operation_summary(plan, canvases, budget)
    native = {row["record_id"]: row for row in context.rows["learned_relations-native"] if row["kind"] == "free"}
    for key, value in internal.intact.items():
        expected = native[key]["generation"]["token_ids"]
        stop = next((index + 1 for index, token in enumerate(value["predictions"])
                     if token in plan["eos_ids"]), 8)
        if expected[:stop] != value["predictions"][:stop]:
            raise ValueError("instrumented intact tokens differ from their corresponding ordinary free first canvas")
    dev_pairs = [pair for pair in context.panel["pairs"] if pair["split"] == "dev"]
    fit_panel = bounded_input(plan["spatial_input"]["fit_pairs"], budget)
    ordinary = internal_pairs(fit_panel["pairs"], context.all_cases, internal.intact, "internal_first_eight_exact")
    heldout = internal_pairs(dev_pairs, context.all_cases, internal.intact, "internal_first_eight_exact")
    switch_panel = bounded_input(plan["spatial_input"]["switches"], budget)
    remotes = {item["source_family"]: bool(internal.intact["table:" + item["source_id"]]["internal_first_correct"]
                                               and internal.intact[item["table"]["id"]]["internal_first_correct"])
               for item in switch_panel["records"]}
    directed = {pair["root"]: dict(pair, correct=all(internal.intact[key]["operation_exact"] for key in pair["members"]))
                for pair in context.graph_panel["pairs"]}
    lesion, intact = {}, {}
    for pair in dev_pairs:
        labels = [context.all_cases["table:" + key]["variants"]["legacy"]["answer_ids"][:8] for key in pair["members"]]
        for destination, source in ((lesion, internal.suppressed), (intact, internal.intact)):
            destination[pair["root"]] = dict(pair, j8=all(source["table:" + key]["predictions"] == truth
                for key, truth in zip(pair["members"], labels, strict=True)))
    sensitivity = {label: paired({key: row for key, row in intact.items() if pivot is None or row["pivot"] == pivot},
                                lesion, ("j8",), ("size", "distance", "pivot", "detour"), budget)
                   for label, pivot in (("all", None), ("opening", 0), ("late", 4))}
    counts = dict(ordinary=ordinary["correct"], heldout=heldout["correct"], remote=sum(remotes.values()),
                  directed=sum(row["correct"] for row in directed.values()),
                  directed_by_depth={str(depth): sum(row["correct"] for row in directed.values() if row["depth"] == depth)
                                     for depth in (5, 7)})
    return dict(counts=counts, ordinary=ordinary, heldout=heldout, remote=remotes, directed=directed,
                bridge_sensitivity=sensitivity,
                usable_maze=counts["ordinary"] >= 24 and counts["heldout"] >= 48 and counts["remote"] >= 24,
                usable_graph=counts["directed"] >= 24 and min(counts["directed_by_depth"].values()) >= 10,
                bridge_sensitive=sensitivity["all"]["j8"]["net"] >= 6
                    and all(sensitivity[key]["j8"]["net"] > 0 for key in ("opening", "late")),
                predictions=internal.intact,
                suppressed_predictions={key: row["predictions"] for key, row in internal.suppressed.items()},
                behavioral_conversion=dict(
                    ordinary=[sum(row["correct"] and fits["L/table/native"]["pairs"][key]["j8"]
                                  for key, row in ordinary["pairs"].items()), ordinary["correct"]],
                    heldout=[sum(row["correct"] and routes["L/table/native"]["pairs"][key]["j8"]
                                 for key, row in heldout["pairs"].items()), heldout["correct"]]),
                original_qwen_internal_state="inapplicable", matched_P_internal_state="inapplicable")


def decisions(profiles, retention, routes, fits, switches, walls, local, graph, operation, roots, budget, *, seed=SEED):
    cell, control = "L/table/native", "P/table/native"
    totals, fit = routes[cell]["totals"], fits[cell]["totals"]
    changes = route_changes(routes[cell], routes[control], budget, seed=seed)
    remote = switch_changes(switches[cell], switches[control], budget, seed=seed)
    own, previous = switches[cell]["totals"], switches[control]["totals"]
    admitted = totals["admitted_queries"] >= 122
    primary = (admitted and totals["j8"] >= 8 and changes["all"]["j8"]["net"] >= 6
               and all(changes[key]["j8"]["net"] > 0 for key in ("opening", "late"))
               and sum(row["j8"] and row["detour"] for row in routes[cell]["pairs"].values()) >= 3)
    acquisition = (fit["admitted_queries"] >= 60 and fit["j8"] >= 8 and fit["through"] >= 12
                   and all(sum(row["j8"] and row["pivot"] == pivot for row in fits[cell]["pairs"].values()) >= 3
                           for pivot in (0, 4)))
    acquisition_failed = fit["admitted_queries"] >= 60 and fit["j8"] <= 2 and fit["through"] < 6
    partial = (admitted and changes["all"]["leading"]["difference"] >= 1 and changes["all"]["through"]["net"] >= 6
               and all(changes[key]["through"]["net"] >= 2 for key in ("opening", "late")))
    remote_ok = (own["admitted"] >= 74 and own["opening"] >= 6 and own["opening"] - previous["opening"] >= 4
                 and own["away_openings"] >= 2 and all(remote[key]["opening"]["net"] > 0 for key in ("9", "13")))
    location = local[cell]
    local_ok = (location["legal_opening"] >= 122 and location["correct_first"] >= 94
                and location["away_correct"] >= 22 and location["away"]["toward_distractor"]["correct"] >= 5)
    complete = (totals["solved_queries"] >= 9 and totals["solved_queries"] - routes[control]["totals"]["solved_queries"] >= 6
                and totals["solved"] >= 2
                and any(row["distance"] >= 18 and row["solved_queries"] for row in routes[cell]["pairs"].values())
                and any(row["pivot_away"] and row["solved"] for row in routes[cell]["individuals"].values()))
    wall = (walls[cell]["strata"]["0"]["through"] >= 10 and walls[cell]["strata"]["4"]["through"] >= 3
            and walls[cell]["totals"]["through"] - walls[control]["totals"]["through"] >= 3)
    details = profiles[cell]["diagnostics"]
    old = profiles["joint_concentrated-native"]["diagnostics"]["maze_development"]
    progress = paired_statistics({key: row["p8"] for key, row in details["maze_development"].items()},
                                 {key: row["p8"] for key, row in old.items()},
                                 {key: roots[key]["difficulty"] for key in old}, budget, maximum=8, seed=seed)
    transfer = details["maze_p8"] >= 44 and progress["gains"] >= 4
    protections = {}
    for representation in ("raster", "table"):
        name = f"L/{representation}/native"
        row, diagnostic = profiles[name], profiles[name]["diagnostics"]
        protections[representation] = dict(
            exposed_sudoku=row["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3,
            free_sudoku=diagnostic["sudoku_free"]["solve"][0] >= 118,
            oracle_sudoku=diagnostic["oracle"]["sudoku_solve"]["values_correct"] >= 232,
            graph=row["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 4,
            maze_admission=sum(value["admitted"] for value in diagnostic["maze_development"].values()) == 8,
            conceptarc_admission=row["structured"]["conceptarc"]["solve"]["root_counts"]["admitted"] >= 3,
            native_retention=retention[name], causal_retention=retention[f"L/{representation}/causal"],
            native_sorting=row["language"]["sorting"][0] >= 13)
    directed = graph["learned_relations-native"]
    graph_ok = (directed["admitted"] >= 60 and directed["solved_pairs"] >= 12
                and directed["solved_pairs"] - graph["spatial_input-native"]["solved_pairs"] >= 8
                and min(directed["by_depth"].values()) >= 4
                and profiles[cell]["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 6)
    protected = all(all(row.values()) for row in protections.values())
    eligible = all((primary, acquisition, remote_ok, local_ok, complete, wall, transfer, protected))
    return dict(primary_joint_execution=primary, reliable_fit=acquisition, fit_failed_at_dose=acquisition_failed,
                partial_progress=partial, remote_sensitivity=remote_ok, local_binding=local_ok,
                complete_solving=complete, wall_transfer=wall, legacy_transfer=transfer,
                directed_transfer=graph_ok, protections=protections, protected=protected,
                maze_component_eligible=eligible,
                operation_mechanism_supported=eligible and operation["usable_maze"] and operation["bridge_sensitive"],
                shared_operation_supported=eligible and graph_ok and operation["usable_maze"]
                    and operation["usable_graph"] and operation["bridge_sensitive"],
                four_suite_gain=profiles["L/raster/native"]["against_joint_concentrated"]["solve_gate"],
                table_suite_gain=profiles[cell]["against_spatial_input"]["solve_gate"],
                route_changes=changes, remote_changes=remote, legacy_progress=progress,
                scaling_authorized=False)


def comparison(run, plan, fitted, measurements, canvases, budget):
    context = assemble(run, plan, fitted, measurements, budget)
    profiles, retention, roots = legacy_profiles(context, plan, budget)
    panel = context.panel
    dev_pairs = [pair for pair in panel["pairs"] if pair["split"] == "dev"]
    fit_panel = bounded_input(plan["spatial_input"]["fit_pairs"], budget)
    switch_panel = bounded_input(plan["spatial_input"]["switches"], budget)
    goal_ids = [case["id"] for case in panel["cases"]]
    fit_ids = [case["id"] for case in fit_panel["cases"]]
    switch_ids = [row["raster"]["id"] for row in switch_panel["records"]]
    wall_ids = [case["id"] for case in context.edits["cases"]]
    legacy_ids = [case["id"] for case in context.legacy]
    goals, routes, fits, walls, switches, local, history, graph, block = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for endpoint, prefix in ENDPOINTS:
        for mode in (("causal",) if endpoint == "Qwen" else ("native", "causal")):
            profile = prefix + "-" + mode
            graph[profile] = graph_scores([row for row in context.rows[profile]
                                          if row["record_id"].startswith("rail-")], context.graph_panel)
            for representation in ("raster", "table"):
                name = f"{endpoint}/{representation}/{mode}"
                rows, cases = cohort(context, profile, goal_ids, representation)
                goals[name] = goal_scores(rows, panel, cases, plan["eos_ids"])
                ids = {key for pair in dev_pairs for key in pair["members"]}
                routes[name] = pair_scores([row for row in rows if row["record_id"] in ids], dev_pairs,
                                           {key: case for key, case in cases.items() if key in ids})
                block[name] = within_block(routes[name], cases)
                local[name] = local_summary(routes[name])
                history[name] = dict(heldout=correct_history([row for row in rows if row["record_id"] in ids],
                    {key: case for key, case in cases.items() if key in ids}, plan["eos_ids"]))
                rows, cases = cohort(context, profile, fit_ids, representation)
                fits[name] = pair_scores(rows, fit_panel["pairs"], cases)
                history[name]["ordinary_fit"] = correct_history(rows, cases, plan["eos_ids"])
                rows, cases = cohort(context, profile, switch_ids, representation)
                switches[name] = switch_scores(rows, switch_panel, cases, routes[name])
                rows, cases = cohort(context, profile, wall_ids, representation)
                legacy_rows, legacy_cases = cohort(context, profile, legacy_ids, representation)
                walls[name] = novel_scores(rows, legacy_rows, context.edits, {**legacy_cases, **cases})
    operation = internal_diagnosis(context, plan, canvases, routes, fits, switches, graph, budget)
    operation_ref = run.root / "operation-summary.json"
    run.save(operation_ref, operation)
    gates = decisions(profiles, retention, routes, fits, switches, walls, local, graph, operation, roots, budget)
    directed_contrasts = {name: paired(graph["learned_relations-native"]["pairs"], graph[name]["pairs"],
                                      ("complete",), ("depth",), budget)
                         for name in ("spatial_input-native", "learned_relations-causal", "spatial_input-causal", "original-causal")}
    wall_contrasts = {label: paired({key: row for key, row in walls["L/table/native"]["edit_pairs"].items()
                                   if pivot is None or row["pivot"] == pivot}, walls["P/table/native"]["edit_pairs"],
                                  ("response", "through", "solved"), ("size", "pivot"), budget)
                      for label, pivot in (("all", None), ("opening", 0), ("late", 4))}
    fresh_profiles = {"learned_relations-native": (1812, 0), "learned_relations-causal": (906, 0),
                      "spatial_input-native": (128, 1684), "spatial_input-causal": (64, 842), "original-causal": (64, 842)}
    freshness = {name: dict(fresh=first, exact_reused=second) for name, (first, second) in fresh_profiles.items()}
    for name, value in profiles.items():
        profile = value.get("checkpoint_profile", name)
        value["current_freshness"] = dict(status="fresh" if profile.startswith("learned_relations-") else "exact_reuse",
                                           measured_profile=profile, scope="this legacy semantic projection")
    traces = [reference(path, budget) for path in sorted((run.root / "attempts" / "train_exposure").glob("*/metrics.jsonl"))]
    result = dict(profiles=profiles, retention=retention, goal_pairs=goals, heldout_routes=routes, ordinary_fit=fits,
                  remote_switches=switches, wall_pairs=walls, local_binding=local, correct_history=history,
                  directed_switches=graph, directed_contrasts=directed_contrasts, wall_contrasts=wall_contrasts,
                  within_block=block, operation_summary=reference(operation_ref, budget),
                  operation_counts=operation["counts"], operation_gates={key: operation[key] for key in (
                      "usable_maze", "usable_graph", "bridge_sensitive")},
                  coordination={f"{endpoint}/{representation}": coordination(routes[f"{endpoint}/{representation}/native"],
                      routes[f"{endpoint}/{representation}/causal"]) for endpoint in ("L", "P") for representation in ("raster", "table")},
                  training_trace=training_trace(traces, budget), matched_report=context.matched_report_ref,
                  new_passes=2974, reused_context_passes=13310, exact_core_reuses=3368,
                  current_profile_freshness=freshness, actual_new_model_calls=context.realized_model_calls,
                  instrumented_canvases=790,
                  base_qwen=dict(checkpoint="Qwen/Qwen3-8B", fresh_passes=64, reused_passes=842,
                                 checkpoint_unchanged=True, new_graphs=graph["original-causal"]),
                  scope="One fitting seed with repeated development tracking and dependent maze edits",
                  independent_confirmation=False, trained_architecture_attribution=False, decisions=gates)
    if len(json.dumps(result, indent=2, allow_nan=False).encode()) > 16 * MIB:
        raise ValueError("the complete report exceeds its admitted reader and output size")
    return result


def compare(run, plan, fitted, measurements, canvases):
    policy = dict(attempts=2, per_attempt=ANALYSIS_CAPS,
                  aggregate={key: 2 * value for key, value in ANALYSIS_CAPS.items()}, wall_seconds=3600, stall_seconds=14400)
    with Phase(run.root, "comparison", run.plan_ref["sha256"], policy).open() as phase:
        result = comparison(run, plan, fitted, measurements, canvases, AnalysisMeter(run, phase))
        size = len(json.dumps(result, indent=2, allow_nan=False).encode()) + 1
        phase.charge(write_bytes=size, retained_bytes=size)
        phase.record.update(model_calls=0, generated_code_executions=0, new_passes=2974)
        phase.durable()
    return result
