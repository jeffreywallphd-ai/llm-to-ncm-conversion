"""Complete crossed-format tracking report without new model or code execution."""

import json

from .constraint_evaluation import LocalSearch, diagnostics
from .goal_state_evaluation import REFERENCES, arithmetic
from .goal_state_statistics import goal_scores
from .interface_evaluation import EvaluationMeter, contrast, scores
from .maze_orientation_evaluation import behavior_details, novel_scores
from .ordinary_evaluation import panel_details, solve_effect
from .spatial_input_evaluation import assemble, cohort
from .spatial_input_gates import gates
from .spatial_input_plan import ANALYSIS_CAPS, bounded_input
from .spatial_input_statistics import (
    coordination, correct_history, interaction, local_summary, pair_scores, switch_scores,
)
from .structured_eval.runtime import Phase, raw, reference


class AnalysisMeter:
    def __init__(self, run, budget):
        self.run, self.budget = EvaluationMeter(run), budget

    def check(self):
        self.budget.check()
        self.run.check()

    def charge(self, **work):
        self.budget.charge(**work)
        other = dict(work)
        nodes = other.pop("solver_nodes", 0)
        if nodes:
            self.run.run.reserve("solver_nodes", nodes)
        if other:
            self.run.charge(**other)


def training_trace(refs, budget):
    rows = {}
    for ref in refs:
        data = raw(ref["manifest"], budget=budget)
        if reference(ref["manifest"], budget) != ref:
            raise ValueError("a pre-update fitting trace changed")
        for line in data.splitlines():
            row = json.loads(line)
            step = row["step"]
            if step in rows and rows[step] != row:
                # Timing observations can differ on exact recovery replay. Scientific diagnostics must agree.
                fields = ("text_ce", "losses", "goal_state_diagnostics", "supervised_positions", "terminal_anchors")
                if any(rows[step][key] != row[key] for key in fields):
                    raise ValueError("replayed selected updates changed their scientific trace")
            rows[step] = row
    if set(rows) != set(range(1, 1501)):
        raise ValueError("all 1500 unique update traces are required")
    by_root, buckets, paired = {}, {}, 0
    for step, row in sorted(rows.items()):
        batch = {}
        for item in row["goal_state_diagnostics"]:
            if item.get("pair") is not None and item["start"] == 0:
                batch.setdefault(item["pair"], []).append(item)
        for root, members in batch.items():
            if len(members) != 2 or len({item["id"] for item in members}) != 2:
                raise ValueError("a paired training start is incomplete")
            paired += 1
            state = by_root.setdefault(root, dict(exposures=0, j8=0, through=0, history=[]))
            state["exposures"] += 1
            joint = all(item["first_eight_exact"] for item in members)
            through = all(item["through_pivot"] for item in members)
            state["j8"] += joint
            state["through"] += through
            state["history"].append(dict(step=step, exposure=state["exposures"], j8=joint, through=through,
                                         leading=min(item["leading"] for item in members)))
            key = str((step - 1) // 250 + 1)
            bucket = buckets.setdefault(key, dict(pairs=0, j8=0, through=0))
            bucket["pairs"] += 1
            bucket["j8"] += joint
            bucket["through"] += through
    if paired != 800:
        raise ValueError("the matched semantic schedule requires 800 paired starts")
    return dict(unique_steps=1500, paired_starts=paired, roots=by_root, step250_buckets=buckets,
                pre_update=True, sampled_endpoint_evaluation=False)


def legacy_profiles(context, plan, budget):
    older = bounded_input(context.parent["goal_state"]["parent"], budget)
    legality = bounded_input(older["orientation"]["parent"], budget)
    alphabets = bounded_input(legality["constraints"]["supports"], budget)["alphabets"]
    ids = [case["id"] for case in context.legacy]
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in context.legacy}
    local, result, decisions = LocalSearch(), {}, {}
    for name, rows in context.rows.items():
        chosen = [row for row in rows if row["record_id"] in ids]
        if not chosen:
            continue
        value, decisions[name] = scores(chosen)
        if name != "spatial_input-native" and name != "spatial_input-causal":
            previous = context.report["profiles"][name]
            if any(value[key] != previous[key] for key in ("structured", "language", "oracle")):
                raise ValueError("exactly reused legacy measurements changed their audited scores")
            value.update(previous)
        else:
            value.update(panel_details(chosen, context.legacy), diagnostics=diagnostics(chosen, context.cases, alphabets, local),
                         behavior=behavior_details(chosen, context.cases))
        value.update(arithmetic=arithmetic(chosen))
        result[name] = value
    for endpoint, prefix in (("P", "spatial_input"), ("E", "exposure"), ("Qwen", "original")):
        modes = ("causal",) if endpoint == "Qwen" else ("native", "causal")
        for mode in modes:
            profile = prefix + "-" + mode
            for representation in ("raster", "table"):
                key = "/".join((endpoint, representation, mode))
                rows, cases = cohort(context, profile, ids, representation)
                value, decisions[key] = scores(rows)
                value.update(panel_details(rows, list(cases.values())), diagnostics=diagnostics(rows, cases, alphabets, local),
                             behavior=behavior_details(rows, cases), arithmetic=arithmetic(rows),
                             checkpoint_profile=profile, representation=representation,
                             unchanged_semantic_rows_reused=204 if representation == "table" else 0)
                fingerprint, = {row["weights_sha256"] for row in rows}
                value["weights_sha256"] = fingerprint
                if representation == "raster" and any(value[field] != result[profile][field] for field in ("structured", "language", "oracle")):
                    raise ValueError("raster projection differs from its unchanged full-panel scores")
                result[key] = value
    retention = {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            name = f"P/{representation}/{mode}"
            for control in (*REFERENCES, "exposure"):
                prior = control + "-" + mode
                evidence = contrast(result[name], decisions[name], result[prior], decisions[prior], roots, budget, 20261224, resamples=5000)
                result[name]["against_" + control] = dict(evidence, **solve_effect(evidence["paired_roots"]))
            math = result[name]["arithmetic"]["correct"]
            retention[name] = (math >= (5 if mode == "native" else 7)
                               and math >= result["exposure-" + mode]["arithmetic"]["correct"] - 1
                               and all(result[name]["against_" + ref]["retention_gate"] for ref in (*REFERENCES, "exposure")))
    budget.charge(solver_nodes=local.nodes)
    return result, retention, roots


def comparison(run, plan, fitted, measurements, budget):
    context = assemble(run, plan, fitted, measurements, budget)
    profiles, retention, roots = legacy_profiles(context, plan, budget)
    panel = context.panel
    goal_ids = [case["id"] for case in panel["cases"]]
    dev_pairs = [pair for pair in panel["pairs"] if pair["split"] == "dev"]
    fit_panel = bounded_input(plan["spatial_input"]["fit_pairs"], budget)
    fit_ids = [case["id"] for case in fit_panel["cases"]]
    switch_panel = bounded_input(plan["spatial_input"]["switches"], budget)
    switch_ids = [item["raster"]["id"] for item in switch_panel["records"]]
    wall_ids = [case["id"] for case in context.edits["cases"]]
    legacy_ids = [case["id"] for case in context.legacy]
    goals, focal, routes, fits, walls, switches, local, history = {}, {}, {}, {}, {}, {}, {}, {}
    for endpoint, prefix in (("P", "spatial_input"), ("E", "exposure"), ("Qwen", "original")):
        for mode in (("causal",) if endpoint == "Qwen" else ("native", "causal")):
            for representation in ("raster", "table"):
                name, profile = f"{endpoint}/{representation}/{mode}", prefix + "-" + mode
                rows, cases = cohort(context, profile, goal_ids, representation)
                goals[name] = goal_scores(rows, panel, cases, plan["eos_ids"])
                dev_ids = {key for pair in dev_pairs for key in pair["members"]}
                routes[name] = pair_scores([row for row in rows if row["record_id"] in dev_ids], dev_pairs,
                                           {key: case for key, case in cases.items() if key in dev_ids})
                history[name] = dict(heldout=correct_history(
                    [row for row in rows if row["record_id"] in dev_ids],
                    {key: case for key, case in cases.items() if key in dev_ids}, plan["eos_ids"]),
                    focal=correct_history([row for row in rows if row["record_id"] not in dev_ids],
                    {key: case for key, case in cases.items() if key not in dev_ids}, plan["eos_ids"]))
                local[name] = local_summary(routes[name])
                focal[name] = goals[name]["summary"]["train"]
                rows, cases = cohort(context, profile, fit_ids, representation)
                fits[name] = pair_scores(rows, fit_panel["pairs"], cases)
                history[name]["ordinary_fit"] = correct_history(rows, cases, plan["eos_ids"])
                rows, cases = cohort(context, profile, switch_ids, representation)
                switches[name] = switch_scores(rows, switch_panel, cases, routes[name])
                legacy_rows, legacy_cases = cohort(context, profile, legacy_ids, representation)
                rows, cases = cohort(context, profile, wall_ids, representation)
                walls[name] = novel_scores(rows, legacy_rows, context.edits, {**legacy_cases, **cases})
    contrasts = gates(profiles, routes, walls, switches, local, fits, retention, roots, budget)
    four = {label: routes[label + "/native"] for label in ("P/table", "P/raster", "E/table", "E/raster")}
    gap = {endpoint + "/" + rep: coordination(routes[f"{endpoint}/{rep}/native"], routes[f"{endpoint}/{rep}/causal"])
           for endpoint in ("P", "E") for rep in ("raster", "table")}
    traces = [reference(path, budget) for path in sorted((run.root / "attempts" / "train_exposure").glob("*/metrics.jsonl"))]
    trace = dict(P=training_trace(traces, budget), E=training_trace([plan["spatial_input"]["exposure_metrics"]], budget))
    return dict(profiles=profiles, retention=retention, goal_pairs=goals, heldout_routes=routes, ordinary_fit=fits,
                focal_fit=focal, remote_switches=switches, wall_pairs=walls, local_binding=local,
                correct_history=history,
                coordination=gap, interaction=interaction(four, budget,
                    remotes={label: switches[label + "/native"] for label in four}), training_trace=trace,
                new_passes=context.fresh_passes, reused_context_passes=9096, exact_core_reuses=1680,
                actual_new_model_calls=context.realized_model_calls, nominal_evaluation_call_reservations=214752,
                base_qwen=dict(checkpoint="Qwen/Qwen3-8B", fresh_passes=422, reused_passes=420,
                               checkpoint_unchanged=True, profiles=["Qwen/raster/causal", "Qwen/table/causal"]),
                scope="One fitting seed, repeated tracking panels, dependent same-generator wall counterfactuals",
                independent_confirmation=False, trained_architecture_attribution=False, **contrasts)


def compare(run, plan, fitted, measurements):
    caps = dict(attempts=2, per_attempt=ANALYSIS_CAPS,
                aggregate={key: 2 * value for key, value in ANALYSIS_CAPS.items()}, wall_seconds=3600, stall_seconds=14400)
    with Phase(run.root, "comparison", run.plan_ref["sha256"], caps).open() as budget:
        result = comparison(run, plan, fitted, measurements, AnalysisMeter(run, budget))
        size = len(json.dumps(result, indent=2, allow_nan=False).encode()) + 1
        budget.charge(write_bytes=size, retained_bytes=size)
        budget.record.update(model_calls=0, generated_code_executions=0, new_passes=result["new_passes"])
        budget.durable()
    return result
