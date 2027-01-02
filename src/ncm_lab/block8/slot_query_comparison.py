"""Closed paired placement results with all preserved puzzle and language controls."""

from types import SimpleNamespace

from ncm_lab.embedded.relation_input import RelationParser

from .prefix_comparison import sidecar
from .prefix_diagnostics import condition_record
from .prefix_statistics import sequence_summary
from .prefix_study import publication
from .relation_comparison import graph_scores
from .short_goal_analysis import task_cells, training_trace
from .short_goal_comparison import legacy_view, save_parts
from .short_goal_replay import summary as replay_summary
from .slot_query_decisions import decisions
from .slot_query_evaluation import assemble
from .slot_query_plan import ARMS, CHILD_CONDITIONS, SPATIAL_CONDITIONS
from .slot_query_statistics import localization, summarize
from .slot_query_training import METRIC_TRACE_BYTES
from .spatial_state_analysis import StateMeasurements, require
from .spatial_state_comparison import CAPS as PREVIOUS_CAPS, ENDPOINTS as PREVIOUS_ENDPOINTS, StateAnalysisMeter, operations, read_diagnostics
from .spatial_state_evaluation import profiles
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, canonical, reference


SEED = 20261231
CAPS = dict(PREVIOUS_CAPS, read_bytes=48*1024**3, asset_read_bytes=192*1024**3,
            write_bytes=4*1024**3, retained_bytes=2*1024**3, files=786432)
POLICY = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2*value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=14400)
ENDPOINTS = dict(slotlate="Y", slotearly="X", **PREVIOUS_ENDPOINTS)


def child_records(run, plan, context, arm, budget):
    fitted = publication(run.root, "train_"+arm, plan, budget)
    profile = profiles(plan, arm, fitted, budget)[0]
    roster = context.sequences
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    raw, summaries, refs = {}, {}, {}
    for condition, expected in CHILD_CONDITIONS.items():
        job = "children_"+arm+"_"+condition
        result = publication(run.root, job, plan, budget)
        require(result["profile"] == profile["id"] and result["condition"] == condition
                and result["raw_passes"] == len(result["cases"]) == expected, "a complete child condition is required")
        requests = [(case, None if condition == "freezero" else 8*view)
                    for case in cases for view in range(1 if condition == "freezero" else 6)]
        records = {}
        for (case, start), ref in zip(requests, result["cases"], strict=True):
            contract = canonical([run.plan_ref, profile, case, start, condition, "block8_slot_queries_v1"])
            body = condition_record(ref, budget, contract=contract)
            require(body["profile"] == profile["id"] and body["weights_sha256"] == fitted["weights_sha256"]
                and body["condition"] == condition and body["record_id"] == case["id"]
                and body["root_id"] == case["root_id"] and body["start"] == start,
                "a child output changed its exact checkpoint, sibling, history or condition")
            key = case["id"]+"/"+str(start)
            require(key not in records, "a child condition repeats a fixed occasion")
            records[key] = body
        raw[condition], refs[condition] = records, result["cases"]
        if condition != "freezero":
            summaries[condition] = summarize(list(records.values()), roster, plan["eos_ids"])
            table = summaries[condition]["sequence"]["tables"]["move_independent_later"]["late_pairs"]
            require(summaries[condition]["canvases"] == 1536 and summaries[condition]["supported_positions"] == 11776
                    and table["unequal"]["opportunities"] == 198 and table["equal"]["opportunities"] == 58,
                    "the fixed supported child-event denominators differ")
    for key, sham in raw["sham"].items():
        intact = raw["intact"][key]
        require(all(sham[field] == intact[field] for field in ("predictions", "alphabet_logits", "witnesses")),
                "the child sham changed exact predictions, logits or registered stage witnesses")
    localization_result = localization(raw["zero"], raw["folded"])
    zero_count, folded_count = (summaries[name]["sequence"]["tables"]["move_independent_later"]["late_pairs"]["unequal"]["failures"]
                                for name in ("zero", "folded"))
    localization_result.update(unequal_failure_net=zero_count-folded_count,
        permitted=abs(zero_count-folded_count) <= 3 and localization_result["agreement"] >= .995)
    zero_free = [dict(body, kind="free", encoding="legacy", suite="sequence",
                     role=context.all_cases[body["record_id"]]["role"],
                     difficulty=context.all_cases[body["record_id"]]["difficulty"])
                 for body in raw["freezero"].values()]
    free_summary = sequence_summary(zero_free, dict(roster, cases=cases), plan["eos_ids"])
    sensitivity = {}
    for condition, records in raw.items():
        if condition == "freezero":
            continue
        pairs = {}
        for family in roster["families"]:
            members = [records[key+"/0"]["predictions"] for key in family["members"]]
            pairs[family["id"]] = dict(first_canvas_changed=members[0] != members[1],
                first_six_unchanged=members[0][:6] == members[1][:6],
                last_pair_changed=members[0][6:] != members[1][6:])
        sensitivity[condition] = pairs
    return dict(conditions=summaries, zero_free=free_summary, localization=localization_result,
                first_canvas_sibling_sensitivity=sensitivity, raw_references=refs)


def compare_endpoints(run, plan, budget, context, *, arms, endpoints, decision,
                      report_values, historical_arms=(), extra_summaries=None):
    names = [arm+"-"+mode for arm in endpoints
             for mode in (("causal",) if arm == "original" else ("native", "causal"))]
    sequence_ids = {case["id"] for case in context.sequences["cases"]}
    sequences, replay, cells = {}, {}, {}
    for name in names:
        rows = context.rows[name]
        sequences[name] = sequence_summary([body for body in rows if body["record_id"] in sequence_ids],
                                           context.sequences, plan["eos_ids"])
        cases = [context.all_cases[key] for key in sorted({body["record_id"] for body in rows})]
        replay[name] = replay_summary(rows, cases, plan["eos_ids"], native=name.endswith("-native"))
        cells[name] = task_cells(rows, context.all_cases)
    measured_arms = (*arms, *historical_arms, "spatial", "interpolation", "direct", "short_goal", "causal", "spatial_input")
    operation_names = [arm+"-"+mode for arm in measured_arms for mode in ("native", "causal")]+["original-causal"]
    operation = {name: operations(context.rows[name], context.operation, plan["eos_ids"],
        native=name.endswith("-native"), budget=budget) for name in operation_names}
    graph_ids = {case["id"] for case in context.graph_panel["cases"]}
    graphs = {name: graph_scores([body for body in context.rows[name] if body["record_id"] in graph_ids],
                                context.graph_panel) for name in operation_names}
    results = {arm: legacy_view(context, arm, plan, budget)
               for arm in (*arms, *historical_arms, "spatial", "interpolation", "direct", "short_goal", "causal")}
    for alias, arm in (("D", "local"), ("S", "prefix"), ("T", "tied"), ("E", "early"), ("prior_L", "learned_relations")):
        results[alias] = legacy_view(context, arm, plan, budget)
    budget.charge(asset_read_bytes=128*1024**2, files=128)
    tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"], settings=plan["inputs"]["settings"]))
    require(tokenizer.identity() == plan["tokenizer"], "the post-generation scoring tokenizer changed")
    coefficients = plan["spatial_state"]["models"][arms[0]]["coefficients"]
    require(coefficients == plan["spatial_state"]["models"][arms[1]]["coefficients"],
            "the two placements require the identical frozen spatial prior")
    measurements = StateMeasurements(coefficients, RelationParser(tokenizer.inner), budget,
                                     read_kinds=dict.fromkeys(arms, "spatial"))
    state, diagnostics, children = {}, {}, {}
    for arm in arms:
        for body in context.rows[arm+"-native"]:
            case = context.all_cases[body["record_id"]]
            inspected = measurements.inspect(body, case, arm)
            measurements.acquire(case, inspected, arm=arm)
        state[arm] = measurements.summary(arm, context.operation)
        diagnostics[arm] = read_diagnostics(run, plan, context, arm, budget, measurements, conditions=SPATIAL_CONDITIONS)
        children[arm] = child_records(run, plan, context, arm, budget)
    verdict = decision(operation, sequences, replay, graphs, results, diagnostics, children, state, context.operation, budget)
    destination = SimpleNamespace(root=run.root/"comparison-attempts"/run.id, save=run.save)
    artifacts = {}
    for category, values in (("sequences", sequences), ("operations", operation), ("graphs", graphs),
                             ("task_cells", cells), ("state", state), ("diagnostics", diagnostics), ("children", children),
                             *(extra_summaries or {}).items()):
        for name, value in values.items():
            artifacts[category+"/"+name] = save_parts(destination, budget, category+"-"+name, value)
    for category, values in (("replay", replay), ("legacy", {name: vars(value) for name, value in results.items()})):
        for name, value in values.items():
            artifacts[category+"/"+name] = {field: save_parts(destination, budget, category+"-"+name+"-"+field, body)
                                           for field, body in value.items()}
    table = []
    for name in names:
        arm, mode = name.rsplit("-", 1)
        if arm in results:
            value = results[arm].profiles["L/table/"+mode]
        elif arm in ("spatial_input", "original"):
            value = results["direct"].profiles[f"{endpoints[arm]}/table/{mode}"]
        else:
            value = results[endpoints[arm]].profiles["L/table/"+mode]
        table.append(dict(model=endpoints[arm], profile=name, mode=mode,
            status="fresh" if arm in arms else "reused_identical_contract",
            native_is_diagnostic=arm == "causal" and mode == "native",
            language=value["language"], arithmetic=value["arithmetic"],
            puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                     for suite in ("sudoku", "graph", "maze", "conceptarc")},
            sequences={bank: sequences[name]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")},
            operation=operation[name]["totals"] if name in operation else None))
    for mode in ("native", "causal"):
        value = results["prior_L"].profiles["L/table/"+mode]
        table.append(dict(model="L", profile="learned_relations-"+mode, mode=mode,
            status="reused_identical_contract", native_is_diagnostic=False,
            language=value["language"], arithmetic=value["arithmetic"],
            puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                     for suite in ("sudoku", "graph", "maze", "conceptarc")}, sequences=None, operation=None,
            unmeasured=["new sequence bank", "R7 operation bank"]))
    operation_ids = {case["id"] for case in context.operation["cases"]}
    qwen_operation = [body for body in context.rows["original-causal"] if body["record_id"] in operation_ids]
    qwen_horizon = dict(questions=len(qwen_operation),
        cap_hits=sum(len(body["generation"]["token_ids"]) == context.all_cases[body["record_id"]]["cap"]
                     and body["generation"]["censored"] for body in qwen_operation),
        genuine_eos=sum(body["generation"]["eos_genuine"] for body in qwen_operation),
        admitted=sum(body["score"]["admitted"] for body in qwen_operation),
        interpretation="Original Qwen retains its previously measured cap and EOS operating contract")
    report = dict(schema="block8_slot_query_report_v1", plan=run.plan_ref, core_table=table,
        new_passes=9852, diagnostic_passes=22828, raw_passes=68038,
        exact_current_control_reuses=45526, historical_context_reuses=12660,
        actual_new_model_calls=context.realized_model_calls, decisions=verdict, summaries=artifacts,
        training={arm: training_trace(run, arm, budget, trace_key="spatial_state_training",
                    expected_exposure=(63224,4800),
                    max_trace_bytes=plan["slot_queries"]["metric_trace_bytes"]
                        if "predictive_state" in plan else METRIC_TRACE_BYTES)
                  for arm in arms},
        base_qwen=dict(reused_passes=1642, fresh_passes=0, profile="original-causal",
                       inference_contract=context.reuse_contract, operation_horizon_qualification=qwen_horizon),
        actual_profile_rows={name: len(rows) for name, rows in context.rows.items()},
        leased_outcomes=plan["slot_queries"]["census"], resampling=budget.resampling.inventory(),
        scope="One matched continuation seed with repeated whole-family development tracking",
        common_interventions=["eight physical rows", "EOS and directed exposure", "twelve-layer Q/V selection", "optimizer restart"],
        retained_engineered_spatial_prior=True, independent_confirmation=False, architecture_attribution=False)
    report.update(report_values)
    ref = sidecar(destination, budget, "summary", report)
    run.save(run.root/"report.json", report, replace=(run.root/"report.json").exists())
    return dict(report=ref, canonical_report=reference(run.root/"report.json", budget),
                artifacts=[ref, *[ref for value in artifacts.values()
                                  for ref in (value.values() if "manifest" not in value else [value])]])


def comparison(run, plan, budget):
    return compare_endpoints(run, plan, budget, assemble(run, plan, budget), arms=ARMS,
                             endpoints=ENDPOINTS, decision=decisions, report_values={})


def compare(run, plan):
    policy = dict(POLICY, wall_seconds=None) if plan.get("origin") == "real_model" else POLICY
    with Phase(run.root, "comparison", canonical(run.plan_ref), policy).open() as phase:
        result = comparison(run, plan, StateAnalysisMeter(run, phase, seed=SEED))
        phase.record.update(model_calls=0, generated_code_executions=0, new_passes=9852,
                            diagnostic_passes=22828, result=result["report"])
        phase.durable()
    return result
