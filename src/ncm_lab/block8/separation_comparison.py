"""Complete protected tracking report for the matched answer-geometry arms."""

from copy import copy
import json
import statistics

from .prefix_comparison import legacy, sidecar
from .prefix_diagnostics import condition_record
from .prefix_statistics import sequence_summary
from .separation_diagnostics import CONDITIONS
from .separation_evaluation import assemble, profiles
from .separation_plan import ARMS
from .separation_statistics import SEED, diagnostic_summary, event_contrast, sequence_contrast
from .spatial_input_comparison import AnalysisMeter
from .structured_eval.runtime import Phase, canonical, checked, raw, reference


CAPS = dict(read_bytes=8 * 1024**3, write_bytes=256 * 1024**2, retained_bytes=128 * 1024**2,
            files=196608, solver_nodes=40000000, bootstrap_draws=200000000)


def legacy_view(context, arm, plan, budget):
    selected = copy(context)
    selected.rows = {key: values for key, values in context.rows.items()
                     if not key.startswith(tuple(value + "-" for value in ARMS))}
    # Reuse the established legacy analysis while giving each real checkpoint
    # its own sidecar. The prior learned-relation checkpoint is measured below.
    for mode in ("native", "causal"):
        selected.rows["prefix-" + mode] = context.rows[arm + "-" + mode]
    return legacy(selected, "prefix", plan, budget)


def retention_against(left, right):
    language = {key: values[0] / values[1] - right["language"][key][0] / right["language"][key][1]
                for key, values in left["language"].items()}
    late, old = left["late_slot_language"], right["late_slot_language"]
    if (late is None) != (old is None):
        raise ValueError("retention requires identical native or causal measurement support")
    late_change = None if late is None else late[0] / late[1] - old[0] / old[1]
    arithmetic = left["arithmetic"]["correct"] - right["arithmetic"]["correct"]
    return dict(language_changes=language, late_change=late_change, arithmetic_change=arithmetic,
                language_passed=min(language.values()) >= -.050000001,
                late_passed=late_change is None or late_change >= -.010000001,
                arithmetic_within_one=arithmetic >= -1)


def protection(results, arm):
    own = results[arm]
    checks = {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            cell = f"L/{representation}/{mode}"
            candidate = own.profiles[cell]
            for prior in ("P", "D", "S", "prior_L"):
                previous = (own.profiles[f"P/{representation}/{mode}"] if prior == "P"
                            else results[prior].profiles[cell])
                checks[f"{representation}/{mode}/" + prior] = retention_against(candidate, previous)
            if arm == "early":
                checks[f"{representation}/{mode}/T"] = retention_against(candidate, results["tied"].profiles[cell])
    native = own.profiles["L/table/native"]
    diagnostic = native["diagnostics"]
    puzzles = dict(exposed_sudoku=native["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3,
                   free_sudoku=diagnostic["sudoku_free"]["solve"][0] >= 118,
                   replay_sudoku=diagnostic["oracle"]["sudoku_solve"]["values_correct"] >= 232,
                   graph=native["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 4,
                   maze_admission=sum(value["admitted"] for value in diagnostic["maze_development"].values()) == 8,
                   maze_progress=diagnostic["maze_p8"] >= 44,
                   conceptarc_admission=native["structured"]["conceptarc"]["solve"]["root_counts"]["admitted"] >= 3)
    language = dict(native_sorting=native["language"]["sorting"][0] >= 13,
                    native_arithmetic=native["arithmetic"]["correct"] >= 5,
                    causal_arithmetic=own.profiles["L/table/causal"]["arithmetic"]["correct"] >= 7,
                    historical_same_mode=all(own.retention.values()),
                    current_same_mode=all(row["language_passed"] and row["late_passed"] for row in checks.values()))
    return dict(puzzles=puzzles, language=language, comparisons=checks,
                passed=all(puzzles.values()) and all(language.values()))


def transfer_measurements(results, arm):
    own, tied = results[arm], results["tied"]
    cell = "L/table/native"
    route, local = own.heldout_routes[cell], own.local_binding[cell]
    opening_firsts = sum(row["correct_first"] == 2 for row in route["pairs"].values() if row["pivot"] == 0)
    tied_firsts = sum(row["correct_first"] == 2 for row in tied.heldout_routes[cell]["pairs"].values() if row["pivot"] == 0)
    recovery = dict(opening_firsts=opening_firsts, correct_firsts=local["correct_first"],
                    correct_twos=route["totals"]["exact_queries"]["2"], drops=local["dropped_firsts"],
                    causal_rescues=own.coordination["table"]["common_causal_conversions"])
    recovery["passed"] = (opening_firsts >= 13 and recovery["correct_firsts"] >= 94 and recovery["correct_twos"] >= 88
                          and recovery["drops"] <= 5 and recovery["causal_rescues"] <= 4)
    comparisons = {}
    native = own.profiles[cell]
    suites = ("sudoku", "graph", "maze", "conceptarc")
    for name, prior in (("T", tied.profiles[cell]), ("P", own.profiles["P/table/native"])):
        counts = {suite: native["structured"][suite]["solve"]["root_counts"]["complete"]
                  - prior["structured"][suite]["solve"]["root_counts"]["complete"] for suite in suites}
        macro = sum(counts[suite] / (4 if suite == "conceptarc" else 8) for suite in suites) / 4
        comparisons[name] = dict(net_counts=counts, macro_change=macro,
                                 passed=macro >= .125 and sum(value > 0 for value in counts.values()) >= 2
                                 and sum(value for suite, value in counts.items() if suite != "graph") >= 2 and counts["graph"] >= 0)
    admissions = {suite + "/" + role: value["root_counts"]["admitted"] >= (3 if suite == "conceptarc" else 6)
                  for suite in suites for role, value in native["structured"][suite].items() if role in ("copy", "solve")}
    return dict(genuine_opening_recovery=recovery,
                table_nonregression_against_T=opening_firsts >= tied_firsts - 2
                    and route["totals"]["through"] >= tied.heldout_routes[cell]["totals"]["through"] - 2,
                four_suite_comparisons=comparisons, procedural_admissions=admissions,
                sudoku_copy_recovered=native["structured"]["sudoku"]["copy"]["root_counts"]["exact"] >= 3,
                inherited_gates=own.gates)


def decisions(sequences, interventions, results, budget):
    early, tied = sequences["early-native"], sequences["tied-native"]
    primary = sequence_contrast(early, tied, budget, bank="move", pattern="independent")
    independent = {key: row for key, row in early["pairs"].items() if row["pattern"] == "independent"}
    if len(independent) != 32:
        raise ValueError("the primary comparison must retain all 32 independent movement families")
    by_length = {str(length): dict(
        early=sum(row["complete"] for row in independent.values() if row["length"] == length),
        tied=sum(tied["pairs"][key]["complete"] for key, row in independent.items() if row["length"] == length))
        for length in (40, 42, 44, 46)}
    for row in by_length.values():
        row["net"] = row["early"] - row["tied"]
    ids = {member for row in independent.values() for member in row["members"]}
    admissions = {name: sum(value["individuals"][key]["admitted"] for key in ids)
                  for name, value in (("early", early), ("tied", tied))}
    tied_complete = sum(tied["pairs"][key]["complete"] for key in independent)
    early_complete = sum(row["complete"] for row in independent.values())
    capable = (primary["net"] >= 8 and early_complete >= 20 and primary["interval"][0] > 0
               and sum(row["net"] > 0 for row in by_length.values()) >= 3
               and min(row["net"] for row in by_length.values()) >= -1
               and min(admissions.values()) >= 60 and admissions["early"] >= admissions["tied"] - 2)
    e = interventions["early"]["conditions"]["intact"]
    t = interventions["tied"]["conditions"]["intact"]
    localized_effect = event_contrast(e["unequal_late"], t["unequal_late"], budget)
    collapse_reduction = sum(row["collapsed"] for row in t["unequal_late"].values()) - sum(
        row["collapsed"] for row in e["unequal_late"].values())
    equal_extra = sum(row["failed"] for row in e["equal_late"].values()) - sum(row["failed"] for row in t["equal_late"].values())
    early_extra = e["earlier_wrong"] - t["earlier_wrong"]
    localization = (localized_effect["avoided_failures"] >= 12 and collapse_reduction >= 8
                    and localized_effect["interval"][0] > 0 and equal_extra <= 2 and early_extra <= 5)
    mechanism = interventions["early"]
    folded = all(value["folded_qualification"]["passed"] for value in interventions.values())
    use = (mechanism["effects"]["crossover"]["avoided_failures"] >= 8
           and mechanism["effects"]["exchange"]["avoided_failures"] >= 8
           and mechanism["oriented_margin"]["positive"] >= 21
           and mechanism["oriented_margin"]["interval"][0] > 0 and folded)
    crossover_reduction = -interventions["tied"]["effects"]["crossover"]["avoided_failures"]
    denominator = localized_effect["avoided_failures"]
    frozen_first = denominator > 0 and crossover_reduction >= .8 * denominator
    contrasts = {arm + "-" + prior: {bank or "all": sequence_contrast(sequences[arm + "-native"], sequences[name + "-native"], budget, bank=bank)
                                    for bank in ("sort", "move", None)}
                 for arm in ARMS for prior, name in (("P", "spatial_input"), ("D", "local"), ("S", "prefix"))}
    pooled = sequence_contrast(early, tied, budget)
    sort = sequence_contrast(early, tied, budget, bank="sort")
    doubled = sequence_contrast(early, tied, budget, bank="move", pattern="doubled")
    early_doubled = sum(row["complete"] for row in early["pairs"].values() if row["pattern"] == "doubled")
    native = results["early"].profiles["L/table/native"]
    broad = (early_doubled >= 28 and early["banks"]["sort"]["exact_pairs"] >= 33
             and doubled["net"] >= -2 and sort["net"] >= -2
             and all(early["banks"][bank]["admitted"] >= 120
                     and early["banks"][bank]["admitted"] >= tied["banks"][bank]["admitted"] - 2 for bank in ("sort", "move"))
             and native["language"]["sorting"][0] >= 22
             and native["structured"]["maze"]["copy"]["root_counts"]["exact"] >= 7
             and sum(row["complete"] for row in early["pairs"].values()) >= 83 and pooled["net"] >= 8)
    late_e, late_t = (value["banks"]["sort"]["replay"] for value in (early, tied))
    cross_task = (sort["net"] >= 6 and late_t["late_digit_errors"] - late_e["late_digit_errors"] >= 8
                  and late_e["late_digit_errors"] <= .75 * late_t["late_digit_errors"]
                  and late_e["early_digit_errors"] <= late_t["early_digit_errors"] + 4
                  and pooled["interval"][0] > 0 and pooled["net"] >= 12)
    protections = {arm: protection(results, arm) for arm in ARMS}
    transfer = {arm: transfer_measurements(results, arm) for arm in ARMS}
    shared = contrasts["tied-P"]["sort"]["net"] >= 8 and contrasts["tied-P"]["move"]["net"] >= 8
    tied_native = results["tied"].profiles["L/table/native"]
    shared = shared and tied_native["language"]["sorting"][0] >= 18 and tied_native["structured"]["maze"]["copy"]["root_counts"]["exact"] >= 4
    d_native = results["D"].profiles["L/table/native"]
    near_d = all(contrasts["tied-D"][bank]["net"] >= -4 for bank in ("sort", "move"))
    near_d = (near_d and tied_native["language"]["sorting"][0] >= d_native["language"]["sorting"][0] - 2
              and tied_native["structured"]["maze"]["copy"]["root_counts"]["exact"]
              >= d_native["structured"]["maze"]["copy"]["root_counts"]["exact"] - 1)
    return dict(primary=primary, independent_complete=dict(early=early_complete, tied=tied_complete),
                by_length=by_length, admissions=admissions, tied_ceiling=32 - tied_complete < 8,
                capability_passed=capable, localization_passed=localization,
                localization=dict(effect=localized_effect, collapse_reduction=collapse_reduction,
                                  equal_extra_failures=equal_extra, earlier_extra_wrong_actions=early_extra),
                ordered_difference_use_passed=use, folded_qualification_passed=folded,
                frozen_geometry_followup_required=frozen_first, tied_crossover_reduction=crossover_reduction,
                contrasts=contrasts, early_minus_tied=dict(all=pooled, sort=sort, doubled=doubled),
                acquisition={arm: {bank: sequences[arm + "-native"]["banks"][bank]["fit"] for bank in ("sort", "move")}
                             for arm in ARMS}, useful_sequence_component=broad,
                substantial_shared_continuation=shared, tied_near_D=near_d,
                cross_task_improvement=cross_task, protections=protections, transfer=transfer,
                component_supported=capable and localization and use and broad
                    and transfer["early"]["table_nonregression_against_T"] and all(row["passed"] for row in protections.values()),
                scaling_authorized=False)


def training_trace(run, arm, budget):
    rows = {}
    fields = ("text_ce", "losses", "separation_training", "supervised_positions", "terminal_anchors", "scheduler")
    for path in sorted((run.root / "attempts" / ("train_" + arm)).glob("*/metrics.jsonl")):
        for line in raw(path, limit=16 * 1024**2, budget=budget).splitlines():
            value = json.loads(line)
            previous = rows.get(value["step"])
            if previous is not None and any(previous[key] != value[key] for key in fields):
                raise ValueError("resumed training changed its scientific trace")
            rows[value["step"]] = value
    if set(rows) != set(range(1, 769)):
        raise ValueError("all 768 fixed completed update traces are required")
    windows = {}
    for start in range(0, 768, 192):
        chosen = [rows[step] for step in range(start + 1, start + 193)]
        windows[str(start // 192 + 1)] = dict(first_step=start + 1, last_step=start + 192,
            mean_losses={key: statistics.mean(row["losses"][key] for row in chosen) for key in chosen[0]["losses"]},
            clipped_updates=sum(row["gradient_clip_factor"] < 1 for row in chosen),
            mean_preclip_norm=statistics.mean(row["gradient_norm"] for row in chosen),
            mean_stored_parameter_change=statistics.mean(row["separation_training"]["parameter_update"]["stored_parameter_l2"]
                                                         for row in chosen))
    return dict(unique_steps=768, windows=windows, trace_sha256=canonical(rows),
                final_exposure=rows[768]["supervised_positions"], final_terminal_anchors=rows[768]["terminal_anchors"])


def comparison(run, plan, budget):
    from .separation_study import publication

    context = assemble(run, plan, budget)
    names = ("tied-native", "tied-causal", "early-native", "early-causal", "local-native", "local-causal",
             "prefix-native", "prefix-causal", "spatial_input-native", "spatial_input-causal", "original-causal")
    sequences = {name: sequence_summary([value for value in context.rows[name] if value["suite"] == "sequence"],
                                       context.sequences, plan["eos_ids"]) for name in names}
    interventions, diagnostic_refs = {}, {}
    by_id = {case["id"]: case for case in context.sequences["cases"] if case["role"] == "heldout_sequence"}
    for arm in ARMS:
        result = publication(run.root, "diagnostics_" + arm, plan, budget)
        fitted = publication(run.root, "train_" + arm, plan, budget)
        profile = profiles(plan, arm, fitted, budget)[0]
        if result["raw_canvases"] != 7680:
            raise ValueError("the complete diagnostic endpoint is required")
        records = [condition_record(ref, budget) for ref in result["canvases"]]
        for body in records:
            case = by_id[body["record_id"]]
            expected = canonical([run.plan_ref, profile, case, body["start"], body["condition"], "ordered_hidden_pair_pre30_v1"])
            if (body["contract"] != expected or body["profile"] != profile["id"]
                    or body["weights_sha256"] != fitted["weights_sha256"] or body["condition"] not in CONDITIONS
                    or body["alphabet"] != plan["early_separation"]["diagnostic_alphabet"]
                    or body["backbone_calls"] != 1 or body["hierarchy_updates"] != 32):
                raise ValueError("the diagnostic changed its exact checkpoint, canvas or intervention contract")
        interventions[arm] = diagnostic_summary(records, context.sequences, arm, plan["eos_ids"], budget)
        diagnostic_refs[arm] = reference(run.root / ("results-diagnostics_" + arm + ".json"), budget)
    results = {arm: legacy_view(context, arm, plan, budget) for arm in ARMS}
    results.update({name: legacy_view(context, profile, plan, budget)
                    for name, profile in (("D", "local"), ("S", "prefix"), ("prior_L", "learned_relations"))})
    gates = decisions(sequences, interventions, results, budget)
    artifacts = {}
    for name, value in sequences.items():
        artifacts["sequences/" + name] = sidecar(run, budget, "sequences-" + name, value)
    for arm in ARMS:
        artifacts["interventions/" + arm] = sidecar(run, budget, "interventions-" + arm, interventions[arm])
    for arm, value in results.items():
        for field, body in vars(value).items():
            artifacts[arm + "/" + field] = sidecar(run, budget, arm + "-" + field, body)
    table = []
    for arm, alias in (("tied", "T"), ("early", "E"), ("local", "D"), ("prefix", "S")):
        view = results[arm if arm in ARMS else alias]
        for mode in ("native", "causal"):
            value = view.profiles["L/table/" + mode]
            table.append(dict(model=alias, mode=mode, status="fresh" if arm in ARMS else "reused_identical_contract",
                              language=value["language"], puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                                for suite in ("sudoku", "graph", "maze", "conceptarc")},
                              sequences={bank: sequences[arm + "-" + mode]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")}))
    for alias, profile, modes in (("P", "spatial_input", ("native", "causal")), ("Qwen", "original", ("causal",))):
        for mode in modes:
            value = results["early"].profiles[f"{alias}/table/{mode}"]
            table.append(dict(model=alias, mode=mode, status="reused_identical_contract", language=value["language"],
                              puzzles={suite: value["structured"][suite]["solve"]["root_counts"]["complete"]
                                       for suite in ("sudoku", "graph", "maze", "conceptarc")},
                              sequences={bank: sequences[profile + "-" + mode]["banks"][bank]["exact_pairs"] for bank in ("sort", "move")}))
    report = dict(schema="block8_early_separation_report_v1", plan=run.plan_ref, core_table=table,
                  new_passes=7164, exact_current_control_reuses=11940, historical_context_reuses=12660,
                  actual_new_model_calls=context.realized_model_calls, diagnostic_canvases=15360,
                  diagnostic_publications=diagnostic_refs, decisions=gates, summaries=artifacts,
                  training={arm: training_trace(run, arm, budget) for arm in ARMS},
                  base_qwen=dict(reused_passes=1194, fresh_passes=0, inference_contract=context.reuse_contract),
                  new_resampling=dict(seed=SEED, draws=5000, ordered_quantile_indices=[124, 4874]),
                  aliases=dict(L="Candidate checkpoint explicitly named by its sidecar", prior_L="Actual preceding learned-relation checkpoint"),
                  scope="One matched training seed and repeated whole-family development tracking panels",
                  independent_confirmation=False, architecture_attribution=False)
    summary = sidecar(run, budget, "summary", report)
    path = run.root / "report.json"
    if path.exists():
        if checked(reference(path, budget), budget) != report:
            raise ValueError("the existing immutable report differs from its recount")
    else:
        run.save(path, report)
    return dict(report=reference(path, budget), summary=summary,
                artifacts=[reference(path, budget), *artifacts.values()])


def compare(run, plan):
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(run.root, "comparison", canonical(run.plan_ref), policy).open() as phase:
        result = comparison(run, plan, AnalysisMeter(run, phase))
        phase.record.update(model_calls=0, generated_code_executions=0, new_passes=7164, result=result["report"])
        phase.durable()
    return result
