"""Prospective operation, transfer, protection and within-block decisions."""

from .separation_comparison import retention_against
from .separation_statistics import sequence_contrast
from .short_goal_statistics import (
    acquisition, causal_advantage, choice_gates, execution_gates, family_contrast, mode_conversion, specificity,
)


def event_change(own, previous, sequences, cohort, event, bootstrap, *, field="failures"):
    """Keep all source families, including those with no conditional occasion."""
    selected = {key: row for key, row in sequences["pairs"].items()
                if (row["pattern"] == "independent" if cohort == "move_independent_later"
                    else row["bank"] == "sort")}
    metadata = {key: row.get("length", 0) for key, row in selected.items()}

    def aggregate(summary):
        result = {key: [0, 0] for key in selected}
        for row in summary["sequence"]["events"].get(cohort + "/" + event, {}).values():
            result[row["root"]][0] += int(row[field])
            result[row["root"]][1] += 1
        return result

    left, right = aggregate(previous), aggregate(own)
    value = bootstrap.ratio(left, right, metadata)
    value.update(avoided_failures=value["left"][0] - value["right"][0],
                 whole_family_numerators=dict(previous=left, candidate=right))
    return value


def sequence_requirements(arm, sequences, replay, results, budget):
    own, tied = sequences[arm + "-native"], sequences["tied-native"]
    native = results[arm].profiles["L/table/native"]
    independent = sequence_contrast(own, tied, budget, bank="move", pattern="independent")
    pooled = sequence_contrast(own, tied, budget)
    sorting = sequence_contrast(own, tied, budget, bank="sort")
    independent_rows = [row for row in own["pairs"].values() if row["pattern"] == "independent"]
    lengths = {str(length): sum(int(row["complete"]) - int(tied["pairs"][row["id"]]["complete"])
                for row in independent_rows if row["length"] == length) for length in (40, 42, 44, 46)}
    counts = dict(sorting=own["banks"]["sort"]["exact_pairs"],
        independent=sum(row["complete"] for row in independent_rows),
        doubled=sum(row["complete"] for row in own["pairs"].values() if row["pattern"] == "doubled"),
        pooled=sum(row["complete"] for row in own["pairs"].values()))
    floors = dict(sorting=counts["sorting"] >= 33, independent=counts["independent"] >= 10,
        doubled=counts["doubled"] >= 26, pooled=counts["pooled"] >= 70,
        admissions=all(own["banks"][bank]["admitted"] >= 120 for bank in ("sort", "move")),
        old_sorting=native["language"]["sorting"][0] >= 22,
        old_maze_copy=native["structured"]["maze"]["copy"]["root_counts"]["exact"] >= 7)
    own_replay, old_replay = replay[arm + "-native"], replay["tied-native"]
    changes = {kind: event_change(own_replay, old_replay, own, "move_independent_later",
                                 "late_unequal", budget.resampling, field=field)
               for kind, field in (("failures", "failures"), ("collapses", "collapses"))}
    own_table = own_replay["sequence"]["tables"]["move_independent_later"]
    old_table = old_replay["sequence"]["tables"]["move_independent_later"]
    equal_extra = own_table["late_pairs"]["equal"]["failures"] - old_table["late_pairs"]["equal"]["failures"]
    earlier_extra = sum(own_table["slots"][i]["wrong"] - old_table["slots"][i]["wrong"] for i in range(6))
    late, previous = own["banks"]["sort"]["replay"], tied["banks"]["sort"]["replay"]
    cross_task = dict(sort_net=sorting["net"] >= 6,
        late_absolute=previous["late_digit_errors"] - late["late_digit_errors"] >= 8,
        late_relative=late["late_digit_errors"] <= .75 * previous["late_digit_errors"],
        early_nonregression=late["early_digit_errors"] <= previous["early_digit_errors"] + 4)
    within = dict(independent_count=counts["independent"] >= 20, independent_net=independent["net"] >= 8,
        independent_bound=independent["interval"][0] > 0, three_lengths=sum(value > 0 for value in lengths.values()) >= 3,
        doubled=counts["doubled"] >= 28, sorting=counts["sorting"] >= 33,
        pooled=counts["pooled"] >= 83, pooled_net=pooled["net"] >= 12,
        fewer_late_failures=changes["failures"]["avoided_failures"] >= 12,
        failure_bound=changes["failures"]["defined"] and changes["failures"]["interval"][0] > 0,
        fewer_collapses=changes["collapses"]["avoided_failures"] >= 8,
        equal_nonregression=equal_extra <= 2, earlier_nonregression=earlier_extra <= 5)
    return dict(counts=counts, protections=floors, protection_passed=all(floors.values()),
        independent=independent, pooled=pooled, sorting=sorting, length_nets=lengths,
        events=changes, equal_extra_failures=equal_extra, earlier_extra_errors=earlier_extra,
        within_block=within, within_block_passed=all(within.values()),
        cross_task=cross_task, cross_task_passed=all(cross_task.values()),
        acquisition={bank: own["banks"][bank]["fit"] for bank in ("sort", "move")})


def retention(results, arm):
    own, comparisons, floors = results[arm], {}, {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            key = f"L/{representation}/{mode}"
            current = own.profiles[key]
            reference_p = own.profiles[f"P/{representation}/{mode}"]
            checks = {name: retention_against(current, results[name].profiles[key])
                      for name in ("D", "S", "T", "E", "prior_L")}
            checks["P"] = retention_against(current, reference_p)
            if arm == "short_goal":
                checks["F"] = retention_against(current, results["direct"].profiles[key])
            arithmetic = current["arithmetic"]["correct"]
            requirements = dict(historical=own.retention[key],
                current_language=all(value["language_passed"] for value in checks.values()),
                late_replay=all(value["late_passed"] for value in checks.values()),
                legacy_sorting=current["language"]["sorting"][0] >= 13,
                arithmetic=arithmetic >= (5 if mode == "native" else 7),
                within_one_p=arithmetic >= reference_p["arithmetic"]["correct"] - 1,
                within_one_exposure=arithmetic >= own.profiles["exposure-" + mode]["arithmetic"]["correct"] - 1)
            comparisons[key], floors[key] = checks, dict(passed=all(requirements.values()), requirements=requirements)
    decisive = [value["passed"] for key, value in floors.items() if arm != "causal" or key.endswith("/causal")]
    return dict(passed=all(decisive), by_mode=floors, comparisons=comparisons,
                native_is_diagnostic=arm == "causal")


def transfer(results, arm):
    own = results[arm]
    route, local = own.heldout_routes["L/table/native"], own.local_binding["L/table/native"]
    opening = sum(row["correct_first"] == 2 for row in route["pairs"].values() if row["pivot"] == 0)
    recovery = dict(opening_forks=opening >= 13, individual_firsts=local["correct_first"] >= 94,
        opening_twos=route["totals"]["exact_queries"]["2"] >= 88, drops=local["dropped_firsts"] <= 5,
        causal_rescues=own.coordination["table"]["common_causal_conversions"] <= 4)
    other = {}
    if arm == "short_goal":
        for name in ("direct", "T"):
            prior = results[name].heldout_routes["L/table/native"]
            previous_openings = sum(row["correct_first"] == 2 for row in prior["pairs"].values() if row["pivot"] == 0)
            other[name] = dict(opening=opening >= previous_openings - 2,
                               through=route["totals"]["through"] >= prior["totals"]["through"] - 2)
    row = own.profiles["L/table/native"]
    procedural = {suite + "/" + role: value["root_counts"]["admitted"] >= (3 if suite == "conceptarc" else 6)
                  for suite in ("sudoku", "graph", "maze", "conceptarc")
                  for role, value in row["structured"][suite].items() if role in ("copy", "solve")}
    suite_changes = {}
    controls = {"P": own.profiles["P/table/native"], "T": results["T"].profiles["L/table/native"],
                "concentrated": own.profiles["joint_concentrated-native"]}
    if arm == "short_goal":
        controls["F"] = results["direct"].profiles["L/table/native"]
    for name, prior in controls.items():
        nets = {suite: row["structured"][suite]["solve"]["root_counts"]["complete"]
                - prior["structured"][suite]["solve"]["root_counts"]["complete"]
                for suite in ("sudoku", "graph", "maze", "conceptarc")}
        macro = sum(count / (4 if suite == "conceptarc" else 8) for suite, count in nets.items()) / 4
        requirements = dict(macro=macro >= .125, two_suites=sum(value > 0 for value in nets.values()) >= 2,
                            non_graph=sum(value for suite, value in nets.items() if suite != "graph") >= 2,
                            graph=nets["graph"] >= 0)
        suite_changes[name] = dict(nets=nets, macro_change=macro, requirements=requirements,
                                   passed=all(requirements.values()))
    protected = own.gates["protections"]["table"]
    protected = dict(protected, maze_progress=row["diagnostics"]["maze_p8"] >= 44)
    return dict(recovery=recovery, recovery_passed=all(recovery.values()),
        h_nonregression=other, procedural_admissions=procedural,
        sudoku_copy_recovery=row["structured"]["sudoku"]["copy"]["root_counts"]["exact"] >= 3,
        inherited=own.gates, protected=protected, protected_passed=all(protected.values()),
        four_suite=suite_changes)


def decisions(operations, sequences, replay, results, budget):
    h, f, p = (operations[name + "-native"] for name in ("short_goal", "direct", "spatial_input"))
    primary = choice_gates(h, f, p, budget.resampling)
    execution = execution_gates(h, f, p, budget.resampling)
    specificity_results = {name: specificity(value) for name, value in operations.items()}
    acquisition_results = {name: acquisition(value) for name, value in operations.items()}
    shared = {}
    for arm in ("direct", "short_goal"):
        own = operations[arm + "-native"]
        effect = family_contrast(own, p, budget.resampling)
        execute = execution_gates(own, p, p, budget.resampling)
        requirements = dict(j2=own["totals"]["dev"]["j"]["2"] >= 24,
            net=effect["net"] >= 10, bound=effect["interval"][0] > 0,
            execution=execute["passed"], specificity=specificity_results[arm + "-native"]["passed"])
        shared[arm] = dict(passed=all(requirements.values()), requirements=requirements,
                           choice=effect, execution=execute)
    reverse = family_contrast(f, h, budget.resampling)
    flags = {left + "_minus_" + right: causal_advantage(operations[left], operations[right], budget.resampling)
        for left, right in (("causal-causal", "short_goal-native"), ("short_goal-causal", "short_goal-native"),
                            ("causal-causal", "short_goal-causal"), ("direct-causal", "direct-native"))}
    operation_effects = {}
    for name, own in operations.items():
        metadata = {key: (row["size"], row["distance"], row["non_toward"])
                    for key, row in own["families"].items() if row["split"] == "dev"}
        for control_name in ("spatial_input-native", "original-causal"):
            control = operations[control_name]
            prefixes = {str(k): family_contrast(own, control, budget.resampling, ("full", "token_j", str(k)))
                        for k in (1, 2, 4, 6, 8)}
            conditional = budget.resampling.ratio(
                {key: (int(own["families"][key]["full"]["token_j"]["8"]),
                       int(own["families"][key]["full"]["j"]["2"])) for key in metadata},
                {key: (int(control["families"][key]["full"]["token_j"]["8"]),
                       int(control["families"][key]["full"]["j"]["2"])) for key in metadata}, metadata)
            operation_effects[name + "_minus_" + control_name] = dict(prefixes=prefixes,
                full=family_contrast(own, control, budget.resampling, ("full", "optimal")),
                j8_conditional_on_j2=conditional)
    sequence_results = {arm: sequence_requirements(arm, sequences, replay, results, budget)
                        for arm in ("direct", "short_goal")}
    sequence_relative = {bank: sequences["short_goal-native"]["banks"][bank]["exact_pairs"]
                         >= sequences["direct-native"]["banks"][bank]["exact_pairs"] - 2 for bank in ("sort", "move")}
    sequence_relative["pooled"] = sequence_results["short_goal"]["counts"]["pooled"] >= sequence_results["direct"]["counts"]["pooled"] - 3
    retained = {arm: retention(results, arm) for arm in ("direct", "short_goal", "causal")}
    transferred = {arm: transfer(results, arm) for arm in ("direct", "short_goal", "causal")}
    required = dict(primary=primary["passed"], specificity=specificity_results["short_goal-native"]["passed"],
        acquisition=acquisition_results["short_goal-native"]["passed"], execution=execution["passed"],
        sequence=sequence_results["short_goal"]["protection_passed"] and all(sequence_relative.values()),
        protected=transferred["short_goal"]["protected_passed"], retained=retained["short_goal"]["passed"],
        legacy_recovery=transferred["short_goal"]["recovery_passed"],
        legacy_transfer=all(transferred["short_goal"]["inherited"][key] for key in (
            "primary_joint_execution", "reliable_fit", "remote_sensitivity", "complete_solving", "directed_transfer")),
        h_nonregression=all(all(values.values()) for values in transferred["short_goal"]["h_nonregression"].values()))
    return dict(primary=primary, edit_specificity=specificity_results, acquisition=acquisition_results,
        execution=execution, causal_flags=flags, shared_improvement=shared,
        operation_effects=operation_effects,
        mode_conversion={arm: mode_conversion(operations[arm + "-native"], operations[arm + "-causal"])
                         for arm in ("direct", "short_goal", "causal", "spatial_input")},
        direct_preferred=reverse["net"] >= 10 and reverse["interval"][0] > 0,
        reverse_primary=reverse, sequences=sequence_results, h_sequence_nonregression=sequence_relative,
        transfer=transferred, retention=retained, component_requirements=required,
        provisional_short_goal_component=all(required.values()), scaling_authorized=False,
        architecture_attribution=False, independent_confirmation=False)
