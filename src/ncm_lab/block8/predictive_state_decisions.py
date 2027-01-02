"""Fixed contextual-transfer, mean-control and retained-capability criteria."""

from .predictive_state_plan import ARMS
from .separation_comparison import retention_against
from .separation_statistics import sequence_contrast
from .short_goal_decisions import event_change
from .slot_query_decisions import directed, near, spatial
from .spatial_state_decisions import gate, retention, sequence_decisions


def primary(own, other, reference, budget):
    effect = sequence_contrast(own, other, budget)
    previous = sequence_contrast(own, reference, budget)
    admission = {name+"/"+bank: value["banks"][bank]["admitted"]
                 for name, value in (("candidate", own), ("matched", other)) for bank in ("move", "sort")}
    result = gate(dict(net_matched=effect["net"] >= 12, positive_lower=effect["interval"][0] > 0),
                  contrast=effect)
    benefit = gate(dict(absolute_pool=effect["left"] >= 104, net_y=previous["net"] >= 12,
        positive_lower_y=previous["interval"][0] > 0, all_bank_admissions=min(admission.values()) >= 120),
        contrast_y=previous, admissions=admission)
    return result, benefit


def breadth(sequences, replay, budget):
    own, previous = sequences["trajctx-native"], sequences["slotlate-native"]
    independent = [row for row in own["pairs"].values() if row["pattern"] == "independent"]
    nets = {str(length): sum(int(row["complete"])-int(previous["pairs"][row["id"]]["complete"])
                            for row in independent if row["length"] == length) for length in (40, 42, 44, 46)}
    counts = dict(independent=sum(row["complete"] for row in independent),
        doubled=sum(row["complete"] for row in own["pairs"].values() if row["pattern"] == "doubled"),
        sorting=own["banks"]["sort"]["exact_pairs"])
    current, old = own["banks"]["sort"]["replay"], previous["banks"]["sort"]["replay"]
    late = old["late_digit_errors"]-current["late_digit_errors"]
    early = current["early_digit_errors"]-old["early_digit_errors"]
    return gate(dict(independent=counts["independent"] >= 24, doubled=counts["doubled"] >= 29,
        sorting=counts["sorting"] >= 49, three_lengths=sum(value > 0 for value in nets.values()) >= 3,
        late_sorting_digits=late >= 7, earlier_sorting_digits=early <= 4),
        counts=counts, independent_length_nets_y=nets, late_sorting_errors_avoided_y=late,
        early_sorting_errors_added_y=early, sorting=sequence_contrast(own, previous, budget, bank="sort"),
        exposed_acquisition={arm: {bank: sequences[arm+"-native"]["banks"][bank]["fit"]
                                 for bank in ("move", "sort")} for arm in ARMS})


def mechanism(sequences, replay, forced, budget):
    own = sequences["trajctx-native"]
    current, previous, average = (replay[name] for name in ("trajctx-native", "slotlate-native", "trajavg-native"))
    unequal = event_change(current, previous, own, "move_independent_later", "late_unequal", budget.resampling)
    collapses = event_change(current, previous, own, "move_independent_later", "late_unequal", budget.resampling,
                             field="collapses")
    mean_contrast = event_change(current, average, own, "move_independent_later", "late_unequal", budget.resampling)
    tables = [value["sequence"]["tables"]["move_independent_later"] for value in (current, previous)]
    equal = tables[0]["late_pairs"]["equal"]["failures"]-tables[1]["late_pairs"]["equal"]["failures"]
    early = sum(tables[0]["slots"][slot]["wrong"]-tables[1]["slots"][slot]["wrong"] for slot in range(6))
    alignment = forced["contrasts"]["CTX_minus_AVG"]
    versus_y = forced["contrasts"]["CTX_minus_Y"]
    return gate(dict(fewer_unequal_y=unequal["avoided_failures"] >= 8,
        fewer_collapses_y=collapses["avoided_failures"] >= 5, equal_nonregression_y=equal <= 2,
        earlier_nonregression_y=early <= 5, fewer_unequal_avg=mean_contrast["avoided_failures"] > 0,
        positive_failure_lower_avg=mean_contrast["defined"] and mean_contrast["interval"][0] > 0,
        alignment_gain=alignment["difference"] >= .05,
        positive_alignment_lower=alignment["defined"] and alignment["interval"][0] > 0,
        alignment_above_y=versus_y["left"] > versus_y["right"]),
        unequal_y=unequal, collapses_y=collapses, equal_added_y=equal, earlier_added_y=early,
        unequal_avg=mean_contrast, alignment_ctx_avg=alignment, alignment_ctx_y=versus_y,
        higher_alignment_alone_is_insufficient=True)


def protections(arm, results):
    inherited = retention(results, arm)
    matched = next(name for name in ARMS if name != arm)
    additional, advancement = {}, {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            cell = f"L/{representation}/{mode}"
            own = results[arm].profiles[cell]
            additional[cell] = {name: retention_against(own, results[name].profiles[cell])
                                for name in ("spatial", "slotlate", matched)}
            advancement[cell] = {}
            for name in ("spatial", "slotlate"):
                other = results[name].profiles[cell]
                nets = {suite: own["structured"][suite]["solve"]["root_counts"]["complete"]
                        -other["structured"][suite]["solve"]["root_counts"]["complete"]
                        for suite in ("sudoku", "graph", "maze", "conceptarc")}
                advancement[cell][name] = dict(nets=nets,
                    unweighted_macro_change=sum(value/(4 if suite == "conceptarc" else 8)
                                                for suite, value in nets.items())/4)
    language = gate(dict(inherited_language=all(row["passed"] for row in inherited["language"].values()),
        additional_language=all(value["language_passed"] for row in additional.values() for value in row.values()),
        additional_late_replay=all(value["late_passed"] for row in additional.values() for value in row.values())))
    advance = gate(dict(each_representation_and_mode=all(value["passed"]
        for row in inherited["structured_advancement"].values() for value in row.values())))
    combined = gate(dict(inherited=inherited["passed"], additional_language=language["passed"]),
        inherited=inherited, same_mode_g_y_matched=additional, advancement=advance,
        advancement_against_g_y=advancement)
    return combined, language, advance


def decisions(operations, sequences, replay, graphs, results, diagnostics, children, state, roster, budget,
              *, forced, inherited_budget):
    contextual, average, previous = (sequences[name+"-native"] for name in ("trajctx", "trajavg", "slotlate"))
    main, benefit = primary(contextual, average, previous, budget)
    reverse, reverse_benefit = primary(average, contextual, previous, budget)
    broad, mechanism_result = breadth(sequences, replay, budget), mechanism(sequences, replay, forced, budget)
    spatial_results = {arm: spatial(arm, operations, results, diagnostics, state, budget) for arm in ARMS}
    near_results = {arm: near(operations[arm+"-native"], roster) for arm in ARMS}
    directed_results = {arm: directed(arm, graphs, results, diagnostics, state) for arm in ARMS}
    protected = {arm: protections(arm, results) for arm in ARMS}
    requirements = dict(primary=main["passed"], no_loss_benefit=benefit["passed"], breadth=broad["passed"],
        mechanism=mechanism_result["passed"], spatial=all(value["passed"] for value in spatial_results.values()),
        near=all(value["passed"] for value in near_results.values()),
        language=all(value[1]["passed"] for value in protected.values()),
        directed=all(value["passed"] for value in directed_results.values()),
        protections=all(value[0]["passed"] for value in protected.values()),
        multi_suite_advancement=all(value[2]["passed"] for value in protected.values()))
    execution = all(requirements[key] for key in ("primary", "no_loss_benefit", "breadth", "mechanism", "spatial", "near", "language"))
    return dict(primary=main, practical_benefit=benefit, mirrored_avg=reverse,
        mirrored_avg_benefit=reverse_benefit, breadth=broad, mechanism=mechanism_result,
        spatial=spatial_results, near=near_results, directed=directed_results,
        protections={arm: value[0] for arm, value in protected.items()},
        inherited_general_tests={arm: sequence_decisions(arm, sequences, replay, results, inherited_budget) for arm in ARMS},
        inherited_test_seed=inherited_budget.bootstrap_seed,
        inherited_resampling=inherited_budget.resampling.inventory(),
        full_route_pair_losses_from_y={arm: operations["slotlate-native"]["totals"]["dev"]["optimal_pairs"]
            -operations[arm+"-native"]["totals"]["dev"]["optimal_pairs"] for arm in ARMS},
        offset_localization={arm: children[arm]["localization"] for arm in ARMS},
        component_requirements=requirements, provisional_execution_component=execution,
        provisional_combined_adoption=all(requirements.values()), scaling_authorized=False,
        architecture_attribution=False, independent_confirmation=False,
        interpretation="Matched contextual-versus-token-mean warm continuation with repeated development tracking")
