"""Prospective placement, mechanism, breadth and retained-capability decisions."""

from .separation_comparison import retention_against
from .separation_statistics import sequence_contrast
from .short_goal_decisions import event_change
from .short_goal_statistics import family_contrast
from .slot_query_statistics import margin_contrast
from .spatial_state_decisions import J8, gate, retention, sequence_decisions


def primary(own, other, budget):
    contrast = sequence_contrast(own, other, budget, bank="move", pattern="independent")
    independent = [row for row in own["pairs"].values() if row["pattern"] == "independent"]
    length_nets = {str(length): sum(int(row["complete"])-int(other["pairs"][row["id"]]["complete"])
        for row in independent if row["length"] == length) for length in (40, 42, 44, 46)}
    return gate(dict(exact_independent=contrast["left"] >= 22, net=contrast["net"] >= 6,
        positive_lower=contrast["interval"][0] > 0, three_lengths=sum(value > 0 for value in length_nets.values()) >= 3,
        own_admission=own["banks"]["move"]["admitted"] >= 120,
        other_admission=other["banks"]["move"]["admitted"] >= 120), contrast=contrast, length_nets=length_nets)


def mechanism(own, other, replay, children, budget):
    x, y = replay["slotearly-native"], replay["slotlate-native"]
    failures = event_change(x, y, own, "move_independent_later", "late_unequal", budget.resampling)
    collapses = event_change(x, y, own, "move_independent_later", "late_unequal", budget.resampling, field="collapses")
    own_table, other_table = (value["sequence"]["tables"]["move_independent_later"] for value in (x, y))
    equal_added = own_table["late_pairs"]["equal"]["failures"]-other_table["late_pairs"]["equal"]["failures"]
    early_added = sum(own_table["slots"][slot]["wrong"]-other_table["slots"][slot]["wrong"] for slot in range(6))
    child = children["slotearly"]
    zero_free = sequence_contrast(own, child["zero_free"], budget, bank="move", pattern="independent")
    intact, reversed_pairs = (child["conditions"][name] for name in ("intact", "reverse"))
    reversal = event_change(intact, reversed_pairs, own, "move_independent_later", "late_unequal", budget.resampling)
    margin = margin_contrast(intact["margins"], reversed_pairs["margins"], own["pairs"], budget.resampling)
    requirements = dict(fewer_unequal_failures=failures["avoided_failures"] >= 8,
        fewer_collapses=collapses["avoided_failures"] >= 6,
        positive_failure_lower=failures["defined"] and failures["interval"][0] > 0,
        equal_nonregression=equal_added <= 2, earlier_nonregression=early_added <= 5,
        free_dependence=zero_free["net"] >= 4, reversal_dependence=reversal["avoided_failures"] >= 8,
        signed_margin=margin["defined"] and margin["mean"] > 0 and margin["interval"][0] > 0)
    return gate(requirements, unequal=failures, collapses=collapses, equal_added=equal_added,
        early_added=early_added, own_zero_free=zero_free, fourth_pair_reversal=reversal,
        signed_margin_change=margin, fine_localization_permitted=child["localization"]["permitted"])


def breadth(sequences, replay, results, budget):
    own, other, parent = (sequences[name+"-native"] for name in ("slotearly", "slotlate", "spatial"))
    pooled = {name: sequence_contrast(own, value, budget) for name, value in (("Y", other), ("G", parent))}
    sorting = sequence_contrast(own, parent, budget, bank="sort")
    doubled = sum(row["complete"] for row in own["pairs"].values() if row["pattern"] == "doubled")
    counts = dict(doubled=doubled, sorting=own["banks"]["sort"]["exact_pairs"],
                  pooled=sum(row["complete"] for row in own["pairs"].values()))
    current_sort, old_sort = (value["banks"]["sort"]["replay"] for value in (own, parent))
    late_avoided = old_sort["late_digit_errors"]-current_sort["late_digit_errors"]
    early_added = current_sort["early_digit_errors"]-old_sort["early_digit_errors"]
    result = gate(dict(doubled=counts["doubled"] >= 28, sorting=counts["sorting"] >= 42,
        pooled=counts["pooled"] >= 89, pooled_nets=all(value["net"] >= 8 for value in pooled.values()),
        pooled_bounds=all(value["interval"][0] > 0 for value in pooled.values()),
        sorting_net=sorting["net"] >= 6, late_digits=late_avoided >= 8, earlier_digits=early_added <= 4),
        counts=counts, pooled=pooled, sorting=sorting, late_digit_errors_avoided=late_avoided,
        early_digit_errors_added=early_added)
    result["inherited_edr13_general_tests"] = {
        arm: sequence_decisions(arm, sequences, replay, results, budget) for arm in ("slotlate", "slotearly")}
    return result


def spatial(arm, operations, results, diagnostics, state, budget):
    own = operations[arm+"-native"]
    counts = own["totals"]["dev"]
    sizes = {str(size): sum(row["split"] == "dev" and row["size"] == size and row["full"]["token_j"]["8"]
                            for row in own["families"].values()) for size in (9, 13)}
    older = results[arm].heldout_routes["L/table/native"]["totals"]
    remote = results[arm].remote_switches["L/table/native"]["totals"]
    zero = family_contrast(own, diagnostics[arm]["operations"]["zero"], budget.resampling, J8)
    donor = diagnostics[arm]["donor"]
    return gate(dict(admitted=counts["admitted"] >= 122, distant_j8=counts["token_j"]["8"] >= 56,
        both_sizes=min(sizes.values()) >= 26, optimal_individuals=counts["individual_optimal"] >= 110,
        optimal_pairs=counts["optimal_pairs"] >= 50, older_j8=older["j8"] >= 55,
        remote_j2=remote["opening"] >= 32, own_zero_net=zero["net"] >= 32,
        sibling_donor_twos=donor["sibling"]["donor_following_net"] >= 64,
        neutral_losses=donor["neutral"]["lost_correct_recipient_twos"] <= 4,
        frozen_read_reconstruction=state[arm]["passed"]),
        distant=counts, sizes=sizes, older=older, remote=remote, zero_contrast=zero, donor=donor)


def near(own, roster):
    counts = own["totals"]["dev"]
    ids = [key for family in roster["families"] if family["split"] == "dev" for key in family["near"]]
    timely = sum(own["individuals"][key]["genuine_eos"] and len(own["individuals"][key]["token_ids"])
                 == own["individuals"][key]["reference_actions"]+1 for key in ids)
    if len(ids) != 128:
        raise ValueError("all 128 held-out nearer questions must retain their actual terminal support")
    return gate(dict(optimal_pairs=counts["near_optimal_pairs"] >= 48,
        every_horizon=min(value["optimal"] for value in counts["near_by_horizon"].values()) >= 10,
        correct_eos_length=timely >= 112), jointly_optimal=counts["near_optimal_pairs"],
        by_horizon=counts["near_by_horizon"], correct_eos_lengths=timely, supported_eos_lengths=128)


def directed(arm, graphs, results, diagnostics, state):
    own = graphs[arm+"-native"]
    previous = graphs["direct-native"]
    zero = diagnostics[arm]["graphs"]["zero"]
    internal = state[arm]["cases"]
    ordered = sum(all(internal[key]["directed_ordering"] for key in pair["members"])
                  for pair in own["pairs"].values())
    return gate(dict(internal_ordering=ordered >= 30, admitted=own["admitted"] >= 60,
        complete_pairs=own["solved_pairs"] >= 12, both_depths=min(own["by_depth"].values()) >= 4,
        net_f=own["solved_pairs"]-previous["solved_pairs"] >= 8,
        net_own_zero=own["solved_pairs"]-zero["solved_pairs"] >= 8,
        donor_following=diagnostics[arm]["donor"]["directed"]["donor_following_net"] >= 16,
        legacy_solve=results[arm].profiles["L/table/native"]["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 6),
        internal_ordered_pairs=ordered, text=own, previous_f=previous, own_zero=zero)


def protections(arm, results):
    inherited = retention(results, arm)
    other = "slotlate" if arm == "slotearly" else "slotearly"
    extra = {}
    for representation in ("raster", "table"):
        for mode in ("native", "causal"):
            key = f"L/{representation}/{mode}"
            extra[key] = {name: retention_against(results[arm].profiles[key], results[name].profiles[key])
                          for name in ("spatial", other)}
    requirements = dict(inherited=inherited["passed"],
        additional_language=all(value["language_passed"] for row in extra.values() for value in row.values()),
        additional_late_replay=all(value["late_passed"] for row in extra.values() for value in row.values()))
    return gate(requirements, inherited=inherited, same_mode_g_and_matched=extra)


def decisions(operations, sequences, replay, graphs, results, diagnostics, children, state, roster, budget):
    x, y = sequences["slotearly-native"], sequences["slotlate-native"]
    primary_result, reverse = primary(x, y, budget), primary(y, x, budget)
    mechanism_result = mechanism(x, y, replay, children, budget)
    breadth_result = breadth(sequences, replay, results, budget)
    arms = ("slotlate", "slotearly")
    spatial_results = {arm: spatial(arm, operations, results, diagnostics, state, budget) for arm in arms}
    near_results = {arm: near(operations[arm+"-native"], roster) for arm in arms}
    directed_results = {arm: directed(arm, graphs, results, diagnostics, state) for arm in arms}
    retained = {arm: protections(arm, results) for arm in arms}
    components = dict(primary=primary_result["passed"], mechanism=mechanism_result["passed"],
        breadth=breadth_result["passed"], spatial=all(value["passed"] for value in spatial_results.values()),
        near=all(value["passed"] for value in near_results.values()),
        directed=all(value["passed"] for value in directed_results.values()),
        protections=all(value["passed"] for value in retained.values()))
    parent_pool = sum(row["complete"] for row in sequences["spatial-native"]["pairs"].values())
    pools = [sum(row["complete"] for row in value["pairs"].values()) for value in (x, y)]
    trained_null_priority = (min(pools)-parent_pool >= 8 and abs(pools[0]-pools[1]) <= 3
                             and not primary_result["passed"] and not reverse["passed"])
    return dict(primary=primary_result, mirrored_adverse=reverse, mechanism=mechanism_result,
        breadth=breadth_result, spatial=spatial_results, near=near_results, directed=directed_results,
        protections=retained, component_requirements=components,
        provisional_combined_adoption=all(components.values()), trained_null_priority=trained_null_priority,
        scaling_authorized=False, architecture_attribution=False, independent_confirmation=False,
        interpretation="Matched placement at one continuation seed with repeated whole-family development tracking")
