"""Frozen spatial-state use, execution, transfer and retention decision rules."""

from .separation_comparison import retention_against
from .separation_statistics import sequence_contrast
from .short_goal_decisions import sequence_requirements
from .short_goal_statistics import acquisition, family_contrast


J8 = ("full","token_j","8")


def gate(requirements, **observed):
    if not requirements or any(type(value) is not bool for value in requirements.values()):
        raise ValueError("every prospective decision needs explicit Boolean conjuncts")
    return dict(passed=all(requirements.values()),requirements=requirements,**observed)


def primary(own, other, control, bootstrap):
    effect = family_contrast(own,other,bootstrap,J8)
    previous = family_contrast(own,control,bootstrap,J8)
    marginals = {name+str(value):family_contrast(own,other,bootstrap,J8,**{name:value})
        for name,values in (("size",(9,13)),("distance",(10,12))) for value in values}
    away = family_contrast(own,other,bootstrap,J8,non_toward=True)
    requirements = dict(j8=effect["left"]>=16,net_matched=effect["net"]>=12,
        net_f=previous["net"]>=12,positive_lower=effect["interval"][0]>0,
        positive_sizes_and_distances=all(value["net"]>0 for value in marginals.values()),
        non_toward=away["left"]>=6,non_toward_net=away["net"]>=4,
        own_admission=own["totals"]["dev"]["admitted"]>=122,
        matched_admission=other["totals"]["dev"]["admitted"]>=122)
    return gate(requirements,matched=effect,against_f=previous,marginals=marginals,non_toward=away)


def execution(own, other, control, bootstrap):
    counts = own["totals"]["dev"]
    effect = family_contrast(own,other,bootstrap)
    previous = family_contrast(own,control,bootstrap)
    away = family_contrast(own,other,bootstrap,non_toward=True)
    families = [row for row in own["families"].values() if row["split"]=="dev"]
    individuals = [own["individuals"][key] for row in families for key in row["full_ids"]]
    drops = sum(bool(row["first_correct_then_second_wrong"]) for row in individuals)
    optimal = {name:counts["individual_optimal"]-value["totals"]["dev"]["individual_optimal"]
               for name,value in (("matched",other),("f",control))}
    neutral = counts["neutral"]
    requirements = dict(j2=counts["j"]["2"]>=32,j2_net_matched=effect["net"]>=12,
        j2_net_f=previous["net"]>=12,individual_twos=counts["individual_twos"]>=96,
        non_toward_j2=away["left"]>=12,non_toward_j2_net=away["net"]>=6,
        firsts_lost=drops<=5,optimal_individuals=counts["individual_optimal"]>=24,
        optimal_individual_nets=min(optimal.values())>=12,optimal_pairs=counts["optimal_pairs"]>=6,
        non_toward_optimal=sum(row["non_toward"] and row["full"]["optimal"] for row in families)>=2,
        optimal_sizes_and_distances=all(any(row[name]==value and row["full"]["optimal"] for row in families)
            for name,values in (("size",(9,13)),("distance",(10,12))) for value in values),
        neutral_admission=neutral["admitted"]>=60,neutral_firsts=neutral["unstable_firsts"]<=6,
        neutral_twos=neutral["lost_correct_twos"]<=4,neutral_triples=neutral["triple"]["8"]>=12)
    return gate(requirements,j2_matched=effect,j2_f=previous,non_toward=away,
                correct_firsts_lost=drops,optimal_individual_nets=optimal,neutral=neutral)


def older_transfer(results, arm, bootstrap):
    own = results[arm]
    route = own.heldout_routes["L/table/native"]
    local = own.local_binding["L/table/native"]
    remote = own.remote_switches["L/table/native"]
    contrasts = {}
    for name in ("interpolation","direct"):
        other = results[name].heldout_routes["L/table/native"]
        selected = route["pairs"]
        contrasts[name] = {str(pivot):bootstrap.paired(
            {key:row["j8"] for key,row in selected.items() if pivot is None or row["pivot"]==pivot},
            {key:other["pairs"][key]["j8"] for key,row in selected.items() if pivot is None or row["pivot"]==pivot},
            {key:(row["size"],row["distance"],row["pivot"],row["detour"]) for key,row in selected.items()
             if pivot is None or row["pivot"]==pivot}) for pivot in (None,0,4)}
    remote_nets = {name:remote["totals"]["opening"]-results[name].remote_switches["L/table/native"]["totals"]["opening"]
                   for name in ("interpolation","direct")}
    requirements = dict(admissions=route["totals"]["admitted_queries"]>=122,
        forks=sum(row["correct_first"]==2 for row in route["pairs"].values() if row["pivot"]==0)>=13,
        firsts=local["correct_first"]>=94,twos=route["totals"]["exact_queries"]["2"]>=88,
        firsts_lost=local["dropped_firsts"]<=5,j8=route["totals"]["j8"]>=8,
        j8_nets=all(value["None"]["net"]>=6 for value in contrasts.values()),
        pivot_nets=all(value[str(pivot)]["net"]>0 for value in contrasts.values() for pivot in (0,4)),
        detour_j8=sum(row["detour"] and row["j8"] for row in route["pairs"].values())>=3,
        individual_solves=route["totals"]["solved_queries"]>=9,solved_pairs=route["totals"]["solved"]>=2,
        remote_admissions=remote["totals"]["admitted"]>=74,remote_twos=remote["totals"]["opening"]>=9,
        remote_nets=min(remote_nets.values())>=4,remote_away=remote["totals"]["away_openings"]>=3)
    return gate(requirements,route=route["totals"],local=local,remote=remote["totals"],
                j8_contrasts=contrasts,remote_nets=remote_nets)


def sequence_decisions(arm, sequences, replay, results, budget):
    inherited = sequence_requirements(arm,sequences,replay,results,budget)
    own,previous = sequences[arm+"-native"],sequences["direct-native"]
    independent = sequence_contrast(own,previous,budget,bank="move",pattern="independent")
    pooled = sequence_contrast(own,previous,budget)
    sorting = sequence_contrast(own,previous,budget,bank="sort")
    current,old = own["banks"]["sort"]["replay"],previous["banks"]["sort"]["replay"]
    requirements = dict(independent_net=independent["net"]>=6,independent_bound=independent["interval"][0]>0,
        pooled_net=pooled["net"]>=8,pooled_bound=pooled["interval"][0]>0,sorting_net=sorting["net"]>=6,
        late_absolute=old["late_digit_errors"]-current["late_digit_errors"]>=8,
        late_relative=current["late_digit_errors"]<=.75*old["late_digit_errors"],
        early_nonregression=current["early_digit_errors"]<=old["early_digit_errors"]+4)
    return dict(inherited=inherited,against_f=gate(requirements,independent=independent,pooled=pooled,sorting=sorting),
        general_within_block_passed=inherited["within_block_passed"] and all(requirements.values()))


def retention(results, arm):
    own = results[arm]
    comparisons,floors,structured,advancement = {},{},{},{}
    for representation in ("raster","table"):
        for mode in ("native","causal"):
            cell = f"L/{representation}/{mode}"
            current = own.profiles[cell]
            previous = {name:results[name].profiles[cell]
                        for name in ("D","S","T","E","prior_L","direct","short_goal")}
            previous["P"] = own.profiles[f"P/{representation}/{mode}"]
            if arm=="spatial":
                previous["interpolation"] = results["interpolation"].profiles[cell]
            checks = {name:retention_against(current,value) for name,value in previous.items()}
            comparisons[cell] = checks
            arithmetic = current["arithmetic"]["correct"]
            floors[cell] = gate(dict(historical=bool(own.retention[cell]),
                language=all(value["language_passed"] for value in checks.values()),
                late_replay=all(value["late_passed"] for value in checks.values()),
                old_sorting=current["language"]["sorting"][0]>=13,
                arithmetic=arithmetic>=(5 if mode=="native" else 7),
                within_one_p=arithmetic>=previous["P"]["arithmetic"]["correct"]-1,
                within_one_exposure=arithmetic>=own.profiles["exposure-"+mode]["arithmetic"]["correct"]-1))
            puzzle = current["structured"]
            requirements = {suite+"/"+role:puzzle[suite][role]["root_counts"]["admitted"]>=(3 if suite=="conceptarc" else 6)
                            for suite in ("sudoku","graph","maze","conceptarc") for role in ("copy","solve")}
            requirements.update(graph=puzzle["graph"]["solve"]["root_counts"]["complete"]>=4,
                exposed_sudoku=puzzle["sudoku"]["fit_solve"]["root_counts"]["complete"]>=3,
                sudoku_copies=puzzle["sudoku"]["copy"]["root_counts"]["exact"]>=3)
            diagnostic = current["diagnostics"]
            requirements.update(free_sudoku=diagnostic["sudoku_free"]["solve"][0]>=118,
                maze_admission=sum(row["admitted"] for row in diagnostic["maze_development"].values())==8,
                maze_progress=diagnostic["maze_p8"]>=44)
            if mode=="native":
                requirements["correct_history_sudoku"] = diagnostic["oracle"]["sudoku_solve"]["values_correct"]>=232
            structured[cell] = gate(requirements)
            advancement[cell] = {}
            for name in ("P","direct"):
                nets = {suite:puzzle[suite]["solve"]["root_counts"]["complete"]
                        -previous[name]["structured"][suite]["solve"]["root_counts"]["complete"]
                        for suite in ("sudoku","graph","maze","conceptarc")}
                macro = sum(value/(4 if suite=="conceptarc" else 8) for suite,value in nets.items())/4
                advancement[cell][name] = gate(dict(macro=macro>=.125,two_suites=sum(value>0 for value in nets.values())>=2,
                    non_graph=sum(value for suite,value in nets.items() if suite!="graph")>=2,graph=nets["graph"]>=0),
                    nets=nets,unweighted_macro_change=macro)
    return dict(passed=all(row["passed"] for row in floors.values()) and all(row["passed"] for row in structured.values()),
        language=floors,comparisons=comparisons,structured_protection=structured,structured_advancement=advancement,
        tiny_denominators=True)


def decisions(operations, sequences, replay, results, diagnostics, state, budget):
    g,i,f = (operations[arm+"-native"] for arm in ("spatial","interpolation","direct"))
    primary_result = primary(g,i,f,budget.resampling)
    reverse = primary(i,g,f,budget.resampling)
    execute = execution(g,i,f,budget.resampling)
    acquisition_result = {arm:acquisition(operations[arm+"-native"]) for arm in ("interpolation","spatial")}
    sequences_result = {arm:sequence_decisions(arm,sequences,replay,results,budget) for arm in ("interpolation","spatial")}
    relative = {name:{bank:sequences["spatial-native"]["banks"][bank]["exact_pairs"]
        >=sequences[name+"-native"]["banks"][bank]["exact_pairs"]-2 for bank in ("sort","move")}
        for name in ("direct","interpolation")}
    for name,value in relative.items():
        value["pooled"] = sum(sequences["spatial-native"]["banks"][bank]["exact_pairs"] for bank in ("sort","move")) \
            >=sum(sequences[name+"-native"]["banks"][bank]["exact_pairs"] for bank in ("sort","move"))-3
    retained = {arm:retention(results,arm) for arm in ("interpolation","spatial")}
    transfer = older_transfer(results,"spatial",budget.resampling)
    contrasts = {condition:family_contrast(g,diagnostics["spatial"]["operations"][condition],budget.resampling,J8)
                 for condition in ("zero","crossover")}
    switched_i = diagnostics["interpolation"]["operations"]["crossover"]
    crossover = family_contrast(switched_i,i,budget.resampling,J8)
    full_net = primary_result["matched"]["net"]
    fixed_read = full_net>0 and crossover["net"]>=.8*full_net \
        and g["totals"]["dev"]["token_j"]["8"]-switched_i["totals"]["dev"]["token_j"]["8"]<4
    donor = diagnostics["spatial"]["donor"]
    causal = gate(dict(zero_net=contrasts["zero"]["net"]>=8,zero_bound=contrasts["zero"]["interval"][0]>0,
        crossover_net=contrasts["crossover"]["net"]>=8,crossover_bound=contrasts["crossover"]["interval"][0]>0,
        donor_following=donor["sibling"]["donor_following_net"]>=32,
        both_directions=all(value>0 for value in donor["sibling"]["orientation_nets"].values()),
        neutral_twos=donor["neutral"]["lost_correct_recipient_twos"]<=4,
        lost_recipient_families=donor["sibling"]["lost_recipient_j2_families"]>=12),
        contrasts=contrasts,i_to_g=crossover,fixed_read_compatible=fixed_read,donor=donor)
    graph = {}
    for arm in ("interpolation","spatial"):
        own = results[arm].directed_switches[arm+"-native"] if arm+"-native" in results[arm].directed_switches \
            else results[arm].directed_switches["learned_relations-native"]
        zero = diagnostics[arm]["graphs"]["zero"]
        previous = results["direct"].directed_switches["learned_relations-native"]
        internal = state[arm]["cases"]
        ordered = sum(all(internal[key]["directed_ordering"] for key in pair["members"]) for pair in own["pairs"].values())
        graph[arm] = gate(dict(admitted=own["admitted"]>=60,complete_pairs=own["solved_pairs"]>=12,
            both_depths=min(own["by_depth"].values())>=4,net_f=own["solved_pairs"]-previous["solved_pairs"]>=8,
            net_zero=own["solved_pairs"]-zero["solved_pairs"]>=8,
            legacy_solve=results[arm].profiles["L/table/native"]["structured"]["graph"]["solve"]["root_counts"]["complete"]>=6,
            donor_choice_net=diagnostics[arm]["donor"]["directed"]["donor_following_net"]>=16,
            internal_ordering=ordered>=30),internal_ordered_pairs=ordered,
            shared_read_package=True,architecture_attribution=False)
    components = dict(primary=primary_result["passed"],state_transfer=state["spatial"]["passed"],
        text_acquisition=acquisition_result["spatial"]["passed"],execution=execute["passed"],causal_use=causal["passed"],
        older_transfer=transfer["passed"],directed=graph["spatial"]["passed"],
        sequence_protection=all(value["inherited"]["protection_passed"] for value in sequences_result.values())
            and all(all(value.values()) for value in relative.values()),
        retained=all(value["passed"] for value in retained.values()))
    return dict(primary=primary_result,reverse_primary=reverse,execution=execute,acquisition=acquisition_result,
        causal_use=causal,older_transfer=transfer,directed=graph,sequences=sequences_result,
        g_sequence_nonregression=relative,retention=retained,component_requirements=components,
        provisional_spatial_state_component=all(components.values()),scaling_authorized=False,
        independent_confirmation=False,architecture_attribution=False,
        interpretation="Engineered learned-state and text-use assay with repeated one-seed tracking panels")
