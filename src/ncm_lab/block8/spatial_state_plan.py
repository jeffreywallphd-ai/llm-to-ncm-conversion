"""Finite two-arm contracts for the spatial-state use experiment."""

from .short_goal_plan import limits as predecessor_limits, scope_caps as predecessor_scope_caps
from .spatial_state_preparation import SCHEMA as SCHEMA
from .spatial_state_training import ARMS, SELECTED_BYTES


GIB, MIB = 1024**3, 1024**2
SEED = 20261229
PANELS = dict(legacy=1260, added=1266, graphs=192, sequences=864, operation=1344)
CONDITIONS = dict(intact=843, zero=843, crossover=767, sibling=128, neutral=64, directed=64)
EVALUATIONS = {f"eval_{arm}_{panel}":count for arm in ARMS for panel,count in PANELS.items()}
DIAGNOSTICS = {f"diagnostics_{arm}_{condition}":count for arm in ARMS for condition,count in CONDITIONS.items()}
JOBS = ("calibrate",
        *(job for arm in ARMS for job in ("gate_"+arm, "restore_"+arm, "retire_gate_"+arm)),
        *(job for arm in ARMS for job in ("train_"+arm, "reload_"+arm, "retire_train_"+arm)),
        *EVALUATIONS, *DIAGNOSTICS, "compare")
SCOPES = {job:next((arm for arm in ARMS if job.endswith("_"+arm)
                            or job.startswith(("eval_"+arm+"_", "diagnostics_"+arm+"_"))), "shared") for job in JOBS}
SCOPES.update(compare="comparison")
WRITES = dict(interpolation=260*GIB, spatial=260*GIB, shared=96*GIB, comparison=8*GIB)
INTAKE = dict(per_invocation=512*MIB, aggregate=48*GIB, max_invocations=96, ledger_bytes=131072)
STATE_COUNTERS = dict(
    state_processor_calls=(55000,210000), state_node_rounds=(550000000,2100000000),
    state_dense_incidence_terms=(40000000000,149000000000),
    state_location_scores=(36000000,135000000), state_coordinate_products=(72000000,270000000),
    state_projection_calls=(55000,206000), state_projection_products=(55000*21504,206000*21504),
    state_projection_gradient_calls=(12300,26000), state_projection_gradient_products=(12300*21504,26000*21504),
    state_observation_elements=(1000000000,10000000000), state_trace_values=(50000000,160000000))


def scope_caps():
    values = predecessor_scope_caps("direct")
    values.update(asset_read_bytes=(512*GIB, 8*1024*GIB), metadata_reads=(16*GIB, 192*GIB),
        metadata_files=(262144, 2000000), charged_steps=(100000, 400000),
        charged_source=(65000000, 150000000), charged_answer_canvas=(400000, 2400000),
        evaluation_passes=(1344, 10000), evaluation_calls=(90000, 285000),
        evaluation_source_positions=(65000000, 105000000), evaluation_answer_canvas=(400000, 1600000),
        evaluation_native_leases=(20000, 70000), evaluation_model_loads=(1, 16),
        sandbox_calls=(96, 160), fitting_model_loads=(1, 6), fit_model_loads=(1, 2),
        gate_model_loads=(1, 4), export_model_loads=(1, 2), export_shards=(2048, 8192),
        fit_native_calls=(10244, 12288), fit_anchor_calls=(10240, 12288),
        fit_backward_calls=(10240, 12288), fit_canvas_positions=(81952, 98304),
        fit_source_positions=(9000000, 9000000))
    values.update({key:(left,right//2) for key,(left,right) in STATE_COUNTERS.items()})
    return values


def limits():
    value = predecessor_limits()
    extra = {key:(item["per_attempt"],item["aggregate"]) for key,item in value["extra"].items()
             if not key.startswith(("direct_", "short_goal_", "causal_", "control_", "original_", "teacher_", "codec_", "target_"))}
    extra.update(asset_read_bytes=(512*GIB,20*1024*GIB), metadata_reads=(16*GIB,512*GIB),
        metadata_files=(262144,6000000), total_model_loads=(2,56),
        evaluation_passes=(1344,20000), evaluation_model_loads=(1,32),
        evaluation_calls=(90000,570000), evaluation_source_positions=(65000000,210000000),
        evaluation_answer_canvas=(400000,3200000), evaluation_native_leases=(20000,140000),
        sandbox_calls=(96,320), fitting_model_loads=(1,12), fit_model_loads=(1,4),
        gate_model_loads=(1,8), export_model_loads=(1,4), export_shards=(2048,16384),
        gate_updates=(3,20), gate_native_calls=(32,256), gate_anchor_calls=(24,192),
        gate_backward_calls=(24,192), gate_source_positions=(200000,1600000),
        gate_answer_canvas=(1024,8192), fit_native_calls=(10244,24576),
        fit_anchor_calls=(10240,24576), fit_backward_calls=(10240,24576),
        fit_canvas_positions=(81952,196608), fit_source_positions=(9000000,18000000),
        diagnostic_head_applications=(10240,26000), charged_steps=(100000,1000000),
        charged_source=(65000000,360000000), charged_answer_canvas=(400000,6000000),
        cache_admission_calls=(2,56), cache_advised_bytes=(96*GIB,5376*GIB),
        cache_advised_files=(4096,229376), cache_inventory_entries=(8192,458752),
        cache_metadata_bytes=(96*MIB,5376*MIB), cache_metadata_write_bytes=(8*MIB,448*MIB),
        solver_nodes=(200000000,800000000), bootstrap_draws=(400000000,1600000000),
        scalar_reductions=(4000000000,16000000000))
    extra.update(STATE_COUNTERS)
    extra.update(state_reconstructions=(6000,24000),state_reference_dense_terms=(5000000000,20000000000))
    extra.update(calibration_native_calls=(256,512),calibration_anchor_calls=(256,512),
        calibration_backward_calls=(192,384),calibration_head_applications=(256,512),
        calibration_source_positions=(2000000,4000000),calibration_answer_canvas=(12288,24576),
        training_original_forward_layers=(36*20480,36*52000),
        training_original_backward_replay_layers=(36*20480,36*52000),
        native_backward_original_layers=(36*10240,36*26000),
        native_backward_answer_row_layers=(217*10240,217*26000))
    per_model = scope_caps()
    for arm in ARMS:
        extra[arm+"_updates"] = (1280,1536)
        for key,cap in per_model.items():
            extra[arm+"_"+key] = cap
    value.update(per_attempt_calls=100000, per_model_calls=400000, aggregate_calls=1000000,
        per_attempt_source_positions=65000000, per_model_source_positions=150000000,
        aggregate_source_positions=360000000, per_attempt_answer_canvas=400000,
        per_model_answer_canvas=2400000, aggregate_answer_canvas=6000000,
        per_attempt_storage=27000000000, per_model_storage=80000000000, aggregate_storage=80000000000,
        per_attempt_writes=128*GIB, per_model_writes=260*GIB, aggregate_writes=640*GIB,
        max_worker_log_bytes=16*MIB,
        extra={key:dict(per_attempt=left,aggregate=right) for key,(left,right) in extra.items()})
    return value


def inventory(previous):
    if previous["total_parameters"] != 8250600480 or previous["joint_parameters"] != 814839840:
        raise ValueError("the exact original 8B common-start inventory is required")
    names = sorted([*previous["joint_names"], "spatial_state.projection"])
    if len(names) != len(set(names)) or len(names) != 252:
        raise ValueError("the exact selected native and projection tensor names are required")
    return dict(previous, total_parameters=8250603173, joint_parameters=814842528,
                joint_names=names, weights_bytes=16501211732, fp32_selected_parameters=2688,
                static_joint_bytes=16501211732+10*814842528+2*2688,
                raw_recovery_bytes=16501211732+8*814842528)


def selected_inventory():
    return dict.fromkeys(ARMS, SELECTED_BYTES)


def prepare(output, acceptance_ref, validation_ref, preparation_ref, fit_proof_ref, replay_proof_ref,
            serializer_ref, layout_ref):
    from pathlib import Path

    from ncm_lab.embedded.relation_input import routing
    from ncm_lab.embedded.spatial_state import SpatialState

    from . import panel_evaluation as panels
    from .interface_plan import fitting_numerics, parameter_inventory
    from .latent_weight_recovery import fingerprint_tree
    from .short_goal_io import read_index
    from .spatial_input_plan import bounded_input
    from .spatial_state_roster import census, intervention_rosters
    from .structured_eval.acceptance import validate
    from .structured_eval.runtime import Phase, canonical, checked, reference, source_identity, write

    output = Path(output).resolve()
    inputs = [acceptance_ref, validation_ref, preparation_ref, fit_proof_ref, replay_proof_ref, serializer_ref, layout_ref]
    caps = dict(read_bytes=16*GIB, write_bytes=256*MIB, retained_bytes=128*MIB, files=262144,
                check_operations=200000000)
    policy = dict(attempts=2, per_attempt=caps, aggregate={key:2*value for key,value in caps.items()},
                  wall_seconds=3600, stall_seconds=3600)
    with Phase(output, "spatial_state_plan_preparation", canonical(inputs), policy).open() as budget:
        source = source_identity()
        validate(checked(validation_ref,budget), source)
        acceptance, prepared, fitted, replayed = [checked(ref,budget)
                                                for ref in (acceptance_ref,preparation_ref,fit_proof_ref,replay_proof_ref)]
        if (prepared["acceptance"] != acceptance_ref or prepared["validation"] != validation_ref
                or prepared["source"] != source or prepared["fixture"] is not False
                or fitted["fixture"] is not False or replayed["fixture"] is not False
                or fitted["fresh_replay"] or not replayed["fresh_replay"]
                or fitted["source"] != source or replayed["source"] != source
                or fitted["training_certificate"] != replayed["training_certificate"]
                or fitted["training_certificate"]["sha256"] != prepared["training_certificate"]["sha256"]):
            raise ValueError("the qualified train-only preparation and fresh fixed-state replay are required")
        preparation_path = Path(preparation_ref["manifest"])
        if preparation_path.parents[1]!=output/"preparation-attempts":
            raise ValueError("the exact owned preparation attempt path is required")
        preparation_owner = checked(reference(output/"ledgers/state_training_preparation"/(preparation_path.parent.name+".json"),budget),budget)
        if preparation_owner["status"]!="completed" or preparation_owner["result"]!=preparation_ref:
            raise ValueError("only completed preparation can authorize the scientific state fit")
        fit_result, replay_result = checked(fitted["result"],budget), checked(replayed["result"],budget)
        if fitted["result"]["sha256"] != replayed["result"]["sha256"] or fit_result != replay_result:
            raise ValueError("both independent CPU state fits must reproduce identical complete results")
        registration_ref = prepared["isolated_fit"]["registration"]
        registration = checked(registration_ref,budget)
        if (registration["fixture"] is not False or registration["source"]!=source
                or registration["certificate"]!=prepared["isolated_fit"]["certificate"]
                or registration["source_root"]!=prepared["isolated_fit"]["source_root"]
                or registration["certificate"]["sha256"]!=prepared["training_certificate"]["sha256"]
                or fitted["registration"]!=registration_ref or replayed["registration"]!=registration_ref):
            raise ValueError("both scientific CPU fits require the exact prepared train-only namespace registration")
        fit_owner = Path(prepared["isolated_fit"]["output"])
        fit_receipts = [reference(path,budget) for path in sorted((fit_owner/"ledgers/state_fit").glob("attempt-*.json"))]
        closed = [checked(ref,budget) for ref in fit_receipts]
        if not 2<=len(closed)<=3:
            raise ValueError("the scientific CPU fit and fresh replay require their closed finite owners")
        from .spatial_state_preparation import FIT_CAPS,closed_fit_proofs,limits as fit_limits

        fitting_policy = checked(reference(fit_owner/"ledgers/state_fit/policy.json",budget),budget)
        if fitting_policy["limits"]!=fit_limits(FIT_CAPS,3) or fitting_policy["identity"]!=canonical(registration):
            raise ValueError("the exact finite fixed-dose CPU fitting policy is required")
        if closed_fit_proofs(fit_owner,budget)!={"fit":fit_proof_ref,"replay":replay_proof_ref}:
            raise ValueError("only the exact unique completed original and fresh replay owners can authorize text fitting")
        for index,owner in enumerate(closed):
            if owner["status"]=="running" and not any(value["status"]=="completed"
                    and fit_receipts[index] in value.get("interrupted_predecessors",[]) for value in closed[index+1:]):
                raise ValueError("an interrupted CPU fit lacks its subsequent exclusive-lock recovery witness")
        for proof_ref,proof in ((fit_proof_ref,fitted),(replay_proof_ref,replayed)):
            owners = [value for value in closed if value.get("result")==proof_ref and value["status"]=="completed"]
            if (len(owners)!=1 or owners[0]["used"]["state_transition_steps"]!=128
                    or owners[0]["used"]["state_address_steps"]!=512
                    or any(proof["actual_namespaces"][name]==registration["host_namespaces"][name]
                           for name in ("mnt","pid","net"))
                    or proof["forbidden_paths_absent"]!=registration["forbidden_paths"]
                    or proof["runtime"]["cuda_visible_devices"]!=""
                    or any(value!="1" for value in proof["runtime"]["thread_environment"].values())):
                raise ValueError("an actual fixed-dose CPU fit changed its closed owner or isolation evidence")
        predecessor = bounded_input(acceptance["predecessor"],budget)
        audit = bounded_input(acceptance["predecessor_audit"],budget)
        if (audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]
                or predecessor["corpus"] != prepared["corpus"]
                or predecessor["short_goal"]["draws"]["direct"] != prepared["draws"]):
            raise ValueError("the exact independently audited common-start and F stream are required")
        serializer, layout = bounded_input(serializer_ref,budget), bounded_input(layout_ref,budget)
        if (serializer["status"] != "passed" or serializer["source_export"] != predecessor["checkpoint"]
                or serializer["source_weights"] != layout["source_weights"]
                or any(source.get(name) != value for name,value in serializer["critical_source"].items())
                or layout["unmatched_wire_upper_bytes"] > 2100000000
                or layout["export_plus_hot_and_temp_upper_bytes"] > 12500000000
                or layout["two_hot_plus_overhead_upper_bytes"] > 17300000000
                or layout["first_arm_retained_upper_plus_outside_bytes"] > 4700000000):
            raise ValueError("the complete current serializer and exact low-peak storage layout must qualify")
        original_inventory = parameter_inventory(predecessor["checkpoint"],budget)
        if original_inventory != predecessor["inventory"]:
            raise ValueError("the complete original P parameter inventory differs")
        modules = {arm:SpatialState(fit_result["coefficients_fp32"],read=arm) for arm in ARMS}
        models = {arm:module.specification() for arm,module in modules.items()}
        initial = {arm:fingerprint_tree({"spatial_state."+name:value for name,value in module.named_parameters()},
                                        budget.check) for arm,module in modules.items()}
        if initial[ARMS[0]] != initial[ARMS[1]]:
            raise ValueError("both read roles require identical frozen coefficients and zero projection bytes")
        rosters = {name:bounded_input(ref,budget)["cases"]
                   for name,ref in predecessor["short_goal"]["rosters"].items()}
        families = read_index(predecessor["short_goal"]["families"],"families",budget)["records"]
        records = {row["id"]:row for row in read_index(prepared["corpus"],budget=budget)["records"]}
        first = {"graph":[],"maze":[]}
        seen = {"graph":set(),"maze":set()}
        for batch in bounded_input(prepared["draws"],budget):
            for draw in batch:
                route = routing(records[draw["id"]]["prompt_ids"])
                if route is not None:
                    kind = route[0]
                    if len(first[kind])<4 and draw["id"] not in seen[kind]:
                        first[kind].append(draw)
                        seen[kind].add(draw["id"])
        calibration = [predecessor["short_goal"]["mixed_gate"],predecessor["short_goal"]["stress_gate"],
                       predecessor["short_goal"]["operation_gate"]["direct"],first["graph"]+first["maze"]]
        if any(len(batch)!=8 for batch in calibration) or any(len(values)!=4 for values in first.values()):
            raise ValueError("all 32 archived and first-occurrence public calibration views are required")
        interventions = intervention_rosters(rosters,families)
        counts = census(rosters,interventions)
        intervention_refs = {condition:write(output/"intervention-rosters"/(condition+".json"),
            dict(schema="block8_spatial_state_interventions_v1",condition=condition,requests=requests,
                 source_rosters=predecessor["short_goal"]["rosters"],data_fixed_before_text_fits=True),budget=budget)
            for condition,requests in interventions.items()}
        spec = dict(predecessor=acceptance["predecessor"],predecessor_audit=acceptance["predecessor_audit"],
            preparation=preparation_ref,state_fit=fitted["result"],state_fit_proof=fit_proof_ref,
            state_replay_proof=replay_proof_ref,state_fit_receipts=fit_receipts,
            targets=prepared["targets"],models=models,
            initialized_parameters=initial[ARMS[0]],rosters=predecessor["short_goal"]["rosters"],
            calibration_batches=calibration,
            interventions=intervention_refs,census=counts,bootstrap_seed=SEED,bootstrap_draws=5000,
            original_qwen_reused=1642,original_qwen_fresh=0,current_control_reuses=35674,
            historical_context_reuses=12660,ordinary_fresh_passes=9852,diagnostic_fresh_passes=5418,
            storage=dict(policy="conditional_streaming_closed_shards",serializer_qualification=serializer_ref,
                layout=layout_ref,max_export_new_bytes=2100000000,incremental_limit=22000000000,
                outside_allowance=1000000000,free_floor=30000000000,admission_free_bytes=53000000000,
                hot_peak_limit=17300000000,export_peak_limit=12500000000,pre_second_fit_growth_limit=4700000000),
            closed_cache_exports=[*predecessor["short_goal"]["closed_cache_exports"]])
        previous_root = Path(acceptance["predecessor"]["manifest"]).parent
        from .concentration_plan import owned

        for arm in ("direct","short_goal","causal"):
            fitted_prior = owned(acceptance["predecessor"],predecessor,"train_"+arm,
                                 reference(previous_root/("results-train_"+arm+".json"),budget),budget)
            spec["closed_cache_exports"].append(fitted_prior["export"])
        if len(spec["closed_cache_exports"]) != 8:
            raise ValueError("all eight registered closed predecessor exports are required")
        legacy = dict(predecessor["short_goal"],draws=dict.fromkeys(ARMS,prepared["draws"]),
            draw_audit=dict.fromkeys(ARMS,predecessor["short_goal"]["draw_audit"]["direct"]),
            operation_gate=dict.fromkeys(ARMS,predecessor["short_goal"]["operation_gate"]["direct"]),
            fixed_roles=dict(interpolation="I",spatial="G"),reservations=counts["both_arms"],
            original_qwen_reused=1642,original_qwen_fresh=0,bootstrap_seed=SEED)
        excluded = {"identity","inputs_identity","schema","initial_executor","acceptance","decision","proposal",
                    "short_goal","inventory","selected_recovery_bytes","selected_recovery_bytes_by_arm"}
        plan = {key:value for key,value in predecessor.items() if key not in excluded}
        budget.charge(read_bytes=16*MIB,write_bytes=16*MIB,retained_bytes=9*MIB,files=1536)
        executor = panels.snapshot(output)
        plan.update(schema=SCHEMA,inputs_identity=canonical(inputs),acceptance=acceptance_ref,
            decision=acceptance["accepted_decision"],proposal=acceptance["proposal"],
            spatial_state=spec,short_goal=legacy,corpus=prepared["corpus"],draws=prepared["draws"],
            draw_audit=predecessor["short_goal"]["draw_audit"]["direct"],inventory=inventory(original_inventory),
            selected_recovery_bytes=SELECTED_BYTES,selected_recovery_bytes_by_arm=selected_inventory(),
            initial_executor=executor,limits=limits(),fitting_numerics=fitting_numerics(),
            admission_free_bytes=53000000000,reserve_free_bytes=30000000000,
            write_scopes=SCOPES,scope_write_limits=WRITES,metadata_admission=INTAKE,
            metadata_recovery_reserve=12,remaining_worker_attempts=2,
            seed=20261220,clock_policy="four-hour durable progress inactivity")
        from .spatial_state_qualification import owner_joins, qualify

        qualification = qualify(plan,budget)
        plan["work_qualification"] = write(output/"normal-entry-work-qualification.json",qualification,budget=budget)
        previous_report = checked(audit["report"],budget)
        joins = owner_joins(rosters,interventions,previous_report["actual_profile_rows"],budget)
        plan["owner_join_qualification"] = write(output/"owner-join-qualification.json",joins,budget=budget)
        plan["identity"] = canonical(plan)
        result = write(output/"plan.json",plan,budget=budget)
        budget.record.update(result=result,scientific_model_calls=0,optimizer_updates=0)
        budget.durable()
    return result
