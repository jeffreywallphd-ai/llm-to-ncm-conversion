"""Finite matched-depth contracts for eight persistent physical answer slots."""

from .spatial_state_plan import INTAKE as INTAKE, PANELS as PANELS
from .spatial_state_plan import limits as previous_limits, scope_caps as previous_scope_caps
from .slot_query_training import ARMS as ARMS, SELECTED_BYTES, SELECTED_PARAMETERS


SCHEMA = "block8_slot_query_study_v1"
GIB, MIB = 1024**3, 1024**2
EVALUATIONS = {f"eval_{arm}_{panel}": count for arm in ARMS for panel, count in PANELS.items()}
SPATIAL_CONDITIONS = dict(intact=843, zero=843, sibling=128, neutral=64, directed=64)
CHILD_CONDITIONS = dict(intact=1536, sham=1536, zero=1536, reverse=1536,
                        crossover=1536, folded=1536, freezero=256)
DIAGNOSTICS = {f"diagnostics_{arm}_{condition}": count
               for arm in ARMS for condition, count in SPATIAL_CONDITIONS.items()}
CHILDREN = {f"children_{arm}_{condition}": count
            for arm in ARMS for condition, count in CHILD_CONDITIONS.items()}
JOBS = ("calibrate",
        *(job for arm in ARMS for job in ("gate_"+arm, "restore_"+arm, "retire_gate_"+arm)),
        *(job for arm in ARMS for job in ("train_"+arm, "reload_"+arm, "retire_train_"+arm)),
        *EVALUATIONS, *DIAGNOSTICS, *CHILDREN, "compare")
SCOPES = {job: next((arm for arm in ARMS if job.endswith("_"+arm)
           or job.startswith(("eval_"+arm+"_", "diagnostics_"+arm+"_", "children_"+arm+"_"))), "shared")
          for job in JOBS}
SCOPES["compare"] = "comparison"
WRITES = dict(slotlate=260*GIB, slotearly=260*GIB, shared=96*GIB, comparison=8*GIB)
SLOT_COUNTERS = dict(slot_attention_mask_elements=(2500000000000, 10000000000000),
                     slot_geometry_elements=(200000000000, 2000000000000),
                     slot_port_calls=(96000, 400000), slot_port_gradient_calls=(24576, 60000))
STATE_COUNTERS = dict(state_processor_calls=(55000, 240000),
    state_node_rounds=(550000000, 2400000000),
    state_dense_incidence_terms=(40000000000, 168000000000),
    state_location_scores=(36000000, 160000000), state_coordinate_products=(72000000, 320000000),
    state_projection_calls=(48000, 200000), state_projection_products=(48000*21504, 200000*21504),
    state_projection_gradient_calls=(12300, 30000), state_projection_gradient_products=(12300*21504, 30000*21504),
    state_observation_elements=(2000000000, 20000000000), state_trace_values=(100000000, 320000000))


def scope_caps():
    values = previous_scope_caps()
    values.update(evaluation_passes=(2000, 20000), evaluation_model_loads=(1, 32),
        evaluation_native_leases=(48000, 100000), diagnostic_head_applications=(12300, 30000))
    values.update({key: (left, right//2) for key, (left, right) in STATE_COUNTERS.items()})
    values.update({key: (left, right//2) for key, (left, right) in SLOT_COUNTERS.items()})
    return values


def limits():
    value = previous_limits()
    extra = {key: (cap["per_attempt"], cap["aggregate"]) for key, cap in value["extra"].items()
             if not key.startswith(("interpolation_", "spatial_"))}
    extra.update(total_model_loads=(2, 68), asset_read_bytes=(512*GIB, 24*1024*GIB),
        evaluation_passes=(2000, 40000), evaluation_model_loads=(1, 48),
        evaluation_calls=(100000, 650000), evaluation_source_positions=(65000000, 250000000),
        evaluation_answer_canvas=(400000, 4000000), evaluation_native_leases=(48000, 200000),
        calibration_native_calls=(512, 1024), calibration_anchor_calls=(256, 512),
        calibration_backward_calls=(256, 512), calibration_head_applications=(512, 1024),
        diagnostic_head_applications=(12300, 60000),
        cache_admission_calls=(2, 68), cache_advised_bytes=(96*GIB, 6528*GIB),
        cache_advised_files=(4096, 278528), cache_inventory_entries=(8192, 557056),
        cache_metadata_bytes=(96*MIB, 6528*MIB), cache_metadata_write_bytes=(8*MIB, 544*MIB),
        native_canvases=(48000, 200000), native_original_layers=(36*48000, 36*200000),
        native_answer_row_layers=(288*48000, 288*200000),
        native_backward_original_layers=(36*12300, 36*30000),
        native_backward_answer_row_layers=(288*12300, 288*30000),
        native_compact_cells=(184*48000, 184*200000), native_hierarchy_updates=(32*48000, 32*200000),
        native_dense_attention_cells=(48000*36*4096**2, 200000*36*4096**2),
        geometry_canvases=(256, 704), geometry_original_layers=(36*256, 36*704),
        geometry_refinements=(32*256, 32*704),
        geometry_mask_cells=(160*36*4096**2, 704*36*4096**2))
    extra.update(STATE_COUNTERS)
    extra.update(SLOT_COUNTERS)
    for arm in ARMS:
        extra[arm+"_updates"] = (1280, 1536)
        extra.update({arm+"_"+key: cap for key, cap in scope_caps().items()})
    value.update(extra={key: dict(per_attempt=left, aggregate=right) for key, (left, right) in extra.items()})
    return value


def inventory(previous):
    if previous["total_parameters"] != 8250603173 or previous["joint_parameters"] != 814842528:
        raise ValueError("the complete audited G parameter inventory is required")
    from .slot_query_training import LAYERS

    projections = {f"backbone.model.layers.{layer}.self_attn.{kind}_proj.weight"
                   for layer in LAYERS for kind in ("q", "v")}
    names = sorted([name for name in previous["joint_names"]
                    if not name.startswith("backbone.") or name in projections]+["slot_queries.offsets"])
    if len(names) != 205 or not projections <= set(names):
        raise ValueError("the exact twelve-layer Q/V and native selected tensor census differs")
    return dict(previous, joint_names=names, causal_names=sorted(projections),
        causal_parameters=251658240, joint_parameters=SELECTED_PARAMETERS, fp32_selected_parameters=19072,
        total_parameters=8250619557, weights_bytes=16501277268,
        static_joint_bytes=16501277268+SELECTED_BYTES, raw_recovery_bytes=16501277268+8*SELECTED_PARAMETERS)


def selected_inventory():
    return dict.fromkeys(ARMS, SELECTED_BYTES)


def prepare(output, acceptance_ref, validation_ref, preparation_ref, serializer_ref, layout_ref):
    from pathlib import Path

    from ncm_lab.embedded.slot_queries import SlotQueries, specification

    from . import panel_evaluation as panels
    from .interface_plan import fitting_numerics, parameter_inventory
    from .latent_weight_recovery import fingerprint_tree
    from .slot_query_qualification import owner_joins, qualify
    from .slot_query_preparation import preparation_phase
    from .spatial_input_plan import bounded_input
    from .spatial_state_plan import inventory as previous_inventory
    from .structured_eval.acceptance import validate
    from .structured_eval.profiles import RealTokenizer
    from .structured_eval.runtime import canonical, checked, source_identity, write

    output = Path(output).resolve()
    inputs = [acceptance_ref, validation_ref, preparation_ref, serializer_ref, layout_ref]
    caps = dict(read_bytes=16*GIB, write_bytes=512*MIB, retained_bytes=256*MIB, files=262144,
                check_operations=200000000)
    policy = dict(attempts=2, per_attempt=caps, aggregate={key: 2*value for key, value in caps.items()},
                  wall_seconds=3600, stall_seconds=3600)
    with preparation_phase(output, "slot_plan_preparation", canonical(inputs), policy) as budget:
        attempt_output = output/"plan-preparation-attempts"/budget.root.name/budget.path.stem
        source = source_identity()
        validate(checked(validation_ref, budget), source)
        acceptance, prepared = (bounded_input(ref, budget) for ref in (acceptance_ref, preparation_ref))
        if (prepared["acceptance"] != acceptance_ref or prepared["validation"] != validation_ref
                or prepared["source"] != source or prepared["fixture"] is not False
                or prepared["model_calls"] != 0 or prepared["state_fit_updates"] != 0):
            raise ValueError("the complete qualified CPU preparation requires its exact accepted source")
        previous = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        if audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]:
            raise ValueError("the complete independently audited R8 scientific parent is required")
        checkpoint = audit["exports"]["spatial"]["export"]
        parent = bounded_input(checkpoint, budget)
        original = parameter_inventory(checkpoint, budget)
        if (previous_inventory(original) != previous["inventory"]
                or parent["metadata"]["spatial_state"] != previous["spatial_state"]["models"]["spatial"]
                or parent["selected_step"] != 1280):
            raise ValueError("the complete common-start G export differs from its audited inventory")
        serializer, layout = (bounded_input(ref, budget) for ref in (serializer_ref, layout_ref))
        if (serializer["status"] != "passed" or serializer["source_export"] != checkpoint
                or serializer["source_weights"] != parent["weights"] or layout["source_export"] != checkpoint
                or any(source.get(name) != digest for name, digest in serializer["critical_source"].items())
                or layout["unmatched_wire_upper_bytes"] > 2100000000
                or layout["selected_hot_raw_bytes"] != SELECTED_BYTES):
            raise ValueError("the actual closed G serializer and selected-shard layout must qualify")
        tokenizer = RealTokenizer(dict(asset_root=previous["asset_root"], settings=previous["inputs"]["settings"]))
        if tokenizer.identity() != previous["tokenizer"]:
            raise ValueError("the pinned deployment tokenizer differs from every cached context and label")
        alphabet = sorted(set([*tokenizer.eos_ids,
            *tokenizer.inner.encode("0123456789,N,E,S,W", add_special_tokens=False),
            *(tokenizer.inner.encode(letter, add_special_tokens=False)[0] for letter in "NESW")]))
        modules = {arm: SlotQueries(specification(arm.removeprefix("slot"))) for arm in ARMS}
        models = {arm: module.specification() for arm, module in modules.items()}
        initialized = {arm: fingerprint_tree({"slot_queries."+name: value for name, value in module.named_parameters()}, budget.check)
                       for arm, module in modules.items()}
        if initialized[ARMS[0]] != initialized[ARMS[1]]:
            raise ValueError("the two placements require identical zero FP32 child matrices")
        draws = bounded_input(prepared["draws"], budget)
        requested = (("near8_eos", 2), ("prefix2", 1), ("prefix4", 1), ("prefix6", 1), ("directed_aug", 2), ("prefix8", 1))
        operation_gate = []
        for code, count in requested:
            selected = [draw for batch in draws for draw in batch if draw.get("operation", {}).get("code") == code][:count]
            if len(selected) != count:
                raise ValueError("the complete new-EOS and directed continuation-proof batch is required")
            operation_gate.extend(selected)
        if len(operation_gate) != 8:
            raise ValueError("one complete eight-view operation proof is required")
        storage = dict(policy="conditional_streaming_closed_shards", serializer_qualification=serializer_ref,
            layout=layout_ref, max_export_new_bytes=2100000000, incremental_limit=17500000000,
            outside_allowance=1000000000, free_floor=20000000000, admission_free_bytes=37500000000,
            physical_reservations=dict(two_hot=6450000000, two_exports=4200000000,
                one_failed_hot=3250000000, temporary=100000000, inside_metadata=2500000000, outside_growth=1000000000))
        state = {key: value for key, value in previous["spatial_state"].items()
                 if key not in ("models", "initialized_parameters", "census", "storage", "interventions", "predecessor", "predecessor_audit")}
        state.update(predecessor=acceptance["predecessor"], predecessor_audit=acceptance["predecessor_audit"],
            targets=prepared["targets"], models=dict.fromkeys(ARMS, parent["metadata"]["spatial_state"]),
            projection_initialization="Inherited learned G projection at step 1280", storage=storage,
            interventions={key: previous["spatial_state"]["interventions"][key] for key in SPATIAL_CONDITIONS},
            calibration_batches=[*previous["spatial_state"]["calibration_batches"], operation_gate],
            census=dict(spatial_passes_per_arm=1942, spatial_total_passes=3884, donor_calls_per_arm=1088),
            original_qwen_reused=1642, original_qwen_fresh=0, current_control_reuses=45526,
            historical_context_reuses=12660, ordinary_fresh_passes=9852, diagnostic_fresh_passes=3884,
            closed_cache_exports=[*previous["spatial_state"]["closed_cache_exports"],
                                  *[audit["exports"][arm]["export"] for arm in ("interpolation", "spatial")]])
        if len(state["closed_cache_exports"]) != 10:
            raise ValueError("the ten unchanged independently audited cache sources are required")
        census_ref = write(attempt_output/"practice-census.json", dict(native_source=2628863, causal_source=2599927,
            labels=63224, terminals=4800, views=10240, source=preparation_ref), budget=budget)
        legacy = dict(previous["short_goal"], draws=dict.fromkeys(ARMS, prepared["draws"]),
            draw_audit=dict.fromkeys(ARMS, prepared["draw_audit"]), census=census_ref,
            operation_gate=dict.fromkeys(ARMS, operation_gate), fixed_roles=dict(slotlate="Y", slotearly="X"),
            bootstrap_seed=20261231, original_qwen_reused=1642, original_qwen_fresh=0,
            calibration_views=40, exact_current_control_reuses=45526,
            reservations=dict(passes=32680, calls=373910, source=115208538, answer=1112368, canvas=843952))
        excluded = {"identity", "inputs_identity", "schema", "initial_executor", "acceptance", "decision", "proposal",
                    "short_goal", "spatial_state", "inventory", "selected_recovery_bytes", "selected_recovery_bytes_by_arm",
                    "work_qualification", "owner_join_qualification"}
        plan = {key: value for key, value in previous.items() if key not in excluded}
        budget.charge(read_bytes=16*MIB, write_bytes=16*MIB, retained_bytes=9*MIB, files=1536)
        executor = panels.snapshot(output)
        plan.update(schema=SCHEMA, inputs_identity=canonical(inputs), acceptance=acceptance_ref,
            decision=acceptance["accepted_decision"], proposal=acceptance["proposal"],
            checkpoint=checkpoint, expected_initial_fingerprint=audit["exports"]["spatial"]["fingerprint"],
            spatial_state=state, short_goal=legacy, draws=prepared["draws"], draw_audit=prepared["draw_audit"],
            slot_queries=dict(parent_arm="spatial", preparation=preparation_ref, models=models,
                initialized_parameters=initialized[ARMS[0]], diagnostic_alphabet=alphabet,
                census=dict(both_arms=dict(passes=32680, calls=373910, source=115208538, answer=1112368, canvas=843952)),
                child_passes_per_arm=9472, diagnostic_passes=22828, common_start=checkpoint,
                metric_row_bytes=24000, metric_trace_bytes=32*MIB,
                optimizer_selection="Twelve Q/V layers with every native hierarchy, state projection and child tensor"),
            inventory=inventory(previous["inventory"]), selected_recovery_bytes=SELECTED_BYTES,
            selected_recovery_bytes_by_arm=selected_inventory(), initial_executor=executor,
            limits=limits(), fitting_numerics=fitting_numerics(), admission_free_bytes=37500000000,
            reserve_free_bytes=20000000000, write_scopes=SCOPES, scope_write_limits=WRITES,
            metadata_admission=INTAKE, metadata_recovery_reserve=0, remaining_worker_attempts=2,
            seed=20261220, clock_policy="Four-hour durable-progress inactivity with finite non-time work and storage")
        qualification = qualify(plan, budget)
        plan["work_qualification"] = write(attempt_output/"normal-entry-work-qualification.json", qualification, budget=budget)
        plan["short_goal"]["work_qualification"] = plan["work_qualification"]
        previous_report = checked(audit["report"], budget)
        rosters = {key: bounded_input(ref, budget)["cases"] for key, ref in state["rosters"].items()}
        joins = owner_joins(rosters, previous_report["actual_profile_rows"], budget)
        plan["owner_join_qualification"] = write(attempt_output/"owner-join-qualification.json", joins, budget=budget)
        plan["identity"] = canonical(plan)
        result = write(output/"plan.json", plan, budget=budget)
        budget.record.update(result=result, scientific_model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
