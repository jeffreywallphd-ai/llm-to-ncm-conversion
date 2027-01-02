"""Finite contracts for matched contextual and token-mean predictive transfer."""

from .predictive_state_targets import ROLES as ARMS, STUDY_SCHEMA
from .slot_query_plan import CHILD_CONDITIONS, SPATIAL_CONDITIONS
from .slot_query_plan import limits as previous_limits, scope_caps as previous_scope_caps
from .slot_query_training import SELECTED_BYTES
from .spatial_state_plan import PANELS


GIB, MIB = 1024**3, 1024**2
SCHEMA = STUDY_SCHEMA
EVALUATIONS = {f"eval_{arm}_{panel}": count for arm in ARMS for panel, count in PANELS.items()}
DIAGNOSTICS = {f"diagnostics_{arm}_{condition}": count
               for arm in ARMS for condition, count in SPATIAL_CONDITIONS.items()}
CHILDREN = {f"children_{arm}_{condition}": count
            for arm in ARMS for condition, count in CHILD_CONDITIONS.items()}
FORCED = dict(forced_spatial="spatial-causal", forced_original="original-causal",
              forced_slotlate="slotlate-native", forced_trajavg="trajavg-native", forced_trajctx="trajctx-native")
EXPECTED = dict(passes=40360, calls=381590, source=116007002, answer=1171248, canvas=880816)
EXPECTED_RESERVED_SOURCE = 115422298
JOBS = ("teacher_cache", "teacher_witness", "calibrate",
        *(job for arm in ARMS for job in ("gate_"+arm, "restore_"+arm, "retire_gate_"+arm)),
        *(job for arm in ARMS for job in ("train_"+arm, "reload_"+arm, "retire_train_"+arm)),
        *EVALUATIONS, *DIAGNOSTICS, *CHILDREN, *FORCED, "compare")
SCOPES = {job: next((arm for arm in ARMS if job.endswith("_"+arm)
           or job.startswith(("eval_"+arm+"_", "diagnostics_"+arm+"_", "children_"+arm+"_"))), "shared")
          for job in JOBS}
SCOPES["compare"] = "comparison"
WRITES = dict(trajavg=260*GIB, trajctx=260*GIB, shared=96*GIB, comparison=8*GIB)
INTAKE = dict(per_invocation=512*MIB, aggregate=64*GIB, max_invocations=128, ledger_bytes=131072)
PREDICTIVE_COUNTERS = dict(
    predictive_teacher_model_loads=(1, 4), predictive_teacher_calls=(4672, 9344),
    predictive_teacher_source_positions=(470000, 940000), predictive_teacher_head_applications=(4672, 9344),
    predictive_teacher_supported_rows=(34000, 68000), predictive_teacher_state_elements=(160000000, 320000000),
    predictive_teacher_layer_calls=(36*4672, 36*9344),
    predictive_teacher_attention_cells=(36*470000*218, 36*940000*218),
    predictive_calibration_updates=(1, 2),
    predictive_tensor_files=(2048, 20000), predictive_target_rows=(40000, 200000),
    predictive_vector_elements=(4000000000, 30000000000),
    predictive_scalar_operations=(64000000000, 640000000000),
    predictive_cpu_vector_elements=(4000000000, 16000000000),
    predictive_cpu_scalar_operations=(16000000000, 64000000000),
    predictive_gradient_probes=(16, 224), predictive_head_backward_applications=(16, 224),
    predictive_normalization_backwards=(32, 448),
    predictive_head_backward_macs=(167772160000, 2348810240000),
    predictive_head_loss_elements=(655360000, 9175040000),
    predictive_gradient_probe_elements=(25165824, 352321536),
    predictive_forced_windows=(1536, 15360), predictive_forced_supported_rows=(11776, 117760),
    predictive_forced_state_elements=(49000000, 490000000))


def scope_caps():
    values = previous_scope_caps()
    values.update(evaluation_passes=(2000, 24000), evaluation_source_positions=(65000000, 110000000),
                  evaluation_model_loads=(1, 32))
    values.update({key: (left, right//2) for key, (left, right) in PREDICTIVE_COUNTERS.items()
                   if not key.startswith("predictive_teacher_")})
    return values


def limits():
    value = previous_limits()
    extra = {key: (item["per_attempt"], item["aggregate"]) for key, item in value["extra"].items()
             if not key.startswith(("slotlate_", "slotearly_"))}
    extra.update(PREDICTIVE_COUNTERS)
    extra.update(total_model_loads=(2, 96), evaluation_model_loads=(1, 64),
        evaluation_passes=(2000, 50000), evaluation_calls=(100000, 750000),
        evaluation_source_positions=(65000000, 260000000), evaluation_answer_canvas=(400000, 4800000),
        evaluation_native_leases=(48000, 220000),
        calibration_native_calls=(768, 1536), calibration_anchor_calls=(512, 1024),
        calibration_backward_calls=(512, 1024), calibration_head_applications=(768, 1536),
        calibration_source_positions=(3000000, 6000000), calibration_answer_canvas=(32768, 65536),
        native_canvases=(48000, 220000), native_original_layers=(36*48000, 36*220000),
        native_answer_row_layers=(288*48000, 288*220000), native_compact_cells=(184*48000, 184*220000),
        native_hierarchy_updates=(32*48000, 32*220000),
        native_dense_attention_cells=(48000*36*4096**2, 220000*36*4096**2),
        geometry_canvases=(1024, 4096), geometry_original_layers=(36*1024, 36*4096),
        geometry_refinements=(32*1024, 32*4096), geometry_mask_cells=(1024*36*4096**2, 4096*36*4096**2),
        state_observation_elements=(6000000000, 32000000000), scalar_reductions=(8000000000, 32000000000),
        state_processor_calls=(55000, 260000),
        cache_admission_calls=(2, 96), cache_advised_bytes=(96*GIB, 9216*GIB),
        cache_advised_files=(4096, 393216), cache_inventory_entries=(8192, 786432),
        cache_metadata_bytes=(96*MIB, 9216*MIB), cache_metadata_write_bytes=(8*MIB, 768*MIB))
    for arm in ARMS:
        extra[arm+"_updates"] = (1280, 1536)
        extra.update({arm+"_"+key: cap for key, cap in scope_caps().items()})
    value["extra"] = {key: dict(per_attempt=left, aggregate=right) for key, (left, right) in extra.items()}
    return value


def selected_inventory():
    return dict.fromkeys(ARMS, SELECTED_BYTES)


def prepare(output, acceptance_ref, validation_ref, preparation_ref, storage_ref):
    from copy import deepcopy
    from pathlib import Path

    from ncm_lab.embedded.slot_queries import SlotQueries, specification

    from . import panel_evaluation as panels, predictive_state_qualification as qualification
    from .latent_weight_recovery import fingerprint_tree
    from .predictive_state_preparation import POLICY
    from .predictive_state_storage import policy as storage_policy
    from .prefix_study import publication
    from .slot_query_preparation import preparation_phase
    from .slot_query_qualification import owner_joins
    from .spatial_input_plan import bounded_input
    from .spatial_state_evaluation import profiles
    from .structured_eval.acceptance import validate
    from .structured_eval.runtime import canonical, checked, reference, source_identity, write

    output = Path(output).resolve()
    inputs = [acceptance_ref, validation_ref, preparation_ref, storage_ref]
    with preparation_phase(output, "predictive_input_preparation", canonical(["plan", inputs]), POLICY) as budget:
        source = source_identity()
        validate(checked(validation_ref, budget), source)
        acceptance, prepared = (bounded_input(ref, budget) for ref in (acceptance_ref, preparation_ref))
        if (acceptance["schema"] != "block8_predictive_state_acceptance_v1"
                or acceptance["arms"] != list(ARMS)
                or acceptance["fixed_optimizer_updates_per_arm"] != 1280
                or prepared["schema"] != "block8_predictive_state_preparation_v1"
                or prepared["source"] != source or prepared["acceptance"] != acceptance_ref
                or prepared["validation"] != validation_ref or prepared["fixture"]
                or prepared["model_calls"] or prepared["optimizer_updates"]
                or not prepared["all_recovery_views_covered"]):
            raise ValueError("the fixed predictive roles require complete same-source CPU qualification")
        previous = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        parent_ref = previous["spatial_state"]["predecessor"]
        parent_plan = bounded_input(parent_ref, budget)
        parent_audit_ref = previous["spatial_state"]["predecessor_audit"]
        parent_audit = bounded_input(parent_audit_ref, budget)
        checkpoint = parent_audit["exports"]["spatial"]["export"]
        storage = storage_policy(storage_ref, budget)
        wire = bounded_input(storage["serializer_qualification"], budget)
        layout = bounded_input(storage["layout"], budget)
        if (audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]
                or parent_audit["status"] != "passed" or parent_audit["plan"] != parent_ref
                or wire["source_export"] != checkpoint or layout["source_export"] != checkpoint
                or any(source.get(name) != digest for name, digest in wire["critical_source"].items())
                or previous["checkpoint"] != checkpoint):
            raise ValueError("G initialization and serialization authority must stay distinct from R9 comparison authority")
        folder = output/"plan-preparation-attempts"/budget.root.name/budget.path.stem
        plan = deepcopy(previous)
        for key in ("identity", "work_qualification", "owner_join_qualification"):
            plan.pop(key)
        state = plan["spatial_state"]
        models = dict.fromkeys(ARMS, parent_plan["spatial_state"]["models"]["spatial"])
        state.update(models=models, targets=prepared["targets"], storage=storage,
            current_control_reuses=55378, historical_context_reuses=12660,
            original_qwen_reused=1642, original_qwen_fresh=1536,
            closed_cache_exports=[*state["closed_cache_exports"],
                                  *[audit["exports"][arm]["export"] for arm in ("slotlate", "slotearly")]])
        if len(state["closed_cache_exports"]) != 12:
            raise ValueError("the twelve audited historical cache exports are required")
        modules = {arm: SlotQueries(specification("late")) for arm in ARMS}
        initialized = [fingerprint_tree({"slot_queries."+key: value for key, value in module.named_parameters()}, budget.check)
                       for module in modules.values()]
        if initialized[0] != initialized[1] or state["predecessor"] != parent_ref:
            raise ValueError("both independent fits require identical zero offsets and untouched G initialization")
        root = Path(acceptance["predecessor"]["manifest"]).parent
        parent_root = Path(parent_ref["manifest"]).parent
        g = publication(parent_root, "train_spatial", parent_plan, budget)
        y = publication(root, "train_slotlate", previous, budget)
        g_profile = profiles(parent_plan, "spatial", g, budget)[1]
        y_profile = profiles(previous, "slotlate", y, budget)[0]
        originals = [value for value in bounded_input(previous["baseline_plan"], budget)["profiles"]
                     if value["id"] == "original-causal"]
        if len(originals) != 1 or originals[0]["fingerprint"] != "840fe2be754ff9be65e8cffd37a59c973b9e54e1074d48793352abb2d01a01c1":
            raise ValueError("the fresh Qwen diagnostic must use the identical original checkpoint")
        references = dict(forced_spatial=dict(profile=g_profile, owner_plan=parent_ref),
            forced_slotlate=dict(profile=y_profile, owner_plan=acceptance["predecessor"]),
            forced_original=dict(profile=originals[0], owner_plan=acceptance["predecessor"]))
        plan["slot_queries"].update(models={arm: module.specification() for arm, module in modules.items()},
            preparation=preparation_ref, initialized_parameters=initialized[0],
            census=dict(both_arms=EXPECTED), metric_row_bytes=32000, metric_trace_bytes=48*MIB)
        old = plan["short_goal"]
        old.update(draws=dict.fromkeys(ARMS, prepared["draws"]),
            draw_audit=dict.fromkeys(ARMS, prepared["draw_audit"]),
            operation_gate=dict.fromkeys(ARMS, previous["short_goal"]["operation_gate"]["slotlate"]),
            fixed_roles=dict(trajavg="AVG", trajctx="CTX"), bootstrap_seed=20270101,
            original_qwen_reused=1642, original_qwen_fresh=1536,
            exact_current_control_reuses=55378, reservations=EXPECTED)
        budget.charge(read_bytes=16*MIB, write_bytes=16*MIB, retained_bytes=9*MIB, files=1536)
        executor = panels.snapshot(output)
        plan.update(schema=SCHEMA, acceptance=acceptance_ref, inputs_identity=canonical(inputs),
            decision=acceptance["accepted_decision"], proposal=acceptance["proposal"],
            draws=prepared["draws"], draw_audit=prepared["draw_audit"], checkpoint=checkpoint,
            expected_initial_fingerprint=parent_audit["exports"]["spatial"]["fingerprint"],
            selected_recovery_bytes=SELECTED_BYTES, selected_recovery_bytes_by_arm=selected_inventory(),
            initial_executor=executor, limits=limits(), admission_free_bytes=storage["admission_free_bytes"],
            reserve_free_bytes=storage["free_floor"], write_scopes=SCOPES, scope_write_limits=WRITES,
            metadata_admission=INTAKE, metadata_recovery_reserve=0, remaining_worker_attempts=2,
            predictive_state=dict(coefficient=1., preparation=preparation_ref,
                teacher_training_joins=prepared["teacher_training_joins"], teacher_census=prepared["teacher_census"],
                teacher_checkpoint=checkpoint, teacher_fingerprint=plan["expected_initial_fingerprint"],
                predecessor=acceptance["predecessor"], predecessor_audit=acceptance["predecessor_audit"],
                predecessor_operation_audit=acceptance["predecessor_operation_audit"],
                initialization_plan=parent_ref, initialization_audit=parent_audit_ref,
                no_loss_gate=reference(root/"results-gate_slotlate.json", budget),
                reference_profiles=references, storage=storage,
                teacher_prediction_index="prefix_length_minus_one_plus_label_index",
                supervision=dict(trajavg="unnormalized_group_mean", trajctx="context_specific"),
                normalize=dict(statistics="training_occurrence_population_FP64_to_FP32", scale_floor=.1,
                    epsilon=1e-6, teacher_raw_dtype="bfloat16", normalized_dtype="float32"),
                fixed_optimizer_updates_per_arm=1280, fresh_forced_windows=7680,
                fresh_outcome_passes=40360, ordinary_context_rows=77890, bootstrap_seed=20270101))
        work = qualification.qualify(plan, budget)
        plan["work_qualification"] = write(folder/"normal-entry-work-qualification.json", work, budget=budget)
        plan["short_goal"]["work_qualification"] = plan["work_qualification"]
        rosters = {key: bounded_input(ref, budget)["cases"] for key, ref in state["rosters"].items()}
        report = checked(audit["report"], budget)
        joins = owner_joins(rosters, report["actual_profile_rows"], budget, registrations=qualification)
        plan["owner_join_qualification"] = write(folder/"owner-join-qualification.json", joins, budget=budget)
        plan["identity"] = canonical(plan)
        result = write(output/"plan.json", plan, budget=budget)
        budget.record.update(result=result, scientific_model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
