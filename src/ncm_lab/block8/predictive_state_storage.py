"""Bind predictive vector storage and measured selected-state wire reservations."""

from .structured_eval.runtime import checked


PHYSICAL = dict(common=9470000000, checkpoint=16920000000,
                export_admission=15720000000, retained=14470000000)
GROWTH = 17150000000
DEFAULT_FLOOR = 15000000000


def policy(qualification_ref, budget):
    proof = checked(qualification_ref, budget)
    byte_fields = ("selected_hot_raw_bytes", "hot_wire_upper_bytes", "max_export_new_bytes",
                   "incremental_limit", "free_floor", "admission_free_bytes", "observed_free_bytes")
    if any(type(proof[name]) is not int for name in byte_fields):
        raise ValueError("measured physical byte reservations require exact integer counters")
    if (proof["schema"] != "block8_predictive_storage_qualification_v1" or proof["status"] != "passed"
            or proof["selected_hot_raw_bytes"] != 3115462464
            or not 3115462464 <= proof["hot_wire_upper_bytes"] <= 3300000000
            or not 1 <= proof["max_export_new_bytes"] <= 850000000
            or proof["physical_reservations"] != PHYSICAL
            or proof["incremental_limit"] != GROWTH
            or not proof["source_files_unchanged"] or proof["scientific_model_calls"]
            or proof["optimizer_updates"]):
        raise ValueError("the complete measured G serializer and prospective failure layout must qualify")
    floor = proof["free_floor"]
    adjustment = proof.get("measured_resource_adjustment", {})
    if (not 0 < floor <= DEFAULT_FLOOR
            or proof["admission_free_bytes"] != floor+GROWTH
            or proof["observed_free_bytes"] < proof["admission_free_bytes"]
            or floor != DEFAULT_FLOOR and (not isinstance(adjustment, dict)
                or not isinstance(adjustment.get("reason"), str) or not adjustment["reason"].strip()
                or adjustment.get("scientific_inputs_unchanged") is not True)):
        raise ValueError("physical admission requires its measured floor and explicit operational adjustment")
    return dict(policy="conditional_streaming_closed_shards", qualification=qualification_ref,
        serializer_qualification=proof["serializer_qualification"], layout=proof["layout"],
        max_export_new_bytes=850000000, selected_hot_wire_bytes=3300000000,
        vector_retained_allowance=1650000000, outside_allowance=1000000000,
        incremental_limit=GROWTH, free_floor=floor, admission_free_bytes=floor+GROWTH,
        physical_reservations=PHYSICAL, maximum_live_hot_owners=2,
        successful_hot_state_retired_after_verified_reload=True)


def validate(plan, budget=None):
    from .slot_query_training import registered_arms

    registered_arms(plan)
    selected = plan["spatial_state"]["storage"]
    expected = policy(selected["qualification"], budget)
    if (selected != expected or plan["predictive_state"]["storage"] != expected
            or plan["reserve_free_bytes"] != expected["free_floor"]
            or plan["admission_free_bytes"] != expected["admission_free_bytes"]):
        raise ValueError("predictive execution changed its measured immutable physical storage contract")
    return expected
