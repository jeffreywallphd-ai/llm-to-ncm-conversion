"""Actual serializer bounds and explicit measured storage amendments are required."""

from copy import deepcopy

import pytest

from ncm_lab.block8.predictive_state_storage import DEFAULT_FLOOR, GROWTH, PHYSICAL, policy
from ncm_lab.block8.structured_eval.runtime import write


def qualification():
    return dict(schema="block8_predictive_storage_qualification_v1", status="passed",
        selected_hot_raw_bytes=3115462464, hot_wire_upper_bytes=3249680192,
        max_export_new_bytes=825678394, physical_reservations=PHYSICAL,
        incremental_limit=GROWTH, source_files_unchanged=True, scientific_model_calls=0,
        optimizer_updates=0, free_floor=DEFAULT_FLOOR, admission_free_bytes=DEFAULT_FLOOR+GROWTH,
        observed_free_bytes=DEFAULT_FLOOR+GROWTH+100000000,
        serializer_qualification=dict(fixture="serializer"), layout=dict(fixture="layout"))


def test_measured_wire_proof_preserves_all_failure_reservations(tmp_path):
    value = qualification()
    actual = policy(write(tmp_path/"qualification.json", value), None)
    assert actual["free_floor"] == 15000000000 and actual["incremental_limit"] == 17150000000
    assert actual["physical_reservations"] == PHYSICAL
    assert actual["selected_hot_wire_bytes"] == 3300000000 and actual["max_export_new_bytes"] == 850000000
    assert actual["vector_retained_allowance"] == 1650000000


@pytest.mark.parametrize("corrupt", ["hot", "negative_hot", "export", "negative_export", "growth", "space", "floor", "owner"])
def test_storage_cannot_silently_relax_measured_admission(tmp_path, corrupt):
    value = deepcopy(qualification())
    if corrupt == "hot":
        value["hot_wire_upper_bytes"] = 3300000001
    elif corrupt == "negative_hot":
        value["hot_wire_upper_bytes"] = -1
    elif corrupt == "export":
        value["max_export_new_bytes"] = 850000001
    elif corrupt == "negative_export":
        value["max_export_new_bytes"] = -1
    elif corrupt == "growth":
        value["incremental_limit"] += 1
    elif corrupt == "space":
        value["observed_free_bytes"] = value["admission_free_bytes"]-1
    elif corrupt == "floor":
        value["free_floor"] -= 250000000
        value["admission_free_bytes"] = value["free_floor"]+GROWTH
    else:
        value["source_files_unchanged"] = False
    with pytest.raises(ValueError, match="qualify|admission"):
        policy(write(tmp_path/"qualification.json", value), None)


def test_resource_adjustment_preserves_fixed_wire_work_and_scientific_contract(tmp_path):
    value = qualification()
    value.update(free_floor=14750000000, admission_free_bytes=14750000000+GROWTH,
                 measured_resource_adjustment=dict(reason="Measured archive growth", scientific_inputs_unchanged=True))
    actual = policy(write(tmp_path/"qualification.json", value), None)
    assert actual["free_floor"] == 14750000000
    assert actual["incremental_limit"] == GROWTH and actual["physical_reservations"] == PHYSICAL


@pytest.mark.parametrize("adjustment", [True, {}, {"reason": "", "scientific_inputs_unchanged": True},
    {"reason": "Measured space", "scientific_inputs_unchanged": False}])
def test_storage_amendment_requires_a_reason_and_unchanged_science(tmp_path, adjustment):
    value = qualification()
    value.update(free_floor=14750000000, admission_free_bytes=14750000000+GROWTH,
                 measured_resource_adjustment=adjustment)
    with pytest.raises(ValueError, match="admission"):
        policy(write(tmp_path/"qualification.json", value), None)


@pytest.mark.parametrize("field", ["hot_wire_upper_bytes", "max_export_new_bytes", "observed_free_bytes"])
def test_storage_proof_rejects_noninteger_physical_counters(tmp_path, field):
    value = qualification()
    value[field] = float(value[field])
    with pytest.raises(ValueError, match="integer"):
        policy(write(tmp_path/"qualification.json", value), None)
