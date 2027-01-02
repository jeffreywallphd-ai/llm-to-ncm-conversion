"""Predictive transfer has distinct roles, finite ownership and both controls."""

from copy import deepcopy

import pytest

from ncm_lab.block8.predictive_state_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, FORCED, JOBS, SCHEMA, SCOPES, WRITES, limits
from ncm_lab.block8.short_goal_training import selected_recovery_bytes
from ncm_lab.block8.slot_query_training import SELECTED_BYTES, registered_arms


def plan():
    return dict(schema=SCHEMA, predictive_state=dict(coefficient=1.),
        slot_queries=dict(models={arm: dict(mode="late") for arm in ARMS}),
        selected_recovery_bytes_by_arm=dict.fromkeys(ARMS, SELECTED_BYTES))


def test_complete_schedule_has_distinct_roles_and_all_five_raw_forced_profiles():
    assert ARMS == ("trajavg", "trajctx")
    assert len(JOBS) == len(set(JOBS)) == 55
    assert JOBS[:3] == ("teacher_cache", "teacher_witness", "calibrate") and JOBS[-1] == "compare"
    assert sum(EVALUATIONS.values()) == 9852 and sum(DIAGNOSTICS.values()) == 3884
    assert sum(CHILDREN.values()) == 18944 and len(FORCED)*1536 == 7680
    assert sum(EVALUATIONS.values())+sum(DIAGNOSTICS.values())+sum(CHILDREN.values())+len(FORCED)*1536 == 40360
    assert set(SCOPES) == set(JOBS) and set(SCOPES.values()) == set(WRITES)
    assert SCOPES["forced_original"] == SCOPES["forced_spatial"] == SCOPES["forced_slotlate"] == "shared"
    assert SCOPES["forced_trajavg"] == "trajavg" and SCOPES["forced_trajctx"] == "trajctx"
    assert all("slotlate" not in job for job in JOBS if job.startswith(("train_", "gate_", "restore_", "reload_")))
    caps = limits()
    assert all(type(item["per_attempt"]) is int and 0 < item["per_attempt"] <= item["aggregate"]
               for item in caps["extra"].values())
    assert all(not key.startswith(("slotlate_", "slotearly_")) for key in caps["extra"])


def test_same_geometry_does_not_alias_new_training_and_recovery_owners():
    value = plan()
    assert registered_arms(value) == ARMS
    for arm in ARMS:
        assert selected_recovery_bytes(value, arm) == SELECTED_BYTES
    with pytest.raises(ValueError):
        selected_recovery_bytes(value, "slotlate")
    crossed = deepcopy(value)
    crossed["selected_recovery_bytes_by_arm"] = dict.fromkeys(("slotlate", "slotearly"), SELECTED_BYTES)
    with pytest.raises(ValueError):
        selected_recovery_bytes(crossed, ARMS[0])


@pytest.mark.parametrize("change", ["schema", "old_role", "early_mode", "missing_policy"])
def test_predictive_roles_require_their_complete_own_schema(change):
    value = plan()
    if change == "schema":
        value["schema"] = "block8_slot_query_study_v1"
    elif change == "old_role":
        value["slot_queries"]["models"] = dict(slotlate=dict(mode="late"), slotearly=dict(mode="late"))
    elif change == "early_mode":
        value["slot_queries"]["models"]["trajctx"]["mode"] = "early"
    else:
        del value["predictive_state"]
    with pytest.raises(ValueError, match="distinct registered"):
        registered_arms(value)
