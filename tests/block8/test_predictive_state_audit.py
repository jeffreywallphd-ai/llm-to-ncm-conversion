"""Independent verification covers the new teacher load and live-loss proofs."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from ncm_lab.block8.predictive_state_audit import calibration
from ncm_lab.block8.predictive_state_plan import ARMS
from ncm_lab.block8.short_goal_audit import counters
from ncm_lab.block8.structured_eval.runtime import write


def calibration_fixture(tmp_path):
    before = dict(model="a"*64, optimizer="b"*64, rng="c"*64, training="d"*64, buffers="e"*64)
    original = write(tmp_path/"original-gate.json", dict(result=dict(before=before)))
    plan = dict(initial_executor=dict(fixture="source"), predictive_state=dict(no_loss_gate=original))
    delivery = {key: dict(base_norm=1., auxiliary_increment_norm=.5) for key in
                ("all", "backbone", "hierarchy", "spatial", "slot")}
    shared = {key: dict(cosine=.99, norm_ratio=1.) for key in ("all", "backbone", "hierarchy", "spatial")}
    evidence = dict(geometry_training=dict(supported_positions=204, greedy_agreement=1., pooled_ce_drift=0.,
        shared_gradients=shared, offset_gradient_norm=1.),
        geometry_inference=dict(supported_positions=204, greedy_agreement=1., pooled_ce_drift=0.),
        exact_causal_parity=True,
        zero_coefficient={arm: dict(status="passed", windows=32, supported=128,
            selected_gradient="f"*64, unchanged_native_states=True, unchanged_existing_losses=True, unchanged_rng=True)
            for arm in ARMS},
        live_coefficient={arm: dict(parameter_tensors=205, unchanged_preupdate_outputs=True,
            selected_gradient=str(index)*64, selected_gradient_delivery=deepcopy(delivery))
            for index, arm in enumerate(ARMS)},
        frozen_y_first_update=dict(status="passed", original_gate=original, before=before,
            model_optimizer_rng_and_buffers_exact=True, calibration_owner_restored=True))
    proof = dict(status="passed", source=plan["initial_executor"], selected_parameters=311542432,
        total_parameters=8250619557, disposable_optimizer_updates=1, fixed_fitting_steps_per_role=1280,
        full_8b_optimizer_proven=False, evidence=evidence)
    return plan, proof


def stage(tmp_path, proof):
    ref = write(tmp_path/"qualification.json", proof)
    return dict(calibrate=dict(status="passed", zero_coefficient_exact=True, fixed_initial_outputs=True,
        live_targets_reach_selected_parameters=True, qualification=ref, artifacts=[ref]))


def test_complete_predictive_calibration_is_verified_from_its_raw_proof(tmp_path):
    plan, proof = calibration_fixture(tmp_path)
    assert calibration(stage(tmp_path, proof), plan, None) == proof


@pytest.mark.parametrize("corrupt", ["geometry", "causal", "zero_gradient", "live_same", "no_slot", "old_update", "owner_restore"])
def test_predictive_audit_rejects_missing_delivery_and_no_loss_witness(tmp_path, corrupt):
    plan, proof = calibration_fixture(tmp_path)
    evidence = proof["evidence"]
    if corrupt == "geometry":
        evidence["geometry_training"]["supported_positions"] = 203
    elif corrupt == "causal":
        evidence["exact_causal_parity"] = False
    elif corrupt == "zero_gradient":
        evidence["zero_coefficient"][ARMS[0]]["selected_gradient"] = "a"*64
    elif corrupt == "live_same":
        evidence["live_coefficient"][ARMS[0]]["selected_gradient"] = evidence["live_coefficient"][ARMS[1]]["selected_gradient"]
    elif corrupt == "no_slot":
        evidence["live_coefficient"][ARMS[0]]["selected_gradient_delivery"]["slot"]["auxiliary_increment_norm"] = 0.
    elif corrupt == "old_update":
        evidence["frozen_y_first_update"]["before"] = dict(different=True)
    else:
        evidence["frozen_y_first_update"]["calibration_owner_restored"] = False
    with pytest.raises(ValueError):
        calibration(stage(tmp_path, proof), plan, None)


def test_independent_load_census_includes_the_separate_frozen_teacher(tmp_path):
    owner = "20270101T000000Z-00000001"
    work = dict(steps=0, source_tokens=0, answer_positions=0, canvas_positions=0)
    limits = dict(total_model_loads=dict(per_attempt=1, aggregate=4),
                  predictive_teacher_model_loads=dict(per_attempt=1, aggregate=4))
    plan = dict(limits=dict(extra=limits, aggregate_writes=1024**2),
        scope_write_limits=dict(shared=1024**2), predictive_state={}, slot_queries={})
    attempts = {owner: dict(job="teacher_cache", scope="shared", work=work, status="completed")}
    for key, cap in limits.items():
        write(tmp_path/"ledgers"/(key+".json"), dict(caps=cap, attempts={owner: 1}, total=1))
    for scope in ("all", "shared"):
        write(tmp_path/"ledgers"/scope/"panel-fixture.json", dict(charges=work))
        write(tmp_path/"ledgers"/(scope+"-writes.json"), dict(reservations={}, attempts={owner: 0}, written_bytes=0))
    run = SimpleNamespace(charge=lambda **_amounts: None)
    by_owner, total = counters(tmp_path, run, plan, attempts, slot_geometry=True)
    assert by_owner[owner]["total_model_loads"] == total["predictive_teacher_model_loads"] == 1
