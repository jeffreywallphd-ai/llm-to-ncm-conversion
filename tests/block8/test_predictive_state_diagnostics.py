"""Forced states preserve exact owners and explicitly privileged causal histories."""

from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ncm_lab.block8.predictive_state_analysis import row_cohorts
from ncm_lab.block8.predictive_state_diagnostics import CONTRACT, validate_record
from ncm_lab.block8.slot_query_audit import physical_native
from ncm_lab.block8.structured_eval.runtime import canonical, write


def packet(tmp_path, native):
    name = "trajavg-native" if native else "original-causal"
    job = "forced_trajavg" if native else "forced_original"
    profile = dict(id=name, mode="native" if native else "causal", fingerprint="a"*64)
    plan = dict(tokenizer=dict(fixture=True), initial_executor=dict(fixture="source"))
    plan_ref = write(tmp_path/"plan.json", plan)
    run = SimpleNamespace(root=tmp_path, plan_ref=plan_ref)
    case = dict(id="sequence", root_id="whole-root", bank="move",
        variants=dict(legacy=dict(prompt_ids=[1, 4, 7])),
        row=dict(family="move_copy", answer_ids=[8]*16+[2], metadata=dict(pattern="independent")))
    start, prefix, truth = 8, [1, 4, 7]+[8]*8, [8]*8
    folder = tmp_path/"attempts"/job/"owned"
    resource = write(folder/"resource-policy.json", dict(fixture=True))
    write(folder/"resolved_config.json", dict(name=job, plan=plan_ref))
    work = None
    if native:
        counts = dict(slot_attention_mask_elements=36*19**2,
            slot_geometry_elements=148*8*4096, slot_port_calls=2,
            slot_port_gradient_calls=0, state_observation_elements=0)
        slots = dict(actual=counts, reserved=deepcopy(counts), ports=[
            dict(site=site, mode="late", condition="intact", gate=int(site == "late"), relative_offset_norm=None)
            for site in ("entry", "late")])
        read = dict(kind="other", offset=0, public_identity=None, condition="intact",
            used_read=[[0.]*7 for _ in range(8)], used_read_sha256=sha256(bytes(224)).hexdigest(), predicted_distance=None)
        spatial = dict(actual=dict(processor_calls=1, node_rounds=0, dense_incidence_terms=0, location_scores=0,
            coordinate_products=0, projection_calls=1, projection_products=21504,
            trace_values=56, observation_elements=45056), observations=[dict(reads=[read],
                fp32_state_projection_norm=0., cast_state_projection_norm=0., projection_to_original_norm=0.)])
        work = dict(native=physical_native(11, 1), slot=slots, spatial=spatial)
    absolute = 11 if native else 10
    value = dict(contract=canonical([plan_ref, profile, case, start, CONTRACT]),
        profile=name, weights_sha256=profile["fingerprint"], record_id=case["id"], root_id=case["root_id"],
        case_sha256=canonical(case), checkpoint_owner=plan_ref, tokenizer=plan["tokenizer"], executor=plan["initial_executor"],
        start=start, reference_ids=truth, valid_positions=8, prefix_sha256=canonical(prefix),
        answer_indices=list(range(8, 16)), absolute_prediction_indices=list(range(absolute, absolute+8)),
        within_window_gold_history=not native, correct_earlier_blocks=True,
        state_location="post_final_norm_pre_head", true_support_selected_after_native_forward=native,
        groups=[["move_copy", slot, 8] for slot in range(8)],
        vectors=dict(shape=[8, 4096], dtype="bfloat16",
            tensor=dict(manifest=str(folder/"forced-states"/(canonical([plan_ref, profile, case, start, CONTRACT])+".pt")))), predictions=truth,
        ce_by_slot=[.2]*8, label_margins=[.5]*8, margin_contract="allowed_vocabulary_label_minus_best_other",
        execution_owner=dict(stage=job, attempt="owned", plan=plan_ref, resource_receipt=resource),
        work=dict(backbone_calls=1, source_positions=19 if native else 18,
                  hierarchy_updates=32 if native else 0, physical=work))
    budget = SimpleNamespace(charge=lambda **_work: None)
    return (run, plan, job, case, start, profile, plan_ref, value, budget)


@pytest.mark.parametrize("native", [False, True])
def test_forced_record_validates_native_and_privileged_causal_history(tmp_path, native):
    values = packet(tmp_path, native)
    assert validate_record(*values) == values[-2]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("corrupt", ["role", "checkpoint", "history", "label", "absolute", "owner", "source", "padding"])
def test_forced_state_owner_and_alignment_corruption_fail_before_scoring(tmp_path, native, corrupt):
    values = packet(tmp_path, native)
    saved = values[-2]
    if corrupt == "role":
        saved["profile"] = "slotlate-native"
    elif corrupt == "checkpoint":
        saved["weights_sha256"] = "b"*64
    elif corrupt == "history":
        saved["within_window_gold_history"] = native
    elif corrupt == "label":
        saved["reference_ids"] = [9]*8
    elif corrupt == "absolute":
        saved["absolute_prediction_indices"][0] += 1
    elif corrupt == "owner":
        saved["execution_owner"]["stage"] = "forced_trajctx"
    elif corrupt == "source":
        saved["work"]["source_positions"] += 1
    else:
        saved["vectors"]["shape"] = [7, 4096]
    with pytest.raises(ValueError, match="forced-state|forced state"):
        validate_record(*values)


def test_principal_cohorts_exclude_partial_padding_and_keep_equal_events():
    case = dict(bank="move", row=dict(metadata=dict(pattern="independent")))
    assert "principal_independent_later_78/equal" in row_cohorts(case, 8, 6, [8]*8, [2])
    assert "principal_independent_later_78/unequal" in row_cohorts(case, 16, 7, [8]*7+[9], [2])
    assert "principal_independent_later_78" not in row_cohorts(case, 40, 6, [8]*6+[2], [2])
    assert "eos" in row_cohorts(case, 40, 6, [8]*6+[2], [2])
    sorting = dict(bank="sort")
    assert "sorting/units" in row_cohorts(sorting, 8, 2, [8]*8, [2])
