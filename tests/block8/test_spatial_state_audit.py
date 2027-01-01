"""Exercise registered diagnostic geometry through its read-only audit entry."""

from types import SimpleNamespace

import pytest

from ncm_lab.block8 import short_goal_audit, slot_query_audit, spatial_state_audit
from ncm_lab.block8 import spatial_state_evaluation
from ncm_lab.block8.structured_eval import execution
from ncm_lab.block8.structured_eval.runtime import canonical, checked, write


@pytest.fixture
def diagnostic_fixture(tmp_path, monkeypatch):
    def make(condition, geometry):
        job = "diagnostics_slotearly_"+condition
        owner = "fixture-owner"
        selected = dict(id="slotearly-native", fingerprint="f"*64)
        cases = {str(index): dict(id=str(index), root_id="root-"+str(index),
                 suite="maze", role="heldout", difficulty="software-fixture",
                 variants=dict(legacy=dict(prompt_ids=[index+1]*(index+2)))) for index in range(2)}
        requests = [dict(recipient=key, donor=None, cap=16) for key in cases]
        roster = dict(requests=requests, source_rosters=[])
        roster_ref = write(tmp_path/"roster.json", roster)
        plan = dict(spatial_state=dict(interventions={condition: roster_ref}))
        plan_ref = write(tmp_path/"plan.json", plan)
        resource_ref = write(tmp_path/"attempts"/job/owner/"resource-policy.json", dict(fixture=True))
        native = geometry or short_goal_audit.physical_native
        def physical_work(prompt, count, native_mode):
            assert native_mode
            initial_rows = 8 if geometry else 4
            positions = count*(prompt+initial_rows)+4*count*(count-1)
            return dict(backbone_calls=count, source_positions=positions, hierarchy_updates=32*count), positions
        count = 1 if condition == "intact" else 2
        refs, source = [], 0
        for request in requests:
            case = cases[request["recipient"]]
            prompt = len(case["variants"]["legacy"]["prompt_ids"])
            work, processed = physical_work(prompt, count, True)
            source += work["source_positions"]
            generation = dict(backbone_calls=count, actual_first_layer_query_positions=work["source_positions"],
                processed_input_positions=processed, original_native_work=native(prompt, count), token_ids=[7, 9])
            body = dict(profile=selected["id"], weights_sha256=selected["fingerprint"],
                record_id=case["id"], root_id=case["root_id"], condition=condition,
                donor_id=None, cap=16, generation=generation, work=work, text="decoded",
                first_canvas_only=condition == "intact", score=None if condition == "intact" else {},
                execution_owner=dict(stage=job, plan=plan_ref, attempt=owner, resource_receipt=resource_ref))
            contract = canonical([plan_ref, selected, condition, request, []])
            body["contract"] = contract
            refs.append(write(tmp_path/(case["id"]+".json"),
                dict(contract=contract, body=body, sha256=canonical(body))))
        stages = {"train_slotearly": {}, job: dict(cases=refs, raw_passes=2)}
        validated, free_cases, extra = [], [], []
        monkeypatch.setattr(spatial_state_evaluation, "profiles", lambda *_: [selected])
        monkeypatch.setattr(execution, "validate_generation", lambda *args: validated.append(args))
        old = SimpleNamespace(physical_work=physical_work, valid_ids=lambda *_: True,
                              free_case=lambda *args: free_cases.append(args))
        tokenizer = SimpleNamespace(inner=SimpleNamespace(decode=lambda *args, **kwargs: "decoded"))
        run = SimpleNamespace(plan_ref=plan_ref, charge=lambda **work: None)
        arguments = (tmp_path, run, plan, stages, SimpleNamespace(all_cases=cases), old,
                     tokenizer, {owner: dict(job=job)})
        options = dict(pass_counts={job: 2}, native_extra=lambda *args: extra.append(args))
        expected = {job: dict(passes=2, calls=2*count, source=source, answer=16*count, canvas=16*count)}
        return arguments, options, expected, validated, free_cases, extra
    return make


@pytest.mark.parametrize("condition", ["intact", "zero"])
@pytest.mark.parametrize("geometry", [None, slot_query_audit.physical_native], ids=["original", "dense-eight"])
def test_diagnostic_geometry_callback_survives_each_record(diagnostic_fixture, condition, geometry):
    arguments, options, expected, validated, free_cases, extra = diagnostic_fixture(condition, geometry)
    observed = []
    if geometry is not None:
        def registered_geometry(prompt, count):
            observed.append((prompt, count))
            return geometry(prompt, count)
        options["physical"] = registered_geometry
    assert spatial_state_audit.diagnostics(*arguments, **options) == expected
    assert len(validated) == len(extra) == 2
    assert len(free_cases) == (0 if condition == "intact" else 2)
    if geometry is not None:
        assert observed == [(2, 1 if condition == "intact" else 2),
                            (3, 1 if condition == "intact" else 2)]


@pytest.mark.parametrize("geometry", [None, slot_query_audit.physical_native], ids=["original", "dense-eight"])
def test_diagnostic_audit_rejects_changed_geometry(diagnostic_fixture, geometry):
    arguments, options, _, _, _, _ = diagnostic_fixture("zero", geometry)
    if geometry is not None:
        options["physical"] = geometry
    stage = arguments[3]["diagnostics_slotearly_zero"]
    record = checked(stage["cases"][-1])
    record["body"]["generation"]["original_native_work"]["answer_row_layers"] += 1
    record["sha256"] = canonical(record["body"])
    stage["cases"][-1] = write(stage["cases"][-1]["manifest"], record, immutable=False)
    with pytest.raises(ValueError, match="physical work"):
        spatial_state_audit.diagnostics(*arguments, **options)
