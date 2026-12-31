"""Software-only owner, accounting, statistical and complete-update regressions."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8.slot_query_audit import physical_native, physical_work, slot_work
from ncm_lab.block8.slot_query_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, JOBS, PANELS, SCOPES, WRITES, inventory, limits
from ncm_lab.block8.slot_query_qualification import owner_joins
from ncm_lab.block8.slot_query_statistics import localization, margin_contrast, summarize
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.structured_eval.runtime import canonical


def test_new_profile_names_and_complete_finite_schedule_do_not_collide_with_archived_early_arm():
    assert ARMS == ("slotlate", "slotearly") and len(JOBS) == len(set(JOBS)) == 48
    assert set(SCOPES.values()) == set(WRITES)
    assert sum(EVALUATIONS.values()) == 9852 and sum(DIAGNOSTICS.values()) == 3884
    assert sum(CHILDREN.values()) == 18944
    caps = limits()
    assert caps["aggregate_calls"] == 1000000 and caps["aggregate_source_positions"] == 360000000
    assert all(0 < value["per_attempt"] <= value["aggregate"] for value in caps["extra"].values())
    for key, factor in (("geometry_canvases", 1), ("geometry_original_layers", 36), ("geometry_refinements", 32)):
        assert caps["extra"][key]["per_attempt"] >= 3*2*40*factor
        assert caps["extra"][key]["aggregate"] == 704*factor
    projections = [f"backbone.model.layers.{index}.self_attn.{kind}_proj.weight"
                   for index in range(36) for kind in ("q", "v")]
    prior = dict(total_parameters=8250603173, joint_parameters=814842528,
                 joint_names=sorted([*projections, *["native-"+str(i) for i in range(179)], "spatial_state.projection"]))
    selected = inventory(prior)
    assert len(selected["joint_names"]) == 205 and selected["joint_parameters"] == 311542432
    assert len(selected["causal_names"]) == 24 and selected["total_parameters"] == 8250619557
    assert selected["static_joint_bytes"]-selected["weights_bytes"] == 3115462464


def test_actual_fresh_case_joins_and_historical_profile_collision_rejection():
    rosters = {panel: [dict(id=panel+"-"+str(i), role="heldout_sequence" if panel == "sequences" and i < 256 else "fit",
                           variants=dict(legacy=dict(prompt_ids=[1, 4, 7]))) for i in range(count//3)]
               for panel, count in PANELS.items()}
    budget = SimpleNamespace(charge=lambda **amounts: None)
    joined = owner_joins(rosters, {"early-native": 2388, "prior-context": 55798}, budget)
    assert joined["ordinary_context_rows"] == 68038 and joined["child_rows"] == 18944
    assert joined["fixture_only"] and joined["scientific_model_calls"] == 0
    with pytest.raises(ValueError, match="collides"):
        owner_joins(rosters, {"slotearly-native": 1, "prior-context": 58185}, budget)


def test_complete_lease_census_accepts_conservative_source_bound_and_rejects_overflow(monkeypatch):
    from ncm_lab.block8 import slot_query_qualification as qualification
    from ncm_lab.block8.slot_query_plan import SPATIAL_CONDITIONS

    rosters = {panel: dict(cases=[dict(id=panel+"-"+str(i), cap=64,
        role="heldout_sequence" if panel == "sequences" and i < 256 else "fit",
        variants=dict(legacy=dict(prompt_ids=[1, 4, 7]))) for i in range(count//3)])
        for panel, count in PANELS.items()}
    requests = {condition: dict(requests=[dict(recipient="legacy-0", cap=64) for _ in range(count)])
                for condition, count in SPATIAL_CONDITIONS.items()}
    draws = [[dict(id="training", start=0)]*8]*1280
    values = dict(rosters, **requests, draws=draws)
    monkeypatch.setattr(qualification, "bounded_input", lambda ref, budget: values[ref])
    monkeypatch.setattr(qualification, "read_index", lambda *args, **kwargs:
        dict(records=[dict(id="training", prompt_ids=[1, 4, 7])]))
    ordinary, spatial, forced, free = 3284, 3884, 18432, 512
    actual = dict(passes=32680, calls=80*ordinary+8*spatial+forced+8*free,
        source=2832*ordinary+312*spatial+31*forced+312*free,
        answer=192*ordinary+64*spatial+8*forced+64*free,
        canvas=128*ordinary+64*spatial+8*forced+64*free)
    monkeypatch.setattr(qualification, "EXPECTED", dict(actual, source=actual["source"]+584704))
    plan = dict(spatial_state=dict(rosters={key: key for key in rosters},
        interventions={key: key for key in requests}), limits=limits(),
        inventory=dict(joint_parameters=311542432), corpus=None, draws="draws")
    result = qualification.qualify(plan, SimpleNamespace(charge=lambda **amounts: None))
    assert result["clean_evaluation"] == actual and result["source_reservation_slack"] == 584704
    assert result["registered_evaluation_envelope"]["source"] == actual["source"]+584704
    assert result["geometry_observer_reserve"] == dict(calibration_per_attempt=240,
        calibration_attempts=2, gates_and_restores=128, enclosing_canvases=608)
    assert result["scientific_model_calls"] == result["optimizer_updates"] == 0
    for bound in (dict(actual, source=actual["source"]-1), dict(actual, calls=actual["calls"]+1)):
        monkeypatch.setattr(qualification, "EXPECTED", bound)
        with pytest.raises(ValueError, match="prospective complete census"):
            qualification.qualify(plan, SimpleNamespace(charge=lambda **amounts: None))
    monkeypatch.setattr(qualification, "EXPECTED", dict(actual))
    plan["limits"]["extra"]["geometry_canvases"]["per_attempt"] = 160
    with pytest.raises(ValueError, match="calibration geometry"):
        qualification.qualify(plan, SimpleNamespace(charge=lambda **amounts: None))


@pytest.mark.parametrize("interrupted", [False, True])
def test_preparation_source_repair_preserves_prior_artifacts_and_enclosing_budget(tmp_path, interrupted):
    from ncm_lab.block8.slot_query_preparation import preparation_phase
    from ncm_lab.block8.structured_eval.runtime import BudgetStop, Phase, checked, read, reference, write

    caps = dict(read_bytes=16*1024**2, write_bytes=8*1024**2,
                retained_bytes=8*1024**2, files=4096, check_operations=10)
    policy = dict(attempts=2, per_attempt=caps, aggregate={key: 2*value for key, value in caps.items()},
                  wall_seconds=60, stall_seconds=60)
    def first():
        with Phase(tmp_path, "prepare_fixture", canonical("original-source"), policy).open() as budget:
            write(tmp_path/"preparation-attempts/attempt-01/practice-census.json", dict(original=True), budget=budget)
            budget.charge(check_operations=3)
            if interrupted:
                raise RuntimeError("injected plan-preparation failure")
    if interrupted:
        with pytest.raises(RuntimeError, match="injected"):
            first()
    else:
        first()
    prior = reference(tmp_path/"ledgers/prepare_fixture/attempt-01.json")
    with preparation_phase(tmp_path, "prepare_fixture", canonical("repaired-source"), policy) as budget:
        assert budget.record["enclosing_prior_attempts"] == 1
        assert budget.record["enclosing_prior_used"]["check_operations"] == 3
        assert budget.limits["aggregate"]["check_operations"] == 17
        destination = tmp_path/"preparation-attempts"/budget.root.name/budget.path.stem/"practice-census.json"
        write(destination, dict(repaired=True), budget=budget)
        budget.charge(check_operations=4)
    assert checked(prior)["status"] == ("failed" if interrupted else "completed")
    assert read(tmp_path/"preparation-attempts/attempt-01/practice-census.json") == dict(original=True)
    assert read(destination) == dict(repaired=True)
    with pytest.raises(BudgetStop, match="enclosing preparation attempt"):
        with preparation_phase(tmp_path, "prepare_fixture", canonical("third-source"), policy):
            pytest.fail("a source change must retain the complete two-attempt cap")


@pytest.mark.parametrize("arm", ARMS)
def test_independent_fitted_slot_geometry_and_tampered_gradient_port(tmp_path, monkeypatch, arm):
    from ncm_lab.block8 import short_goal_io, slot_query_audit

    batch = [dict(id="record", start=2) for _ in range(8)]
    expected = dict(slot_attention_mask_elements=36*8*13**2,
        slot_geometry_elements=150*8*4096*8, slot_port_calls=16,
        slot_port_gradient_calls=16, state_observation_elements=131088*8)
    mode = arm.removeprefix("slot")
    work = dict(actual=expected, reserved=deepcopy(expected), placement=mode,
        ports={site: dict(gate=int(site == ("entry" if mode == "early" else "late")),
                         relative_offset_norms=[0.]*8) for site in ("entry", "late")})
    observed = dict(slot_query_work=work, native_work=dict(actual=dict(answer_row_layers=8*288)),
                    slot_parameter_change_norm=.01, slot_parameter_norm=.02)
    path = tmp_path/"attempts"/("train_"+arm)/"owned"/"metrics.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(step=1, spatial_state_training=observed))+"\n")
    monkeypatch.setattr(short_goal_io, "read_index", lambda *args, **kwargs:
        dict(records=[dict(id="record", prompt_ids=[1, 4, 7])]))
    monkeypatch.setattr(slot_query_audit, "checked", lambda *args: [batch])
    run = SimpleNamespace(charge=lambda **amounts: None)
    plan = dict(corpus=None, draws=None)
    result = slot_query_audit.fitted_slot_work(tmp_path, run, plan)
    assert result[arm] == dict(expected, executed_updates=1)
    damaged = deepcopy(observed)
    damaged["slot_query_work"]["actual"]["slot_port_gradient_calls"] -= 1
    path.write_text(json.dumps(dict(step=1, spatial_state_training=damaged))+"\n")
    with pytest.raises(ValueError, match="fitting masks"):
        slot_query_audit.fitted_slot_work(tmp_path, run, plan)


@pytest.mark.parametrize("mode", ["early", "late"])
@pytest.mark.parametrize("condition", ["intact", "sham", "zero", "reverse", "crossover", "folded"])
def test_independent_slot_work_transport_and_each_tampered_counter(mode, condition):
    prompt, count = 17, 2
    folded = condition == "folded"
    expected = {} if folded else dict(slot_attention_mask_elements=36*((17+8)**2+(25+8)**2),
        slot_geometry_elements=148*8*4096*2, slot_port_calls=4,
        slot_port_gradient_calls=0, state_observation_elements=0)
    effective = ("late" if mode == "early" else "early") if condition == "crossover" else mode
    active = "entry" if effective == "early" else "late"
    ports = [] if folded else [dict(site=site, mode=effective, condition=condition,
        gate=int(site == active and condition != "zero"), relative_offset_norm=None)
        for _ in range(count) for site in ("entry", "late")]
    work = dict(actual=expected, reserved=deepcopy(expected), ports=ports)
    slot_work(work, prompt, count, mode, condition, folded=folded)
    for key in expected:
        altered = deepcopy(work)
        altered["actual"][key] += 1
        with pytest.raises(ValueError, match="work differs"):
            slot_work(altered, prompt, count, mode, condition, folded=folded)
    shape = physical_native(prompt, count)
    assert shape["answer_row_layers"] == 576 and shape["compact_cells"] == 368
    physical, processed = physical_work(prompt, count, True)
    assert physical["source_positions"] == processed == 58


def sequence_fixture():
    cases, records = [], []
    alphabet = [10, 11, 12, 13, 2]
    for member in range(2):
        tokens = [10+i % 4 for i in range(46)]+[2]
        case = dict(id="member-"+str(member), root_id="root", bank="move", role="heldout_sequence",
                    row=dict(answer_ids=tokens, metadata=dict(pattern="independent", length=46)))
        cases.append(case)
        for start in range(0, 48, 8):
            labels = tokens[start:start+8]
            logits = [[2. if token == expected else 0. for token in alphabet] for expected in labels]
            logits.extend([[0.]*len(alphabet) for _ in range(8-len(labels))])
            records.append(dict(record_id=case["id"], root_id="root", start=start,
                reference_ids=labels, valid_positions=len(labels), predictions=labels+[10]*(8-len(labels)),
                alphabet=alphabet, alphabet_logits=logits))
    return dict(cases=cases), records


def test_child_reductions_keep_partial_terminal_support_and_whole_family_margins():
    roster, records = sequence_fixture()
    intact = summarize(records, roster, [2])
    assert intact["canvases"] == 12 and intact["supported_positions"] == 94
    assert intact["sequence"]["tables"]["move_independent_later"]["late_pairs"]["unequal"]["failures"] == 0
    reversed_records = deepcopy(records)
    for row in reversed_records:
        row["alphabet_logits"][6:8] = row["alphabet_logits"][6:8][::-1]
    reversed_summary = summarize(reversed_records, roster, [2])
    budget = SimpleNamespace(charge=lambda **amounts: None)
    bootstrap = FamilyBootstrap(budget, seed=20261231)
    effect = margin_contrast(intact["margins"], reversed_summary["margins"],
                            dict(root=dict(pattern="independent", length=46)), bootstrap)
    assert effect["families"] == 1 and effect["occasions"] == 8
    assert effect["mean"] == 8 and effect["interval"] == [8., 8.]
    mapped = {row["record_id"]+"/"+str(row["start"]): row for row in records}
    assert localization(mapped, mapped) == dict(matches=94, supported=94, agreement=1.)
    damaged = deepcopy(records)
    damaged[-1]["valid_positions"] += 1
    with pytest.raises(ValueError, match="true support"):
        summarize(damaged, roster, [2])


@pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1", reason="Explicit actual tensor gate")
def test_complete_selected_update_uses_all_native_layers_ports_losses_and_bounded_metrics(block8_fixture, tmp_path):
    from ncm_lab.block8.config import Training
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.block8.interface_training import update
    from ncm_lab.block8.slot_query_training import optimizer_group, select, selected_names
    from ncm_lab.block8.spatial_state_training import optimizer_group as spatial_group
    from ncm_lab.embedded.slot_queries import specification
    from ncm_lab.runtime.io import reference, write_json
    from ncm_lab.stage3.schedule import Schedule
    from ncm_lab.training.optimizer import TiledAdamW
    from test_spatial_state_tensors import fixture_model

    model, settings = fixture_model(block8_fixture["settings"])
    model.architecture = replace(model.architecture, activation_checkpointing=True)
    model.enable_slot_queries(specification("early", model.backbone.config.hidden_size))
    active = select_parameters(model, "joint_copy")
    names = selected_names(model)
    inventory = dict(joint_names=names, joint_parameters=sum(active[name].numel() for name in names),
                     fp32_selected_parameters=sum(active[name].numel() for name in names if active[name].dtype == torch.float32))
    selected = select(model, active, inventory)
    options = Training(steps=1280, head_chunk=8, warmup_steps=20)
    optimizer = TiledAdamW(selected.items(), lr=2e-6, new_lr=2e-5, tile_elements=1048576, observe_group_updates=True)
    spatial_group(model, optimizer)
    optimizer_group(model, optimizer)
    schedule = Schedule(1280, 20)
    peaks = [group["lr"] for group in optimizer.groups]
    rows, batch, targets = {}, [], {}
    for index in range(8):
        key = "software-"+str(index)+"-"+"x"*96
        row = dict(id=key, group_id="root-"+"y"*100, family="maze", split="train", prompt_ids=[1, 4, 7], answer_ids=[8]*7+[2])
        rows[key] = row
        tensor = tmp_path/(str(index)+".pt")
        torch.save(dict(fine=torch.zeros(8, 384)), tensor)
        metadata = tmp_path/(str(index)+".json")
        write_json(metadata, dict(tensor=reference(tensor)))
        targets[key] = reference(metadata)
        batch.append(dict(id=key, record_sha256=canonical(row), start=0, length=8, pool="copy",
            operation=dict(family=row["group_id"], code="near8_eos", quarter=0, sampled_prefix=False,
                           true_parent_length=8, public_goal="near", includes_true_eos=True)))
    plan = dict(optimization=asdict(options), short_goal={}, inventory=inventory, eos_ids=[2], limits=limits(),
        spatial_state=dict(models=dict(slotearly=model.spatial_state.specification())),
        slot_queries=dict(models=dict(slotearly=model.slot_queries.specification())))
    charged = Counter()
    def reserve(key, count):
        assert key in plan["limits"]["extra"] and type(count) is int and count >= 0
        charged[key] += count
    run = SimpleNamespace(plan=plan, reserve=reserve, charge=lambda **amounts: None,
                          meter=SimpleNamespace(check=lambda: None))
    context = SimpleNamespace(model=model, optimizer=optimizer, options=options, settings=settings,
        records=rows, arm="slotearly", schedule=schedule, peaks=peaks, constraints={},
        state=dict(step=0, supervised_positions=0, terminal_anchors=0, views=dict(copy=0, short=0, long=0)))
    target_data = dict(targets=targets, scales={str(level): [1.]*384 for level in range(1, 32, 2)})
    measured = update(run, context, batch, target_data)
    assert measured["step"] == 1 and context.state["supervised_positions"] == 64
    assert context.state["terminal_anchors"] == 8
    work = measured["spatial_state_training"]
    assert work["native_work"]["actual"]["answer_row_layers"] == 8*288
    assert work["original_layer_execution"] == dict(forward=[16]*36, backward=[16]*36)
    assert work["slot_query_work"]["ports"]["entry"]["gate"] == 1
    assert len(work["slot_query_work"]["ports"]["entry"]["relative_offset_norms"]) == 8
    assert len(json.dumps(measured, allow_nan=False).encode())+1000 <= 24000
    assert 24000*1280 < 32*1024**2
    assert model.native_work_observer is model.geometry_observer is model.diagnostic_observer is None
