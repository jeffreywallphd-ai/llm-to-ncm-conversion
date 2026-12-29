"""Owned progress, strict trace recount and isolated train-only fitting fixtures."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import subprocess

import pytest
import torch

from ncm_lab.block8.spatial_state_analysis import StateMeasurements
from ncm_lab.block8.spatial_state_preparation import closed_fit_proofs, isolated_fit_command, progress, stage_fit
from ncm_lab.block8.spatial_state_work import observed
from ncm_lab.block8.structured_eval.runtime import Phase, canonical, checked, read, reference, source_identity, write
from ncm_lab.embedded.relation_input import PublicGraph
from test_spatial_state_fit import certificate


def test_preparation_reports_only_major_stage_and_keeps_finite_owned_receipts(tmp_path,capsys):
    caps = dict(read_bytes=16*2**20,write_bytes=8*2**20,retained_bytes=8*2**20,files=2048)
    policy = dict(attempts=1,per_attempt=caps,aggregate=caps,wall_seconds=30,stall_seconds=30)
    with Phase(tmp_path,"fixture_progress",canonical("software fixture"),policy).open() as budget:
        for stage in ("loading_pinned_tokenizer","certifying_selected_training_graphs","verifying_frozen_contextual_targets","ready"):
            progress(tmp_path,stage,budget)
    assert read(tmp_path/"preparation-progress.json")["stage"]=="ready"
    assert len(capsys.readouterr().out.splitlines())==4
    assert read(tmp_path/"ledgers/fixture_progress/attempt-01.json")["status"]=="completed"


@pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS")!="1",reason="Explicit actual tensor and isolation gate")
def test_state_trace_recounts_actual_tensor_work_and_rejects_each_changed_field(block8_fixture):
    from types import SimpleNamespace
    from test_spatial_state_tensors import fixture_model

    model,_ = fixture_model(block8_fixture["settings"])
    model.requires_grad_(False).eval()
    used = Counter()
    plan = dict(spatial_state=dict(models=dict(spatial=model.spatial_state.specification())))
    run = SimpleNamespace(plan=plan,reserve=lambda key,count:used.update({key:count}))
    context = SimpleNamespace(model=model,arm="spatial")
    with torch.inference_mode(),observed(run,context,expected_views=1,backward=False) as work:
        model(torch.tensor([[1,4,7]]),torch.ones(1,3,dtype=torch.bool))
    body = dict(kind="free",generation=dict(token_ids=[8,2],spatial_state_work=work["spatial_state"]),
                work=dict(backbone_calls=1))
    graph = PublicGraph("graph",("v0","v1","v2"),((0,1,4),),0,(1,2))
    parser = SimpleNamespace(parse=lambda ids:replace(graph,offset=len(ids)-3))
    budget = SimpleNamespace(charge=lambda **amounts:used.update(amounts))
    measurement = StateMeasurements(model.spatial_state.specification()["coefficients"],parser,budget,hidden_width=8)
    case = dict(id="software-graph",variants=dict(legacy=dict(prompt_ids=[1,4,7],answer_ids=[8,2])),
        row=dict(suite="graph",reference="v1",truth=dict(edges=[["v0","v1"]],start="v0",options=["v1","v2"])))
    inspected = measurement.inspect(body,case,"spatial")
    measurement.acquire(case,inspected,arm="spatial")
    assert measurement.scored["spatial/software-graph"]["directed_ordering"]
    for field in ("public_identity","offset","used_read_sha256","first_hits","round_state_bitsets"):
        changed = deepcopy(body)
        changed["generation"]["spatial_state_work"]["observations"][0]["reads"][0][field] = None
        with pytest.raises((ValueError,TypeError)):
            measurement.inspect(changed,case,"spatial")
    changed = deepcopy(body)
    changed["generation"]["spatial_state_work"]["actual"]["processor_calls"] += 1
    with pytest.raises(ValueError,match="recounted"):
        measurement.inspect(changed,case,"spatial")


@pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS")!="1",reason="Explicit actual tensor and isolation gate")
def test_real_train_only_namespace_fitting_and_fresh_replay_exclude_heldout(tmp_path):
    inventory = source_identity()
    assert len(inventory)<=1024
    heldout = tmp_path/"forbidden-heldout.json"
    write(heldout,dict(software_fixture=True,answers="must remain outside the fit mount"))
    cert = write(tmp_path/"training-certificate.json",certificate())
    caps = dict(read_bytes=64*2**20,write_bytes=64*2**20,retained_bytes=64*2**20,files=8192)
    policy = dict(attempts=1,per_attempt=caps,aggregate=caps,wall_seconds=60,stall_seconds=60)
    with Phase(tmp_path,"fixture_staging",canonical("software fixture"),policy).open() as budget:
        staged = stage_fit(tmp_path/"stage",cert,inventory,[str(heldout)],budget,fixture=True)
    owner,source = Path(staged["output"]),Path(staged["source_root"])
    assert (source/"LICENSE").is_file()
    cert = staged["certificate"]
    for replay in (False,True):
        command = isolated_fit_command(owner,source,cert,replay=replay)
        assert str(heldout) not in command and str(tmp_path) not in command
        result = subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
        assert result.returncode==0,result.stdout[-6000:]
    proofs = closed_fit_proofs(owner)
    first,repeated = checked(proofs["fit"]),checked(proofs["replay"])
    assert first["fixture"] and repeated["fixture"] and repeated["fresh_replay"]
    assert first["result"]["sha256"]==repeated["result"]["sha256"]
    assert first["actual_namespaces"]!=repeated["actual_namespaces"]
    assert first["forbidden_paths_absent"]==[str(heldout)] and heldout.exists()
    assert read(owner/"ledgers/state_fit/attempt-01.json")["used"]["state_address_steps"]==512
    assert read(owner/"ledgers/state_fit/attempt-02.json")["used"]["state_transition_steps"]==128


def test_isolation_builder_rejects_aliasing_and_any_nonowned_certificate(tmp_path):
    with pytest.raises(ValueError,match="separate leaves"):
        isolated_fit_command(tmp_path,tmp_path,dict(manifest=str(tmp_path/"training.json")))
    with pytest.raises(ValueError,match="owned train-only"):
        isolated_fit_command(tmp_path/"output",tmp_path/"source",dict(manifest=str(tmp_path/"heldout.json")))


def test_all_ordinary_context_and_diagnostic_joins_and_interrupted_normal_leases(monkeypatch):
    from types import SimpleNamespace
    from ncm_lab.block8 import spatial_state_qualification as qualification
    from ncm_lab.block8.prefix_preparation import reserve_census
    from ncm_lab.block8.spatial_state_plan import CONDITIONS,PANELS,limits

    rosters = {panel:[dict(id=panel+"-"+str(index),cap=16 if index%3 else 8,
        variants=dict(legacy=dict(prompt_ids=[7]*(12+index%5)))) for index in range(count//3)]
        for panel,count in PANELS.items()}
    all_cases = [case for cases in rosters.values() for case in cases]
    requests = {condition:[dict(recipient=all_cases[index]["id"],donor=None,
        cap=8 if condition=="intact" else all_cases[index]["cap"]) for index in range(count)]
        for condition,count in CONDITIONS.items()}
    previous = {}
    groups = {216:("uniform_content_ce","causal_copy","joint_copy","causal_ordinary","joint_ordinary"),
        276:("joint_concentrated","balanced"),420:("crossed","state_supervised"),842:("exposure",),
        906:("learned_relations",),1194:("local","prefix","tied","early"),
        1642:("direct","short_goal","causal","spatial_input")}
    for count,names in groups.items():
        for name in names:
            previous[name+"-native"],previous[name+"-causal"] = 2*count,count
    previous["original-causal"] = 1642
    used = Counter()
    budget = SimpleNamespace(charge=lambda **work:used.update(work))
    joined = qualification.owner_joins(rosters,requests,previous,budget)
    assert joined["ordinary_context_rows"]==58186 and joined["diagnostic_rows"]==5418
    assert joined["fixture_only"] and joined["scientific_model_calls"]==0
    counts = Counter()
    for cases in rosters.values():
        counts.update(reserve_census(cases,(8,8,1)))
    by_id = {case["id"]:case for case in all_cases}
    for rows in requests.values():
        counts.update(reserve_census([dict(by_id[row["recipient"]],cap=row["cap"]) for row in rows],(8,)))
    sources = {panel:dict(cases=cases) for panel,cases in rosters.items()}
    sources.update({condition:dict(requests=rows) for condition,rows in requests.items()})
    sources["fitting-census"] = dict(native_source=4000000,causal_source=3000000,labels=65468)
    monkeypatch.setattr(qualification,"bounded_input",lambda ref,budget:sources[ref])
    plan = dict(limits=limits(),spatial_state=dict(rosters={panel:panel for panel in PANELS},
        interventions={condition:condition for condition in CONDITIONS},
        census=dict(both_arms={key:2*value for key,value in counts.items()},donor_calls_per_arm=1088)),
        short_goal=dict(census="fitting-census"))
    result = qualification.qualify(plan,budget)
    assert result["status"]=="passed" and result["clean_evaluation"]["passes"]==15270
    assert result["interrupted_evaluation"]["passes"]==15271
    assert result["planned_fit"]["calls"]==61440
    missing = dict(rosters,legacy=rosters["legacy"][:-1])
    with pytest.raises(ValueError,match="1642"):
        qualification.owner_joins(missing,requests,previous,budget)
    repeated = deepcopy(requests)
    repeated["zero"][0] = repeated["zero"][1]
    with pytest.raises(ValueError,match="repeat or omit"):
        qualification.owner_joins(rosters,repeated,previous,budget)


def test_cpu_fit_recovery_preserves_a_durable_failed_proof_and_reuses_completed_stages(tmp_path,monkeypatch):
    from ncm_lab.block8 import spatial_state_preparation as preparation

    owner = tmp_path/"software-fault-fixture"
    owner.mkdir()
    cert = write(owner/"training-state-certificate.json",certificate())
    write(owner/"fit-registration.json",dict(schema="block8_spatial_state_fit_registration_v1",certificate=cert,
        source=source_identity(),heldout_rosters_mounted=False,
        host_namespaces={name:"synthetic-parent-namespace" for name in ("mnt","pid","net")},
        forbidden_paths=[str(tmp_path/"absent-heldout-fixture")],fixture=True))
    for name,value in dict(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1").items():
        monkeypatch.setenv(name,value)
    original_write = preparation.write
    def interrupted_write(path,value,**options):
        ref = original_write(path,value,**options)
        if Path(path)==owner/"fit-attempts/attempt-01/proof.json":
            raise RuntimeError("fixture interruption after durable proof")
        return ref
    monkeypatch.setattr(preparation,"write",interrupted_write)
    with pytest.raises(RuntimeError,match="after durable proof"):
        preparation.fit_worker(owner,cert)
    failed = reference(owner/"fit-attempts/attempt-01/proof.json")
    assert read(owner/"ledgers/state_fit/attempt-01.json")["status"]=="failed"
    assert preparation.closed_fit_proofs(owner)=={}
    fitted = preparation.fit_worker(owner,cert)
    assert Path(fitted["manifest"])==owner/"fit-attempts/attempt-02/proof.json"
    assert preparation.fit_worker(owner,cert)==fitted
    replayed = preparation.fit_worker(owner,cert,replay=True)
    assert preparation.fit_worker(owner,cert,replay=True)==replayed
    assert preparation.closed_fit_proofs(owner)==dict(fit=fitted,replay=replayed)
    assert checked(fitted)["result"]["sha256"]==checked(replayed)["result"]["sha256"]
    assert reference(failed["manifest"])==failed and checked(failed)["fixture"] is True
    assert len(list((owner/"ledgers/state_fit").glob("attempt-*.json")))==3
    assert sum(read(path)["used"]["state_address_steps"] for path in (owner/"ledgers/state_fit").glob("attempt-*.json"))==1536
