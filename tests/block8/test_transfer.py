"""Software fixtures check the diagnostic; they do not establish model quality."""

from copy import deepcopy
from dataclasses import replace
import json
import random

import pytest
import torch

from test_curriculum import inputs as _curriculum_inputs, opd_plan as _opd_plan
from ncm_lab.block8 import curriculum as parent_study
from ncm_lab.block8 import transfer as study
from ncm_lab.block8 import transfer_evaluation as evaluation
from ncm_lab.block8.commitment import generate_committing
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.probe_quality import isolated_function_check, sandbox_identity
from ncm_lab.block8.transfer_data import build_cohort, exclusion_key, long_task, validate_cohort, LONG_FAMILIES
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import digest, read, write_json
from ncm_lab.teacher.model import load_original, prediction_states

curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


@pytest.fixture
def inputs(curriculum_inputs,tmp_path):
    parent,_,settings = curriculum_inputs
    for job in parent_study.JOBS:
        assert parent_study.execute_job(parent,job) == 0
    prior = parent_study.load_plan(parent)[1]
    policy = replace(study.Policy(),short_per_family=1,long_per_family=1,generation_cap=8,bootstrap_resamples=32)
    data = build_cohort(fixture_tokenizer(),2,read(prior["corpus"]["manifest"]),short_per_family=1,long_per_family=1,fixture=True)
    for row in data["records"]:
        row["prompt_ids"],row["answer_ids"] = [1,4],[8,9,2]
    fixture = tmp_path/"transfer-fixture.json"
    write_json(fixture,data)
    root = tmp_path/"transfer"
    study.make_plan(parent,root,policy,fixture)
    return root,policy,settings


def test_bounded_disjoint_data_and_long_gold(curriculum_inputs):
    root,_,_ = curriculum_inputs
    prior = parent_study.load_plan(root)[1]
    previous = read(prior["corpus"]["manifest"])
    data = build_cohort(fixture_tokenizer(),2,previous,fixture=True)
    validate_cohort(data,previous,fixture=True)
    assert data["counts"] == dict(new_instances=512,long_composition=128)
    assert not {r["exclusion_key"] for r in data["records"]} & {exclusion_key(r) for r in previous["records"]}
    assert {r["family"] for r in data["records"] if r["cohort"] == "long_composition"} == set(LONG_FAMILIES)
    assert exclusion_key(dict(family="multiply",prompt="Compute 7 times 14.")) == exclusion_key(dict(family="multiply",prompt="Compute 14 times 7."))
    damaged = deepcopy(data)
    damaged["records"][0]["group_id"] = previous["records"][0]["group_id"]
    with pytest.raises(ValueError,match="contract"):
        validate_cohort(damaged,previous,fixture=True)
    for bad in (dict(short_per_family=33),dict(generation_cap=129),dict(max_attempts=3),dict(seed=True)):
        with pytest.raises(ValueError):
            replace(study.Policy(),**bad)


def test_authored_compositional_gold_in_isolated_namespace():
    identity = sandbox_identity()
    for family in LONG_FAMILIES:
        row = long_task(family,0,20261204)
        if row["domain"] == "code":
            result = isolated_function_check(row["answer"],identity,"solve",row["tests"])
            assert result["passed"] and result["tests"] == 8
        elif family == "sort16":
            values = list(map(int,row["answer"].split(",")))
            assert len(values) == 16 and all(a < b for a,b in zip(values,values[1:]))
        elif family == "copy32":
            assert row["prompt"].split(": ")[-1] == row["answer"]
        elif family == "json16":
            assert len(json.loads(row["answer"])["values"]) == 16
        else:
            assert [s[0] for s in row["answer"].split(";")] == list("abcdefgh")


def frozen(curriculum_inputs):
    root,_,settings = curriculum_inputs
    plan = parent_study.load_plan(root)[1]
    model,_ = warm_model(dict(checkpoint=plan["checkpoint"],dataset=plan["original_dataset"]),settings["settings"])
    model.requires_grad_(False).eval()
    return model,settings["settings"]


def test_oracle_actual_lengths_all_updates_and_prefix_geometry(curriculum_inputs,monkeypatch):
    model,_ = frozen(curriculum_inputs)
    original = model.forward_cached_context
    seen,work = [],[]

    def forward(ids,mask,cache,**kwargs):
        assert not kwargs and mask.dtype == torch.bool and bool(mask.all())
        seen.append(ids.tolist()[0])
        out = original(ids,mask,cache)
        assert out.answer_states.shape[1] == 8 and len(out.trace) == 36
        return out

    monkeypatch.setattr(model,"forward_cached_context",forward)
    prompt,answer = [1,4],[8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,2]
    stamp = evaluation.shared.parameter_stamp(model)
    views = evaluation.oracle_native(model,prompt,answer,[],lambda **w:work.append(w))
    assert seen == [prompt+answer[:s] for s in (0,8,16)]
    assert [v["valid_positions"] for v in views] == [8,8,3]
    assert [t for v in views for t in v["reference_ids"]] == answer
    with torch.inference_mode():
        for view,context in zip(views,seen,strict=True):
            ids = torch.tensor([context])
            output = model(ids,torch.ones_like(ids,dtype=torch.bool))
            measured = evaluation.logits_measure(model.backbone.lm_head(output.answer_states)[0],view["reference_ids"],[])
            assert measured["token_ce"] == pytest.approx(view["token_ce"],abs=2e-5)
    assert sum(w["canvas"] for w in work) == 24
    assert evaluation.shared.parameter_stamp(model) == stamp
    assert not any(p.grad is not None or p.requires_grad for p in model.parameters())


def test_observer_has_no_label_length_or_decoding_effect_and_is_removed(curriculum_inputs):
    model,_ = frozen(curriculum_inputs)
    args = (model,[1,4])
    before = len(model.backbone.lm_head._forward_hooks)
    actual,trace = evaluation.traced_native(*args,[8,9,2],16,[2],[0,1,3],128,lambda **_:None)
    changed,_ = evaluation.traced_native(*args,[27]*15+[2],16,[2],[0,1,3],128,lambda **_:None)
    short,_ = evaluation.traced_native(*args,[2],16,[2],[0,1,3],128,lambda **_:None)
    plain = generate_committing(model,[1,4],dict(max_new_tokens=16,max_blocks=2),[2],
        commit_tokens=8,max_context_tokens=128,suppressed_ids=[0,1,3])
    assert actual == changed == short == plain and len(trace) == actual["blocks"]
    assert len(model.backbone.lm_head._forward_hooks) == before

    def fail(**_):
        raise BudgetStop("injected work cap")

    with pytest.raises(BudgetStop):
        evaluation.traced_native(*args,[8,9,2],16,[2],[],128,fail)
    assert len(model.backbone.lm_head._forward_hooks) == before and model.diagnostic_observer is None


def test_original_ar_cache_and_teacher_p_minus_one_alignment(curriculum_inputs):
    _,_,f = curriculum_inputs
    settings = f["settings"]
    teacher = load_original(settings["model"],frozen=True)
    prompt,answer = [1,4],[8,9,10,2]
    with torch.inference_mode():
        states = prediction_states(teacher,prompt,answer)
        for i in range(len(answer)):
            local = teacher.model(input_ids=torch.tensor([prompt+answer[:i]]),use_cache=False).last_hidden_state[0,-1]
            assert torch.allclose(states[i],local,atol=2e-5,rtol=2e-5)
        actual = evaluation.ar_generate(teacher,prompt,8,[2],[0,1,3],128,lambda **_:None)
        tokens = []
        for _ in range(8):
            out = teacher.model(input_ids=torch.tensor([prompt+tokens]),use_cache=False)
            logits = teacher.lm_head(out.last_hidden_state[:,-1])[0].float()
            logits[[0,1,3]] = -torch.inf
            tokens.append(int(logits.argmax()))
            if tokens[-1] == 2:
                break
        assert actual["token_ids"] == tokens
        reference = evaluation.ar_reference(teacher,prompt,answer,[0,1,3],lambda **_:None)
    assert [t for v in reference for t in v["reference_ids"]] == answer
    assert not any(p.requires_grad or p.grad is not None for p in teacher.parameters())


def test_paired_statistics_and_committed_prefix_denominators():
    from ncm_lab.block8.curriculum_data import FAMILIES
    rows = [dict(family=f) for f in FAMILIES for _ in range(2)]
    policy = replace(study.Policy(),bootstrap_resamples=64)
    tied = evaluation.paired_contrast([True]*32,[True]*32,rows,policy,random.Random(1))
    assert tied["interval"][0] < 0 < tied["interval"][1] and tied["exact_mcnemar_p"] == 1
    contrast = evaluation.paired_contrast([True]*32,[False]*8+[True]*24,rows,policy,random.Random(1))
    assert contrast["difference"] == .25 and contrast["new_correct"] == 8 and contrast["lost_correct"] == 0
    record = dict(oracle_views=[dict(start=0,token_ce=[1.,2.,3.],correct=[True,False,False])],
        rollouts={"8":dict(proposal_views=[dict(start=0,token_ce=[2.,4.,90.],committed_reference_positions=2,prefix_matches_reference=False)])})
    value = evaluation.prefix_summary([record])
    assert value["matched_actually_committed_positions"] == value["positions_with_diverged_prefix"] == 2
    assert value["generated_minus_oracle_mean_case_ce"] == value["diverged_prefix_mean_case_ce_gap"] == 1.5
    assert value["oracle_slots"][2]["positions"] == 1


def test_frozen_pipeline_committed_case_resume_and_immutable_outputs(inputs,monkeypatch):
    root,_,_ = inputs
    plan = study.load_plan(root)[1]
    original = study.shared.Run.event

    def interrupt(self,event,**fields):
        original(self,event,**fields)
        if self.name == "direct500" and event == "evaluation_case" and fields["completed"] == 2:
            raise RuntimeError("injected interruption after durable second case")

    assert study.execute_job(root,"original20k") == 0
    monkeypatch.setattr(study.shared.Run,"event",interrupt)
    assert study.execute_job(root,"direct500") == 2
    retained = {p:digest(p) for p in (root/"cases/direct500").glob("*.json")}
    assert len(retained) == 2
    monkeypatch.setattr(study.shared.Run,"event",original)
    for job in study.JOBS[1:]:
        assert study.execute_job(root,job) == 0,job
    assert all(digest(p) == sha for p,sha in retained.items())
    report = study.result(root,"compare",plan)
    assert set(report["primary_new_instances"]) == {"curriculum8_minus_direct8","direct8_minus_direct1","curriculum8_minus_curriculum1"}
    assert all(study.result(root,n,plan)["optimizer_updates"] == 0 for n in study.JOBS)
    snapshots = {p:digest(p) for p in (root/"cases").rglob("*.json")}
    for job in study.JOBS:
        assert study.execute_job(root,job) == 0
    assert all(digest(p) == sha for p,sha in snapshots.items())
    assert len(list((root/"attempts/direct500").glob("*/receipt.json"))) == 2
    preflights = [read(p)["row"]["observer_preflight"] for p in (root/"cases/direct500").glob("*.json")]
    assert sum(v is not None for v in preflights) == 2
    assert all(all(v.values()) for v in preflights if v is not None)


def test_failure_remains_visible_in_step_monitor(inputs,capsys):
    root,_,_ = inputs
    write_json(root/"status.json",dict(status="failed",stage="direct500"))
    write_json(root/"progress-direct500.json",dict(event="evaluation_case",completed=50,total=640))
    assert study.monitor(root,max_polls=1,interval=0)["status"] == "failed"
    assert '"status": "failed"' in capsys.readouterr().out


def test_work_failure_preserves_finite_attempts_and_source_guard(inputs,monkeypatch):
    root,_,_ = inputs
    real_hash = study.implementation_hash
    monkeypatch.setattr(study,"implementation_hash",lambda:"different source")
    with pytest.raises(ValueError,match="sealed"):
        study.execute_job(root,"original20k")
    assert not (root/"attempts/original20k").exists()
    monkeypatch.setattr(study,"implementation_hash",real_hash)
    original = study.shared.Run.charge

    def cap(self,**work):
        original(self,**work)
        raise BudgetStop("injected finite allowance")

    monkeypatch.setattr(study.shared.Run,"charge",cap)
    for _ in range(2):
        assert study.execute_job(root,"original20k") == 2
    with pytest.raises(BudgetStop,match="attempts"):
        study.execute_job(root,"original20k")
    receipts = list((root/"attempts/original20k").glob("*/receipt.json"))
    assert len(receipts) == 2 and all(read(p)["status"] == "budget_stopped" for p in receipts)
