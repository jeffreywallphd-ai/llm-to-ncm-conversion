"""Software fixtures for matched preparation, warm starts, recovery and evaluation."""

from contextlib import closing
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest
import torch

from ncm_lab.block8.pilot import PilotPolicy, execute_stage, load_plan, plan_pilot, writer_lock
from ncm_lab.block8.pilot_data import PilotData, generate_batch, next_batch, number, python_blocks, screen_pair
from ncm_lab.block8.runtime import checked
from ncm_lab.block8.training import load_export
from ncm_lab.block8.workflow import run_workflow
from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.targets import TensorStore, TARGETS
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import digest, read, write_json
from ncm_lab.training.checkpoints import CheckpointReader


def fixture_plan(f, root):
    parent = run_workflow(f["settings"],experiment_dir=root/"parent",execute=True,
                          data_manifest=f["data"],evaluation_manifest=f["evaluation"])
    assert parent["status"] == "completed",parent
    policy = PilotPolicy(training_examples=2,domain_counts=dict(instruction=2),scan_limit=4,candidate_limit=4,
        teacher_batch_size=2,teacher_new_tokens=24,dev_examples=2,short_eval_tokens=16,full_eval_tokens=24,
        steps=2,accumulation=1,validation_interval=1,checkpoint_interval=1,warmup_steps=1,shard_bytes=8192)
    path = plan_pilot(parent["experiment"],root/"pilot",policy)
    return path,policy


@pytest.fixture
def pilot(block8_fixture,tmp_path,monkeypatch):
    import ncm_lab.block8.pilot_data as prepared
    path,policy = fixture_plan(block8_fixture,tmp_path)
    calls = []

    def teacher(model,tokenizer,parents,policy,eos):
        assert not any(p.requires_grad for p in model.parameters())
        calls.extend(p.identity for p in parents)
        return [[8,10,2] for _ in parents]

    monkeypatch.setattr(prepared,"generate_batch",teacher)
    return path,policy,calls


def test_quality_screens_are_explicit_and_never_execute_python(block8_fixture):
    assert number("Answer: \\boxed{1,200.5}") == "2401/2"
    assert number("Answer: \\boxed{\\frac{3}{4}}") == "3/4"
    assert number(r"\boxed{(1,2)}") is None
    assert number(r"\boxed{(12,3)}") is None
    assert number(r"\boxed{\sqrt{2}}") is None
    assert number("Answer: 2 and 3") is None
    assert number(r"\boxed{\text{(D) 9}}") == "9"
    assert number(r"\boxed{50\%}") == "1/2"
    assert number(r"\boxed{\$145.00}") == "145"
    assert number(r"\boxed{220 \text{ minutes}}") == "220"
    assert number("### Answer: **(A) 58** ✅") == "58"
    assert number(r"\boxed{0} and \boxed{2}") is None
    assert number(r"\boxed{2x}") is None
    assert number(r"\boxed{1/0}") is None
    assert number(r"\boxed{2} and \boxed{2}") == "2"
    assert python_blocks("```python\ndef f():\n    return 2\n```")
    assert python_blocks("```python\ndef invalid(:\n```") is None
    assert python_blocks("```python\nimport os\nos.system('never executed')\n```")
    tok = fixture_tokenizer()
    parent = block8_fixture["parents"][0]
    assert screen_pair(parent,[8,9],tok,[2],32)[0] == "no_genuine_eos"
    assert screen_pair(parent,[8]*16+[2],tok,[2],32)[0] == "identical_token_run"
    reason,details = screen_pair(parent,[8,9,2],tok,[2],32)
    assert reason is None and "unmeasured" in details["correctness_scope"]


def test_policy_rejects_nonfinite_or_mismatched_work():
    for kwargs in (dict(training_examples=1),dict(steps=0),dict(teacher_batch_size=0),
                   dict(full_eval_tokens=9),dict(learning_rate=float('nan'))):
        with pytest.raises(ValueError):
            PilotPolicy(**kwargs)


def test_batched_teacher_masks_left_padding_and_preserves_real_eos(block8_fixture):
    from types import SimpleNamespace
    from dataclasses import replace
    parents=[block8_fixture["parents"][0],replace(block8_fixture["parents"][1],prompt_ids=[1,4,5,6,7])]

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
            self.config=SimpleNamespace(vocab_size=32)

        def generate(self,input_ids,attention_mask,generation_config):
            assert input_ids.shape == (2,5)
            assert attention_mask[0].tolist() == [0,0,1,1,1]
            assert generation_config.forced_eos_token_id is None
            return torch.cat([input_ids,torch.tensor([[8,2,0,0],[9,10,11,12]])],dim=1)

    policy=PilotPolicy()
    rows=generate_batch(Teacher(),fixture_tokenizer(),parents,policy,[2])
    assert rows == [[8,2],[9,10,11,12]]


def test_generation_batches_stay_full_after_a_domain_quota(tmp_path):
    from types import SimpleNamespace
    from collections import Counter
    parents={key:SimpleNamespace(source_type="reference",provenance=dict(component_source=(
        "math" if key%2 else "flan"))) for key in range(10)}
    data=SimpleNamespace(parent=parents.__getitem__)
    cursor,batch=next_batch(data,list(parents),0,4,Counter(instruction=1),
                          dict(instruction=1,math=4),tmp_path,{})
    assert cursor==8 and [key for key,_ in batch]==[1,3,5,7]


def test_matched_preparation_frozen_targets_and_answer_alignment(pilot):
    path,policy,calls = pilot
    root = path.parent
    plan = read(path)
    old = {checked(plan[k]):digest(checked(plan[k])) for k in ("parent","checkpoint","dataset","codec","targets")}
    assert execute_stage(root,"prepare") == 0
    assert len(calls) == 2
    value = read(root/"prepared/manifest.json")
    assert value["teacher_frozen"] and value["codec_frozen"] and not value["test_data_used"]
    assert len(value["pairs"]) == policy.training_examples
    assert execute_stage(root,"prepare") == 0
    assert len(calls) == 2
    settings = read(checked(plan["parent_settings"]))
    with closing(BlockDataset(checked(plan["dataset"]),settings)) as data:
        with closing(TensorStore(checked(plan["targets"]),settings,data,TARGETS)) as original:
            a,b = (PilotData(root,arm,data,original) for arm in ("control","distilled"))
            assert a.ids == b.ids
            for key in a.ids["train"]:
                pa,pb = a.parent(key),b.parent(key)
                assert pa.prompt_ids == pb.prompt_ids and pa.group_id == pb.group_id
                assert pa.answer_ids != pb.answer_ids
                assert a.target(key,pa).shape[0] == len(pa.answer_ids)
                assert b.target(key,pb).shape[0] == len(pb.answer_ids)
                assert a.target(key,pa).dtype == b.target(key,pb).dtype == torch.float32
                with pytest.raises(ValueError,match="identity"):
                    b.target(key,pa)
    assert all(digest(p)==sha for p,sha in old.items())


def test_prepare_resumes_a_decision_saved_before_its_pair(pilot,monkeypatch):
    import ncm_lab.block8.pilot as controller
    path,_,calls = pilot
    original = controller.PilotRun.save_json
    failed = False

    def interrupt(self,path,value):
        nonlocal failed
        if Path(path).name.startswith("pair-") and not failed:
            failed = True
            raise RuntimeError("injected pair publication interruption")
        return original(self,path,value)

    monkeypatch.setattr(controller.PilotRun,"save_json",interrupt)
    assert execute_stage(path.parent,"prepare") == 2
    attempts = list((path.parent/"attempts/prepare").iterdir())
    failure = (attempts[0]/"receipt.json").read_bytes()
    generated = len(calls)
    assert execute_stage(path.parent,"prepare") == 0
    assert len(calls) == generated
    assert (attempts[0]/"receipt.json").read_bytes() == failure



def test_revised_screen_preserves_old_pair_but_excludes_it_before_training(pilot,monkeypatch):
    import ncm_lab.block8.pilot as controller
    import ncm_lab.block8.pilot_data as prepared
    path,_,calls = pilot
    original_event=controller.PilotRun.event
    rejected=[]

    def stop_after_pair(self,kind,**fields):
        original_event(self,kind,**fields)
        if kind=="pair_prepared" and not rejected:
            rejected.append(fields["parent"])
            raise RuntimeError("review before training")

    monkeypatch.setattr(controller.PilotRun,"event",stop_after_pair)
    assert execute_stage(path.parent,"prepare")==2
    old=path.parent/"prepared"/f"pair-{rejected[0]}.json"
    old_bytes=old.read_bytes()
    # Represent an implementation-only validator revision without altering old receipts.
    old_validator=prepared.implementation_hash
    original_screen=prepared.screen_pair
    monkeypatch.setattr(prepared,"implementation_hash",lambda:"revised-"+old_validator())

    def revised(parent,*args):
        if parent.identity in calls[:1]:
            return "unsupported_scalar_reference",None
        return original_screen(parent,*args)

    monkeypatch.setattr(prepared,"screen_pair",revised)
    monkeypatch.setattr(controller.PilotRun,"event",original_event)
    assert execute_stage(path.parent,"prepare")==0
    result=read(path.parent/"prepared/manifest.json")
    assert old.read_bytes()==old_bytes
    assert old not in [checked(ref) for ref in result["pairs"]]
    assert len(result["pairs"])==2
    assert len(result["screening_reviews"])==2

def test_both_arms_recover_and_compare_same_development(pilot,monkeypatch):
    import ncm_lab.block8.pilot as controller
    path,policy,_ = pilot
    root = path.parent
    assert execute_stage(root,"prepare") == execute_stage(root,"baseline") == 0
    initial = read(path)["checkpoint"]
    original_event = controller.PilotRun.event
    injected = False

    def stop_after_checkpoint(self,kind,**fields):
        nonlocal injected
        original_event(self,kind,**fields)
        if self.stage == "control" and kind == "recovery_checkpoint" and fields["step"] == 1 and not injected:
            injected = True
            raise RuntimeError("injected training interruption")

    monkeypatch.setattr(controller.PilotRun,"event",stop_after_checkpoint)
    assert execute_stage(root,"control") == 2
    first = read(root/"recovery-control.json")
    checkpoint = CheckpointReader(checked(first["checkpoint"]))
    training = checkpoint.materialize(checkpoint.field("training"))
    assert training["step"] == 1
    assert execute_stage(root,"control") == 0
    executor=read(checked(read(path)["initial_executor"]))
    child=subprocess.run([sys.executable,"-m","ncm_lab.block8.pilot","--output",str(root),"--worker","distilled"],
        env=dict(os.environ,PYTHONPATH=executor["source_root"],NCM_REPO_ROOT=read(path)["asset_root"]),
        capture_output=True,text=True,timeout=120)
    assert child.returncode == 0,child.stdout+child.stderr
    assert execute_stage(root,"compare") == 0
    a,b = (read(root/f"results-{arm}.json") for arm in ("control","distilled"))
    assert a["completed_steps"] == b["completed_steps"] == policy.steps
    assert a["full_backbone_trainable"] and b["full_backbone_trainable"]
    assert not a["teacher_or_codec_loaded_during_training"]
    for result in (a,b):
        model,tokenizer,meta = load_export(checked(result["final_export"]),"cpu")
        assert meta["metadata"]["parent_checkpoint"] == initial
        assert meta["metadata"]["cumulative_completed_steps"] == read(path)["base_completed_steps"]+policy.steps
        assert len(model.architecture.resolutions) == 32

    def draws(arm):
        result={}
        for metric in (root/"attempts"/arm).glob("*/metrics.jsonl"):
            for row in map(json.loads,metric.read_text().splitlines()):
                result[row["step"]]=[(x["parent"],x["relative_offset"]) for x in row["draws"]]
        return result

    assert draws("control") == draws("distilled")
    reports = [read(checked(x["evaluation"])) for x in (a,b)]
    assert [read(checked(r))["row"]["parent"] for r in reports[0]["raw_cases"]] == [
        read(checked(r))["row"]["parent"] for r in reports[1]["raw_cases"]]
    before = {p:digest(p) for p in (root/"ledgers").glob('*.json')}
    assert execute_stage(root,"control") == 0
    assert before == {p:digest(p) for p in (root/"ledgers").glob('*.json')}

    # Compare interrupted recovery against a clean continuation from identical weights.
    clean=plan_pilot(read(path)["parent"]["manifest"],root.parent/"clean",policy).parent
    for stage in ("prepare","baseline","control"):
        assert execute_stage(clean,stage) == 0
    left,_,_=load_export(checked(a["final_export"]),"cpu")
    right,_,_=load_export(checked(read(clean/"results-control.json")["final_export"]),"cpu")
    for name,value in left.state_dict().items():
        assert torch.equal(value,right.state_dict()[name]),name


def test_plan_is_sealed_and_executor_snapshot_verified(pilot):
    path,_,_ = pilot
    original = read(path)
    assert load_plan(path.parent)[1] == original
    original["policy"]["steps"] = 1
    write_json(path,original)
    with pytest.raises(ValueError,match="identity"):
        load_plan(path.parent)


def test_advisory_lock_survives_a_stale_text_file(tmp_path):
    path = tmp_path/"writer.lock"
    path.write_text("999999999")
    with writer_lock(path):
        assert path.read_text() != "999999999"
    with writer_lock(path):
        pass


def test_monitor_is_step_based_and_read_only(tmp_path,monkeypatch,capsys):
    import ncm_lab.block8.pilot as controller
    from ncm_lab.runtime.io import write_json
    write_json(tmp_path/"status.json",dict(status="running",stage="control",stages={}))
    write_json(tmp_path/"plan.json",dict(policy=dict(steps=500)))
    write_json(tmp_path/"progress-control.json",dict(stage="control",event="optimizer_step",attempt="one",step=20))
    folder=tmp_path/"attempts/control/one"
    folder.mkdir(parents=True)
    (folder/"metrics.jsonl").write_text(json.dumps(dict(step=20,losses=dict(text_ce=2.0),progress=dict(
        average_seconds_per_step=42,remaining_seconds=20160,estimate_step=20)))+"\n")
    before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    polls=0

    def stop(_):
        nonlocal polls
        polls+=1
        if polls==3:
            raise KeyboardInterrupt

    monkeypatch.setattr(controller.time,"sleep",stop)
    with pytest.raises(KeyboardInterrupt):
        controller.monitor(tmp_path,follow=True)
    output=capsys.readouterr().out
    assert output.count("pilot_control step 20/500") == 1
    assert "estimate_step=20" in output
    assert before == {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
