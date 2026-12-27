"""Sealed, restartable two-arm warm-start pilot with finite work and durable progress."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager

import torch

from ncm_lab.block8.config import Training
from ncm_lab.block8.data import BlockDataset
from ncm_lab.block8.hierarchy_ablation import AblationPolicy
from ncm_lab.block8.inference_experiment import select_cases
from ncm_lab.block8.pilot_data import PilotData, candidate_order, prepare
from ncm_lab.block8.pilot_eval import evaluate, compare, checked_report
from ncm_lab.block8.runtime import checked, charge_write, admission
from ncm_lab.block8.targets import TensorStore, TARGETS
from ncm_lab.block8.training import EXPORT, _save_candidate, example_loss, load_export
from ncm_lab.monitoring.step_progress import StepEstimate, format_step
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import atomic_json, canonical_hash, digest, implementation_hash, read, reference, write_json
from ncm_lab.stage1.io import WriteMeter
from ncm_lab.stage3.schedule import Schedule
from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
from ncm_lab.training.optimizer import TiledAdamW

STAGES = ("prepare", "baseline", "control", "distilled", "compare")


@dataclass(frozen=True)
class PilotPolicy:
    training_examples: int = 1024
    domain_counts: dict = field(default_factory=lambda:dict(math=512, code=256, instruction=256))
    scan_limit: int = 30000
    candidate_limit: int = 16000
    teacher_batch_size: int = 8
    teacher_new_tokens: int = 256
    dev_examples: int = 64
    short_eval_tokens: int = 256
    full_eval_tokens: int = 1024
    steps: int = 500
    accumulation: int = 16
    validation_interval: int = 100
    checkpoint_interval: int = 100
    warmup_steps: int = 50
    learning_rate: float = 0.000002
    new_learning_rate: float = 0.00002
    shard_bytes: int = 67108864
    seed: int = 17
    selection_seed: int = 20261130
    max_stall_seconds: int = 14400
    max_attempts: int = 3

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name not in {"domain_counts", "learning_rate", "new_learning_rate"} and (type(value) is not int or value <= 0):
                raise ValueError("positive finite pilot policy required: " + name)
        if (sum(self.domain_counts.values()) != self.training_examples
                or any(k not in {"math", "code", "instruction"} or type(v) is not int or v <= 0
                       for k,v in self.domain_counts.items())
                or self.training_examples > 2000 or self.dev_examples > 128
                or self.candidate_limit > 16000 or self.scan_limit > 100000
                or self.teacher_new_tokens > 512 or self.full_eval_tokens > 1024
                or any(x % 8 for x in (self.teacher_new_tokens,self.short_eval_tokens,self.full_eval_tokens))
                or self.short_eval_tokens > self.full_eval_tokens or self.steps > 500
                or self.max_attempts > 3 or self.teacher_batch_size > 16):
            raise ValueError("invalid bounded two-arm pilot policy")
        self.optimization()

    def optimization(self):
        return Training(steps=self.steps, accumulation=self.accumulation, warmup_steps=self.warmup_steps,
                        learning_rate=self.learning_rate,new_learning_rate=self.new_learning_rate,
                        validation_interval=self.validation_interval,checkpoint_interval=self.checkpoint_interval,
                        shard_bytes=self.shard_bytes)


def snapshot_source(output):
    sha = implementation_hash()
    destination = Path(output) / "executors" / sha
    package = Path(__file__).resolve().parents[1]
    if not (destination / "manifest.json").exists():
        files = {}
        for source in sorted(package.rglob("*.py")):
            name = Path("ncm_lab") / source.relative_to(package)
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[str(name)] = digest(target)
        from ncm_lab.runtime.io import root
        for name in ("LICENSE","NOTICE"):
            source = root() / name
            if source.is_file():
                shutil.copy2(source,destination/name)
                files[name] = digest(destination/name)
        write_json(destination / "manifest.json", dict(schema="block8_pilot_executor_v1", sha256=sha,
                   files=files, source_root=str(destination.resolve())), exclusive=True)
    return reference(destination / "manifest.json")


def plan_pilot(experiment, output, policy=PilotPolicy()):
    output, experiment = Path(output).resolve(), Path(experiment).resolve()
    state = read(experiment)
    settings = read(checked(state["settings"]))
    checkpoint = state["selected"]
    export = read(checked(checkpoint))
    if not settings["model"].get("fixture") and export["selected_step"] != 20000:
        raise ValueError("the real pilot requires the completed 20,000-step generator export")
    refs = {}
    for stage,key in (("prepare","dataset"),("targets","targets"),("codec","codec")):
        refs[key] = read(checked(state["stages"][stage]["receipt"]))["result"][key]
        checked(refs[key])
    with closing(BlockDataset(checked(refs["dataset"]), settings)) as data:
        candidates = candidate_order(data, policy)
        dev = select_cases(data, AblationPolicy(examples=policy.dev_examples,
                           candidate_parents=min(1024,len(data.ids["dev"])),seed=policy.selection_seed))
        dev_groups = {row["group_id"] for row in dev}
        if any(data.parent(key).group_id in dev_groups for key in candidates):
            raise ValueError("pilot conversation group crosses training/development")
    asset_root = next((p for p in experiment.parents if (p / ".ncm-lab").exists()), None)
    if asset_root is None:
        from ncm_lab.runtime.io import root
        asset_root = root()
    executor = snapshot_source(output)
    value = dict(schema="block8_two_arm_pilot_plan_v1", parent=reference(experiment),
                 parent_settings=state["settings"], checkpoint=checkpoint, **refs,
                 policy=asdict(policy), optimization=asdict(policy.optimization()),
                 candidates=candidates, dev_cases=dev, teacher=settings["model"],
                 hierarchy_evaluation=dict(examples=min(16,policy.dev_examples),offsets=["first","last"],
                                           conditions=["intact","late_bridges_off","late_compact_off","early_bridges_off"]),
                 teacher_generation=dict(greedy=True, batch_size=policy.teacher_batch_size,
                                        max_new_tokens=policy.teacher_new_tokens, forced_eos=False),
                 eos_ids=settings["model"]["eos_ids"], initial_executor=executor,
                 asset_root=str(asset_root), base_completed_steps=export["selected_step"],
                 origin="software_fixture" if settings["model"].get("fixture") else "real_model",
                 invariant="same initial weights, accepted prompts, loss weights, optimizer/schedule and paired parent/relative-offset draws",
                 target_coordinates="frozen original codec; unchanged original targets reused; changed answers receive new targets",
                 training_selection="development only; short rollouts use a common cap; fixed 500-step finals are compared",
                 limitations=["Reference agreement does not independently prove mathematical correctness.",
                     "Python syntax only; generated Python is never executed on the host.",
                     "Free-form semantic correctness and code functional correctness remain unmeasured.",
                     "This pilot tests data adaptation, not a research benchmark or demonstrated speedup."])
    value = json.loads(json.dumps(value))
    value["identity"] = canonical_hash(value)
    output.mkdir(parents=True,exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("two-arm pilot plan is immutable")
    else:
        write_json(path,value,exclusive=True)
    return path


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = read(path)
    raw = dict(plan)
    identity = raw.pop("identity")
    if canonical_hash(raw) != identity or plan["schema"] != "block8_two_arm_pilot_plan_v1":
        raise ValueError("pilot immutable plan identity differs")
    for key in ("parent","parent_settings","checkpoint","dataset","targets","codec","initial_executor"):
        checked(plan[key])
    policy = PilotPolicy(**plan["policy"])
    if asdict(policy.optimization()) != plan["optimization"]:
        raise ValueError("pilot optimization contract changed")
    return path,plan,policy


def selected_executor(root,plan):
    pointer = Path(root)/"executor-current.json"
    if pointer.exists():
        transition = read(checked(read(pointer)))
        if transition["plan"] != reference(Path(root)/"plan.json") or not transition["reason"].strip():
            raise ValueError("pilot executor transition lacks its sealed contract")
        checked(transition["previous"])
        return transition["executor"]
    return plan["initial_executor"]


def revise_executor(output,reason):
    with writer_lock(Path(output)/"writer.lock"):
        path,plan,_ = load_plan(output)
        executor = snapshot_source(path.parent)
        destination = path.parent/"executor-revisions"/(read(checked(executor))["sha256"]+".json")
        write_json(destination,dict(schema="block8_pilot_executor_transition_v1",plan=reference(path),
                   previous=selected_executor(path.parent,plan),executor=executor,reason=reason,
                   unchanged_semantic_contract=canonical_hash([plan["policy"],plan["optimization"],plan["codec"]])),exclusive=True)
        atomic_json(path.parent/"executor-current.json",reference(destination))
        return reference(destination)


def phase_budget(plan, stage):
    preparation = stage == "prepare"
    storage=10000000000 if preparation else 400000000000 if stage in {"control","distilled"} else 128000000
    return Budget(phase_id="pilot-" + plan["identity"][:20] + "-" + stage,
        max_wall_seconds=43200,max_phase_wall_seconds=129600,enforce_wall_time_limits=False,
        max_steps=5000000 if preparation else 150000,max_phase_steps=15000000 if preparation else 450000,
        max_source_tokens=5000000000 if preparation else 100000000,
        max_phase_source_tokens=15000000000 if preparation else 300000000,
        max_answer_positions=5000000 if preparation else 4000000,
        max_phase_answer_positions=15000000 if preparation else 12000000,
        max_canvas_positions=5000000 if preparation else 4000000,
        max_phase_canvas_positions=15000000 if preparation else 12000000,
        max_storage_bytes=storage,max_phase_storage_bytes=3*storage)


class PilotRun:
    def __init__(self, root, stage, plan, policy):
        self.root,self.stage,self.plan,self.policy = Path(root),stage,plan,policy
        self.plan_ref = reference(self.root / "plan.json")
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        self.path = self.root / "attempts" / stage / self.id
        self.path.mkdir(parents=True)
        self.meter = Meter(phase_budget(plan,stage), self.path, self.root / "ledgers")
        self.meter.write_meter = WriteMeter(dict(ledger=str(self.root / "ledgers" / f"{stage}-writes.json"),
            max_run_bytes=2000000000000,max_phase_bytes=6000000000000), self.id)
        self.progress_path = self.root / f"progress-{stage}.json"
        self.sequence = 0
        self.weights = plan["checkpoint"]
        ordinary_check = self.meter.check_disk

        def reserve_disk(additional=0):
            shared=[]
            if stage == "prepare":
                shared=[self.root/"prepared"]
            elif stage in {"baseline","control","distilled"}:
                shared=[p for p in (self.root/"evaluations").glob("*")
                        if p.name == stage or p.name.startswith(stage+"-")]
            shared_bytes=sum(p.stat().st_size for folder in shared if folder.exists()
                             for p in folder.rglob("*") if p.is_file())
            ordinary_check(additional+shared_bytes)
            minimum = 1 if plan["origin"] == "software_fixture" else 50000000000
            if shutil.disk_usage(self.root).free < minimum + additional:
                raise BudgetStop("pilot free-disk reserve exhausted")

        self.meter.check_disk = reserve_disk
        self.save_json(self.path / "resolved_config.json",dict(plan=self.plan_ref,stage=stage,
                       executor_sha256=implementation_hash(),budget=asdict(self.meter.budget)))

    def save_json(self,path,value):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        payload = len(json.dumps(value).encode()) + 65536
        self.meter.check_disk(payload)
        charge_write(self,payload)
        temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".pending")
        write_json(temporary,value,exclusive=True)
        os.link(temporary,path)  # Atomic publication that cannot replace a sealed record.
        temporary.unlink()
        descriptor = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def event(self,kind,**fields):
        self.sequence += 1
        value = dict(stage=self.stage,event=kind,sequence=self.sequence,attempt=self.id,
                     charged_work=self.meter.used,**fields)
        atomic_json(self.progress_path,value)
        print(json.dumps(value),flush=True)


def prepared_data(root, arm, plan, settings):
    base = BlockDataset(checked(plan["dataset"]), settings)
    targets = TensorStore(checked(plan["targets"]),settings,base,TARGETS)
    try:
        return base,targets,PilotData(root,arm,base,targets)
    except BaseException:
        base.close()
        targets.close()
        raise


def warm_model(plan, settings, *, load_admission=None):
    load_options = {} if load_admission is None else dict(load_admission=load_admission)
    model,tokenizer,export = load_export(checked(plan["checkpoint"]),settings["device"], **load_options)
    meta = export["metadata"]
    if meta["architecture"] != settings["architecture"] or meta["template_sha256"] != read(checked(plan["dataset"]))["template_sha256"]:
        raise ValueError("warm start geometry/template differs")
    model.set_phase("full")
    return model,tokenizer


def train_arm(run, plan, settings, policy, arm):
    base,targets,data = prepared_data(run.root,arm,plan,settings)
    try:
        options = policy.optimization()
        configured = dict(settings,training=asdict(options),identity=plan["identity"],
                          implementation_sha256=implementation_hash())
        admission(run,configured,training=True,kind="generator",data=base)
        torch.manual_seed(policy.seed)
        model,tokenizer = warm_model(plan,settings)
        optimizer = TiledAdamW(model.named_parameters(),lr=options.learning_rate,new_lr=options.new_learning_rate,
                              weight_decay=options.weight_decay,tile_elements=options.optimizer_tile_elements,
                              seed=options.optimizer_seed)
        scheduler = Schedule(policy.steps,policy.warmup_steps,options.minimum_lr_ratio)
        peaks = [g["lr"] for g in optimizer.groups]
        sampler = random.Random(policy.seed)
        prepared = read(run.root / "prepared/manifest.json")
        metadata = dict(schema="block8_pilot_recovery_v1",plan=run.plan_ref,arm=arm,
                        data_sha256=data.sha256,prepared=reference(run.root / "prepared/manifest.json"),
                        parent_checkpoint=plan["checkpoint"],codec=plan["codec"],optimization=asdict(options))
        identity = canonical_hash(metadata)
        state_path = run.root / f"recovery-{arm}.json"
        state = dict(step=0,scheduler=scheduler.state(peaks,0),selected=plan["checkpoint"],
                     best_key=read(checked_report(read(run.root / "results-baseline.json")["evaluation"]))["selection_key"],
                     last_evaluated_step=0,supervised_positions=0,seen_parents=[],seen_views=[])
        state.update(first_block_draws=0,terminal_block_draws=0)
        recovery = None
        if state_path.exists():
            saved = read(state_path)
            recovery = saved["checkpoint"]
            reader = CheckpointReader(checked(recovery),identity=identity,check=run.meter.check)
            if reader.materialize(reader.field("metadata")) != metadata:
                raise ValueError("pilot recovery data/parent/recipe differs")
            reader.load_model(model)
            state = reader.materialize(reader.field("training"))
            if state["scheduler"] != scheduler.state(peaks,state["step"]):
                raise ValueError("pilot recovery schedule differs")
            reader.load_optimizer(optimizer)
            restore_rng(reader.materialize(reader.field("rng")),sampler)
            if saved.get("completed_evaluation",{}).get("step") == state["step"]:
                checked_report(saved["completed_evaluation"]["report"])
                for key in ("selected","best_key","last_evaluated_step"):
                    state[key] = saved[key]
        seen_parents,seen_views = set(state["seen_parents"]),set(map(tuple,state["seen_views"]))
        recoveries = []

        def checkpoint():
            nonlocal recovery
            state["seen_parents"],state["seen_views"] = sorted(seen_parents),sorted(seen_views)
            value = save_checkpoint(run.path / "checkpoints",recovery_payload(model,optimizer,identity,metadata,state,sampler),
                                    meter=run.meter,shard_bytes=options.shard_bytes)
            recovery = reference(value["manifest"])
            atomic_json(state_path,dict(checkpoint=recovery,step=state["step"],selected=state["selected"],
                                       best_key=state["best_key"],last_evaluated_step=state["last_evaluated_step"]))
            run.event("recovery_checkpoint",step=state["step"],checkpoint=recovery)
            recoveries.append(Path(value["manifest"]).parent)
            if len(recoveries) > 2:
                shutil.rmtree(recoveries.pop(0))

        def export(step,report):
            path = run.path / "exports" / f"step-{step:09d}" / "manifest.json"
            if path.exists():
                return reference(path)
            value = read(checked_report(report))
            return _save_candidate(model,configured,data,run,EXPORT,step,value["mean_reference_ce"],
                dict(parent_checkpoint=plan["checkpoint"],base_completed_steps=plan["base_completed_steps"],
                     cumulative_completed_steps=plan["base_completed_steps"]+step,
                     codec=plan["codec"],targets_sha256=digest(run.root / "prepared/manifest.json"),
                     development_selection_key=value["selection_key"],training_arm=arm))

        def validation():
            run.weights = recovery
            cap = policy.full_eval_tokens if state["step"] == policy.steps else policy.short_eval_tokens
            report = evaluate(run,model,tokenizer,data,plan,policy,f"{arm}-step-{state['step']:06d}",cap)
            value = read(checked_report(report))
            if tuple(value["selection_key"]) > tuple(state["best_key"]):
                state["selected"],state["best_key"] = export(state["step"],report),value["selection_key"]
            state["last_evaluated_step"] = state["step"]
            atomic_json(state_path,dict(checkpoint=recovery,step=state["step"],selected=state["selected"],
                best_key=state["best_key"],last_evaluated_step=state["step"],
                completed_evaluation=dict(step=state["step"],report=report)))
            model.train()
            return report

        last_report = None
        if (state["step"] and state["last_evaluated_step"] < state["step"]
                and (state["step"] % policy.validation_interval == 0 or state["step"] == policy.steps)):
            last_report = validation()
        estimator = StepEstimate(policy.steps,state["step"])
        model.train()
        while state["step"] < policy.steps:
            optimizer.zero_grad()
            totals,draws = Counter(),[]
            for _ in range(policy.accumulation):
                key = data.ids["train"][sampler.randrange(len(data.ids["train"]))]
                quantile = sampler.random()
                parent = data.parent(key)
                start = 8 * min(int(quantile * ((len(parent.answer_ids)+7)//8)),(len(parent.answer_ids)-1)//8)
                context,answer = data.view(key,start)
                raw = data.target(key,parent)[start:start+8]
                fine = torch.zeros(1,8,raw.shape[-1],device=settings["device"],dtype=getattr(torch,settings["dtype"]))
                fine[0,:len(answer)] = raw.to(device=fine.device,dtype=fine.dtype)
                run.meter.charge(source=len(context)+8,answer=len(answer),canvas=8,steps=1)
                run.meter.charge(source=len(context)+len(answer)-1,answer=len(answer),steps=1)
                loss,parts,counts = example_loss(model,context,answer,fine,prepared["scales"],options)
                if not bool(torch.isfinite(loss)) or len(counts) != 16:
                    raise ValueError("finite loss and all sixteen frozen cumulative targets required")
                (loss / policy.accumulation).backward()
                for name,value in parts.items():
                    totals[name] += float(value.detach()) / policy.accumulation
                state["supervised_positions"] += len(answer)
                state["first_block_draws"] += int(start == 0)
                state["terminal_block_draws"] += int(start+len(answer) == len(parent.answer_ids))
                seen_parents.add(key)
                seen_views.add((key,start))
                draws.append(dict(parent=key,relative_offset=quantile,start=start))
            gradient = optimizer.check_gradients()
            gate_gradients = model.gates.grad.detach().float().tolist()
            gradient.clip_(options.gradient_clip)
            scheduler.apply(optimizer,peaks,state["step"]+1)
            optimizer.step(gradient)
            optimizer.zero_grad()
            state["step"] += 1
            state["scheduler"] = scheduler.state(peaks,state["step"])
            metric = dict(step=state["step"],losses=dict(totals),gradient_norm=gradient.norm,
                          gate_gradients=gate_gradients,gates=model.gates.detach().float().tolist(),
                          scheduler=state["scheduler"],progress=estimator.advance(state["step"]),
                          supervised_positions=state["supervised_positions"],unique_parents=len(seen_parents),
                          first_block_draws=state["first_block_draws"],terminal_block_draws=state["terminal_block_draws"],
                          unique_block_views=len(seen_views),draws=draws)
            charge_write(run,8192)
            with (run.path / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metric,allow_nan=False)+"\n")
                stream.flush()
            print(format_step("pilot_"+arm,metric,policy.steps),flush=True)
            run.event("optimizer_step",step=state["step"],target=policy.steps)
            if (state["step"] % policy.checkpoint_interval == 0 or state["step"] == policy.steps
                    or state["step"] == min(10,policy.steps)):
                checkpoint()
            if state["step"] % policy.validation_interval == 0 or state["step"] == policy.steps:
                if recovery is None or read(state_path)["step"] != state["step"]:
                    checkpoint()
                last_report = validation()
        if last_report is None:
            last_report = read(state_path)["completed_evaluation"]["report"]
        final = export(policy.steps,last_report)
        return dict(completed_steps=state["step"],cumulative_completed_steps=plan["base_completed_steps"]+state["step"],
                    final_export=final,selected_export=state["selected"],evaluation=last_report,recovery=recovery,
                    data=reference(data.path),supervised_positions=state["supervised_positions"],
                    first_block_draws=state["first_block_draws"],terminal_block_draws=state["terminal_block_draws"],
                    full_backbone_trainable=all(p.requires_grad for p in model.backbone.parameters()),
                    hierarchy_updates=32,teacher_or_codec_loaded_during_training=False)
    finally:
        targets.close()
        base.close()


def _execute_stage(output,stage):
    path,plan,policy = load_plan(output)
    root = path.parent
    executor = read(checked(selected_executor(root,plan)))
    if implementation_hash() != executor["sha256"]:
        raise ValueError("worker must use its registered immutable executor snapshot")
    published = published_result(root,stage)
    if published:
        print(json.dumps(dict(stage=stage,status="reused_completed_stage",result=published)),flush=True)
        return 0
    settings = read(checked(plan["parent_settings"]))
    attempts = root / "attempts" / stage
    if attempts.exists() and len(list(attempts.iterdir())) >= policy.max_attempts:
        raise BudgetStop("pilot stage retry allowance exhausted")
    run = PilotRun(root,stage,plan,policy)
    result = None
    try:
        if stage == "prepare":
            result = prepare(run,plan,settings,policy)
        elif stage == "baseline":
            base,targets,data = prepared_data(root,"control",plan,settings)
            try:
                model,tokenizer = warm_model(plan,settings)
                result = dict(evaluation=evaluate(run,model,tokenizer,data,plan,policy,"baseline",policy.full_eval_tokens))
            finally:
                targets.close()
                base.close()
        elif stage in ("control","distilled"):
            result = train_arm(run,plan,settings,policy,stage)
        elif stage == "compare":
            result = compare(run,{key:read(root/f"results-{key}.json") for key in ("baseline","control","distilled")})
        else:
            raise ValueError("unknown pilot stage")
        status = "completed"
        run.save_json(root / f"results-{stage}.json",result)
    except BaseException as exc:
        status = "budget_stopped" if isinstance(exc,BudgetStop) else "failed"
        result = dict(error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
    finally:
        run.meter.close()
        receipt = dict(schema="block8_pilot_attempt_v1",stage=stage,status=status,result=result,
                       executor_sha256=implementation_hash(),plan=run.plan_ref,charged_work=run.meter.used,
                       elapsed_seconds=run.meter.elapsed_seconds(),wall_policy=run.meter.wall_report())
        if status == "completed":
            receipt["published_result"] = reference(root / f"results-{stage}.json")
        write_json(run.path / "receipt.json",receipt,exclusive=True)
    print(json.dumps(dict(stage=stage,status=status,result=result),indent=2),flush=True)
    return 0 if status == "completed" else 2


def published_result(root,stage):
    root = Path(root)
    path = root / f"results-{stage}.json"
    if not path.exists():
        return None
    for receipt in sorted((root/"attempts"/stage).glob("*/receipt.json"),reverse=True):
        saved = read(receipt)
        if saved["status"] == "completed" and saved.get("published_result"):
            checked(saved["published_result"])
            if read(path) != saved["result"]:
                raise ValueError("published pilot result differs from its attempt receipt")
            return reference(path)
    # A worker can die after writing a result but before sealing its receipt.
    # Preserve that unpublished result and repeat from committed recovery state.
    destination = root / "unpublished" / (stage+"-"+uuid.uuid4().hex+".json")
    destination.parent.mkdir(exist_ok=True)
    path.rename(destination)
    return None


@contextmanager
def writer_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(event="waiting_for_pilot_writer",lock=str(path))),flush=True)
            fcntl.flock(stream,fcntl.LOCK_EX)
        stream.seek(0)
        stream.truncate()
        stream.write(str(os.getpid()))
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def execute_stage(output,stage):
    with writer_lock(Path(output)/"worker.lock"):
        return _execute_stage(output,stage)


def _supervise(output):
    path,plan,policy = load_plan(output)
    root = path.parent
    executor = read(checked(selected_executor(root,plan)))
    for name,sha in executor["files"].items():
        if digest(Path(executor["source_root"]) / name) != sha:
            raise ValueError("snapshotted pilot executor changed")
    status = read(root / "status.json") if (root / "status.json").exists() else dict(status="running",stages={})
    if status.get("error"):
        status.setdefault("failure_history",[]).append(dict(error=status.pop("error"),
            receipt=status.pop("failure_receipt",None)))
    try:
        for stage in STAGES:
            if status["stages"].get(stage) == "completed":
                if not published_result(root,stage):
                    raise ValueError("completed pilot stage result missing")
                continue
            status.update(status="running",stage=stage)
            status["stages"][stage] = "running"
            atomic_json(root / "status.json",status)
            while True:
                existing = list((root / "attempts" / stage).iterdir()) if (root / "attempts" / stage).exists() else []
                if len(existing) >= policy.max_attempts:
                    status.update(status="failed",error="finite stage retries exhausted")
                    break
                env = dict(os.environ,NCM_REPO_ROOT=plan["asset_root"],PYTHONPATH=executor["source_root"],
                           HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
                command = [sys.executable,"-u","-m","ncm_lab.block8.pilot","--output",str(root),"--worker",stage]
                with (root / f"{stage}.log").open("a") as log:
                    child = subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    print(json.dumps(dict(stage=stage,pid=child.pid,log=str(root/f"{stage}.log"))),flush=True)
                    last,changed = None,time.monotonic()
                    try:
                        while child.poll() is None:
                            progress = root / f"progress-{stage}.json"
                            now = digest(progress) if progress.exists() else None
                            ledgers = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in (root/"ledgers").glob("*.json")]
                            marker = now,ledgers
                            if marker != last:
                                last,changed = marker,time.monotonic()
                            if time.monotonic()-changed >= policy.max_stall_seconds:
                                os.killpg(child.pid,signal.SIGINT)
                                try:
                                    child.wait(timeout=30)
                                except subprocess.TimeoutExpired:
                                    os.killpg(child.pid,signal.SIGKILL)
                                    child.wait()
                                raise BudgetStop("pilot four-hour inactivity guard stopped its owned worker")
                            time.sleep(5)
                    finally:
                        if child.poll() is None:
                            os.killpg(child.pid,signal.SIGINT)
                            try:
                                child.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid,signal.SIGKILL)
                                child.wait()
                if child.returncode == 0:
                    result = published_result(root,stage)
                    if not result:
                        raise ValueError("worker exited without a published result")
                    status["stages"][stage] = "completed"
                    status.setdefault("results",{})[stage] = result
                    atomic_json(root / "status.json",status)
                    break
                status["stages"][stage] = "failed"
                latest = max((root/"attempts"/stage).glob("*/receipt.json"),key=lambda p:p.stat().st_mtime_ns,default=None)
                status.update(status="failed",error=read(latest)["result"].get("error") if latest else
                              "worker exited without a sealed receipt")
                if latest:
                    status["failure_receipt"] = reference(latest)
                atomic_json(root / "status.json",status)
                return status  # Preserve retry allowance for a reviewed fix/resume.
            if status["status"] == "failed":
                status["stages"][stage] = "failed"
                atomic_json(root / "status.json",status)
                return status
        status.update(status="completed",comparison=read(root / "results-compare.json")["comparison"])
        atomic_json(root / "status.json",status)
        return status
    except BaseException as exc:
        status.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        atomic_json(root / "status.json",status)
        raise


def supervise(output):
    with writer_lock(Path(output)/"writer.lock"):
        viewer=threading.Thread(target=monitor,args=(output,True),daemon=True,name="pilot-step-viewer")
        viewer.start()
        try:
            return _supervise(output)
        finally:
            viewer.join(timeout=3)


def monitor(output,follow=False):
    root = Path(output)
    seen_stage,seen_metric,seen_detail = None,None,None
    while True:
        status = read(root/"status.json") if (root/"status.json").exists() else dict(status="planned")
        stage = status.get("stage",status["status"])
        if stage != seen_stage:
            print("pilot stage: "+stage,flush=True)
            seen_stage = stage
        progress_path = root/f"progress-{stage}.json"
        if progress_path.exists():
            progress = read(progress_path)
            attempt = progress["attempt"]
            metrics = root/"attempts"/stage/attempt/"metrics.jsonl"
            if metrics.exists() and metrics.stat().st_size:
                with metrics.open("rb") as stream:
                    stream.seek(max(0,metrics.stat().st_size-65536))
                    lines = stream.read().splitlines()
                try:
                    metric = json.loads(lines[-1])
                except (ValueError,IndexError):
                    metric = None
                if metric and seen_metric != (stage,attempt,metric["step"]):
                    print(format_step("pilot_"+stage,metric,read(root/"plan.json")["policy"]["steps"],attempt=attempt),flush=True)
                    seen_metric = stage,attempt,metric["step"]
            detail = None
            if stage == "prepare" and "accepted" in progress:
                detail = ("prepared",progress["accepted"]//64)
                if detail != seen_detail:
                    print(f"matched training pairs: {progress['accepted']}/{progress['target']}",flush=True)
            elif progress["event"] == "evaluation_case":
                detail = (progress["label"],progress["completed"]//16)
                if detail != seen_detail:
                    print(f"evaluation {progress['label']}: {progress['completed']}/{progress['total']}",flush=True)
            if detail is not None:
                seen_detail = detail
        if status["status"] in {"completed","failed","budget_stopped"}:
            print(json.dumps(status,indent=2),flush=True)
            return
        if not follow:
            return
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--experiment",type=Path)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--follow",action="store_true")
    parser.add_argument("--update-executor",metavar="REASON")
    parser.add_argument("--worker",choices=STAGES)
    args = parser.parse_args()
    if args.worker:
        return execute_stage(args.output,args.worker)
    if args.update_executor:
        print(json.dumps(revise_executor(args.output,args.update_executor),indent=2))
        return 0
    if args.follow:
        monitor(args.output,follow=True)
        return 0
    if args.status:
        value = read(args.output/"status.json")
        stage = value.get("stage")
        if stage and (args.output/f"progress-{stage}.json").exists():
            value["progress"] = read(args.output/f"progress-{stage}.json")
        print(json.dumps(value,indent=2))
        return 0
    if args.experiment:
        if (args.output/"plan.json").exists():
            _,existing,_=load_plan(args.output)
            if existing["parent"] != reference(args.experiment):
                raise ValueError("resume parent experiment changed")
        else:
            plan_pilot(args.experiment,args.output)
    if args.execute:
        return 0 if supervise(args.output)["status"] == "completed" else 2
    print(json.dumps(dict(status="planned",plan=str(args.output/"plan.json"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
