"""Fixed-weight Block8 objective/position diagnosis after completed coverage.

No optimizer, downloads, generated code, fresh confirmation probes or model
exports. Small software fixtures do not establish model/research outcomes.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import traceback
import uuid

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ncm_lab.block8 import coverage_scaling_study as scaling
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_study import Run, runtime_signature
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.block8.objective_gradients import copy_gradients, gradient_geometry, slot_observations, summarize_batches
from ncm_lab.block8.opd_training import physical_updates
from ncm_lab.block8.pilot import warm_model
from ncm_lab.block8.runtime import admission
from ncm_lab.block8.training import example_loss
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference

SCHEMA = 'block8_fixed_weight_objective_diagnostic_v1'
MODULE = 'ncm_lab.block8.objective_diagnostic'
JOBS = ('diagnostic',)
COMPONENTS = ('text_ce', 'latent_loss', 'ar_ce', 'objective')


@dataclass(frozen=True)
class Policy:
    records_per_family: int = 4
    short_per_family: int = 1
    batch_size: int = 8
    seed: int = 20261211
    max_attempts: int = 2
    max_stall_seconds: int = 14400
    tile_elements: int = 1048576

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError('positive finite objective diagnostic policy required')
        if (self.records_per_family > 4 or self.short_per_family != 1 or self.batch_size != 8
                or self.max_attempts > 2 or self.max_stall_seconds > 14400 or self.tile_elements > 1048576):
            raise ValueError('objective diagnostic exceeds reviewed limits')


def limits():
    return dict(per_attempt_calls=10000, per_model_calls=20000, aggregate_calls=20000,
        per_attempt_source_positions=5000000, per_model_source_positions=10000000,
        aggregate_source_positions=10000000, per_attempt_answer_canvas=100000,
        per_model_answer_canvas=200000, aggregate_answer_canvas=200000,
        per_attempt_storage=32000000000, per_model_storage=64000000000, aggregate_storage=64000000000,
        per_attempt_writes=128*1024**2, per_model_writes=256*1024**2, aggregate_writes=256*1024**2,
        max_worker_log_bytes=16*1024**2, max_cuda_allocated_bytes=112000000000,
        extra=dict(asset_read_bytes=dict(per_attempt=128*1024**3, aggregate=256*1024**3)))


def small_ref(ref):
    path = Path(ref['manifest'])
    if path.stat().st_size > 16*1024**2:
        raise BudgetStop('bounded objective input metadata exceeded')
    return runtime.small_json(runtime.checked(ref), 16*1024**2)


def basis(parent):
    parent = Path(parent).resolve()
    plan_ref = reference(parent/'plan.json')
    plan = small_ref(plan_ref)
    if (plan['schema'] != scaling.SCHEMA
            or canonical_hash({k:v for k,v in plan.items() if k != 'identity'}) != plan['identity']):
        raise ValueError('sealed completed coverage basis required')
    state = runtime.small_json(parent/'status.json')
    if state['status'] != 'completed' or state['completed'] != list(scaling.JOBS):
        raise ValueError('all coverage stages must close before objective diagnosis')
    completed = {name:scaling.result(parent,name,plan) for name in ('targets','expanded','compare')}
    if not all(completed.values()):
        raise ValueError('closed coverage receipts required')
    settings = small_ref(plan['inputs']['settings'])
    fixture = bool(settings['model'].get('fixture'))
    closure = reference(parent/'validation/completed-study-audit.json') if not fixture else None
    if not fixture:
        proof = small_ref(closure)
        if (plan_ref['sha256'] != '3d144459214ec3996ea485a45a34b0f2d2a6bf7dbd5fa46c3c4921b71ac30093'
                or proof['result'] != reference(parent/'results-compare.json')
                or proof['plan'] != plan_ref or not proof['all5_registered_contrasts_recomputed']
                or proof['actual_controller_terminal_exit_code'] != 0):
            raise ValueError('selected audited real coverage endpoint required')
    final = small_ref(completed['expanded']['evaluations'][-1])
    inputs = dict(parent=plan_ref, completion=reference(parent/'results-compare.json'), closure=closure,
        settings=plan['inputs']['settings'], checkpoint=completed['expanded']['export'],
        expected_fingerprint=final['weights_sha256'], original_dataset=plan['original_dataset'],
        corpus=plan['corpus'], targets=reference(parent/'results-targets.json'), eos_ids=plan['eos_ids'],
        asset_root=plan['asset_root'],
        optimization=asdict(scaling.Policy(**plan['policy']).optimization()), fixture=fixture)
    return inputs


def probe_batches(corpus, policy):
    records = corpus['records']
    if len(records)>2000 or len({r['group_id'] for r in records})!=len(records):
        raise ValueError('bounded whole-group corpus required')
    batches=[]
    for cohort,split in (('fit_long','long_train'),('dev_long','dev'),('rehearsal','shared')):
        rows=[r for r in records if r['split']==split]
        families=sorted({r['family'] for r in rows})
        if len(families)!=(16 if cohort=='rehearsal' else 8):
            raise ValueError('all registered long/short families required')
        selected={f:sorted((r for r in rows if r['family']==f),
            key=lambda r:canonical_hash([policy.seed,cohort,r['id']])) for f in families}
        count=policy.short_per_family if cohort=='rehearsal' else policy.records_per_family
        if any(len(v)<count for v in selected.values()):
            raise ValueError('enough sealed probe groups per family required')
        anchors=('first',) if cohort=='rehearsal' else ('first','terminal')
        for index in range(count):
            for anchor in anchors:
                views=[]
                for family in families:
                    row=selected[family][index]
                    n=len(row['answer_ids'])
                    if not 1<=n<=128 or not row['prompt_ids'] or len(row['prompt_ids'])>256:
                        raise ValueError('bounded actual prompt/answer lengths required')
                    start=0 if anchor=='first' else 8*((n-1)//8)
                    views.append(dict(record_id=row['id'],record_sha256=canonical_hash(row),
                        group_id=row['group_id'],cohort=cohort,family=family,anchor=anchor,
                        start=start,length=min(8,n-start)))
                batches.extend([views[i:i+policy.batch_size] for i in range(0,len(views),policy.batch_size)])
    if sum(map(len,batches))>144:
        raise ValueError('finite probe view allowance exceeded')
    return batches


def core(inputs,policy,executor):
    return dict(inputs=inputs,policy=asdict(policy),limits=limits(),jobs=list(JOBS),
        probes=probe_batches(small_ref(inputs['corpus']),policy),initial_executor=executor,
        asset_root=inputs['asset_root'],
        reserve_free_bytes=1 if inputs['fixture'] else 30000000000,
        runtime=runtime_signature(),origin='software_fixture' if inputs['fixture'] else 'fixed_weight_objective_diagnostic',
        design=dict(optimizer_updates=0,confirmation_used=False,physical_canvas=8,hierarchy_updates=32,
            latent_losses=16,component_gradients=list(COMPONENTS),gradient_backend='unchanged default training SDPA',
            alignment_backend='separate eval-mode uncached MathSDPA; no parity tolerance relaxation',
            weighting='Actual true-label weighted mean within each sealed batch; missing component gradients are zero',
            interpretation='Exploratory probe batches; no quality, speed, architectural mechanism or seed-variance claim'),
        clock_policy='Four-hour durable-progress inactivity; observed elapsed; no absolute-hour cutoff')


def make_plan(parent,output,policy=Policy()):
    output=Path(output).resolve()
    scaling.metadata_admission(output)
    with runtime.kernel_lock(output/'writer.lock'):
        if (output/'plan.json').exists():
            path,plan,loaded=load_plan(output)
            if plan['inputs']['parent']!=reference(Path(parent).resolve()/'plan.json') or loaded!=policy:
                raise ValueError('cannot retarget immutable objective diagnostic')
            return path
        inputs=basis(parent)
        if not inputs['fixture'] and policy!=Policy():
            raise ValueError('real objective probe policy cannot be weakened')
        ledger=output/'planning-attempts.json'
        attempts=read(ledger) if ledger.exists() else []
        if len(attempts)>=2:
            raise BudgetStop('finite objective planning attempts exhausted')
        owner='planning-'+uuid.uuid4().hex
        for writer in runtime.writers(output,'diagnostic',dict(limits=limits()),owner):
            runtime.logical_write(writer,32*1024**2)
        attempts.append(dict(attempt=owner,source=implementation_hash()))
        atomic_json(ledger,attempts)
        value=core(inputs,policy,runtime.snapshot(output))
        coverage.seal(output/'resolved_config.json',dict(schema=SCHEMA+'_resolved',**value))
        plan=dict(schema=SCHEMA,**value,resolved_config=reference(output/'resolved_config.json'))
        plan['identity']=canonical_hash(plan)
        coverage.seal(output/'plan.json',plan)
        return output/'plan.json'


def load_plan(output):
    root=Path(output).resolve()
    scaling.metadata_admission(root)
    plan=runtime.small_json(root/'plan.json')
    raw={k:v for k,v in plan.items() if k!='identity'}
    if plan['schema']!=SCHEMA or canonical_hash(raw)!=plan['identity']:
        raise ValueError('sealed objective plan changed')
    policy=Policy(**plan['policy'])
    inputs=basis(Path(runtime.checked(plan['inputs']['parent'])).parent)
    if not inputs['fixture'] and policy!=Policy():
        raise ValueError('real objective policy changed')
    expected=core(inputs,policy,plan['initial_executor'])
    if (raw!=dict(schema=SCHEMA,**expected,resolved_config=plan['resolved_config'])
            or small_ref(plan['resolved_config'])!=dict(schema=SCHEMA+'_resolved',**expected)):
        raise ValueError('objective source/inputs/probes/budgets/runtime changed')
    verified_executor(root,plan['initial_executor'])
    return root/'plan.json',plan,policy


def completed(root,plan):
    path=Path(root)/'results-diagnostic.json'
    if not path.exists():
        return None
    wrapper=runtime.small_json(path)
    value=wrapper['result']
    if wrapper['plan_identity']!=plan['identity'] or canonical_hash(value)!=wrapper['sha256']:
        raise ValueError('objective result changed')
    owner=value['attempt']
    if not isinstance(owner,str) or Path(owner).name!=owner:
        raise ValueError('objective result owner changed')
    receipt=Path(root)/'attempts/diagnostic'/owner/'receipt.json'
    if not receipt.exists() or read(receipt)['status']!='completed':
        return None
    if read(receipt)['result']!=reference(path) or read(receipt)['plan']!=reference(Path(root)/'plan.json'):
        raise ValueError('objective result closure changed')
    for ref in value['artifacts']:
        runtime.checked(ref)
    return value


def memory_check(run,model):
    device=next(model.parameters()).device
    if device.type=='cuda':
        if torch.cuda.memory_allocated(device)>run.plan['limits']['max_cuda_allocated_bytes']:
            raise BudgetStop('finite objective live CUDA allocation exceeded')
    run.meter.check()


def diagnostic_batch(run,model,views,records,targets,options,policy,eos):
    """Four independent accumulated backwards on identical, fixed parameters."""
    total_positions=sum(v['length'] for v in views)
    native_reference=None
    components,observations={},[]
    initial_cpu=torch.get_rng_state()
    device=next(model.parameters()).device
    initial_cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    try:
        for component in COMPONENTS:
            torch.set_rng_state(initial_cpu)
            if initial_cuda is not None:
                torch.cuda.set_rng_state(initial_cuda,device)
            model.zero_grad(set_to_none=True)
            total_loss=0.
            for view in views:
                row=records[view['record_id']]
                if canonical_hash(row)!=view['record_sha256'] or row['split'] not in ('long_train','dev','shared'):
                    raise ValueError('sealed non-confirmation probe record required')
                start,n=view['start'],view['length']
                answer=row['answer_ids'][start:start+n]
                context=row['prompt_ids']+row['answer_ids'][:start]
                target=small_ref(targets['targets'][row['id']])
                tensor_path=runtime.checked(target['tensor'])
                if tensor_path.stat().st_size>1024**2:
                    raise BudgetStop('bounded frozen fine target tensor exceeded')
                fine=torch.load(tensor_path,map_location='cpu',weights_only=True)['fine']
                if (fine.requires_grad or fine.shape!=(len(row['answer_ids']),model.architecture.latent_width)
                        or not bool(fine.isfinite().all())):
                    raise ValueError('aligned detached frozen fine targets required')
                values=torch.zeros(1,8,fine.shape[-1],device=device,dtype=next(model.parameters()).dtype)
                values[0,:n]=fine[start:start+n].to(values)
                capture=[]
                handle=model.register_forward_hook(lambda _m,_a,out:capture.append(out.answer_states)) if component=='text_ce' else None
                # example_loss always performs both native and causal-auxiliary traversals.
                run.charge(source=len(context)+8,answer=n,canvas=8,steps=1)
                run.charge(source=len(context)+n-1,answer=n,steps=1)
                try:
                    with physical_updates(model):
                        objective,parts,counts=example_loss(model,context,answer,values,targets['scales'],options)
                    loss=objective if component=='objective' else parts[component]
                    if len(counts)!=16 or not bool(loss.isfinite()):
                        raise ValueError('finite all32-update/sixteen-target objective required')
                    if component=='text_ce':
                        run.charge(steps=1)
                        slots=slot_observations(model,capture.pop(),answer,eos)
                        observations.append(dict(view=view,default_training=slots))
                    weight=n/total_positions
                    run.charge(steps=1)
                    (loss*weight).backward()
                    total_loss+=float(loss.detach())*weight
                finally:
                    if handle is not None:
                        handle.remove()
                memory_check(run,model)
            run.charge(steps=1)
            geometry=gradient_geometry(model,native_reference,policy.tile_elements)
            if component=='text_ce':
                run.charge(steps=1)
                native_reference=copy_gradients(model)
            gates=model.gates.grad.detach().float().tolist() if model.gates.grad is not None else None
            components[component]=dict(loss=total_loss,geometry=geometry,gate_gradients=gates,
                objective_weight=dict(text_ce=1.,latent_loss=options.auxiliary_weight,ar_ce=options.ar_weight,objective=1.)[component])
            memory_check(run,model)
        model.zero_grad(set_to_none=True)
        del native_reference
        model.eval()
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            for saved in observations:
                view=saved['view']
                row=records[view['record_id']]
                start,n=view['start'],view['length']
                ids=torch.tensor([row['prompt_ids']+row['answer_ids'][:start]],device=device)
                run.charge(source=ids.shape[1]+8,answer=n,canvas=8,steps=1)
                with physical_updates(model):
                    output=model(ids,torch.ones_like(ids,dtype=torch.bool))
                run.charge(steps=1)
                saved['math_evaluation']=slot_observations(model,output.answer_states,row['answer_ids'][start:start+n],eos)
        return dict(components=components,position_observations=observations,supervised_positions=total_positions)
    finally:
        model.zero_grad(set_to_none=True)
        model.train()
        torch.set_rng_state(initial_cpu)
        if initial_cuda is not None:
            torch.cuda.set_rng_state(initial_cuda,device)


def diagnose(run,plan,policy):
    from ncm_lab.block8.config import Training
    settings=small_ref(plan['inputs']['settings'])
    # Existing admission is conservative about external checkpoint disk staging.
    run.charge_logical(65536)
    run.storage(65536)
    inventory=admission(run,settings,training=False)
    minimum=inventory['minimum_declared_memory_bytes']+2*inventory['weights_bytes']+16*policy.tile_elements
    capacity=inventory['memory_capacity']['effective_capacity_bytes']
    if capacity is None or minimum>capacity or minimum>plan['limits']['max_cuda_allocated_bytes']:
        raise ValueError('fixed weights, current/reference gradients and activation reserve exceed capacity')
    run.save(run.path/'objective-admission.json',dict(declared_minimum_bytes=minimum,
        memory_capacity=capacity,parameter_gradient_copies=2,optimizer_states=0,
        scope='Declared envelope; actual activation/allocator peaks remain measured separately'))
    run.reserve('asset_read_bytes',128*1024**3)
    random.seed(policy.seed)
    torch.manual_seed(policy.seed)
    model,_=warm_model(dict(checkpoint=plan['inputs']['checkpoint'],dataset=plan['inputs']['original_dataset']),settings)
    if getattr(model.backbone.config,'attention_dropout',0)!=0:
        raise ValueError('zero attention dropout required for backend/mode observation')
    fingerprint=model_fingerprint(model,run.meter.check)
    if fingerprint!=plan['inputs']['expected_fingerprint']:
        raise ValueError('fixed broader endpoint fingerprint differs')
    stamp=parameter_stamp(model)
    model.train()
    records={r['id']:r for r in small_ref(plan['inputs']['corpus'])['records']}
    wrapper=small_ref(plan['inputs']['targets'])
    targets=wrapper['result']
    if canonical_hash(targets)!=wrapper['sha256'] or not targets['teacher_frozen'] or not targets['codec_frozen']:
        raise ValueError('closed original frozen targets required')
    options=Training(**plan['inputs']['optimization'])
    if not options.ar_weight or not options.auxiliary_weight:
        raise ValueError('all current objective components required')
    artifacts,measurements=[],[]
    if next(model.parameters()).device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for index,views in enumerate(plan['probes'],1):
        value=diagnostic_batch(run,model,views,records,targets,options,policy,plan['inputs']['eos_ids'])
        path=run.path/f'batch-{index:03d}.json'
        run.save(path,dict(plan=run.plan_ref,weights_sha256=fingerprint,batch=index,**value))
        artifacts.append(reference(path))
        measurements.append(value)
        run.event('objective_probe_batch',completed=index,total=len(plan['probes']),cohort=views[0]['cohort'])
        print(json.dumps(dict(stage='objective_diagnostic',batch=index,total=len(plan['probes']),cohort=views[0]['cohort'])),flush=True)
    if (parameter_stamp(model)!=stamp or any(p.grad is not None for p in model.parameters())
            or model_fingerprint(model,run.meter.check)!=fingerprint):
        raise ValueError('fixed-weight diagnostic modified parameters or left gradients')
    peak=(torch.cuda.max_memory_allocated(next(model.parameters()).device)
        if next(model.parameters()).device.type=='cuda' else None)
    if peak is not None and peak>plan['limits']['max_cuda_allocated_bytes']:
        raise BudgetStop('measured objective CUDA peak exceeds declared allowance')
    run.charge(steps=1)
    summary=summarize_batches(measurements)
    summary_path=run.path/'summary.json'
    run.save(summary_path,dict(cohorts=summary,weights_sha256=fingerprint,
        optimizer_updates=0,interpretation=plan['design']['interpretation'],
        gradient_precision=str(next(model.parameters()).dtype),automatic_recipe_selection=None))
    artifacts.append(reference(summary_path))
    return dict(artifacts=artifacts,weights_sha256=fingerprint,optimizer_updates=0,
        confirmation_used=False,full_parameter_fingerprint_unchanged=True,
        summary=reference(summary_path),actual_cuda_peak_allocated_bytes=peak,
        probe_batches=len(plan['probes']),views=sum(map(len,plan['probes'])),
        scope=plan['design']['interpretation'])


def execute_job(output,name='diagnostic'):
    if name not in JOBS:
        raise ValueError('registered objective diagnostic job required')
    with runtime.kernel_lock(Path(output)/'worker.lock'):
        path,plan,policy=load_plan(output)
        if implementation_hash()!=small_ref(plan['initial_executor'])['sha256']:
            raise ValueError('use sealed objective executor')
        if completed(path.parent,plan):
            return 0
        if len(list((path.parent/'attempts/diagnostic').glob('*')))>=policy.max_attempts:
            raise BudgetStop('finite objective worker retries exhausted')
        run=Run(path.parent,name,plan)
        status,value='failed',None
        try:
            run.start()
            value=dict(diagnose(run,plan,policy),attempt=run.id)
            pub=dict(plan_identity=plan['identity'],result=value,sha256=canonical_hash(value))
            run.save(run.path/'publication.json',pub)
            run.save(path.parent/'results-diagnostic.json',pub,replace=(path.parent/'results-diagnostic.json').exists())
            status='completed'
        except BaseException as exc:
            status='budget_stopped' if isinstance(exc,BudgetStop) else 'failed'
            value=dict(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()[-16000:])
            print(json.dumps(dict(stage=name,status=status,**value)),flush=True)
        finally:
            status=run.finish(status,value,path)
        return 0 if status=='completed' else 2


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--monitor',action='store_true')
    parser.add_argument('--worker',choices=JOBS,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError('worker requires explicit execution')
            return execute_job(args.output,args.worker)
        if args.monitor:
            state=coverage.monitor(args.output)
        else:
            if args.parent:
                make_plan(args.parent,args.output)
            else:
                load_plan(args.output)
            if not args.execute:
                print(json.dumps(dict(status='planned',model_work_started=False)),flush=True)
                return 0
            state=runtime.supervise(args.output,loader=load_plan,jobs=JOBS,worker_module=MODULE)
        return 0 if state['status']=='completed' else 2
    except (ValueError,OSError,BudgetStop,KeyError,TypeError) as exc:
        print(json.dumps(dict(status='failed',error=f'{type(exc).__name__}: {exc}')),flush=True)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
