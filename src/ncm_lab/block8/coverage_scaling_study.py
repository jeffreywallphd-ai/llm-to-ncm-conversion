"""Separate, budgeted128-versus512 coverage workflow after the frozen diagnostic."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import traceback
import uuid

from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import commitment_study as diagnostic
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_data import inventory_rows
from ncm_lab.block8.coverage_scaling_admission import RESERVE_BYTES, STAGING, training_admission
from ncm_lab.block8.coverage_scaling_data import ARMS, prepare_corpus, validate_corpus, paired_draws, audit_draws
from ncm_lab.block8.coverage_scaling_inference import POLICY as INFERENCE_POLICY
from ncm_lab.block8.coverage_scaling_policy import Policy
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference

SCHEMA = 'block8_coverage_scaling_study_v1'
MODULE = 'ncm_lab.block8.coverage_scaling_study'
JOBS = ('qa','targets','initial','replay','expanded','confirm_replay','confirm_expanded',
        'causal_replay','causal_expanded','compare')


def limits():
    value = coverage.limits()
    value.update(per_attempt_storage=180000000000,per_model_storage=200000000000,
        aggregate_storage=200000000000,
        extra=dict(asset_read_bytes=dict(per_attempt=2*1024**4,aggregate=10*1024**4)))
    return value


def metadata_admission(root, *, caps=None):
    """Reserve bounded metadata verification even before the main plan exists."""
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    path = root/'metadata-read-reservations.json'
    caps = dict(per_invocation=2*1024**3,aggregate=256*1024**3,max_invocations=128,
        ledger_bytes=65536) if caps is None else caps
    if (set(caps) != {"per_invocation", "aggregate", "max_invocations", "ledger_bytes"}
            or any(type(value) is not int or value <= 0 for value in caps.values())
            or caps["per_invocation"] * caps["max_invocations"] > caps["aggregate"]):
        raise ValueError("complete finite metadata admission bounds required")
    with runtime.kernel_lock(path.with_suffix('.lock')):
        value = read(path) if path.exists() else dict(caps=caps,attempts={},total=0)
        if (value['caps'] != caps or len(value['attempts']) >= caps['max_invocations']
                or value['total']+caps['per_invocation'] > caps['aggregate']):
            raise BudgetStop('finite scaling metadata verification allowance exhausted')
        value['attempts'][uuid.uuid4().hex] = caps['per_invocation']
        value['total'] += caps['per_invocation']
        if len(json.dumps(value).encode()) > caps['ledger_bytes']:
            raise BudgetStop('finite scaling metadata ledger bytes exhausted')
        atomic_json(path,value)


def selected_inputs(parent,policy):
    parent = Path(parent).resolve()
    plan = runtime.small_json(parent/'plan.json')
    if (plan['schema'] != diagnostic.SCHEMA
            or canonical_hash({k:v for k,v in plan.items() if k != 'identity'}) != plan['identity']):
        raise ValueError('sealed diagnostic basis changed')
    if read(parent/'status.json')['status'] != 'completed':
        raise ValueError('completed four-mode diagnostic required')
    preview = runtime.small_json(parent/'results-diagnostic.json')['result']
    if (len(preview['artifacts']) > 4096
            or sum(Path(r['manifest']).stat().st_size for r in preview['artifacts']) > 256*1024**2):
        raise BudgetStop('finite diagnostic-basis metadata/artifact bound exhausted')
    completed = diagnostic.result(parent,plan)
    if not completed or completed['generation_results'] != 4*completed['conversations']:
        raise ValueError('complete four-mode diagnostic outcomes required')
    origin = read(runtime.checked(plan['inputs']['preparation_inputs']))
    prior = read(runtime.checked(origin['parent']))
    settings = read(runtime.checked(origin['settings']))
    fixture = bool(settings['model'].get('fixture',False))
    basis = parent/'validation/completed-study-audit.json'
    if not fixture:
        audit = read(basis)
        if (policy != Policy() or plan['checkpoint']['sha256'] != preparation.REFERENCE_CHECKPOINT
                or audit['result'] != reference(parent/'results-diagnostic.json')
                or audit['plan'] != reference(parent/'plan.json')
                or audit['actual_model_session_terminal_exit_code'] != 0
                or not audit['all16_registered_contrasts_recomputed']
                or not audit['all_work_caps_and_closed_elapsed_verified']):
            raise ValueError('selected real checkpoint, complete audited basis and full scaling policy required')
    source = read(runtime.checked(prior['corpus']))
    rows = {r['id']:r for r in source['records']}
    ids = {d['id'] for batch in prior['draws']['expanded'] for d in batch if d['pool']=='long'}
    retained = [rows[i] for i in sorted(ids)]
    if any(d['record_sha256'] != canonical_hash(rows[d['id']])
            for batch in prior['draws']['expanded'] for d in batch):
        raise ValueError('retained long draw-bank records changed')
    short = [r for r in source['records'] if r['split']=='shared']
    inputs = dict(schema=SCHEMA+'_inputs',diagnostic=reference(parent/'plan.json'),
        diagnostic_completion=reference(parent/'results-diagnostic.json'),
        basis=reference(basis) if not fixture else None,parent=origin['parent'],
        settings=origin['settings'],checkpoint=plan['checkpoint'],
        expected_initial_fingerprint=origin['expected_fingerprint'],original_dataset=prior['original_dataset'],
        teacher=prior['teacher'],codec=prior['codec'],eos_ids=prior['eos_ids'],asset_root=prior['asset_root'],
        source_corpus=prior['corpus'],retained_ids=sorted(ids),shared_ids=sorted(r['id'] for r in short),
        retained_records_sha256=canonical_hash(retained),short_records_sha256=canonical_hash(short),
        fixture=fixture,policy=asdict(policy),sandbox=preparation.sandbox_identity(),
        reserve_free_bytes=1 if fixture else RESERVE_BYTES)
    return inputs,short,retained,prior


def check_inputs(inputs):
    policy = Policy(**inputs['policy'])
    expected,short,retained,_ = selected_inputs(Path(inputs['diagnostic']['manifest']).parent,policy)
    if any(inputs[k] != v for k,v in expected.items()):
        raise ValueError('scaling diagnostic lineage or retained training bank changed')
    return policy,short,retained


def prepared_result(folder,inputs):
    path = folder/'results-author.json'
    if not path.exists():
        return None
    wrapper = read(path)
    if wrapper['plan_identity'] != inputs['identity'] or wrapper['sha256'] != canonical_hash(wrapper['result']):
        raise ValueError('scaling authoring result changed')
    result = wrapper['result']
    receipt = folder/'attempts/author'/result['attempt']/'receipt.json'
    if not receipt.exists() or read(receipt)['status'] != 'completed':
        return None
    if read(receipt)['result'] != reference(path) or read(receipt)['plan'] != reference(folder/'preparation-inputs.json'):
        raise ValueError('scaling authoring receipt changed')
    for ref in result['artifacts']:
        runtime.checked(ref)
    return result


def prepare(parent,output,policy):
    from ncm_lab.teacher.model import load_tokenizer
    output = Path(output).resolve()
    inputs,short,retained,prior = selected_inputs(parent,policy)
    folder = output/'preparation'
    if (folder/'preparation-inputs.json').exists():
        saved = read(folder/'preparation-inputs.json')
        if any(saved[k] != v for k,v in inputs.items()):
            raise ValueError('immutable scaling preparation inputs changed')
        inputs = saved
    else:
        refs = preparation.discover_inventories(Path(inputs['parent']['manifest']).parent,prior,inputs['fixture'])
        diagnostic_plan = read(runtime.checked(inputs['diagnostic']))
        refs = list({str(Path(r['manifest']).resolve()):r
            for r in [*refs,diagnostic_plan['corpus']]}.values())
        refs.sort(key=lambda r:r['manifest'])
        refs = [r for r in refs if not Path(r['manifest']).is_relative_to(output)]
        if sum(Path(r['manifest']).stat().st_size for r in refs) > 256*1024**2:
            raise BudgetStop('finite scaling inventory input bound exhausted')
        inputs.update(inventories=refs,limits=preparation.limits(),
            inventory_limits=dict(manifests=64,bytes_per_manifest=16*1024**2,
                bytes_per_attempt=1024**3,aggregate_bytes=2*1024**3))
        # The authoring worst-case includes145,536 bounded candidate probes and
        # complete tokenization work; no model calls share this phase allowance.
        inputs['limits'].update(per_attempt_calls=400000,per_model_calls=800000,aggregate_calls=800000)
        inputs['identity'] = canonical_hash(inputs)
        coverage.seal(folder/'preparation-inputs.json',inputs)
    if prepared_result(folder,inputs):
        return inputs
    if len(list((folder/'attempts/author').glob('*'))) >= policy.max_attempts:
        raise BudgetStop('finite scaling authoring retries exhausted')
    run = preparation.PreparationRun(folder,'author',inputs)
    status,value = 'failed',None
    try:
        run.start()
        previous = [row for ref in inputs['inventories'] for row in inventory_rows(run.inventory_read(ref))]
        settings = read(runtime.checked(inputs['settings']))
        tokenizer = load_tokenizer(settings['model'])
        def emit(phase,**fields):
            run.event('preparation_stage',summary=phase)
            run.save(output/'preparation.json',dict(status='preparing',phase=phase,**fields),replace=True)
            print(json.dumps(dict(stage='coverage_scaling_preparation',phase=phase)),flush=True)
        corpus = prepare_corpus(tokenizer,inputs['eos_ids'][0],short,retained,previous,policy,
            inputs['fixture'],run.charge,emit)
        if (folder/'corpus.json').exists():
            if read(folder/'corpus.json') != corpus:
                raise ValueError('immutable previously authored scaling corpus changed')
        else:
            run.save(folder/'corpus.json',corpus)
        value = dict(attempt=run.id,artifacts=[reference(folder/'corpus.json')],
            conversations=len(corpus['records']),model_calls=0)
        publication = dict(plan_identity=inputs['identity'],result=value,sha256=canonical_hash(value))
        run.save(run.path/'publication.json',publication)
        run.save(folder/'results-author.json',publication,replace=(folder/'results-author.json').exists())
        status = 'completed'
    except BaseException as exc:
        status = 'budget_stopped' if isinstance(exc,BudgetStop) else 'failed'
        value = dict(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()[-16000:])
        print(json.dumps(dict(stage='coverage_scaling_preparation',status=status,**value)),flush=True)
    finally:
        status = run.finish(status,value,folder/'preparation-inputs.json')
    if status != 'completed':
        raise ValueError('scaling authoring failed; preserved attempt: '+str(run.path))
    return inputs


def make_plan(parent,output,policy=Policy()):
    output = Path(output).resolve()
    metadata_admission(output)
    with runtime.kernel_lock(output/'writer.lock'):
        if (output/'plan.json').exists():
            path,saved,loaded = load_plan(output)
            lineage = read(runtime.checked(saved['inputs']['lineage']))
            if lineage['diagnostic'] != reference(Path(parent).resolve()/'plan.json') or loaded != policy:
                raise ValueError('cannot retarget an immutable scaling experiment')
            return path
        planning = output/'planning-attempts.json'
        attempts = read(planning) if planning.exists() else []
        if len(attempts) >= 2:
            raise BudgetStop('finite scaling planning retries exhausted')
        attempt = 'planning-'+uuid.uuid4().hex
        for writer in runtime.writers(output,'planning',dict(limits=limits()),attempt):
            runtime.logical_write(writer,32*1024**2)
        attempts.append(dict(attempt=attempt,source=implementation_hash()))
        atomic_json(planning,attempts)
        inputs = prepare(parent,output,policy)
        corpus = read(output/'preparation/corpus.json')
        draws = paired_draws(corpus,policy)
        core = dict(inputs=dict(settings=inputs['settings'],lineage=reference(output/'preparation/preparation-inputs.json')),
            checkpoint=inputs['checkpoint'],expected_initial_fingerprint=inputs['expected_initial_fingerprint'],
            original_dataset=inputs['original_dataset'],teacher=inputs['teacher'],codec=inputs['codec'],
            corpus=reference(output/'preparation/corpus.json'),eos_ids=inputs['eos_ids'],asset_root=inputs['asset_root'],
            policy=asdict(policy),jobs=list(JOBS),draws=draws,draw_audit=audit_draws(corpus,draws,policy),
            arm_record_ids=corpus['arm_record_ids'],sandbox=inputs['sandbox'],
            reserve_free_bytes=inputs['reserve_free_bytes'],limits=limits(),retention=coverage.retention_contract(),
            inference_policy=INFERENCE_POLICY,staging_policy=STAGING,
            origin='software_fixture' if inputs['fixture'] else 'fourfold_hierarchical_block8_coverage',
            initial_executor=runtime.snapshot(output),
            clock_policy='Four-hour durable-progress inactivity; observed elapsed; no absolute-hour cutoff',
            design=dict(primary='Expanded minus replay strict complete-answer accuracy on untouched confirmation',
                initialization='Same fixed expanded endpoint parameters, fresh optimizers',
                geometry='8 committed/physical slots, all32 updates,16 cumulative latent losses',
                intervention='128 retained long problems versus their512-problem superset; matched sealed exposure',
                selection=f'Fixed{policy.steps} endpoints; interim development never selects',
                practical_margin=.05,retention_margin=.05,automatic_winner=None))
        coverage.seal(output/'resolved_config.json',dict(schema=SCHEMA+'_resolved',**core))
        plan = dict(schema=SCHEMA,**core,resolved_config=reference(output/'resolved_config.json'))
        plan['identity'] = canonical_hash(plan)
        coverage.seal(output/'plan.json',plan)
        return output/'plan.json'


def load_plan(output):
    root = Path(output).resolve()
    metadata_admission(root)
    path = root/'plan.json'
    plan = read(path)
    raw = {k:v for k,v in plan.items() if k != 'identity'}
    if plan['schema'] != SCHEMA or canonical_hash(raw) != plan['identity']:
        raise ValueError('sealed scaling plan changed')
    core = {k:v for k,v in raw.items() if k not in ('schema','resolved_config')}
    if read(runtime.checked(plan['resolved_config'])) != dict(schema=SCHEMA+'_resolved',**core):
        raise ValueError('immutable scaling resolved settings changed')
    inputs = read(runtime.checked(plan['inputs']['lineage']))
    if canonical_hash({k:v for k,v in inputs.items() if k != 'identity'}) != inputs['identity']:
        raise ValueError('immutable scaling input bundle changed')
    policy,short,retained = check_inputs(inputs)
    if not prepared_result(root/'preparation',inputs):
        raise ValueError('completed scaling authoring required')
    if (plan['policy'] != inputs['policy'] or plan['limits'] != limits() or plan['jobs'] != list(JOBS)
            or plan['inference_policy'] != INFERENCE_POLICY or plan['staging_policy'] != STAGING
            or plan['origin'] != ('software_fixture' if inputs['fixture'] else 'fourfold_hierarchical_block8_coverage')
            or plan['reserve_free_bytes'] != inputs['reserve_free_bytes']
            or plan['retention'] != coverage.retention_contract()):
        raise ValueError('scaling policy/budgets/precision/staging/retention changed')
    for key in ('checkpoint','expected_initial_fingerprint','original_dataset','teacher','codec','eos_ids','asset_root','sandbox'):
        if plan[key] != inputs[key]:
            raise ValueError('scaling model/teacher/codec/source identity changed')
    if plan['inputs']['settings'] != inputs['settings']:
        raise ValueError('scaling settings source changed')
    if (inputs['limits'] != dict(preparation.limits(),per_attempt_calls=400000,per_model_calls=800000,aggregate_calls=800000)
            or inputs['inventory_limits'] != dict(manifests=64,bytes_per_manifest=16*1024**2,
                bytes_per_attempt=1024**3,aggregate_bytes=2*1024**3)
            or not 1 <= len(inputs['inventories']) <= 64
            or any(Path(r['manifest']).stat().st_size > 16*1024**2 for r in inputs['inventories'])
            or sum(Path(r['manifest']).stat().st_size for r in inputs['inventories']) > 256*1024**2):
        raise ValueError('scaling inventory/preparation limits changed')
    previous = [row for ref in inputs['inventories'] for row in inventory_rows(read(runtime.checked(ref)))]
    corpus = read(runtime.checked(plan['corpus']))
    validate_corpus(corpus,short,retained,previous,policy,inputs['fixture'])
    if (plan['arm_record_ids'] != corpus['arm_record_ids'] or plan['draws'] != paired_draws(corpus,policy)
            or plan['draw_audit'] != audit_draws(corpus,plan['draws'],policy)):
        raise ValueError('scaling paired draw bank or nested memberships changed')
    if corpus['template_sha256'] != read(runtime.checked(plan['original_dataset']))['template_sha256']:
        raise ValueError('original tokenizer template required')
    if (plan['design']['practical_margin'] != .05 or plan['design']['retention_margin'] != .05
            or plan['design']['automatic_winner'] is not None):
        raise ValueError('scaling decision protocol changed')
    from ncm_lab.block8.coverage_seed_study import verified_executor
    verified_executor(root,plan['initial_executor'])
    return path,plan,policy


def result(root,name,plan):
    root = Path(root)
    path = root/f'results-{name}.json'
    if not path.exists():
        return None
    wrapper = runtime.small_json(path)
    if wrapper['plan_identity'] != plan['identity'] or wrapper['sha256'] != canonical_hash(wrapper['result']):
        raise ValueError('sealed scaling result changed')
    value = wrapper['result']
    attempt = value.get('attempt')
    if not isinstance(attempt,str) or not 1 <= len(attempt) <= 128 or Path(attempt).name != attempt:
        raise ValueError('scaling result requires its owning attempt')
    receipt = root/'attempts'/name/attempt/'receipt.json'
    if not receipt.exists() or read(receipt)['status'] != 'completed':
        return None
    closed = read(receipt)
    if (closed['result'] != reference(path) or closed['plan'] != reference(root/'plan.json')
            or closed['attempt'] != attempt or closed['name'] != name or closed['cleanup_errors']):
        raise ValueError('completed scaling receipt/result ownership changed')
    for ref in value.get('artifacts',[]):
        runtime.checked(ref)
    return value


def prerequisites(root,name,plan):
    if name not in JOBS or any(not result(root,n,plan) for n in JOBS[:JOBS.index(name)]):
        raise ValueError('earlier sealed scaling jobs required; confirmation cannot run early')


def execute_job(output,name):
    from ncm_lab.block8.curriculum_training import targets
    from ncm_lab.block8.coverage_training import train
    from ncm_lab.block8.coverage_evaluation import baseline,confirmation
    from ncm_lab.block8.coverage_scaling_evaluation import causal_control,compare
    with runtime.kernel_lock(Path(output)/'worker.lock'):
        path,plan,policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(plan['initial_executor']))['sha256']:
            raise ValueError('use the sealed scaling executor')
        if result(path.parent,name,plan):
            return 0
        prerequisites(path.parent,name,plan)
        if len(list((path.parent/'attempts'/name).glob('*'))) >= policy.max_attempts:
            raise BudgetStop('finite scaling worker retries exhausted')
        run = diagnostic.Run(path.parent,name,plan)
        status,value = 'failed',None
        try:
            run.start()
            # Includes all checkpoint verification/load/fingerprint passes and
            # bounded target rereads. Failed attempts retain the reservation.
            run.reserve('asset_read_bytes',2*1024**4 if name in ARMS else 128*1024**3)
            if name == 'qa':
                value = coverage.qa(run,plan)
            elif name == 'targets':
                value = targets(run,plan)
            elif name == 'initial':
                value = baseline(run,plan,policy,name)
            elif name in ARMS:
                value = train(run,plan,policy,name,admission_fn=training_admission)
            elif name.startswith('confirm_'):
                value = confirmation(run,plan,policy,name.removeprefix('confirm_'))
            elif name.startswith('causal_'):
                value = causal_control(run,plan,policy,name.removeprefix('causal_'))
            else:
                value = compare(run,plan,policy)
            value = dict(value,attempt=run.id)
            publication = dict(plan_identity=plan['identity'],result=value,sha256=canonical_hash(value))
            run.save(run.path/'publication.json',publication)
            target = path.parent/f'results-{name}.json'
            run.save(target,publication,replace=target.exists())
            status = 'completed'
        except BaseException as exc:
            status = 'budget_stopped' if isinstance(exc,BudgetStop) else 'failed'
            value = dict(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()[-16000:])
            print(json.dumps(dict(stage=name,status=status,**value)),flush=True)
        finally:
            status = run.finish(status,value,path)
        return 0 if status == 'completed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--monitor',action='store_true')
    parser.add_argument('--worker',choices=JOBS,help=argparse.SUPPRESS)
    parser.add_argument('--fixture-policy',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.monitor:
            state = coverage.monitor(args.output)
        elif args.worker:
            if not args.execute:
                raise ValueError('worker requires explicit execution')
            return execute_job(args.output,args.worker)
        else:
            if args.parent:
                make_plan(args.parent,args.output,Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy())
            else:
                load_plan(args.output)
            if not args.execute:
                print(json.dumps(dict(status='planned',model_work_started=False)),flush=True)
                return 0
            state = runtime.supervise(args.output,loader=load_plan,jobs=JOBS,worker_module=MODULE)
        return 0 if state['status']=='completed' else 2
    except (ValueError,OSError,BudgetStop,KeyError,TypeError) as exc:
        if not args.worker and not (args.output/'plan.json').exists():
            args.output.mkdir(parents=True,exist_ok=True)
            atomic_json(args.output/'preparation.json',dict(status='failed',phase='preparation',
                error=f'{type(exc).__name__}: {exc}'[:2048]))
        print(json.dumps(dict(status='failed',error=f'{type(exc).__name__}: {exc}')),flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
