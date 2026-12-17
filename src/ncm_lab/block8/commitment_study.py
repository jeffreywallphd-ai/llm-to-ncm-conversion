"""Frozen four-mode diagnosis of full-eight-token hierarchical generation."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import commitment_numerics as numerics
from ncm_lab.block8 import curriculum
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_data import COHORTS
from ncm_lab.block8.commitment_inference import MODES
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = 'block8_commitment_diagnostic_v1'
MODULE = 'ncm_lab.block8.commitment_study'
JOBS = ('diagnostic',)


def runtime_signature():
    import torch
    import transformers
    return dict(python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
        cuda_build=torch.version.cuda, torch_build_sha256=canonical_hash(torch.__config__.show()),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        attention_backends={name: getattr(torch.backends.cuda, name)() for name in
            ('flash_sdp_enabled', 'math_sdp_enabled', 'mem_efficient_sdp_enabled')})


def limits(numerical_policy=None):
    value = dict(per_attempt_calls=600000, per_model_calls=1200000, aggregate_calls=1200000,
        per_attempt_source_positions=340000000, per_model_source_positions=680000000,
        aggregate_source_positions=680000000, per_attempt_answer_canvas=1000000,
        per_model_answer_canvas=2000000, aggregate_answer_canvas=2000000,
        per_attempt_storage=2000000000, per_model_storage=4000000000, aggregate_storage=4000000000,
        per_attempt_writes=4000000000, per_model_writes=8000000000, aggregate_writes=8000000000,
        max_worker_log_bytes=32 * 1024**2, max_worker_log_bytes_per_invocation=16 * 1024**2,
        max_live_parameter_bytes=20000000000, max_cuda_allocated_bytes=40000000000,
        extra=dict(backbone_calls=dict(per_attempt=500000, aggregate=1000000),
            asset_read_bytes=dict(per_attempt=128 * 1024**3, aggregate=256 * 1024**3)))
    if numerical_policy is not None:
        numerics.validate(numerical_policy)
        value.update(max_live_parameter_bytes=40000000000, max_cuda_allocated_bytes=48000000000)
    return value


def parity_contract(corpus):
    prefixes = []
    for family in sorted({r['family'] for r in corpus['records'] if r['cohort'] == 'held_in_long'}):
        for cohort in ('held_in_long', 'fresh_long_canonical'):
            row = min((r for r in corpus['records'] if r['cohort'] == cohort and r['family'] == family),
                key=lambda r: r['id'])
            if len(row['answer_ids']) <= 8:
                raise ValueError('registered parity prefixes require genuine multi-block long references')
            for start in (0, 8):
                prefixes.append(dict(id=row['id'] + '-' + str(start), case_id=row['id'], start=start,
                    group_id=row['group_id'], family=family, cohort=cohort))
    if len(prefixes) != 32:
        raise ValueError('exactly32 balanced matching parity prefixes required')
    return dict(prefixes=prefixes, absolute_tolerance=.08, relative_tolerance=.02,
        modes=['native', 'adapted_ar', 'original_ar'], require_zero_outside_tolerance=True,
        require_zero_argmax_disagreements=True, precedes_complete_rollouts=True)


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('immutable diagnostic plan artifact changed')
    else:
        write_json(path, value, exclusive=True)


def core_contract(inputs, corpus, prep_path, numerical_policy=None):
    value = dict(inputs=dict(settings=inputs['settings'], preparation_inputs=reference(prep_path / 'preparation-inputs.json')),
        preparation=reference(prep_path / 'results-preparation.json'), checkpoint=inputs['checkpoint'],
        expected_fingerprint=inputs['expected_fingerprint'], original_dataset=inputs['original_dataset'],
        corpus=reference(prep_path / 'corpus.json'), eos_ids=inputs['eos_ids'], asset_root=inputs['asset_root'],
        sandbox=inputs['sandbox'], policy=inputs['policy'], limits=limits(numerical_policy), jobs=list(JOBS), modes=list(MODES),
        parity=parity_contract(corpus), reserve_free_bytes=inputs['reserve_free_bytes'],
        runtime=runtime_signature(),
        origin='software_fixture' if inputs['fixture'] else 'frozen_hierarchical_block8_commitment_diagnostic',
        design=dict(primary='native8-minus-adapted_ar/fresh_long_canonical',
            contrasts=16, conversations=len(corpus['records']), logical_groups=corpus['logical_groups'],
            training=False, optimizer_updates=0, native_canvas=8, native_hierarchy_updates=32,
            generation='greedy; strict original answer contracts and genuine EOS; AR controls never repair native',
            weighting='Family-stratified whole logical problems; paired wording is dependent',
            source_selection='Fixed reference20261206 expanded endpoint; no score-based winner'),
        clock_policy='Four-hour durable-progress inactivity; elapsed observations; no absolute-hour cutoff')
    if numerical_policy is not None:
        value.update(numerics=numerical_policy, numerical_policy_selection=reference(
            prep_path.parent / 'numerical-policy.json'))
    return value


def make_plan(output, numerical_policy=None):
    output = Path(output).resolve()
    with runtime.kernel_lock(output / 'writer.lock'):
        if (output / 'plan.json').exists():
            path, plan, _ = load_plan(output)
            if numerical_policy is not None and plan.get('numerics', {}).get('id') != numerical_policy:
                raise ValueError('cannot change the numerical policy of an existing diagnostic')
            return path
        inputs, corpus, _ = preparation.load_prepared(output / 'preparation')
        selection = output / 'numerical-policy.json'
        selected = read(selection) if selection.exists() else None
        if numerical_policy is not None:
            if numerical_policy != numerics.POLICY_ID:
                raise ValueError('unregistered frozen diagnostic numerical policy')
            if selected is not None and selected != numerics.contract():
                raise ValueError('immutable diagnostic numerical selection changed')
            selected = numerics.contract()
        if selected is not None:
            numerics.validate(selected)
        caps = limits(selected)
        # Two bounded metadata-only planning attempts; no model/optimizer work.
        ledger = output / 'planning-attempts.json'
        attempts = read(ledger) if ledger.exists() else []
        if len(attempts) >= 2:
            raise BudgetStop('finite diagnostic plan-preparation attempts exhausted')
        attempt = 'planning-' + uuid.uuid4().hex
        for writer in runtime.writers(output, 'diagnostic', dict(limits=caps), attempt):
            runtime.logical_write(writer, 32 * 1024**2)
        attempts.append(dict(attempt=attempt, source=implementation_hash()))
        atomic_json(ledger, attempts)
        if selected is not None:
            seal(selection, selected)
        core = core_contract(inputs, corpus, output / 'preparation', selected)
        core['initial_executor'] = runtime.snapshot(output)
        seal(output / 'resolved_config.json', dict(schema=SCHEMA + '_resolved', **core))
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(output / 'resolved_config.json'))
        plan['identity'] = canonical_hash(plan)
        seal(output / 'plan.json', plan)
        if runtime.tree_bytes(output) > caps['per_attempt_storage']:
            raise BudgetStop('diagnostic plan storage allowance exhausted')
        return output / 'plan.json'


def load_plan(output):
    root = Path(output).resolve()
    path = root / 'plan.json'
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != 'identity'}
    if plan['schema'] != SCHEMA or canonical_hash(raw) != plan['identity']:
        raise ValueError('sealed diagnostic plan changed')
    core = {k: v for k, v in raw.items() if k not in ('schema', 'resolved_config')}
    if read(runtime.checked(plan['resolved_config'])) != dict(schema=SCHEMA + '_resolved', **core):
        raise ValueError('immutable diagnostic resolved settings changed')
    inputs, corpus, policy = preparation.load_prepared(root / 'preparation')
    selected = read(runtime.checked(plan['numerical_policy_selection'])) if 'numerics' in plan else None
    if selected != plan.get('numerics'):
        raise ValueError('diagnostic numerical policy selection changed')
    expected = core_contract(inputs, corpus, root / 'preparation', selected)
    if {k: v for k, v in core.items() if k != 'initial_executor'} != expected:
        raise ValueError('diagnostic data/model/geometry/scorer/budget contract changed')
    verified_executor(root, plan['initial_executor'])
    return path, plan, policy


class Run(curriculum.Run):
    def storage(self, additional):
        # Reserve bounded growth for the two persistent extra-counter files.
        super().storage(additional + 16384)

    def markdown(self, path, text):
        path = Path(path)
        size = len(text.encode())
        if size > 1024**2:
            raise BudgetStop('bounded diagnostic report allowance exhausted')
        self.storage(2 * size + 4096)
        if sum(self.shared_sizes.values()) + size > self.plan['limits']['per_attempt_storage']:
            raise BudgetStop('diagnostic report per-attempt storage exhausted')
        with ExitStack() as stack:
            for writer in self.writers:
                stack.enter_context(writer.account(path, size + 4096))
            with path.open('x') as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        self.shared_sizes[str(path)] = size

    def reserve(self, key, count):
        if key not in self.plan['limits']['extra'] or type(count) is not int or count < 0:
            raise ValueError('bounded explicit diagnostic reservation required')
        self.meter.check()
        caps = self.plan['limits']['extra'][key]
        path = self.root / 'ledgers' / (key + '.json')
        with runtime.kernel_lock(path.with_suffix('.lock')):
            state = read(path) if path.exists() else dict(caps=caps, attempts={}, total=0)
            own = state['attempts'].get(self.id, 0)
            if (state['caps'] != caps or own + count > caps['per_attempt']
                    or state['total'] + count > caps['aggregate']):
                raise BudgetStop('finite diagnostic ' + key + ' allowance exhausted')
            state['attempts'][self.id] = own + count
            state['total'] += count
            encoded = len(json.dumps(state, indent=2).encode()) + 1
            if encoded > 4096:
                raise BudgetStop('bounded diagnostic reservation metadata exhausted')
            previous = self.shared_sizes.get(str(path), 0)
            if sum(self.shared_sizes.values()) - previous + encoded > self.plan['limits']['per_attempt_storage']:
                raise BudgetStop('diagnostic counter per-attempt storage exhausted')
            # Exact logical metadata plus bounded atomic staging allowance;
            # avoids a filesystem-tree walk on every decoder-layer hook.
            self.charge_logical(2 * encoded)
            atomic_json(path, state)
            self.shared_sizes[str(path)] = encoded


def result(root, plan):
    path = Path(root) / 'results-diagnostic.json'
    if not path.exists():
        return None
    value = runtime.small_json(path)
    if value['plan_identity'] != plan['identity'] or value['sha256'] != canonical_hash(value['result']):
        raise ValueError('diagnostic result changed')
    payload = value['result']
    receipt_path = Path(root) / 'attempts/diagnostic' / payload['attempt'] / 'receipt.json'
    if not receipt_path.exists() or read(receipt_path)['status'] != 'completed':
        return None
    receipt = read(receipt_path)
    if receipt['plan'] != reference(Path(root) / 'plan.json') or receipt['result'] != reference(path):
        raise ValueError('diagnostic completed receipt changed')
    for ref in payload['artifacts']:
        runtime.checked(ref)
    return payload


def report_text(analysis):
    lines = ['# Frozen hierarchical Block8 commitment diagnostic', '',
        'All modes use fixed weights, the same prompts and strict complete-answer scoring with genuine EOS.', '',
        '| Cohort | Native8 | Native1 | Adapted AR | Original AR | Cases |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for cohort in COHORTS:
        counts = [analysis['summaries'][mode][cohort]['complete_correct'] for mode in MODES]
        n = analysis['summaries']['native8'][cohort]['conversations']
        lines.append('| ' + ' | '.join([cohort, *map(str, counts), str(n)]) + ' |')
    lines.extend(['', 'Wording variants share logical problems and are not independent extra cases.', '',
        '## Primary comparison', ''])
    primary = analysis['contrasts']['fresh_long_canonical/native8-minus-adapted_ar']
    low, high = primary['interval95']
    lines.append(f"Native8 minus adapted AR: {100 * primary['difference']:.2f} percentage points; "
        f"descriptive paired95% interval [{100 * low:.2f}, {100 * high:.2f}]; "
        f"{primary['gains']} gains/{primary['losses']} losses across {primary['logical_groups']} groups.")
    lines.extend(['', '## Interpretation limits', '', *['- ' + v for v in analysis['limitations']], ''])
    return '\n'.join(lines)


def execute_job(output, name='diagnostic'):
    from ncm_lab.block8.commitment_evaluation import execute
    from ncm_lab.block8.commitment_statistics import analyze
    if name != 'diagnostic':
        raise ValueError('one finite diagnostic job contains all modes and statistics')
    with runtime.kernel_lock(Path(output) / 'worker.lock'):
        path, plan, policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(plan['initial_executor']))['sha256']:
            raise ValueError('use the sealed diagnostic executor')
        if result(path.parent, plan):
            return 0
        if len(list((path.parent / 'attempts/diagnostic').glob('*'))) >= policy.max_attempts:
            raise BudgetStop('finite overall diagnostic retry allowance exhausted')
        run = Run(path.parent, 'diagnostic', plan)
        status, value = 'failed', None
        try:
            run.start()
            corpus = read(runtime.checked(plan['corpus']))
            outputs = execute(run, plan, policy, corpus)
            run.event('analyzing_paired_outcomes', contrasts=16)
            analysis = analyze(corpus, outputs, policy, run.charge)
            run.save(run.path / 'analysis.json', analysis)
            run.markdown(run.path / 'report.md', report_text(analysis))
            artifacts = [reference(run.path / 'analysis.json'), reference(run.path / 'report.md')]
            from ncm_lab.block8.commitment_evaluation import case_path, parity_path
            artifacts.extend(reference(case_path(run.root, mode, row)) for mode in MODES for row in corpus['records'])
            artifacts.extend(reference(parity_path(run.root, mode, prefix))
                for mode in plan['parity']['modes'] for prefix in plan['parity']['prefixes'])
            if plan.get('numerics'):
                artifacts.extend(reference(run.root / 'model-identities' / (name + '.json'))
                    for name in ('adapted', 'original'))
            value = dict(attempt=run.id, analysis=artifacts[0], report=artifacts[1], artifacts=artifacts,
                conversations=len(corpus['records']), generation_results=len(corpus['records']) * 4,
                logical_groups=corpus['logical_groups'], optimizer_updates=0,
                training=False, hierarchy_preserved=True, automatic_winner=None)
            wrapper = dict(plan_identity=plan['identity'], result=value, sha256=canonical_hash(value))
            run.save(run.path / 'publication.json', wrapper)
            run.save(path.parent / 'results-diagnostic.json', wrapper, replace=(path.parent / 'results-diagnostic.json').exists())
            status = 'completed'
        except BaseException as exc:
            status = 'budget_stopped' if isinstance(exc, BudgetStop) else 'failed'
            value = dict(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-16000:])
            print(json.dumps(dict(event='diagnostic_failure', **value)), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == 'completed' else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--numerics', choices=(numerics.POLICY_ID,),
        help='explicit matched FP32 policy for a new frozen diagnostic')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', choices=JOBS, help=argparse.SUPPRESS)
    parser.add_argument('--fixture-policy', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError('worker requires explicit execution')
            return execute_job(args.output, args.worker)
        if (args.output / 'plan.json').exists() and args.execute:
            raw = runtime.small_json(args.output / 'plan.json')
            if raw['schema'] != SCHEMA or canonical_hash({k: v for k, v in raw.items() if k != 'identity'}) != raw['identity']:
                raise ValueError('diagnostic plan changed before source dispatch')
            if args.numerics is not None and raw.get('numerics', {}).get('id') != args.numerics:
                raise ValueError('cannot change the numerical policy of an existing diagnostic')
            executor = verified_executor(args.output, raw['initial_executor'])
            if implementation_hash() != executor['sha256']:
                env = dict(os.environ, PYTHONPATH=executor['source_root'], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
                os.execve(sys.executable, [sys.executable, '-u', '-m', MODULE, '--output', str(args.output.resolve()), '--execute'], env)
        if args.parent:
            policy = preparation.Policy(**read(args.fixture_policy)) if args.fixture_policy else preparation.Policy()
            preparation.prepare(args.parent, args.output / 'preparation', args.selection, policy)
        make_plan(args.output, args.numerics)
        if not args.execute:
            print(json.dumps(dict(status='planned', model_work_started=False)), flush=True)
            return 0
        state = runtime.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE)
        return 0 if state['status'] == 'completed' else 2
    except (ValueError, OSError, KeyError, TypeError, BudgetStop) as exc:
        print(json.dumps(dict(status='failed', error=f'{type(exc).__name__}: {exc}')), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
