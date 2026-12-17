"""Finite counters and immutable case contracts; tiny tensors are tested separately."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import weakref

import pytest

from test_coverage import (
    inputs as _coverage_inputs,
    long_inputs as _long_inputs,
    transfer_inputs as _transfer_inputs,
    curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan,
)
from ncm_lab.block8 import commitment_study as study
from ncm_lab.block8 import commitment_evaluation as evaluation
from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import commitment_numerics as numerics
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json

coverage_inputs = _coverage_inputs
long_inputs = _long_inputs
transfer_inputs = _transfer_inputs
curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


def test_actual_call_and_asset_counters_persist_across_failure(tmp_path):
    plan = dict(identity='1' * 64, limits=study.limits(), reserve_free_bytes=1)
    plan['limits']['extra']['backbone_calls'] = dict(per_attempt=2, aggregate=3)
    plan['limits']['extra']['asset_read_bytes'] = dict(per_attempt=100, aggregate=150)
    write_json(tmp_path / 'plan.json', plan)
    a = study.Run(tmp_path, 'diagnostic', plan)
    a.start()
    a.reserve('backbone_calls', 2)
    a.reserve('asset_read_bytes', 100)
    with pytest.raises(BudgetStop, match='backbone_calls'):
        a.reserve('backbone_calls', 1)
    assert a.finish('failed', dict(error='injected failure'), tmp_path / 'plan.json') == 'failed'
    b = study.Run(tmp_path, 'diagnostic', plan)
    b.start()
    b.reserve('backbone_calls', 1)
    b.reserve('asset_read_bytes', 50)
    with pytest.raises(BudgetStop, match='backbone_calls'):
        b.reserve('backbone_calls', 1)
    with pytest.raises(BudgetStop, match='asset_read_bytes'):
        b.reserve('asset_read_bytes', 1)
    assert read(tmp_path / 'ledgers/backbone_calls.json')['total'] == 3
    assert read(tmp_path / 'ledgers/asset_read_bytes.json')['total'] == 150
    b.finish('failed', dict(error='injected failure'), tmp_path / 'plan.json')


def test_cached_case_binds_weights_data_mode_source_and_strict_eos(tmp_path):
    plan = dict(identity='1' * 64, checkpoint='fixed-weights', preparation='fixed-data',
        eos_ids=[2], policy=dict(generation_cap=16))
    row = dict(id='case-a', group_id='problem-a', cohort='fresh_long_canonical', family='sort16', domain='instruction')
    value = dict(**row, mode='native8', task_correct=False, complete_correct=False,
        generation=dict(token_ids=[8, 2], eos_genuine=True, stop_reason='eos', censored=False,
            blocks=1, backbone_calls=3), physical_canvas=8, hierarchy_updates=32,
        oracle_implies_exact_rollout=True)
    path = evaluation.case_path(tmp_path, 'native8', row)
    def save(v, contract=None):
        write_json(path, dict(contract=contract or evaluation.contract(plan, 'native8', row),
            row=v, sha256=canonical_hash(v)))
    save(value)
    assert evaluation.checked_case(tmp_path, plan, 'native8', row) == value
    for key in ('identity', 'checkpoint', 'preparation'):
        changed = plan | {key: 'different'}
        with pytest.raises(ValueError, match='contract'):
            evaluation.checked_case(tmp_path, changed, 'native8', row)
    for damage in ('eos', 'geometry', 'oracle', 'source'):
        changed = deepcopy(value)
        if damage == 'eos':
            changed['generation']['token_ids'][-1] = 8
        elif damage == 'geometry':
            changed['hierarchy_updates'] = 16
        elif damage == 'oracle':
            changed['oracle_implies_exact_rollout'] = False
        else:
            changed['group_id'] = 'different'
        save(changed)
        with pytest.raises(ValueError):
            evaluation.checked_case(tmp_path, plan, 'native8', row)


@pytest.mark.parametrize('fp32', [False, True])
def test_complete_four_mode_recovery_frozen_dispatch_and_actual_counters(coverage_inputs, monkeypatch, fp32):
    parent, _ = coverage_inputs
    for name in coverage.JOBS:
        assert coverage.execute_job(parent, name) == 0
    write_json(parent / 'status.json', dict(status='completed', completed=list(coverage.JOBS)))
    root = parent.parent / 'four-mode'
    policy = preparation.Policy(held_per_family=1, fresh_long_per_family=1,
        fresh_short_per_family=1, generation_cap=16, bootstrap_resamples=32)
    preparation.prepare(parent, root / 'preparation', policy=policy)
    study.make_plan(root, numerics.POLICY_ID if fp32 else None)
    _, plan, _ = study.load_plan(root)
    original_flags = numerics.flags()
    if fp32:
        assert plan['numerics'] == numerics.contract()
        assert plan['limits'] == study.limits(numerics.contract())
    assert len(plan['parity']['prefixes']) == 32 and plan['design']['logical_groups'] == 32
    source_hashes = {Path(ref['manifest']): digest(ref['manifest'])
        for ref in (plan['inputs']['settings'], plan['checkpoint'], plan['corpus'])}
    original_save = study.Run.save
    pending = []
    resident, load_order = [], []
    original_load = evaluation.load_model

    def one_resident_model(run, plan, adapted):
        assert all(item() is None for item in resident)
        if fp32:
            active = numerics.flags()
            assert active['attention']['math_sdp_enabled']
            assert not any(v for k, v in active['attention'].items() if k != 'math_sdp_enabled')
            assert active['float32_precision'] == 'highest' and active['tf32'] is False
        loaded = original_load(run, plan, adapted)
        resident.append(weakref.ref(loaded[0]))
        load_order.append(adapted)
        return loaded

    monkeypatch.setattr(evaluation, 'load_model', one_resident_model)

    def interrupted(self, path, value, replace=False):
        path = Path(path)
        if path.parent == root / 'cases/diagnostic/original_ar' and len(list(path.parent.glob('*.json'))) == 4 and not pending:
            assert len(list((root / 'parity').glob('*/*.json'))) == 96
            pending.append(value)
            raise RuntimeError('injected interruption before case publication')
        return original_save(self, path, value, replace=replace)

    with monkeypatch.context() as patch:
        patch.setattr(study.Run, 'save', interrupted)
        assert study.execute_job(root) == 2
    assert numerics.flags() == original_flags
    first_receipt = next((root / 'attempts/diagnostic').glob('*/receipt.json'))
    assert read(first_receipt)['status'] == 'failed'
    first_hash = digest(first_receipt)
    committed = {p: digest(p) for p in (root / 'cases/diagnostic').glob('*/*.json')}
    assert len(committed) == 4 and pending
    first_calls = read(root / 'ledgers/backbone_calls.json')['total']
    assert first_calls > 0
    assert study.execute_job(root) == 0
    assert numerics.flags() == original_flags
    assert digest(first_receipt) == first_hash and all(digest(p) == h for p, h in committed.items())
    result = study.result(root, plan)
    assert result['generation_results'] == 160 and result['logical_groups'] == 32
    assert result['optimizer_updates'] == 0 and result['training'] is False
    analysis = read(result['analysis']['manifest'])
    assert len(analysis['contrasts']) == 16 and analysis['bootstrap_work'] == 512
    cases = [read(p)['row'] for p in (root / 'cases/diagnostic').glob('*/*.json')]
    parities = [read(p)['row'] for p in (root / 'parity').glob('*/*.json')]
    assert len(cases) == 160 and len(parities) == 96 and all(p['passed'] for p in parities)
    if fp32:
        identities = {name: read(root / 'model-identities' / (name + '.json'))['row']
            for name in ('adapted', 'original')}
        assert identities['adapted']['source_weights_sha256'] == plan['expected_fingerprint']
        assert all(c['numerical_policy'] == plan['numerics'] for c in cases)
        assert all(c['weights_sha256'] == identities['original' if c['mode'] == 'original_ar'
            else 'adapted']['execution_weights_sha256'] for c in cases)
    assert all(c['hierarchy_updates'] == 32 * c['generation']['blocks'] for c in cases if c['mode'].startswith('native'))
    assert all(c['hierarchy_updates'] == 0 for c in cases if not c['mode'].startswith('native'))
    stored_calls = sum(c['actual_generation_backbone_calls'] + c['actual_oracle_backbone_calls'] for c in cases)
    stored_calls += sum(p['actual_backbone_calls'] for p in parities)
    pending_calls = pending[0]['row']['actual_generation_backbone_calls'] + pending[0]['row']['actual_oracle_backbone_calls']
    counter = read(root / 'ledgers/backbone_calls.json')
    assert counter['total'] == stored_calls + pending_calls
    assert len(counter['attempts']) == 2 and counter['total'] > first_calls
    assert load_order == [True, False, False, True]
    assert all(item() is None for item in resident)
    assert all(digest(p) == h for p, h in source_hashes.items())
    before = {p: digest(p) for p in (root / 'cases').rglob('*.json')}
    assert study.execute_job(root) == 0
    assert all(digest(p) == h for p, h in before.items())
    assert len(list((root / 'attempts/diagnostic').glob('*'))) == 2

    with monkeypatch.context() as patch:
        current = study.runtime_signature()
        patch.setattr(study, 'runtime_signature', lambda: current | dict(torch='different-library-build'))
        with pytest.raises(ValueError, match='contract changed'):
            study.load_plan(root)
    assert Path(result['report']['manifest']).suffix == '.md'
    if fp32:
        selection_path = root / 'numerical-policy.json'
        original_selection = read(selection_path)
        write_json(selection_path, original_selection | dict(parameter_dtype='bfloat16'))
        with pytest.raises(ValueError):
            study.load_plan(root)
        write_json(selection_path, original_selection)
        assert study.load_plan(root)[1] == plan
    else:
        with pytest.raises(ValueError, match='cannot change the numerical policy'):
            study.make_plan(root, numerics.POLICY_ID)

    # A changed checkout dispatches to the original frozen source before loading
    # models or admitting another attempt. Every successful case stays immutable.
    shadow = root.parent / 'shadow/src/ncm_lab'
    shutil.copytree(Path(study.__file__).resolve().parents[1], shadow,
        ignore=shutil.ignore_patterns('__pycache__'))
    changed_module = shadow / 'block8/commitment_study.py'
    changed_module.write_text(changed_module.read_text() + '\n# changed checkout, sealed run remains unchanged\n')
    env = dict(os.environ, PYTHONPATH=str(shadow.parent), CUDA_VISIBLE_DEVICES='',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    done = subprocess.run([sys.executable, '-u', '-m', study.MODULE, '--output', str(root), '--execute'],
        env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert all(digest(p) == h for p, h in before.items())
    assert len(list((root / 'attempts/diagnostic').glob('*'))) == 2

    damaged = deepcopy(plan)
    damaged['parity']['absolute_tolerance'] = .09
    resolved = {k: v for k, v in damaged.items() if k not in ('schema', 'identity', 'resolved_config')}
    write_json(root / 'resolved_config.json', dict(schema=study.SCHEMA + '_resolved', **resolved))
    damaged['resolved_config'] = dict(schema='native_reference_v1', manifest=str(root / 'resolved_config.json'),
        sha256=digest(root / 'resolved_config.json'))
    damaged['identity'] = canonical_hash({k: v for k, v in damaged.items() if k != 'identity'})
    write_json(root / 'plan.json', damaged)
    with pytest.raises(ValueError, match='contract changed'):
        study.load_plan(root)


def test_preserved_parity_failure_stops_before_loading_any_model(tmp_path, monkeypatch):
    prefix = dict(id='prefix-a', case_id='a', start=0)
    plan = dict(identity='1' * 64, checkpoint='fixed', preparation='data',
        parity=dict(modes=['native', 'adapted_ar', 'original_ar'], prefixes=[prefix]))
    path = evaluation.parity_path(tmp_path, 'native', prefix)
    row = dict(passed=False, outside_tolerance_fraction=.1)
    write_json(path, dict(contract=evaluation.contract(plan, 'parity/native', prefix), row=row, sha256=canonical_hash(row)))
    monkeypatch.setattr(evaluation, 'load_model', lambda *args: pytest.fail('failed parity must stop before allocation'))
    with pytest.raises(ValueError, match='preserved parity failure'):
        evaluation.execute(SimpleNamespace(root=tmp_path), plan, None, dict(records=[]))


def test_asset_read_allowance_counts_the_exported_tokenizer_directory(tmp_path):
    export = tmp_path / 'export'
    write_json(export / 'tokenizer/tokenizer.json', dict(tokenizer='software fixture'))
    shard = export / 'weights/shard.pt'
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b'software fixture only')
    weights = export / 'weights/manifest.json'
    write_json(weights, dict(files={'shard.pt': dict(bytes=shard.stat().st_size)}))
    manifest = export / 'manifest.json'
    write_json(manifest, dict(weights=reference(weights), tokenizer_files={'tokenizer.json': 'fixture-hash'}))
    expected = 2 * sum(p.stat().st_size for p in (manifest, weights, shard, export / 'tokenizer/tokenizer.json')) + 16 * 1024**2
    assert evaluation.asset_allowance(dict(checkpoint=reference(manifest)), {}, True) == expected


def test_controller_refuses_per_invocation_log_overflow_before_aggregate_cap(tmp_path, monkeypatch):
    from ncm_lab.block8 import panel_evaluation as runtime
    executor = tmp_path / 'executor.json'
    write_json(executor, dict(source_root=str(tmp_path), files={}))
    plan = dict(identity='1' * 64, initial_executor=reference(executor), asset_root=str(tmp_path),
        limits=study.limits() | dict(max_worker_log_bytes=1024, max_worker_log_bytes_per_invocation=32))
    write_json(tmp_path / 'plan.json', plan)
    original = runtime.subprocess.Popen
    children = []
    def fixed_child(*args, **kwargs):
        child = original([sys.executable, '-c', 'print("x" * 64)'], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(runtime.subprocess, 'Popen', fixed_child)
    with pytest.raises(BudgetStop, match='per-invocation'):
        runtime.supervise(tmp_path, loader=lambda root: (root / 'plan.json', plan, SimpleNamespace(max_stall_seconds=10)),
            jobs=('diagnostic',))
    assert len(children) == 1 and children[0].poll() is not None
    assert read(tmp_path / 'status.json')['status'] == 'budget_stopped'
