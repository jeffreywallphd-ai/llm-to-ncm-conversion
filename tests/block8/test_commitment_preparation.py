"""Actual preparation, isolated gold QA, durable failures and budgeted restart."""

from copy import deepcopy
from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_coverage import (
    inputs as _coverage_inputs,
    long_inputs as _long_inputs,
    transfer_inputs as _transfer_inputs,
    curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan,
)
from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, read, write_json

coverage_inputs = _coverage_inputs
long_inputs = _long_inputs
transfer_inputs = _transfer_inputs
curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


def test_completed_fixture_preparation_cli_gold_qa_restart_and_tamper(coverage_inputs, monkeypatch):
    parent, _ = coverage_inputs
    for name in coverage.JOBS:
        assert coverage.execute_job(parent, name) == 0
    write_json(parent / 'status.json', dict(status='completed', completed=list(coverage.JOBS)))
    policy = preparation.Policy(held_per_family=1, fresh_long_per_family=1, fresh_short_per_family=1,
        generation_cap=16, bootstrap_resamples=32)
    root = parent.parent / 'diagnostic'
    # Data preparation must never instantiate a teacher, backbone or generator.
    def forbidden_model(*args, **kwargs):
        raise AssertionError('model allocation during data preparation')
    monkeypatch.setattr('ncm_lab.teacher.model.load_original', forbidden_model)
    monkeypatch.setattr('ncm_lab.teacher.model.load_generator', forbidden_model)
    preparation.prepare(parent, root, policy=policy)
    inputs, corpus, restored = preparation.load_prepared(root)
    assert restored == policy
    assert corpus['counts'] == dict(held_in_long=8, fresh_long_canonical=8,
        fresh_long_new_template=8, fresh_short=16)
    assert corpus['logical_groups'] == 32
    result = preparation.prepared_result(root, inputs)
    qa = read(result['qa']['manifest'])
    assert qa['model_calls'] == 0 and len(qa['functions']) == 12 and qa['functional_tests'] == 96
    assert all(v['passed'] and v['executed'] for v in qa['functions'])
    receipt = read(root / 'attempts/preparation' / result['attempt'] / 'receipt.json')
    assert receipt['status'] == 'completed' and receipt['wall_policy']['numeric_wall_limits_active'] is False
    assert all(v['steps'] > 0 for v in receipt['charged_work'])
    hashes = {p: digest(p) for p in root.rglob('*.json')}
    policy_path = parent.parent / 'diagnostic-fixture-policy.json'
    write_json(policy_path, asdict(policy))
    env = dict(os.environ, PYTHONPATH=str(Path(preparation.__file__).resolve().parents[2]),
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    done = subprocess.run([sys.executable, '-m', 'ncm_lab.block8.commitment_preparation',
        '--parent', str(parent), '--output', str(root), '--fixture-policy', str(policy_path)],
        env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert '"model_calls": 0' in done.stdout
    assert all(digest(p) == h for p, h in hashes.items())

    # A failed authored-data check is retained and charged; the second attempt
    # restarts deterministically under the same aggregate caps.
    retry = parent.parent / 'diagnostic-retry'
    original = preparation.reference_qa
    with monkeypatch.context() as patch:
        patch.setattr(preparation, 'reference_qa', lambda *args: (_ for _ in ()).throw(ValueError('injected QA failure')))
        with pytest.raises(BudgetStop, match='injected QA failure'):
            preparation.prepare(parent, retry, policy=policy)
    failures = list((retry / 'attempts/preparation').glob('*/receipt.json'))
    assert len(failures) == 1 and read(failures[0])['status'] == 'failed'
    failure_hash = digest(failures[0])
    preparation.prepare(parent, retry, policy=policy)
    assert digest(failures[0]) == failure_hash
    assert len(list((retry / 'attempts/preparation').glob('*/receipt.json'))) == 2
    read_ledger = read(retry / 'ledgers/inventory-reads.json')
    assert len(read_ledger['attempts']) == 2 and read_ledger['total'] <= 2 * 1024**3

    # Interrupt after the result publication but before a completed receipt.
    # A new attempt reuses only exactly equal deterministic data, preserving the
    # old attempt's immutable publication and every original charge.
    interrupted = parent.parent / 'diagnostic-publication-interruption'
    finish = preparation.PreparationRun.finish
    with monkeypatch.context() as patch:
        def fail_finish(self, status, value, path):
            return finish(self, 'failed', dict(error='injected post-publication interruption'), path)
        patch.setattr(preparation.PreparationRun, 'finish', fail_finish)
        with pytest.raises(BudgetStop):
            preparation.prepare(parent, interrupted, policy=policy)
    publication = next((interrupted / 'attempts/preparation').glob('*/publication.json'))
    publication_hash = digest(publication)
    assert preparation.prepared_result(interrupted, read(interrupted / 'preparation-inputs.json')) is None
    preparation.prepare(parent, interrupted, policy=policy)
    assert digest(publication) == publication_hash
    preparation.load_prepared(interrupted)

    # No unbounded retry loop or resetting the phase ledger after failure.
    stopped = parent.parent / 'diagnostic-exhausted'
    with monkeypatch.context() as patch:
        patch.setattr(preparation, 'reference_qa', lambda *args: (_ for _ in ()).throw(ValueError('repeat failure')))
        for _ in range(2):
            with pytest.raises(BudgetStop, match='repeat failure'):
                preparation.prepare(parent, stopped, policy=policy)
        with pytest.raises(BudgetStop, match='retry allowance exhausted'):
            preparation.prepare(parent, stopped, policy=policy)
    assert len(list((stopped / 'attempts/preparation').glob('*'))) == 2
    assert preparation.reference_qa is original

    # Tampering remains an error even when the result content hash is repaired.
    wrapper = read(root / 'results-preparation.json')
    wrapper['result']['logical_groups'] += 1
    wrapper['sha256'] = canonical_hash(wrapper['result'])
    write_json(root / 'results-preparation.json', wrapper)
    with pytest.raises(ValueError, match='receipt/publication changed'):
        preparation.load_prepared(root)


def minimal_inputs(root):
    plan = dict(schema=preparation.SCHEMA, identity='1' * 64, limits=preparation.limits(),
        reserve_free_bytes=1, inventory_limits=dict(manifests=64, bytes_per_manifest=16 * 1024**2,
            bytes_per_attempt=1024**3, aggregate_bytes=2 * 1024**3))
    write_json(root / 'preparation-inputs.json', plan)
    return plan


def test_preparation_charges_persist_and_refuse_work_read_and_storage_overruns(tmp_path):
    root = tmp_path / 'caps'
    plan = minimal_inputs(root)
    plan['limits'].update(per_attempt_calls=3, per_model_calls=4, aggregate_calls=4)
    first = preparation.PreparationRun(root, 'preparation', plan)
    first.start()
    first.charge(steps=3)
    with pytest.raises(BudgetStop, match='steps'):
        first.charge(steps=1)
    assert first.finish('failed', dict(error='intentional exhaustion'), root / 'preparation-inputs.json') == 'failed'
    second = preparation.PreparationRun(root, 'preparation', plan)
    second.start()
    second.charge(steps=1)
    with pytest.raises(BudgetStop, match='steps'):
        second.charge(steps=1)
    with pytest.raises(BudgetStop, match='storage'):
        second.storage(129 * 1024**2)
    second.finish('failed', dict(error='intentional exhaustion'), root / 'preparation-inputs.json')

    # The read cap is persistent and charged before attempting a dependency hash.
    root = tmp_path / 'read-caps'
    plan = minimal_inputs(root)
    plan['inventory_limits'].update(bytes_per_attempt=100, aggregate_bytes=100)
    run = preparation.PreparationRun(root, 'preparation', deepcopy(plan))
    run.start()
    source = root / 'small.json'
    write_json(source, dict(value=1))
    ref = preparation.bounded_reference(source)
    assert run.inventory_read(ref) == dict(value=1)
    before = read(root / 'ledgers/inventory-reads.json')['total']
    assert before == 2 * source.stat().st_size
    changed = dict(ref, sha256='f' * 64)
    with pytest.raises(ValueError, match='inventory changed'):
        run.inventory_read(changed)
    assert read(root / 'ledgers/inventory-reads.json')['total'] == 2 * before
    with pytest.raises(BudgetStop, match='read allowance'):
        run.inventory_read(ref)
    run.finish('failed', dict(error='intentional input failure'), root / 'preparation-inputs.json')
