"""Measurement-workflow checks; all model tensors here are tiny CPU fixtures."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

from test_commitment import native as _native
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.block8.mechanism import parameter_stamp
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, implementation_hash, read, reference, write_json

native = _native
path = Path(__file__).resolve().parents[2] / 'scripts/calibrate_block8_cache.py'
spec = importlib.util.spec_from_file_location('calibrate_block8_cache', path)
workflow = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = workflow
spec.loader.exec_module(workflow)


def test_observer_actual_layers_tail_alignment_and_noninterference(native):
    native.to(dtype=torch.bfloat16)
    row = dict(prompt_ids=[1, 4, 5], answer_ids=[8] * 10 + [2])
    calls, charges = [], []
    before = parameter_stamp(native)
    measured, heads = workflow.observe(native, row, 8, 'native', lambda **v: charges.append(v), calls.append, [])
    plain = workflow.probes.native_parity(native, row['prompt_ids'], row['answer_ids'][:8], lambda **v: None)
    assert measured['raw'] == plain
    assert len(heads) == 2 and all(h.shape == (8, 32) for h in heads)
    assert len(measured['layers']) == 36 and [v['layer'] for v in measured['layers']] == list(range(1, 37))
    assert all(v['prefix_tokens'] == 11 and 1 <= v['answer_positions'] <= 8 for v in measured['layers'])
    assert measured['actual_backbone_calls'] == len(calls) == len(charges) == 4
    assert len(measured['policy']['reference_nll']) == 3
    assert [v['reference_id'] for v in measured['policy']['reference_nll']] == [8, 8, 2]
    assert parameter_stamp(native) == before and not native.backbone.lm_head._forward_hooks
    causal, heads = workflow.observe(native, row, 8, 'causal', lambda **v: None, lambda n: None, [])
    assert causal['actual_backbone_calls'] == 3 and all(h.shape == (1, 32) for h in heads)
    assert len(causal['policy']['reference_nll']) == 1


def test_probabilities_and_external_labels_are_correct():
    a = torch.tensor([[1., 2., 3.], [3., 1., 2.]])
    measured = workflow.probability_metrics(a, a, [2, 0], [1])
    assert measured['kl_full_to_cached'] == [0., 0.]
    assert measured['total_variation'] == [0., 0.]
    assert measured['cached_predictions'] == [2, 0]
    expected = -a[:, [0, 2]].log_softmax(-1)[[0, 1], [1, 0]]
    assert torch.allclose(torch.tensor([v['cached_nll'] for v in measured['reference_nll']]), expected)
    with pytest.raises(ValueError, match='reference'):
        workflow.probability_metrics(a, a, [1], [1])


@pytest.mark.parametrize('policy', workflow.POLICIES)
def test_flags_restore_after_exception(policy):
    before = workflow.flags()
    with pytest.raises(RuntimeError, match='injected'):
        with workflow.numerical_policy(policy) as active:
            if policy != 'bf16_default':
                assert active['attention']['math_sdp_enabled']
                assert not active['attention']['flash_sdp_enabled']
            raise RuntimeError('injected')
    assert workflow.flags() == before


def test_round_trip_restores_fp32_nonpersistent_buffer_exactly(native):
    native.to(dtype=torch.bfloat16)
    native.register_buffer('precision_fixture', torch.tensor([1.001, 2.003], dtype=torch.float32), persistent=False)
    state = workflow.OriginalState.capture(native)
    params = {k: p.detach().clone() for k, p in native.named_parameters()}
    native.to(dtype=torch.float32)
    # A global BF16 conversion alone would corrupt this original FP32 buffer.
    state.restore(native)
    assert native.precision_fixture.dtype == torch.float32
    assert torch.equal(native.precision_fixture, torch.tensor([1.001, 2.003]))
    assert all(torch.equal(p, params[k]) for k, p in native.named_parameters())


def test_observer_failure_removes_hooks(native):
    with pytest.raises(BudgetStop, match='observer memory'):
        with workflow.LayerObserver(native, 3, 0, maximum_bytes=1), torch.inference_mode():
            from ncm_lab.block8.model import prefill
            prefill(native, torch.tensor([[1, 4, 5]]))
    assert all(not layer._forward_hooks and not layer._forward_pre_hooks for layer in native.backbone.model.layers)


def fixture_selection(root, fingerprint, monkeypatch):
    # This fixture has its own tiny records and never reads actual project runs.
    monkeypatch.setattr(workflow, 'CORE', implementation_hash())
    ids = ['held-coverage-code_branch-10', 'diagnostic-sort16-0-canonical', 'diagnostic-code_clamp-0-canonical']
    rows = [dict(id=key, prompt_ids=[1, 4, 5], answer_ids=[8] * 10 + [2]) for key in ids]
    write_json(root / 'data.json', dict(fixture=True, records=rows))
    write_json(root / 'settings.json', dict(model=dict(fixture=True, eos_ids=[2]), device='cpu'))
    write_json(root / 'checkpoint.json', dict(scope='software_fixture'))
    write_json(root / 'dataset.json', dict(scope='software_fixture'))
    parent = dict(checkpoint=reference(root / 'checkpoint.json'), expected_fingerprint=fingerprint,
        corpus=reference(root / 'data.json'), original_dataset=reference(root / 'dataset.json'),
        asset_root=str(root), inputs=dict(settings=reference(root / 'settings.json')))
    write_json(root / 'parent.json', parent)
    write_json(root / 'basis.json', dict(plan=reference(root / 'parent.json'), raw_metrics=dict(case_id=ids[0])))
    caps = dict(max_attempts=2, model_loads_per_attempt=1, actual_backbone_calls_per_attempt=128,
        aggregate_backbone_calls=256, work_per_attempt=20000, aggregate_work=40000,
        source_positions_per_attempt=1000000, aggregate_source_positions=2000000,
        answer_canvas_positions_per_attempt=4096, aggregate_answer_canvas_positions=8192,
        retained_bytes_per_attempt=536870912, aggregate_retained_bytes=1073741824,
        writes_per_attempt=1073741824, aggregate_writes=2147483648,
        model_asset_read_bytes_per_attempt=48 * 1024**3, aggregate_model_asset_read_bytes=96 * 1024**3,
        max_parameter_bytes=40000000000, max_cuda_allocated_bytes=48000000000, max_stall_seconds=14400)
    selected = dict(schema='block8_cache_numerical_calibration_selection_v1', basis=reference(root / 'basis.json'),
        checkpoint=parent['checkpoint'], expected_fingerprint=fingerprint, corpus=parent['corpus'],
        settings=parent['inputs']['settings'], original_dataset=parent['original_dataset'], asset_root=str(root),
        core_source=implementation_hash(), frozen_core_executor=runtime.snapshot(root / 'base'),
        cases=[dict(case_id=r['id'], start=8 if i == 2 else 0, record_sha256=canonical_hash(r)) for i, r in enumerate(rows)],
        policies=list(workflow.POLICIES), limits=caps, reference_tolerances=dict(absolute=.08, relative=.02),
        training=False, free_generation=False, changes_original_main_tolerances=False)
    write_json(root / 'selection.json', selected)
    return selected


def test_complete_fixture_workflow_frozen_plan_counters_and_reports(native, tmp_path, monkeypatch):
    native.to(dtype=torch.bfloat16)
    native.register_buffer('precision_fixture', torch.tensor([1.001], dtype=torch.float32), persistent=False)
    fingerprint = model_fingerprint(native)
    root = tmp_path / 'numerics'
    selected = fixture_selection(root, fingerprint, monkeypatch)
    load_count = []
    def load(run, plan, adapted):
        load_count.append(adapted)
        assert all(load_count) and len(load_count) <= 2
        run.reserve('asset_read_bytes', 1024)
        return native, fixture_tokenizer(), dict(model=dict(fixture=True, eos_ids=[2])), parameter_stamp(native), fingerprint
    monkeypatch.setattr(workflow, 'load_model', load)
    workflow.make_plan(root)
    observe = workflow.observe
    seen = []
    def interrupted(*args, **kwargs):
        seen.append(True)
        if len(seen) == 2:
            raise RuntimeError('injected measurement interruption')
        return observe(*args, **kwargs)
    original_flags = workflow.flags()
    with monkeypatch.context() as patch:
        patch.setattr(workflow, 'observe', interrupted)
        assert workflow.execute_job(root) == 2
    failed = next((root / 'attempts/numerics').glob('*/receipt.json'))
    assert read(failed)['status'] == 'failed' and workflow.flags() == original_flags
    preserved = {p: digest(p) for p in failed.parent.iterdir() if p.is_file()}
    assert read(root / 'ledgers/backbone_calls.json')['total'] == 3
    assert workflow.execute_job(root) == 0
    result = read(root / 'results-numerics.json')['result']
    assert len(result['comparisons']) == 24 and result['actual_backbone_calls'] == 71
    assert result['bf16_parameter_and_buffer_round_trip_verified']
    assert read(root / 'ledgers/backbone_calls.json')['total'] == 74
    assert read(root / 'ledgers/asset_read_bytes.json')['total'] == 2048
    assert all(digest(p) == h for p, h in preserved.items())
    assert result['optimizer_updates'] == 0 and result['free_generation'] is False
    assert result['origin'] == 'software_fixture'
    assert model_fingerprint(native) == fingerprint and native.precision_fixture.dtype == torch.float32
    for ref in result['artifacts']:
        assert runtime.checked(ref).stat().st_size < 8 * 1024**2
    before = {p: digest(p) for p in (root / 'attempts/numerics').rglob('*') if p.is_file()}
    assert workflow.execute_job(root) == 0 and load_count == [True, True]
    assert all(digest(p) == h for p, h in before.items())
    assert read(root / 'selection.json') == selected
    damaged = deepcopy(selected)
    damaged['limits']['actual_backbone_calls_per_attempt'] = 129
    with pytest.raises(ValueError, match='registered'):
        workflow.limits(damaged)
