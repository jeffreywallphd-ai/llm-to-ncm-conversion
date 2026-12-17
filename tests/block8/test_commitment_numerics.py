"""Matched frozen precision, source verification and caller-global restoration."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ncm_lab.block8 import commitment_evaluation as evaluation
from ncm_lab.block8 import commitment_numerics as numerics
from ncm_lab.block8 import commitment_study as study
from ncm_lab.block8.curriculum_training import model_fingerprint
from ncm_lab.runtime.io import read, reference, write_json


def test_explicit_policy_and_failure_restore_all_attention_and_matmul_flags():
    before = numerics.flags()
    with pytest.raises(RuntimeError, match='injected'):
        with numerics.policy(numerics.contract()):
            active = numerics.flags()
            assert active['float32_precision'] == 'highest'
            assert active['tf32'] is False and active['math_reduction'] is False
            assert active['attention']['math_sdp_enabled']
            assert not any(v for k, v in active['attention'].items() if k != 'math_sdp_enabled')
            raise RuntimeError('injected')
    assert numerics.flags() == before
    with numerics.policy():
        assert numerics.flags() == before
    with pytest.raises(ValueError, match='unregistered'):
        with numerics.policy(numerics.contract() | dict(matmul_tf32=True)):
            pytest.fail('invalid policy entered')
    assert numerics.flags() == before


def test_exact_bf16_source_values_and_original_fp32_buffers_survive_cast():
    model = torch.nn.Linear(4, 3).to(torch.bfloat16).requires_grad_(False)
    model.register_buffer('rotary', torch.tensor([.123456789], dtype=torch.float32))
    model.register_buffer('integers', torch.tensor([3], dtype=torch.int64))
    source = {n: p.detach().float().clone() for n, p in model.named_parameters()}
    rotary = model.rotary.clone()
    with torch.inference_mode():
        numerics.cast(model, numerics.contract())
    assert all(torch.equal(p, source[n]) and p.dtype == torch.float32
        and isinstance(p._version, int) and p.requires_grad is False for n, p in model.named_parameters())
    assert torch.equal(model.rotary, rotary) and model.integers.dtype == torch.int64


def test_load_verifies_bf16_source_then_persists_distinct_fp32_identity(tmp_path, monkeypatch):
    source = torch.nn.Linear(4, 3).to(torch.bfloat16).requires_grad_(False).eval()
    source.register_buffer('rotary', torch.tensor([.123456789], dtype=torch.float32))
    fingerprint = model_fingerprint(source, lambda: None)
    settings_path = tmp_path / 'settings.json'
    write_json(settings_path, dict(device='cpu', dtype='bfloat16', model=dict(fixture=True)))
    plan = dict(identity='1' * 64, checkpoint='fixed', preparation='fixed', original_dataset='fixed',
        inputs=dict(settings=reference(settings_path)), expected_fingerprint=fingerprint,
        limits=study.limits(numerics.contract()), numerics=numerics.contract())
    writes, events = [], []
    run = SimpleNamespace(root=tmp_path, meter=SimpleNamespace(check=lambda: None),
        reserve=lambda *v: writes.append(v), event=lambda *a, **kw: events.append((a, kw)),
        save=lambda path, value: write_json(path, value))
    monkeypatch.setattr(evaluation, 'asset_allowance', lambda *a: 100)
    monkeypatch.setattr(evaluation, 'warm_model', lambda *a: (deepcopy(source), object()))
    with torch.inference_mode():
        model, _, settings, stamp, converted = evaluation.load_model(run, plan, True)
    assert fingerprint != converted and converted == model_fingerprint(model, lambda: None)
    assert settings['dtype'] == 'float32' and read(settings_path)['dtype'] == 'bfloat16'
    evaluation.frozen_check(model, stamp)
    identity_path = tmp_path / 'model-identities/adapted.json'
    identity = read(identity_path)['row']
    assert identity['source_weights_sha256'] == fingerprint
    assert identity['execution_weights_sha256'] == converted
    before = identity_path.read_bytes()
    assert evaluation.load_model(run, plan, True)[-1] == converted
    assert identity_path.read_bytes() == before and writes == [('asset_read_bytes', 100)] * 2
    casted = []
    monkeypatch.setattr(numerics, 'cast', lambda *a: casted.append(True))
    with pytest.raises(ValueError, match='fixed reference endpoint'):
        evaluation.load_model(run, plan | dict(expected_fingerprint='0' * 64), True)
    assert not casted


def test_only_numerical_memory_caps_change():
    old, new = study.limits(), study.limits(numerics.contract())
    assert {k for k in old if old[k] != new[k]} == {'max_live_parameter_bytes', 'max_cuda_allocated_bytes'}
    assert new['max_live_parameter_bytes'] == 40000000000
    assert new['max_cuda_allocated_bytes'] == 48000000000
    with pytest.raises(ValueError, match='unregistered'):
        study.limits(numerics.contract() | dict(parity_absolute_tolerance=.09))
