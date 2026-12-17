"""Finite admission accounts for atomic replacement, exports and existing space."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from ncm_lab.block8 import coverage_scaling_admission as admission
from ncm_lab.block8.coverage_study import retention_contract
from ncm_lab.runtime.io import write_json


def setup(tmp_path,monkeypatch,free=100000000):
    run=SimpleNamespace(path=tmp_path,root=tmp_path,saved={},reserved=[])
    def save(path,value):
        run.saved[path.name]=value
        write_json(path,value)
    run.save=save
    run.storage=lambda n:run.reserved.append(n)
    inventory=dict(parameters=100,weights_bytes=200,minimum_declared_memory_bytes=1000,
        memory_capacity=dict(effective_capacity_bytes=10000))
    def inventory_admission(*a,**kw):
        write_json(tmp_path/'admission.json',inventory)
        return inventory
    monkeypatch.setattr(admission,'admission',inventory_admission)
    monkeypatch.setattr(admission.shutil,'disk_usage',lambda _:SimpleNamespace(free=free))
    plan=dict(staging_policy=admission.STAGING,retention=retention_contract(),reserve_free_bytes=1)
    settings=dict(model=dict(fixture=True),dtype='bfloat16',resources=dict(reserve_free_bytes=0))
    return run,plan,settings,inventory


def test_atomic_staging_excludes_export_that_is_written_after_prune(tmp_path,monkeypatch):
    run,plan,settings,_=setup(tmp_path,monkeypatch)
    value=admission.training_admission(run,settings,plan)
    assert value['full_recovery_bytes']==1000
    assert value['additional_staging_bytes']==2000+64*1024**2
    assert value['minimum_declared_memory_bytes']==2000
    assert run.reserved==[value['additional_staging_bytes']]
    assert value['reserve_free_bytes']==1 and not value['blockers']


def test_preserved_failed_states_and_other_exports_are_not_credited_as_free(tmp_path,monkeypatch):
    run,plan,settings,_=setup(tmp_path,monkeypatch,free=2000+64*1024**2)
    with pytest.raises(ValueError,match='disk reserve'):
        admission.training_admission(run,settings,plan)
    assert run.saved['training-admission.json']['blockers'] and not run.reserved


@pytest.mark.parametrize('field',['staging_policy','reserve_free_bytes','retention'])
def test_cannot_weaken_new_admission_contract(tmp_path,monkeypatch,field):
    run,plan,settings,_=setup(tmp_path,monkeypatch)
    plan[field]=0
    with pytest.raises(ValueError,match='reviewed scaling'):
        admission.training_admission(run,settings,plan)


def test_real_floor_is_prospective_and_cannot_lower_settings_floor(tmp_path,monkeypatch):
    run,plan,settings,_=setup(tmp_path,monkeypatch,free=40000000000)
    settings['model']['fixture']=False
    settings['resources']['reserve_free_bytes']=31000000000
    plan['reserve_free_bytes']=admission.RESERVE_BYTES
    before=deepcopy(settings)
    value=admission.training_admission(run,settings,plan)
    assert value['reserve_free_bytes']==31000000000 and settings==before
