"""Prospective storage admission for atomic checkpoint replacement then export."""

import shutil

from ncm_lab.block8.coverage_study import retention_contract
from ncm_lab.block8.runtime import admission
from ncm_lab.runtime.io import reference

STAGING = 'two_atomic_recoveries_then_single_export_v1'
RESERVE_BYTES = 30000000000


def training_admission(run,settings,plan):
    if (plan.get('staging_policy') != STAGING or plan['retention'] != retention_contract()
            or plan['reserve_free_bytes'] != (1 if settings['model'].get('fixture',False) else RESERVE_BYTES)):
        raise ValueError('reviewed scaling staging/reserve/retention contract required')
    inventory = admission(run,settings,training=False)
    parameter_item = 2 if settings['dtype']=='bfloat16' else 4
    recovery = inventory['parameters']*(parameter_item+8)
    # save() commits and prunes the old active recovery before final export.
    # An earlier arm's export/failed states already occupy free disk and the
    # enclosing retained-tree meter. Do not subtract or delete those artifacts.
    staging = max(2*recovery,recovery+inventory['weights_bytes']) + 64*1024**2
    minimum = inventory['minimum_declared_memory_bytes']+recovery
    capacity = inventory['memory_capacity']['effective_capacity_bytes']
    reserve = max(plan['reserve_free_bytes'],settings['resources']['reserve_free_bytes'])
    free = shutil.disk_usage(run.path).free
    blockers = []
    if capacity is None or minimum > capacity:
        blockers.append('training state and activation reserve exceed known capacity')
    if free < staging+reserve:
        blockers.append('atomic recovery replacement and disk reserve exceed available space')
    value = dict(schema='block8_coverage_scaling_training_admission_v1',
        inventory=reference(run.path/'admission.json'),staging_policy=STAGING,
        parameters=inventory['parameters'],full_recovery_bytes=recovery,
        additional_staging_bytes=staging,minimum_declared_memory_bytes=minimum,
        memory_capacity=inventory['memory_capacity'],available_disk_bytes=free,
        reserve_free_bytes=reserve,blockers=blockers,
        ordering='Two recoveries coexist until commit; old active recovery pruned before export; failed states preserved',
        scope='Declared inventory only; actual8B activation and recovery peaks need measured evidence')
    run.save(run.path/'training-admission.json',value)
    if blockers:
        raise ValueError('scaling training admission blocked: '+'; '.join(blockers))
    run.storage(staging)
    return value
