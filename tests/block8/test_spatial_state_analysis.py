"""Independent state arithmetic, trace integrity and predeclared decision fixtures."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from ncm_lab.block8.short_goal_audit_statistics import VerifiedBootstrap
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.spatial_state_analysis import close
from ncm_lab.block8.spatial_state_comparison import operations
from ncm_lab.block8.spatial_state_decisions import execution, primary
from ncm_lab.block8.spatial_state_plan import ARMS, DIAGNOSTICS, EVALUATIONS, JOBS, SEED, limits
from ncm_lab.block8.spatial_state_reference import StateReference
from ncm_lab.embedded.relation_input import PublicGraph
from ncm_lab.embedded.spatial_state import SpatialState
from test_short_goal_statistics import Budget, software_outputs
from test_spatial_state import COEFFICIENTS, maze


@pytest.mark.parametrize("graph",[None,maze(),maze(88),PublicGraph("graph",("v0","v1","v2"),((0,1,4),(1,0,4)),0,(1,2))])
@pytest.mark.parametrize("coefficients",[COEFFICIENTS,(0.,)*5])
def test_independent_reference_matches_all_actual_torch_values_and_uses_one_cached_state(graph,coefficients):
    used = Counter()
    reference = StateReference(SpatialState(coefficients,read="spatial").specification()["coefficients"],
                               lambda **work:used.update(work))
    module = SpatialState(coefficients,read="spatial")
    actual = module.read_graph(graph,capture_history=True)
    expected = reference.read(graph)
    for name in ("spatial","interpolation","states","first_hits","history","attention","locations"):
        wanted = expected["hits" if name=="first_hits" else name]
        value = getattr(actual,name)
        if graph is None and name in ("states","first_hits","history"):
            continue
        if value is None:
            assert wanted is None
        else:
            close(value.detach().cpu().numpy(),wanted,name)
    if graph is not None:
        reference.read(replace(graph,offset=0))
        assert used["state_reconstructions"]==1 and len(reference.cache)==1
        assert used["state_reference_dense_terms"]==70*(2 if graph.kind=="maze" else 1)*len(graph.vertices)**2


def test_reference_rejects_nonfinite_or_wrong_support_and_strict_absolute_tolerance():
    for coefficients in ([0]*4,[0]*6,[0,0,0,0,np.nan]):
        with pytest.raises(ValueError):
            StateReference(coefficients,lambda **_:None)
    with pytest.raises(ValueError,match="differs"):
        close([1],[1.000021],"software fixture")
    with pytest.raises(ValueError,match="differs"):
        close([[1]],[1],"software fixture")
    with pytest.raises(ValueError,match="differs"):
        close([np.nan],[0],"software fixture")


def test_new_registered_seed_is_shared_with_independent_resampling_and_zero_effect_bound():
    budget = Budget()
    first,second = FamilyBootstrap(budget,seed=SEED),VerifiedBootstrap(budget,seed=SEED)
    metadata = {str(index):(index%4,index%2) for index in range(64)}
    own = {key:int(int(key)%3==0) for key in metadata}
    other = {key:int(int(key)%5==0) for key in metadata}
    assert first.paired(own,other,metadata)==second.paired(own,other,metadata)
    assert first.paired(own,own,metadata)["interval"][0]<0
    with pytest.raises(ValueError,match="seed"):
        first.paired(own,other,metadata,seed=20261228)


@pytest.fixture(scope="module")
def state_operation_fixture():
    return software_outputs()


def test_new_primary_uses_eight_real_action_ids_and_preserves_every_failed_conjunct(state_operation_fixture):
    roster,outputs = state_operation_fixture
    own = operations(outputs("spatial-native"),roster,[99],native=True)
    other = operations(outputs("interpolation-native",wrong=True),roster,[99],native=True)
    bootstrap = FamilyBootstrap(Budget(),seed=SEED)
    result = primary(own,other,other,bootstrap)
    assert result["passed"] and result["matched"]["net"]==64
    assert execution(own,other,other,bootstrap)["passed"]
    assert not primary(other,own,own,bootstrap)["passed"]
    damaged = deepcopy(own)
    damaged["totals"]["dev"]["admitted"] = 121
    result = primary(damaged,other,other,bootstrap)
    assert not result["passed"] and not result["requirements"]["own_admission"]
    assert result["requirements"]["net_matched"]


def test_new_full_workflow_orders_both_proofs_before_fits_and_reload_before_retirement():
    assert len(JOBS)==len(set(JOBS)) and set(ARMS)=={"interpolation","spatial"}
    assert sum(EVALUATIONS.values())==9852 and sum(DIAGNOSTICS.values())==5418
    first_fit = JOBS.index("train_interpolation")
    assert all(JOBS.index("retire_gate_"+arm)<first_fit for arm in ARMS)
    for arm in ARMS:
        assert JOBS.index("train_"+arm)<JOBS.index("reload_"+arm)<JOBS.index("retire_train_"+arm)
    assert JOBS.index("retire_train_interpolation")<JOBS.index("train_spatial")
    caps = limits()
    assert caps["extra"]["total_model_loads"]["aggregate"]==56
    assert caps["extra"]["native_canvases"]["aggregate"]==180000
    assert caps["extra"]["calibration_native_calls"]["per_attempt"]==256
    assert caps["extra"]["state_reference_dense_terms"]["aggregate"]==20000000000

