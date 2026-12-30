"""Independent state arithmetic, trace integrity and predeclared decision fixtures."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ncm_lab.block8.short_goal_audit_statistics import VerifiedBootstrap
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.spatial_state_analysis import StateMeasurements, close, queue_distances
from ncm_lab.block8.spatial_state_comparison import operations
from ncm_lab.block8.spatial_state_decisions import execution, primary
from ncm_lab.block8.spatial_state_plan import ARMS, DIAGNOSTICS, EVALUATIONS, JOBS, SEED, limits
from ncm_lab.block8.spatial_state_reference import StateReference
from ncm_lab.block8.structured_eval.runtime import WorkLease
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


def test_distance_work_lease_preserves_directed_distances_and_prepays_bounded_work():
    graph = PublicGraph("graph",tuple("v"+str(index) for index in range(71)),
        tuple((index,index+1,4) for index in range(69)),0,(68,70))
    direct,calls = Counter(),[]
    budget = SimpleNamespace(charge=lambda **work:calls.append(work))
    lease = WorkLease(budget)
    for seed in range(71):
        expected = queue_distances(graph,seed,SimpleNamespace(charge=lambda **work:direct.update(work)))
        actual = queue_distances(graph,seed,lease)
        assert np.array_equal(actual,expected)
        assert actual[seed]==0
        assert actual[70]==(0 if seed==70 else 71)
        charged = sum(call["solver_nodes"] for call in calls)
        assert charged>=direct["solver_nodes"]
        assert charged-direct["solver_nodes"]<256
    assert lease.actual["solver_nodes"]==direct["solver_nodes"]
    assert len(calls)<direct["solver_nodes"]//100


def test_state_measurements_share_one_distance_lease_and_abort_before_unreserved_work():
    from ncm_lab.block8.structured_eval.runtime import BudgetStop

    budget = SimpleNamespace(charge=lambda **_:None)
    measurements = StateMeasurements(COEFFICIENTS,None,budget)
    assert measurements.solver_work.budget is budget
    graph = PublicGraph("graph",("v0","v1","v2"),((0,1,4),),0,(1,2))
    inspected = [dict(graph=graph,expected=dict(hits=np.array([[0,1,71]]),distance=1,
        states=np.array([[1.,1.,0.]])))]
    case = dict(id="software-fixture",row=dict(suite="graph",reference="v1",
        truth=dict(edges=[["v0","v1"]],start="v0",options=["v1","v2"])))
    measurements.acquire(case,inspected,arm="spatial")
    lease = measurements.solver_work
    measurements.acquire(dict(case,id="second-fixture"),inspected,arm="spatial")
    assert measurements.solver_work is lease and lease.actual["solver_nodes"]==6

    def reject(**_):
        raise BudgetStop("software fixture reservation exhausted")

    exhausted = StateMeasurements(COEFFICIENTS,None,SimpleNamespace(charge=reject))
    with pytest.raises(BudgetStop,match="reservation exhausted"):
        exhausted.acquire(case,inspected,arm="spatial")
    assert exhausted.scored=={} and exhausted.solver_work.actual=={}


@pytest.mark.parametrize("origin,wall",[("real_model",None),("software_fixture",3600),(None,3600)])
def test_comparison_clock_matches_full_run_policy_and_preserves_all_other_caps(monkeypatch,origin,wall):
    from contextlib import contextmanager
    from ncm_lab.block8 import spatial_state_comparison as comparison

    captured = {}
    @contextmanager
    def phase(*args):
        captured["arguments"] = args
        yield SimpleNamespace(record={},durable=lambda:None)
    monkeypatch.setattr(comparison,"Phase",lambda *args:SimpleNamespace(open=lambda:phase(*args)))
    monkeypatch.setattr(comparison,"StateAnalysisMeter",lambda *args:None)
    monkeypatch.setattr(comparison,"comparison",lambda *args:dict(report="software-fixture"))
    result = comparison.compare(SimpleNamespace(root="fixture",plan_ref="fixture-plan"),dict(origin=origin))
    policy = captured["arguments"][-1]
    assert result==dict(report="software-fixture") and policy["wall_seconds"]==wall
    assert {key:value for key,value in policy.items() if key!="wall_seconds"}=={
        key:value for key,value in comparison.POLICY.items() if key!="wall_seconds"}
    assert comparison.POLICY["wall_seconds"]==3600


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

