"""Accepted decision thresholds preserve puzzle protection and the block8 gate."""

from types import SimpleNamespace

import pytest

from ncm_lab.block8 import predictive_state_decisions as decisions
from ncm_lab.block8.predictive_state_plan import ARMS


@pytest.mark.parametrize("net,lower,absolute,prior_net,admitted,expected", [
    (12, .01, 104, 12, 120, (True, True)),
    (11, .01, 104, 12, 120, (False, True)),
    (12, 0., 104, 12, 120, (False, True)),
    (12, .01, 103, 12, 120, (True, False)),
    (12, .01, 104, 11, 120, (True, False)),
    (12, .01, 104, 12, 119, (True, False)),
])
def test_registered_primary_and_practical_boundaries(monkeypatch, net, lower, absolute, prior_net, admitted, expected):
    contrasts = iter((dict(net=net, interval=[lower, .5], left=absolute),
                      dict(net=prior_net, interval=[.01, .5])))
    monkeypatch.setattr(decisions, "sequence_contrast", lambda *_args: next(contrasts))
    panel = dict(banks={name: dict(admitted=admitted) for name in ("move", "sort")})
    primary, practical = decisions.primary(panel, panel, panel, None)
    assert (primary["passed"], practical["passed"]) == expected


@pytest.mark.parametrize("failure", [None, "directed", "protections", "advancement", "language", "spatial", "near"])
def test_execution_component_and_combined_adoption_keep_distinct_required_evidence(monkeypatch, failure):
    def passed(name):
        return dict(passed=failure != name)

    monkeypatch.setattr(decisions, "primary", lambda *_args: (dict(passed=True), dict(passed=True)))
    monkeypatch.setattr(decisions, "breadth", lambda *_args: dict(passed=True))
    monkeypatch.setattr(decisions, "mechanism", lambda *_args: dict(passed=True))
    monkeypatch.setattr(decisions, "spatial", lambda *_args: passed("spatial"))
    monkeypatch.setattr(decisions, "near", lambda *_args: passed("near"))
    monkeypatch.setattr(decisions, "directed", lambda *_args: passed("directed"))
    monkeypatch.setattr(decisions, "protections", lambda *_args: (
        passed("protections"), passed("language"), passed("advancement")))
    monkeypatch.setattr(decisions, "sequence_decisions", lambda *_args: dict(passed=True))
    sequences = {name+"-native": {} for name in (*ARMS, "slotlate")}
    operations = {name+"-native": dict(totals=dict(dev=dict(optimal_pairs=64))) for name in (*ARMS, "slotlate")}
    children = {name: dict(localization={}) for name in ARMS}
    historical = SimpleNamespace(bootstrap_seed=20261231, resampling=SimpleNamespace(inventory=lambda: {}))
    result = decisions.decisions(operations, sequences, {}, {}, {}, {}, children, {}, {}, None,
                                 forced={}, inherited_budget=historical)
    assert result["provisional_execution_component"] == (failure not in ("language", "spatial", "near"))
    assert result["provisional_combined_adoption"] == (failure is None)
    assert result["scaling_authorized"] is False
    assert result["architecture_attribution"] is False
    assert result["independent_confirmation"] is False
    assert result["inherited_test_seed"] == 20261231
