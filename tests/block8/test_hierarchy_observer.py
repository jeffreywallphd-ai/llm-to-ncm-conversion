"""Hierarchy inspection composes with existing instrumentation and restores it."""

from types import SimpleNamespace

import pytest

from ncm_lab.block8.transfer_evaluation import hierarchy


@pytest.mark.parametrize("failure", [False, True])
def test_nested_hierarchy_observers_preserve_arguments_and_restore_after_failure(failure):
    received = []

    def original(*values):
        received.append(values)
        if failure:
            raise RuntimeError("fixture observer failure")

    model = SimpleNamespace(diagnostic_observer=original)
    payload = tuple(object() for _ in range(5))
    with hierarchy(model) as outer:
        installed = model.diagnostic_observer
        with hierarchy(model) as inner:
            if failure:
                with pytest.raises(RuntimeError, match="fixture observer failure"):
                    model.diagnostic_observer(31, 8, *payload)
            else:
                model.diagnostic_observer(31, 8, *payload)
        assert model.diagnostic_observer is installed
    assert outer == inner == [(31, 8)]
    assert received == [(31, 8, *payload)]
    assert model.diagnostic_observer is original


def test_hierarchy_observer_without_existing_instrumentation():
    model = SimpleNamespace(diagnostic_observer=None)
    with hierarchy(model) as observed:
        model.diagnostic_observer(0, 4, object())
    assert observed == [(0, 4)]
    assert model.diagnostic_observer is None
