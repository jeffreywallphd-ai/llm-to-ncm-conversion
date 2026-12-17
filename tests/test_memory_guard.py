from dataclasses import asdict

import pytest

from ncm_lab.runtime.memory_guard import GIB, Thresholds, UserService, memory_decision, run_guard


class Unit:
    def __init__(self, states):
        self.states = iter(states)
        self.state = None
        self.signals = []

    def status(self):
        self.state = next(self.states, self.state)
        return {"ActiveState": self.state}

    running = staticmethod(UserService.running)

    def signal(self, name):
        self.signals.append(name)


def policy():
    return dict(unit="ncm-guard-software.service", thresholds=asdict(Thresholds()),
                poll_seconds=.05, caps=dict(polls=10, startup_polls=3, metadata_write_bytes=65536))


def test_low_memory_debounce_resets_and_emergency_is_immediate():
    thresholds = Thresholds()
    assert memory_decision(11*GIB, 0, thresholds) == ("warning", 1)
    assert memory_decision(12*GIB, 1, thresholds) == ("warning", 0)
    assert memory_decision(11*GIB, 1, thresholds) == ("stop", 2)
    assert memory_decision(7*GIB, 0, thresholds) == ("stop", 1)
    assert memory_decision(17*GIB, 2, thresholds) == ("healthy", 0)


@pytest.mark.parametrize("available", [None, -1, 1.5, True])
def test_missing_or_invalid_observation_cannot_look_healthy(available):
    with pytest.raises(ValueError):
        memory_decision(available, 0, Thresholds())


def test_guard_kills_only_named_unit_and_escalates_when_term_does_not_exit(tmp_path):
    unit = Unit(["active"]*10)
    result = run_guard(policy(), tmp_path, sample=lambda: 7*GIB, unit=unit, pause=lambda _: None)
    assert result["status"] == "terminated"
    assert unit.signals[:2] == ["SIGTERM", "SIGKILL"]
    assert (tmp_path / "trigger.json").exists()


def test_invalid_memory_read_fails_closed(tmp_path):
    unit = Unit(["active"]*10)
    with pytest.raises(ValueError):
        run_guard(policy(), tmp_path, sample=lambda: None, unit=unit, pause=lambda _: None)
    assert unit.signals[:2] == ["SIGTERM", "SIGKILL"]


def test_completed_worker_is_not_killed(tmp_path):
    unit = Unit(["active", "inactive", "inactive"])
    result = run_guard(policy(), tmp_path, sample=lambda: 30*GIB, unit=unit, pause=lambda _: None)
    assert result["status"] == "completed"
    assert not unit.signals


def test_guard_work_exhaustion_terminates_worker_and_reservation_cannot_reset(tmp_path):
    unit = Unit(["active"]*20)
    with pytest.raises(RuntimeError, match="observations exhausted"):
        run_guard(policy(), tmp_path, sample=lambda: 30*GIB, unit=unit, pause=lambda _: None)
    assert unit.signals[:2] == ["SIGTERM", "SIGKILL"]
    with pytest.raises(FileExistsError):
        run_guard(policy(), tmp_path, sample=lambda: 30*GIB, unit=unit, pause=lambda _: None)


@pytest.mark.parametrize("name", ["ssh.service", "ncm-test.service; reboot", "../ncm-test.service", "ncm-x.socket"])
def test_guard_refuses_unconfined_service_names(name):
    with pytest.raises(ValueError):
        UserService(name)
