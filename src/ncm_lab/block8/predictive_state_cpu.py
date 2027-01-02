"""Additive finite CPU grouping budgets inside guarded teacher workers."""

from contextlib import contextmanager

from .interface_evaluation import EvaluationMeter
from .predictive_state_preparation import CAPS as INPUT_CAPS
from .structured_eval.runtime import Phase, canonical


CAPS = dict(INPUT_CAPS, predictive_cpu_vector_elements=4000000000,
            predictive_cpu_scalar_operations=16000000000)
POLICY = dict(attempts=4, per_attempt=CAPS, aggregate={key: 4*value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=3600)


class CPUWork:
    def __init__(self, run, phase):
        self.worker, self.phase = EvaluationMeter(run), phase

    def check(self):
        self.phase.check()
        self.worker.check()

    def charge(self, **amounts):
        self.phase.charge(**amounts)
        for key, count in amounts.items():
            if key.startswith("predictive_cpu_"):
                self.worker.run.reserve(key, count)
            else:
                self.worker.charge(**{key: count})

    def durable(self):
        self.phase.durable()
        self.worker.durable()


@contextmanager
def preparation_scope(run):
    with Phase(run.root, "predictive_cpu_cache_preparation", canonical(run.plan_ref), POLICY).open() as phase:
        phase.record.update(guarded_worker=run.id, stage=run.name, plan=run.plan_ref)
        phase.durable()
        yield CPUWork(run, phase)
