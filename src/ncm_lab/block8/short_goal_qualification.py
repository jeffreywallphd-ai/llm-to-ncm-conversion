"""Metadata-only normal-entry-point work and interrupted-suffix qualification."""

from collections import Counter

from .prefix_preparation import reserve_census
from .short_goal_plan import ARMS, PASS_COUNTS, SCOPES
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import InferenceLease


class LeaseMeter:
    def __init__(self):
        self.work = Counter()

    def charge(self, **work):
        self.work.update(work)

    def check(self):
        pass


def qualify(plan, budget):
    rosters = {name: bounded_input(ref, budget)["cases"] for name, ref in plan["short_goal"]["rosters"].items()}
    caps = plan["limits"]
    by_job, by_scope, aggregate = {}, {}, Counter()
    largest_case = None
    for job, count in PASS_COUNTS.items():
        panel = job.rsplit("_", 1)[1]
        meter = LeaseMeter()
        passes = 0
        for case in rosters[panel]:
            for variant in case["variants"].values():
                for commit in ((1,) if job == "eval_original_operation" else (8, 8, 1)):
                    before = meter.work.copy()
                    InferenceLease(meter, len(variant["prompt_ids"]), case["cap"], commit)
                    actual = meter.work - before
                    if largest_case is None or actual["source_positions"] > largest_case[1]["source_positions"]:
                        largest_case = job, actual
                    passes += 1
        expected = reserve_census(rosters[panel], (1,) if job == "eval_original_operation" else (8, 8, 1))
        translated = dict(passes=passes, calls=meter.work["model_calls"], source=meter.work["source_positions"],
                          answer=meter.work["answer_positions"], canvas=meter.work["canvas_positions"])
        if translated != expected or passes != count:
            raise ValueError("normal inference leases disagree with the independent registered census")
        by_job[job] = translated
        by_scope.setdefault(SCOPES[job], Counter()).update(translated)
        aggregate.update(translated)
        if (translated["calls"] > caps["per_attempt_calls"] or translated["source"] > caps["per_attempt_source_positions"]
                or translated["answer"] + translated["canvas"] > caps["per_attempt_answer_canvas"]):
            raise ValueError("a complete evaluation job exceeds its actual primary counter allowance")
    if dict(aggregate) != plan["short_goal"]["reservations"]:
        raise ValueError("the complete clean evaluation lease graph differs from registration")
    for scope, values in by_scope.items():
        if (values["calls"] > caps["per_model_calls"] or values["source"] > caps["per_model_source_positions"]
                or values["answer"] + values["canvas"] > caps["per_model_answer_canvas"]):
            raise ValueError("a fitted or unchanged control scope exceeds its work allowance")
    interrupted = Counter(aggregate)
    extra = largest_case[1]
    interrupted.update(passes=1, calls=extra["model_calls"], source=extra["source_positions"],
                       answer=extra["answer_positions"], canvas=extra["canvas_positions"])
    for name, key in (("passes", "evaluation_passes"), ("calls", "evaluation_calls"),
                      ("source", "evaluation_source_positions")):
        if interrupted[name] > caps["extra"][key]["aggregate"]:
            raise ValueError("a lost in-flight case exhausts the registered interrupted-suffix allowance")
    census = bounded_input(plan["short_goal"]["census"], budget)
    native_source = census["native_source"] + census["causal_source"]
    fitted_source = 2 * native_source + census["causal_source"]
    fit_calls = 2 * 30720 + 20480
    fit_answer = 5 * census["labels"] + 2 * 81920
    if (aggregate["calls"] + fit_calls + 5000 > caps["aggregate_calls"]
            or aggregate["source"] + fitted_source + 6000000 > caps["aggregate_source_positions"]
            or aggregate["answer"] + aggregate["canvas"] + fit_answer + 250000 > caps["aggregate_answer_canvas"]):
        raise ValueError("the clean inference, targets, proof and fit graph exceeds the enclosing primary budgets")
    return dict(status="passed", model_calls=0, optimizer_updates=0, jobs=by_job,
        scopes={key: dict(value) for key, value in by_scope.items()}, clean_evaluation=dict(aggregate),
        interrupted_case=dict(stage=largest_case[0], reservation=dict(extra)), interrupted_evaluation=dict(interrupted),
        planned_fit=dict(calls=fit_calls, source=fitted_source, answer_and_canvas=fit_answer),
        fitted_roles=list(ARMS), native_training_calls=dict(direct=10240, short_goal=10240, causal=0))
