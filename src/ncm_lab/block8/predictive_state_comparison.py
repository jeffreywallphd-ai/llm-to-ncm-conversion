"""Complete predictive-transfer reports with exact ordinary baseline reuse."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

from .ordinary_evaluation import CONTRACT, collect
from .predictive_state_analysis import forced_summary, training_summary
from .predictive_state_decisions import decisions
from .predictive_state_plan import ARMS, EVALUATIONS
from .prefix_study import publication
from .short_goal_bootstrap import FamilyBootstrap
from .slot_query_comparison import CAPS as PREVIOUS_CAPS, ENDPOINTS as PREVIOUS_ENDPOINTS, compare_endpoints
from .slot_query_evaluation import assemble as previous_assemble
from .spatial_input_plan import bounded_input
from .spatial_state_comparison import StateAnalysisMeter
from .spatial_state_evaluation import evaluation_inputs
from .structured_eval.runtime import Phase, canonical


SEED = 20270101
ENDPOINTS = dict(trajavg="AVG", trajctx="CTX", **PREVIOUS_ENDPOINTS)
CAPS = dict(PREVIOUS_CAPS, read_bytes=64*1024**3, files=1048576,
            scalar_reductions=8000000000, bootstrap_draws=600000000)
POLICY = dict(attempts=3, per_attempt=CAPS, aggregate={key: 3*value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=14400)
VECTOR_CAPS = dict(read_bytes=64*1024**2, write_bytes=8*1024**2,
    retained_bytes=8*1024**2, files=8192,
    predictive_recount_vector_elements=10000000000,
    predictive_recount_scalar_operations=40000000000)
VECTOR_POLICY = dict(attempts=7, per_attempt=VECTOR_CAPS,
    aggregate={key: 7*value for key, value in VECTOR_CAPS.items()}, wall_seconds=3600, stall_seconds=3600)


class PredictiveAnalysisMeter(StateAnalysisMeter):
    def __init__(self, run, budget, vector_budget):
        super().__init__(run, budget, seed=SEED)
        self.vector_budget = vector_budget

    def check(self):
        self.vector_budget.check()
        super().check()

    def charge(self, **work):
        vectors = {key: value for key, value in work.items() if key.startswith("predictive_recount_")}
        if vectors:
            self.vector_budget.charge(**vectors)
        remainder = {key: value for key, value in work.items() if key not in vectors}
        if remainder:
            super().charge(**remainder)


class SeededStatistics:
    """Reuse the work owner while retaining a historical test's original seed."""

    def __init__(self, budget, seed):
        self.budget, self.bootstrap_seed = budget, seed
        bootstrap = FamilyBootstrap
        if getattr(budget, "is_independent_audit", False):
            from .short_goal_audit_statistics import VerifiedBootstrap

            bootstrap = VerifiedBootstrap
        self.resampling = bootstrap(budget, seed=seed)

    def charge(self, **amounts):
        self.budget.charge(**amounts)

    def paired_statistics(self, left, right, metadata, **options):
        return self.resampling.paired(left, right, metadata,
            **dict(options, seed=self.bootstrap_seed, resamples=5000))


def assemble(run, plan, budget):
    spec = plan["predictive_state"]
    previous = bounded_input(spec["predecessor"], budget)
    audit = bounded_input(spec["predecessor_audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != spec["predecessor"]
            or any(plan[key] != previous[key] for key in (*CONTRACT, "teacher", "codec", "baseline", "baseline_plan"))
            or plan["spatial_state"]["rosters"] != previous["spatial_state"]["rosters"]):
        raise ValueError("ordinary baseline reuse requires identical checkpoints, data and inference contracts")
    root = Path(spec["predecessor"]["manifest"]).parent
    context = previous_assemble(SimpleNamespace(root=root, plan_ref=spec["predecessor"]), previous, budget)
    if sum(map(len, context.rows.values())) != 68038:
        raise ValueError("the complete audited R9 ordinary owner graph is required")
    fresh = calls = 0
    for job, count in EVALUATIONS.items():
        result = publication(run.root, job, plan, budget)
        selected, cases = evaluation_inputs(run.root, plan, job, budget)
        values = collect(run.plan_ref, result["cases"], selected, cases, budget)
        if len(values) != result["raw_passes"] or len(values) != count:
            raise ValueError("both predictive endpoints must complete all five ordinary rosters")
        for body in values.values():
            context.rows.setdefault(body["profile"], []).append(body)
            calls += body["work"]["backbone_calls"]
        fresh += count
    if fresh != 9852 or sum(map(len, context.rows.values())) != 77890:
        raise ValueError("the new, exactly reused and historical ordinary census differs")
    context.fresh_passes, context.realized_model_calls = fresh, calls
    context.reused_current_passes, context.historical_context_reuses = 55378, 12660
    context.current_qwen_passes, context.new_qwen_passes = 1642, 0
    context.reuse_contract = dict(predecessor=spec["predecessor"], audit=spec["predecessor_audit"],
        checkpoints_unchanged=True, data_unchanged=True, inference_unchanged=True,
        tracking=True, independent_confirmation=False, architecture_attribution=False)
    return context


def comparison(run, plan, budget, *, context=None):
    context = assemble(run, plan, budget) if context is None else context
    forced = forced_summary(run, plan, context, budget)
    training = {arm: training_summary(run, plan, arm, budget) for arm in ARMS}
    historical = SeededStatistics(budget, 20261231)
    return compare_endpoints(run, plan, budget, context, arms=ARMS, endpoints=ENDPOINTS,
        historical_arms=("slotlate", "slotearly"),
        decision=partial(decisions, forced=forced, inherited_budget=historical),
        extra_summaries=dict(predictive_state=dict(forced=forced), predictive_training=training),
        report_values=dict(schema="block8_predictive_state_report_v1", new_passes=9852,
            diagnostic_passes=30508, raw_passes=77890, all_fresh_outcome_passes=40360,
            exact_current_control_reuses=55378, forced_state_passes=7680,
            forced_actual_model_calls=7680, actual_new_model_calls_scope="fresh ordinary profile passes",
            original_qwen_fresh_forced_windows=1536, fresh_qwen_forced_contract_reused=False,
            predictive_state=dict(coefficient=1., teacher_checkpoint=plan["checkpoint"],
                roles=plan["predictive_state"]["supervision"], forced_profiles=list(forced["profiles"]),
                training_cache=forced["training"]["cache"], cold_witness=forced["training"]["cold_witness"],
                principal={name: values["principal_independent_later_78"] for name, values in forced["profiles"].items()},
                contrasts=forced["contrasts"], conditioning_is_diagnostic=True),
            common_interventions=["late slot geometry", "G initialization", "unchanged R9 practice",
                                  "unit-coefficient predictive supervision on four eligible categories"]))


def compare(run, plan):
    import torch

    torch.set_num_threads(1)
    policy = dict(POLICY, wall_seconds=None) if plan.get("origin") == "real_model" else POLICY
    with Phase(run.root, "comparison", canonical(run.plan_ref), policy).open() as phase:
        with Phase(run.root, "predictive_vector_recount", canonical(run.plan_ref), VECTOR_POLICY).open() as vectors:
            result = comparison(run, plan, PredictiveAnalysisMeter(run, phase, vectors))
            vectors.record.update(result=result["report"], scientific_model_calls=0)
            vectors.durable()
        phase.record.update(model_calls=0, generated_code_executions=0,
                            new_passes=9852, diagnostic_passes=30508, result=result["report"])
        phase.durable()
    return result
