"""Normal inference leases and an interrupted suffix, qualified before model work."""

from collections import Counter

from .short_goal_qualification import LeaseMeter
from .ordinary_evaluation import matrix
from .spatial_input_plan import bounded_input
from .spatial_state_plan import ARMS, DIAGNOSTICS, EVALUATIONS, SCOPES
from .structured_eval.runtime import InferenceLease,canonical


def owner_joins(rosters, interventions, previous_profile_rows, budget):
    """Exercise the full symbolic owner graph alongside actual fresh case keys."""
    cases = [case for values in rosters.values() for case in values]
    if len(cases)!=1642 or len({case["id"] for case in cases})!=1642:
        raise ValueError("all 1642 distinct unchanged current questions are required")
    old,new,diagnostic = set(),set(),set()
    for profile,count in previous_profile_rows.items():
        kinds = ("free","gold_prefix") if profile.endswith("-native") else ("free",)
        if type(count) is not int or count<=0 or count%len(kinds) or count//len(kinds)>1642:
            raise ValueError("the closed per-profile symbolic owner support differs")
        old.update((profile,"prior-case-"+str(index),"legacy",kind)
                   for index in range(count//len(kinds)) for kind in kinds)
    for arm in ARMS:
        profiles = [dict(id=arm+"-"+mode,mode=mode) for mode in ("native","causal")]
        for panel,roster in rosters.items():
            expected = matrix(profiles,roster)
            if new.intersection(expected) or len(expected)!=EVALUATIONS["eval_"+arm+"_"+panel]:
                raise ValueError("the fresh report joins contain a duplicate or missing ordinary owner")
            new.update(expected)
        for condition,requests in interventions.items():
            keys = {(arm,condition,row["recipient"],row["donor"],row["cap"]) for row in requests}
            if len(keys)!=DIAGNOSTICS["diagnostics_"+arm+"_"+condition] or diagnostic.intersection(keys):
                raise ValueError("the intervention report joins repeat or omit a registered recipient")
            diagnostic.update(keys)
    if len(old)!=48334 or len(new)!=9852 or len(old|new)!=58186 or len(diagnostic)!=5418:
        raise ValueError("the complete ordinary/context and separately tagged diagnostic owner census differs")
    budget.charge(check_operations=4*(len(old)+len(new)+len(diagnostic)))
    return dict(schema="block8_spatial_state_symbolic_owner_joins_v1",status="passed",
        previous_ordinary_context_rows=len(old),new_ordinary_rows=len(new),ordinary_context_rows=len(old|new),
        diagnostic_rows=len(diagnostic),new_ordinary_keys_sha256=canonical(sorted(new)),
        symbolic_prior_keys_sha256=canonical(sorted(old)),diagnostic_keys_sha256=canonical(sorted(diagnostic)),
        actual_fresh_case_keys=True,prior_case_identities="Synthetic per-profile identities with exact closed row counts",
        actual_prior_ownership="Verified by the closed predecessor audit, full assembly and the subsequent independent raw audit",
        fixture_only=True,scientific_model_calls=0)


def qualify(plan, budget):
    spec,caps = plan["spatial_state"],plan["limits"]
    rosters = {name:bounded_input(ref,budget)["cases"] for name,ref in spec["rosters"].items()}
    cases = {case["id"]:case for values in rosters.values() for case in values}
    by_job,by_scope,aggregate = {},{},Counter()
    largest = None
    for job,count in {**EVALUATIONS,**DIAGNOSTICS}.items():
        meter,passes = LeaseMeter(),0
        if job in EVALUATIONS:
            panel = job.rsplit("_",1)[1]
            inputs = [(case,commit) for case in rosters[panel] for commit in (8,8,1)]
        else:
            condition = job.rsplit("_",1)[1]
            requests = bounded_input(spec["interventions"][condition],budget)["requests"]
            inputs = [(dict(cases[row["recipient"]],cap=row["cap"]),8) for row in requests]
        for case,commit in inputs:
            variant, = case["variants"].values()
            before = meter.work.copy()
            InferenceLease(meter,len(variant["prompt_ids"]),case["cap"],commit)
            extra = meter.work-before
            if largest is None or extra["source_positions"]>largest[1]["source_positions"]:
                largest = job,extra
            passes += 1
        value = dict(passes=passes,calls=meter.work["model_calls"],source=meter.work["source_positions"],
                     answer=meter.work["answer_positions"],canvas=meter.work["canvas_positions"])
        if (passes!=count or value["calls"]>caps["per_attempt_calls"]
                or value["source"]>caps["per_attempt_source_positions"]
                or value["answer"]+value["canvas"]>caps["per_attempt_answer_canvas"]):
            raise ValueError("a complete normal-entry spatial-state job exceeds its finite work allowance")
        by_job[job] = value
        by_scope.setdefault(SCOPES[job],Counter()).update(value)
        aggregate.update(value)
    if dict(aggregate)!=spec["census"]["both_arms"]:
        raise ValueError("actual inference leases differ from the complete independently registered census")
    for value in by_scope.values():
        if (value["calls"]>caps["per_model_calls"] or value["source"]>caps["per_model_source_positions"]
                or value["answer"]+value["canvas"]>caps["per_model_answer_canvas"]):
            raise ValueError("an entire read arm exceeds its finite primary inference allowance")
    interrupted = Counter(aggregate)
    extra = largest[1]
    interrupted.update(passes=1,calls=extra["model_calls"],source=extra["source_positions"],
                       answer=extra["answer_positions"],canvas=extra["canvas_positions"])
    for field,counter in (("passes","evaluation_passes"),("calls","evaluation_calls"),
                          ("source","evaluation_source_positions")):
        if interrupted[field]>caps["extra"][counter]["aggregate"]:
            raise ValueError("one interrupted case exceeds the registered recovery work reserve")
    census = bounded_input(plan["short_goal"]["census"],budget)
    fit_source = 2*(census["native_source"]+census["causal_source"])
    fit_calls = 2*30720
    fit_answer = 4*census["labels"]+2*81920
    if (aggregate["calls"]+fit_calls+5000>caps["aggregate_calls"]
            or aggregate["source"]+fit_source+6000000>caps["aggregate_source_positions"]
            or aggregate["answer"]+aggregate["canvas"]+fit_answer+250000>caps["aggregate_answer_canvas"]):
        raise ValueError("the clean proof, fit and complete inference graph exceeds the enclosing primary budgets")
    return dict(status="passed",scientific_model_calls=0,optimizer_updates=0,jobs=by_job,
        scopes={key:dict(value) for key,value in by_scope.items()},clean_evaluation=dict(aggregate),
        interrupted_case=dict(stage=largest[0],reservation=dict(extra)),interrupted_evaluation=dict(interrupted),
        planned_fit=dict(calls=fit_calls,source=fit_source,answer_and_canvas=fit_answer),
        fitted_roles=list(ARMS),native_training_calls=dict.fromkeys(ARMS,10240),
        donor_processor_leases_per_arm=spec["census"]["donor_calls_per_arm"],
        diagnostic_sequences_are_separate=True,first_canvas_repeats_supply_no_solve_outcomes=True)
