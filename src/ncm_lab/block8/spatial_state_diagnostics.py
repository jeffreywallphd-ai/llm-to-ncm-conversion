"""Tagged complete native sequences with public-input state interventions."""

from copy import copy

import torch

from .interface_evaluation import EvaluationMeter
from .ordinary_evaluation import collect
from .prefix_diagnostics import condition_record
from .prefix_study import publication
from .spatial_input_plan import bounded_input
from .spatial_state_evaluation import evaluation_inputs, profiles
from .spatial_state_plan import DIAGNOSTICS
from .structured_eval.execution import validate_generation
from .structured_eval.profiles import RealBackend
from .structured_eval.runtime import canonical, reference
from .structured_eval.serialization_data import score_output


def ordinary_records(run, plan, arm, budget):
    cases,free = {},{}
    for panel in ("legacy","added","graphs","operation"):
        job = "eval_"+arm+"_"+panel
        selected,roster = evaluation_inputs(run.root,plan,job,budget)
        result = publication(run.root,job,plan,budget)
        values = collect(run.plan_ref,result["cases"],selected,roster,budget)
        cases.update({case["id"]:case for case in roster})
        free.update({value["record_id"]:value for value in values.values()
                     if value["profile"]==arm+"-native" and value["kind"]=="free"})
    return cases,free


def validate_repeat(body, ordinary):
    expected = ordinary["generation"]["token_ids"][:8]
    if body["generation"]["token_ids"] != expected:
        raise ValueError("the intact first canvas differs from its ordinary committed IDs and first terminator")
    actual = body["generation"]["spatial_state_work"]["observations"][0]["reads"]
    previous = ordinary["generation"]["spatial_state_work"]["observations"][0]["reads"]
    if [value["used_read_sha256"] for value in actual] != [value["used_read_sha256"] for value in previous]:
        raise ValueError("the intact first canvas changed its preintervention state-read bytes")


def execute(run, plan, job):
    diagnostics = DIAGNOSTICS
    if "slot_queries" in plan:
        from .slot_query_plan import DIAGNOSTICS as diagnostics
    if "predictive_state" in plan:
        from .predictive_state_plan import DIAGNOSTICS as diagnostics
        from .slot_query_training import registered_arms

        registered_arms(plan)
    if job not in diagnostics:
        raise ValueError("one complete predeclared state intervention is required")
    arm,condition = job.removeprefix("diagnostics_").rsplit("_",1)
    budget = EvaluationMeter(run)
    fitted = publication(run.root,"train_"+arm,plan,budget)
    profile = profiles(plan,arm,fitted,budget)[0]
    roster = bounded_input(plan["spatial_state"]["interventions"][condition],budget)
    requests = roster["requests"]
    if roster["condition"]!=condition or len(requests)!=diagnostics[job]:
        raise ValueError("the complete frozen public-input intervention roster changed")
    cases,ordinary = ordinary_records(run,plan,arm,budget)
    jobs = []
    for request in requests:
        contract = canonical([run.plan_ref,profile,condition,request,roster["source_rosters"]])
        path = run.root/"diagnostics"/job/(contract+".json")
        saved = condition_record(reference(path,budget),budget,contract=contract) if path.exists() else None
        jobs.append((request,contract,path,saved))
    backend,refs = None,[]
    try:
        if any(saved is None for *_,saved in jobs):
            budget.charge(model_loads=1)
            backend = RealBackend(profile,plan,budget)
        for request,contract,path,saved in jobs:
            case = cases[request["recipient"]]
            if saved is None:
                budget.charge(cases=1)
                variant, = case["variants"].values()
                backend.plan = dict(plan,max_context_tokens=request["context"])
                mode = condition if condition in ("intact","zero","crossover") else "donor"
                donor = None
                if request["donor"] is not None:
                    donor_variant, = cases[request["donor"]]["variants"].values()
                    donor = backend.model.relation_parser.parse(donor_variant["prompt_ids"])
                    if donor is None:
                        raise ValueError("an intervention donor must activate its public parser")
                with torch.inference_mode(),backend.model.spatial_state.diagnostic(mode,donor=donor):
                    generation = backend.generate(variant["prompt_ids"],request["cap"])
                eos = validate_generation(generation,profile,plan,request["cap"],False)
                text = backend.decode(generation["token_ids"])
                score = None if condition=="intact" else score_output(case["row"],text,eos,"legacy")
                saved = dict(contract=contract,profile=profile["id"],weights_sha256=fitted["weights_sha256"],
                    condition=condition,record_id=case["id"],root_id=case["root_id"],donor_id=request["donor"],
                    cap=request["cap"],first_canvas_only=condition=="intact",generation=generation,text=text,score=score,
                    work=dict(backbone_calls=generation["backbone_calls"],
                        source_positions=generation["actual_first_layer_query_positions"],
                        hierarchy_updates=generation["hierarchy_updates"]),
                    execution_owner=dict(stage=run.name,attempt=run.id,plan=run.plan_ref,
                                         resource_receipt=reference(run.path/"resource-policy.json",budget)))
                run.save(path,dict(contract=contract,body=saved,sha256=canonical(saved)))
                budget.durable()
            if (saved["profile"]!=profile["id"] or saved["weights_sha256"]!=fitted["weights_sha256"]
                    or saved["condition"]!=condition or saved["record_id"]!=case["id"]
                    or saved["donor_id"]!=request["donor"] or saved["cap"]!=request["cap"]):
                raise ValueError("a cached state intervention changed its model, public request or decoding cap")
            if condition=="intact":
                validate_repeat(saved,ordinary[case["id"]])
            if condition=="sibling" and arm=="interpolation":
                rows = [row for packet in saved["generation"]["spatial_state_work"]["observations"] for row in packet["reads"]]
                same_distance = all(row["predicted_distance"]==row["donor_predicted_distance"] for row in rows)
                if same_distance and saved["generation"]["token_ids"]!=ordinary[case["id"]]["generation"]["token_ids"]:
                    raise ValueError("an interpolation sibling swap violated its exact same-distance numerical null")
            refs.append(reference(path,budget))
            if len(refs)%100==0 or len(refs)==len(jobs):
                run.save(run.root/"diagnostics"/job/"status.json",
                         dict(stage=job,completed=len(refs),total=len(jobs)),replace=True)
                print(dict(stage=job,completed=len(refs),total=len(jobs)),flush=True)
    finally:
        if backend is not None:
            backend.close()
    return dict(cases=refs,raw_passes=len(refs),condition=condition,profile=profile["id"],artifacts=refs)


def body_as_ordinary(body, case):
    """Reuse unchanged outcome scorers on complete tagged diagnostic sequences."""
    if body["first_canvas_only"] or body["score"] is None:
        raise ValueError("first-canvas repeats cannot supply completed solve outcomes")
    value = copy(body)
    value.update(kind="free",encoding=next(iter(case["variants"])),suite=case["suite"],
                 role=case["role"],difficulty=case["difficulty"])
    return value
