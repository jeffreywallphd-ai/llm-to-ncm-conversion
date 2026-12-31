"""Complete ordinary and tagged-intervention reports for the two state reads."""

from collections import Counter
from types import SimpleNamespace

from ncm_lab.embedded.relation_input import RelationParser

from .prefix_comparison import sidecar
from .prefix_diagnostics import condition_record
from .prefix_statistics import sequence_summary
from .prefix_study import publication
from .constraint_data import next_cell
from .relation_comparison import graph_scores
from .short_goal_analysis import AnalysisMeter, task_cells, training_trace
from .short_goal_comparison import ENDPOINTS as PREVIOUS_ENDPOINTS, legacy_view, save_parts
from .short_goal_replay import summary as replay_summary
from .short_goal_statistics import mode_conversion, operation_summary
from .spatial_input_plan import bounded_input
from .spatial_state_analysis import StateMeasurements, require
from .spatial_state_decisions import decisions
from .spatial_state_diagnostics import body_as_ordinary, validate_repeat
from .spatial_state_evaluation import assemble, profiles
from .spatial_state_plan import ARMS, CONDITIONS, SEED
from .structured_eval.profiles import RealTokenizer
from .structured_eval.scoring import MOVES
from .structured_eval.runtime import Phase, canonical, reference


GIB,MIB = 1024**3,1024**2
CAPS = dict(read_bytes=32*GIB,asset_read_bytes=160*GIB,write_bytes=3*GIB,retained_bytes=GIB,
    files=524288,solver_nodes=200000000,bootstrap_draws=400000000,scalar_reductions=4000000000,
    state_reconstructions=6000,state_reference_dense_terms=5000000000)
POLICY = dict(attempts=2,per_attempt=CAPS,aggregate={key:2*value for key,value in CAPS.items()},
              wall_seconds=3600,stall_seconds=14400)
ENDPOINTS = dict(interpolation="I",spatial="G",**PREVIOUS_ENDPOINTS)


class StateAnalysisMeter(AnalysisMeter):
    def __init__(self, run, budget, *, seed=SEED):
        super().__init__(run,budget,seed=seed)

    def charge(self, **work):
        state = {key:value for key,value in work.items() if key.startswith("state_")}
        if state:
            self.budget.charge(**state)
            for key,value in state.items():
                self.run.run.reserve(key,value)
        super().charge(**{key:value for key,value in work.items() if key not in state})


def operations(rows, roster, eos_ids, *, native, budget=None):
    if budget is not None:
        positions = sum(len(case["row"]["reference"].split(",")) for case in roster["cases"])
        budget.charge(solver_nodes=4*positions,scalar_reductions=16*positions)
    result = operation_summary(rows,roster,eos_ids,native=native)
    cases = {case["id"]:case for case in roster["cases"]}
    non_toward,positions = [],{}
    for family in roster["families"]:
        result["families"][family["id"]]["full_ids"] = family["full"]
        if family["split"]!="dev":
            continue
        for key in family["full"]:
            case,individual = cases[key],result["individuals"][key]
            truth = case["row"]["truth"]
            direction = MOVES[individual["expected_actions"][0]]
            if sum((truth["goal"][axis]-truth["start"][axis])*direction[axis] for axis in (0,1))<=0:
                non_toward.append(key)
            here,previous = tuple(truth["start"]),None
            for index,move in enumerate(individual["expected_actions"]):
                choices = sum((following:=next_cell(truth["maze"],here,option)) is not None and following!=previous
                              for option in MOVES)
                kind = "room_decision" if index%2==0 else "corridor_repeat"
                label = kind+("/branching" if choices>1 else "/forced")
                counts = positions.setdefault(label,Counter())
                counts.update(supported=1,raw_correct=index<len(individual["actions"]) and individual["actions"][index]==move,
                    admitted=individual["admitted"],correct_prior=individual["actions"][:index]==individual["expected_actions"][:index])
                previous,here = here,next_cell(truth["maze"],here,move)
    result["non_toward_individuals"] = dict(queries=len(non_toward),registered_real_queries=40,
        ids=non_toward,admitted=sum(result["individuals"][key]["admitted"] for key in non_toward),
        firsts=sum(bool(result["individuals"][key]["prefix"]["1"]) for key in non_toward),
        twos=sum(bool(result["individuals"][key]["prefix"]["2"]) for key in non_toward),
        eights=sum(bool(result["individuals"][key]["token_prefix"]["8"]) for key in non_toward),
        optimal=sum(result["individuals"][key]["optimal"] for key in non_toward))
    result["decision_positions"] = {key:dict(value) for key,value in positions.items()}
    result["near_full_transfer"] = {}
    for split in ("train","dev"):
        for horizon in (2,4,6,8):
            selected = [row for row in result["families"].values() if row["split"]==split and row["horizon"]==horizon]
            result["near_full_transfer"][split+"/"+str(horizon)] = dict(families=len(selected),
                raw_2x2={str(near)+"/"+str(full):sum(bool(row["near_raw_exact"])==near
                    and bool(row["full"]["raw_token_j"][str(horizon)])==full for row in selected)
                    for near in (False,True) for full in (False,True)},
                near_admitted=sum(row["near_admitted_exact"] for row in selected),
                near_timely_optimal=sum(row["near_optimal"] for row in selected),
                full_optimal=sum(row["full"]["optimal"] for row in selected),
                same_horizon_conversion=sum(row["near_raw_exact"] and row["full"]["raw_token_j"][str(horizon)] for row in selected))
    return result


def read_diagnostics(run, plan, context, arm, budget, state, *, conditions=CONDITIONS):
    fitted = publication(run.root,"train_"+arm,plan,budget)
    profile = profiles(plan,arm,fitted,budget)[0]
    ordinary = {body["record_id"]:body for body in context.rows[arm+"-native"] if body["kind"]=="free"}
    values,refs = {},{}
    for condition,count in conditions.items():
        job = "diagnostics_"+arm+"_"+condition
        result = publication(run.root,job,plan,budget)
        roster = bounded_input(plan["spatial_state"]["interventions"][condition],budget)
        require(result["condition"]==condition and result["profile"]==profile["id"]
            and result["raw_passes"]==len(result["cases"])==count==len(roster["requests"]),
            "a complete separately tagged intervention publication is required")
        selected = {}
        for request,ref in zip(roster["requests"],result["cases"],strict=True):
            contract = canonical([run.plan_ref,profile,condition,request,roster["source_rosters"]])
            body = condition_record(ref,budget,contract=contract)
            require(body["condition"]==condition and body["record_id"]==request["recipient"]
                and body["donor_id"]==request["donor"] and body["cap"]==request["cap"]
                and body["profile"]==profile["id"] and body["weights_sha256"]==fitted["weights_sha256"]
                and body["first_canvas_only"]==(condition=="intact"),"an intervention changed its fixed public request")
            case = context.all_cases[body["record_id"]]
            selected[case["id"]] = body
            mode = condition if condition in ("intact","zero","crossover") else "donor"
            inspected = dict(body,kind="free")
            state.inspect(inspected,case,arm,condition=mode,
                          donor=context.all_cases[request["donor"]] if request["donor"] is not None else None)
            if condition=="intact":
                validate_repeat(body,ordinary[case["id"]])
        values[condition],refs[condition] = selected,result["cases"]
    operation,graphs = {},{}
    for condition in (name for name in conditions if name!="intact"):
        replacements = {key:body_as_ordinary(body,context.all_cases[key]) for key,body in values[condition].items()}
        merged = [replacements.get(key,body) for key,body in ordinary.items()]
        operation[condition] = operations(merged,context.operation,plan["eos_ids"],native=False,budget=budget)
        rail_ids = {case["id"] for case in context.graph_panel["cases"]}
        graphs[condition] = graph_scores([body for body in merged if body["record_id"] in rail_ids],context.graph_panel)
    donor_results = {}
    original_operation = operations(list(ordinary.values()),context.operation,plan["eos_ids"],native=False,budget=budget)
    for condition in ("sibling","neutral","directed"):
        measured,orientation = [],Counter()
        for index,body in enumerate(values[condition].values()):
            recipient,donor = context.all_cases[body["record_id"]],context.all_cases[body["donor_id"]]
            variant, = recipient["variants"].values()
            other_variant, = donor["variants"].values()
            before,after = ordinary[recipient["id"]],body
            width = 2 if condition!="directed" else len(other_variant["answer_ids"])-1
            donor_ids = other_variant["answer_ids"][:width]
            before_ids,after_ids = before["generation"]["token_ids"],after["generation"]["token_ids"]
            following = int(after_ids[:width]==donor_ids)-int(before_ids[:width]==donor_ids)
            orientation[str(index%2)] += following
            own = variant["answer_ids"][:2]
            measured.append(dict(recipient=recipient["id"],donor=donor["id"],donor_following_change=following,
                before_follows_donor=before_ids[:width]==donor_ids,after_follows_donor=after_ids[:width]==donor_ids,
                lost_correct_recipient_two=bool(before["score"]["admitted"] and before_ids[:2]==own
                    and not (after["score"]["admitted"] and after_ids[:2]==own)),
                admitted_before=before["score"]["admitted"],admitted_after=after["score"]["admitted"],
                changed=before_ids!=after_ids,both_wrong=not before["score"]["complete"] and not after["score"]["complete"],
                predicted_distance_mismatch=any(row.get("predicted_distance")!=row.get("donor_predicted_distance")
                    for packet in after["generation"]["spatial_state_work"]["observations"] for row in packet["reads"])))
            if arm=="interpolation" and condition=="sibling" and not measured[-1]["predicted_distance_mismatch"]:
                require(before_ids==after_ids,"the exact same-distance interpolation donor null changed")
        lost = sum(row["split"]=="dev" and row["full"]["j"]["2"]
            and not operation[condition]["families"][key]["full"]["j"]["2"]
            for key,row in original_operation["families"].items())
        donor_results[condition] = dict(queries=len(measured),donor_following_net=sum(row["donor_following_change"] for row in measured),
            orientation_nets=dict(orientation),lost_correct_recipient_twos=sum(row["lost_correct_recipient_two"] for row in measured),
            lost_recipient_j2_families=lost,individuals=measured,
            mismatched_predicted_distance=sum(row["predicted_distance_mismatch"] for row in measured))
    return dict(operations=operation,graphs=graphs,donor=donor_results,raw_references=refs,
                first_canvas_repeats_counted_as_solved_cases=False)


def comparison(run, plan, budget):
    context = assemble(run,plan,budget)
    names = [arm+"-"+mode for arm in ENDPOINTS for mode in (("causal",) if arm=="original" else ("native","causal"))]
    sequence_ids = {case["id"] for case in context.sequences["cases"]}
    sequences,replay,cells = {},{},{}
    for name in names:
        values = context.rows[name]
        sequences[name] = sequence_summary([body for body in values if body["record_id"] in sequence_ids],
                                          context.sequences,plan["eos_ids"])
        cases = [context.all_cases[key] for key in sorted({body["record_id"] for body in values})]
        replay[name] = replay_summary(values,cases,plan["eos_ids"],native=name.endswith("-native"))
        cells[name] = task_cells(values,context.all_cases)
    operation_names = [arm+"-"+mode for arm in (*ARMS,"direct","short_goal","causal","spatial_input")
                       for mode in ("native","causal")]+["original-causal"]
    operation = {name:operations(context.rows[name],context.operation,plan["eos_ids"],native=name.endswith("-native"),budget=budget)
                 for name in operation_names}
    results = {arm:legacy_view(context,arm,plan,budget) for arm in (*ARMS,"direct","short_goal","causal")}
    for alias,arm in (("D","local"),("S","prefix"),("T","tied"),("E","early"),("prior_L","learned_relations")):
        results[alias] = legacy_view(context,arm,plan,budget)
    budget.charge(asset_read_bytes=128*MIB,files=128)
    tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"],settings=plan["inputs"]["settings"]))
    require(tokenizer.identity()==plan["tokenizer"],"post-generation scoring requires the unchanged pinned tokenizer")
    coefficients = plan["spatial_state"]["models"]["spatial"]["coefficients"]
    require(coefficients==plan["spatial_state"]["models"]["interpolation"]["coefficients"],"both fitted arms require identical state coefficients")
    measurements = StateMeasurements(coefficients,RelationParser(tokenizer.inner),budget)
    state,diagnostics = {},{}
    for arm in ARMS:
        for body in context.rows[arm+"-native"]:
            case = context.all_cases[body["record_id"]]
            inspected = measurements.inspect(body,case,arm)
            measurements.acquire(case,inspected,arm=arm)
        state[arm] = measurements.summary(arm,context.operation)
        diagnostics[arm] = read_diagnostics(run,plan,context,arm,budget,measurements)
    verdict = decisions(operation,sequences,replay,results,diagnostics,state,budget)
    destination = SimpleNamespace(root=run.root/"comparison-attempts"/run.id,save=run.save)
    artifacts = {}
    for category,values in (("sequences",sequences),("operations",operation),("task_cells",cells),
                            ("state",state),("diagnostics",diagnostics)):
        for name,value in values.items():
            artifacts[category+"/"+name] = save_parts(destination,budget,category+"-"+name,value)
    for category,values in (("replay",replay),("legacy",{name:vars(value) for name,value in results.items()})):
        for name,value in values.items():
            artifacts[category+"/"+name] = {field:save_parts(destination,budget,category+"-"+name+"-"+field,body)
                                           for field,body in value.items()}
    table = []
    for name in names:
        arm,mode = name.rsplit("-",1)
        if arm in results:
            value = results[arm].profiles["L/table/"+mode]
        elif arm in ("spatial_input","original"):
            value = results["direct"].profiles[f"{ENDPOINTS[arm]}/table/{mode}"]
        else:
            value = results[ENDPOINTS[arm]].profiles["L/table/"+mode]
        table.append(dict(model=ENDPOINTS[arm],profile=name,mode=mode,
            status="fresh" if arm in ARMS else "reused_identical_contract",
            native_is_diagnostic=arm=="causal" and mode=="native",language=value["language"],arithmetic=value["arithmetic"],
            puzzles={suite:value["structured"][suite]["solve"]["root_counts"]["complete"]
                     for suite in ("sudoku","graph","maze","conceptarc")},
            sequences={bank:sequences[name]["banks"][bank]["exact_pairs"] for bank in ("sort","move")},
            operation=operation[name]["totals"] if name in operation else None))
    for mode in ("native","causal"):
        name = "learned_relations-"+mode
        value = results["prior_L"].profiles["L/table/"+mode]
        table.append(dict(model="L",profile=name,mode=mode,status="reused_identical_contract",
            native_is_diagnostic=False,language=value["language"],arithmetic=value["arithmetic"],
            puzzles={suite:value["structured"][suite]["solve"]["root_counts"]["complete"]
                     for suite in ("sudoku","graph","maze","conceptarc")},sequences=None,operation=None,
            unmeasured=["new sequence bank","R7 operation bank"],actual_profile_rows=len(context.rows[name])))
    report = dict(schema="block8_spatial_state_report_v1",plan=run.plan_ref,core_table=table,
        new_passes=9852,diagnostic_passes=5418,exact_current_control_reuses=35674,historical_context_reuses=12660,
        raw_passes=sum(map(len,context.rows.values())),actual_new_model_calls=context.realized_model_calls,
        leased_outcomes=plan["spatial_state"]["census"],decisions=verdict,summaries=artifacts,
        training={arm:training_trace(run,arm,budget,trace_key="spatial_state_training") for arm in ARMS},
        base_qwen=dict(reused_passes=1642,fresh_passes=0,profile="original-causal",inference_contract=context.reuse_contract),
        resampling=budget.resampling.inventory(),actual_profile_rows={name:len(rows) for name,rows in context.rows.items()},
        mode_conversion={arm:mode_conversion(operation[arm+"-native"],operation[arm+"-causal"])
                         for arm in (*ARMS,"direct","short_goal","causal","spatial_input")},
        state_fit=plan["spatial_state"]["state_fit"],scope="One matched training seed with repeated whole-family development tracking panels",
        strong_engineered_spatial_prior=True,independent_confirmation=False,architecture_attribution=False)
    report_ref = sidecar(destination,budget,"summary",report)
    run.save(run.root/"report.json",report,replace=(run.root/"report.json").exists())
    return dict(report=report_ref,canonical_report=reference(run.root/"report.json",budget),
                artifacts=[report_ref,*[ref for value in artifacts.values()
                    for ref in (value.values() if "manifest" not in value else [value])]])


def compare(run, plan):
    policy = dict(POLICY,wall_seconds=None) if plan.get("origin")=="real_model" else POLICY
    with Phase(run.root,"comparison",canonical(run.plan_ref),policy).open() as phase:
        result = comparison(run,plan,StateAnalysisMeter(run,phase))
        phase.record.update(model_calls=0,generated_code_executions=0,new_passes=9852,diagnostic_passes=5418,result=result["report"])
        phase.durable()
    return result
