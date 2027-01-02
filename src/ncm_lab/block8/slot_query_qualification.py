"""Complete normal-entry leases, observer bounds and disjoint owned case joins."""

from collections import Counter

from .ordinary_evaluation import matrix
from .short_goal_io import read_index
from .short_goal_qualification import LeaseMeter
from .slot_query_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, SCOPES
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import InferenceLease, canonical


EXPECTED = dict(passes=32680, calls=373910, source=115208538, answer=1112368, canvas=843952)


def qualify(plan, budget, *, registrations=None):
    evaluations = EVALUATIONS if registrations is None else registrations.EVALUATIONS
    diagnostics = DIAGNOSTICS if registrations is None else registrations.DIAGNOSTICS
    children_registry = CHILDREN if registrations is None else registrations.CHILDREN
    write_scopes = SCOPES if registrations is None else registrations.SCOPES
    expected_work = EXPECTED if registrations is None else registrations.BASE_EXPECTED
    rosters = {name: bounded_input(ref, budget)["cases"] for name, ref in plan["spatial_state"]["rosters"].items()}
    cases = {case["id"]: case for roster in rosters.values() for case in roster}
    if len(cases) != 1642 or sum(map(len, rosters.values())) != 1642:
        raise ValueError("the complete unchanged single-variant ordinary roster is required")
    children = [case for case in rosters["sequences"] if case["role"] == "heldout_sequence"]
    if len(children) != 256:
        raise ValueError("all held-out sequence siblings must enter every registered child condition")
    jobs, scopes, aggregate = {}, {}, Counter()
    groups = dict(ordinary=Counter(), spatial=Counter(), children=Counter())
    native_by_scope = Counter()
    geometry_by_scope, geometry_total = {}, Counter()
    for job, expected in {**evaluations, **diagnostics, **children_registry}.items():
        meter, count = LeaseMeter(), 0
        geometry = Counter()

        def native_geometry(prompt, canvases, *, folded=False):
            geometry.update(native_canvases=canvases)
            if not folded:
                geometry.update(slot_attention_mask_elements=36*sum((prompt+8*index+8)**2 for index in range(canvases)),
                    slot_geometry_elements=148*8*4096*canvases, slot_port_calls=2*canvases)
        if job in evaluations:
            panel = job.rsplit("_", 1)[1]
            requests = [(case, commit) for case in rosters[panel] for commit in (8, 8, 1)]
            group = "ordinary"
        elif job in diagnostics:
            condition = job.rsplit("_", 1)[1]
            requests = [(dict(cases[row["recipient"]], cap=row["cap"]), 8)
                        for row in bounded_input(plan["spatial_state"]["interventions"][condition], budget)["requests"]]
            group = "spatial"
        else:
            condition = job.rsplit("_", 1)[1]
            requests = [(case, 8) for case in children] if condition == "freezero" else []
            group = "children"
            if condition != "freezero":
                for case in children:
                    prompt = len(case["variants"]["legacy"]["prompt_ids"])
                    for start in range(0, 48, 8):
                        if prompt+start+8 > 129:
                            raise ValueError("a forced child request exceeds its registered source bound")
                        meter.charge(model_calls=1, source_positions=prompt+start+8, answer_positions=8, canvas_positions=8)
                        native_geometry(prompt+start, 1, folded=condition == "folded")
                        count += 1
        for case, commit in requests:
            variant, = case["variants"].values()
            if group == "children" and len(variant["prompt_ids"])+case["cap"] > 145:
                raise ValueError("a complete zero-offset free child request exceeds its context bound")
            InferenceLease(meter, len(variant["prompt_ids"]), case["cap"], commit)
            if commit == 8:
                native_geometry(len(variant["prompt_ids"]), case["cap"]//8)
            count += 1
        value = dict(passes=count, calls=meter.work["model_calls"], source=meter.work["source_positions"],
                     answer=meter.work["answer_positions"], canvas=meter.work["canvas_positions"])
        caps = plan["limits"]
        if (count != expected or value["calls"] > caps["per_attempt_calls"]
                or value["source"] > caps["per_attempt_source_positions"]
                or value["answer"]+value["canvas"] > caps["per_attempt_answer_canvas"]):
            raise ValueError("a complete normal-entry job exceeds its finite enclosing work envelope")
        jobs[job] = value
        for key, amount in geometry.items():
            if amount > caps["extra"][key]["per_attempt"]:
                raise ValueError("a complete job exceeds its actual expanded geometry allowance")
        jobs[job]["geometry"] = dict(geometry)
        geometry_by_scope.setdefault(write_scopes[job], Counter()).update(geometry)
        geometry_total.update(geometry)
        quantities = {key: value[key] for key in ("passes", "calls", "source", "answer", "canvas")}
        scopes.setdefault(write_scopes[job], Counter()).update(quantities)
        aggregate.update(quantities)
        groups[group].update(quantities)
        native_by_scope[write_scopes[job]] += value["canvas"]//8
    if (dict(aggregate) != dict(expected_work, source=aggregate["source"])
            or not 0 < aggregate["source"] <= expected_work["source"]):
        raise ValueError("actual ordinary, spatial and child leases differ from the prospective complete census")
    for value in scopes.values():
        if (value["calls"] > caps["per_model_calls"] or value["source"] > caps["per_model_source_positions"]
                or value["answer"]+value["canvas"] > caps["per_model_answer_canvas"]):
            raise ValueError("an entire placement arm exceeds its finite primary inference envelope")
    shared = plan["inventory"]["joint_parameters"]-16384
    draws = bounded_input(plan["draws"], budget)
    records = {row["id"]: row for row in read_index(plan["corpus"], budget=budget)["records"]}
    fit_mask = 36*sum((len(records[draw["id"]]["prompt_ids"])+draw["start"]+8)**2 for batch in draws for draw in batch)
    fit_geometry = dict(slot_attention_mask_elements=fit_mask+2048*36*2329**2,
        slot_geometry_elements=150*8*4096*12288, slot_port_calls=24576,
        slot_port_gradient_calls=24576, native_canvases=12288)
    for arm, counters in geometry_by_scope.items():
        counters.update(fit_geometry)
        for key, amount in counters.items():
            scope_key = arm+"_"+key
            if scope_key in caps["extra"] and amount > caps["extra"][scope_key]["aggregate"]:
                raise ValueError("an entire placement exceeds its expanded geometry allowance")
    geometry_total.update(fit_geometry)
    geometry_total.update(fit_geometry)
    qualification_geometry = dict(slot_attention_mask_elements=768*36*2329**2,
        slot_geometry_elements=150*8*4096*768, slot_port_calls=1536,
        slot_port_gradient_calls=896, native_canvases=768)
    geometry_total.update(qualification_geometry)
    if any(amount > caps["extra"][key]["aggregate"] for key, amount in geometry_total.items()):
        raise ValueError("the complete inference and replayed fitting geometry exceeds its enclosing caps")
    calibration_geometry = 3*2*40 if registrations is None else registrations.CALIBRATION_GEOMETRY
    gate_geometry = 4*caps["extra"]["gate_native_calls"]["per_attempt"]
    enclosing_geometry = 2*calibration_geometry+gate_geometry
    for key, factor in (("geometry_canvases", 1), ("geometry_original_layers", 36), ("geometry_refinements", 32)):
        cap = caps["extra"][key]
        if calibration_geometry*factor > cap["per_attempt"] or enclosing_geometry*factor > cap["aggregate"]:
            raise ValueError("the complete training and inference calibration geometry exceeds its observation allowance")
    mask_cap = caps["extra"]["geometry_mask_cells"]
    if (calibration_geometry*36*2329**2 > mask_cap["per_attempt"]
            or enclosing_geometry*36*2329**2 > mask_cap["aggregate"]):
        raise ValueError("the complete calibration and recovery mask observation exceeds its allowance")
    multiplier = 5 if registrations is None else registrations.CALIBRATION_OBSERVATION_MULTIPLIER
    calibration_observations = multiplier*shared+100000000
    fitting_observations = 10240*(45056+131088)+1280*57216
    arm_observations = 12288*(45056+131088)+1536*57216+sum(native_by_scope.values())//2*45056+9216*5*32768
    observation_cap = caps["extra"]["state_observation_elements"]
    if (max(calibration_observations, fitting_observations) > observation_cap["per_attempt"]
            or 2*arm_observations+2*calibration_observations > observation_cap["aggregate"]):
        raise ValueError("the full calibration, replay, fitting and diagnostic observation census exceeds registration")
    clean_fit = dict(calls=61440, source=2*(2628863+2599927), answer=4*63224, canvas=163840)
    if (aggregate["calls"]+clean_fit["calls"]+6000 > caps["aggregate_calls"]
            or aggregate["source"]+clean_fit["source"]+6000000 > caps["aggregate_source_positions"]
            or aggregate["answer"]+aggregate["canvas"]+clean_fit["answer"]+clean_fit["canvas"]+250000
                > caps["aggregate_answer_canvas"]):
        raise ValueError("the entire fixed scientific schedule exceeds its enclosing primary work allowances")
    return dict(status="passed", scientific_model_calls=0, optimizer_updates=0, jobs=jobs,
        scopes={key: dict(value) for key, value in scopes.items()}, groups={key: dict(value) for key, value in groups.items()},
        clean_evaluation=dict(aggregate), registered_evaluation_envelope=dict(expected_work),
        source_reservation_slack=expected_work["source"]-aggregate["source"], clean_fit=clean_fit, observations=dict(
            calibration=calibration_observations, enclosing_calibration_attempts=2, clean_fit_per_arm=fitting_observations,
            enclosing_per_arm=arm_observations,
            enclosing_both_plus_calibration=2*arm_observations+2*calibration_observations),
        geometry_scopes={key: dict(value) for key, value in geometry_by_scope.items()},
        geometry_aggregate=dict(geometry_total), replay_enclosing_fit_geometry_per_arm=fit_geometry,
        calibration_and_recovery_geometry_reserve=qualification_geometry,
        geometry_observer_reserve=dict(calibration_per_attempt=calibration_geometry,
            calibration_attempts=2, gates_and_restores=gate_geometry, enclosing_canvases=enclosing_geometry),
        port_observation_policy="Training observes both port inputs. Frozen inference retains work counters and registered diagnostic stage witnesses.",
        native_canvases_by_scope=dict(native_by_scope), donor_processor_leases_per_arm=1088)


def owner_joins(rosters, previous_profile_rows, budget, *, registrations=None):
    arms = ARMS if registrations is None else registrations.ARMS
    evaluations = EVALUATIONS if registrations is None else registrations.EVALUATIONS
    expected_previous = 58186 if registrations is None else registrations.PREVIOUS_ORDINARY_ROWS
    if sum(previous_profile_rows.values()) != expected_previous:
        raise ValueError("all independently audited prior ordinary owners are required")
    fresh, diagnostic = set(), set()
    for arm in arms:
        profiles = [dict(id=arm+"-"+mode, mode=mode) for mode in ("native", "causal")]
        if any(profile["id"] in previous_profile_rows for profile in profiles):
            raise ValueError("a new placement profile collides with a historical checkpoint identity")
        for panel, cases in rosters.items():
            expected = matrix(profiles, cases)
            if fresh.intersection(expected) or len(expected) != evaluations["eval_"+arm+"_"+panel]:
                raise ValueError("a fresh ordinary checkpoint/case/kind owner is repeated or omitted")
            fresh.update(expected)
        for case in rosters["sequences"]:
            if case["role"] != "heldout_sequence":
                continue
            for condition in ("intact", "sham", "zero", "reverse", "crossover", "folded"):
                diagnostic.update((arm, condition, case["id"], start) for start in range(0, 48, 8))
            diagnostic.add((arm, "freezero", case["id"], None))
    if len(fresh) != 9852 or len(diagnostic) != 18944:
        raise ValueError("the complete new ordinary and child owner-key censuses differ")
    budget.charge(check_operations=4*(expected_previous+len(fresh)+len(diagnostic)))
    return dict(status="passed", fixture_only=True, scientific_model_calls=0,
        actual_fresh_case_keys=True, previous_ordinary_context_rows=expected_previous, new_ordinary_rows=9852,
        ordinary_context_rows=expected_previous+9852, child_rows=18944,
        fresh_keys_sha256=canonical(sorted(fresh)), child_keys_sha256=canonical(sorted(diagnostic)),
        historical_ownership="Closed raw-audit authority with unchanged checkpoint and inference contracts")
