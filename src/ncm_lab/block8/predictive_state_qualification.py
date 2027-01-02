"""Recount every old and forced-state lease before predictive model execution."""

from collections import Counter
import sys

from .predictive_state_plan import (
    ARMS as ARMS, CHILDREN as CHILDREN, DIAGNOSTICS as DIAGNOSTICS,
    EVALUATIONS as EVALUATIONS, EXPECTED, EXPECTED_RESERVED_SOURCE, FORCED,
    SCOPES as SCOPES,
)
from . import slot_query_qualification
from .slot_query_qualification import qualify as original_qualification
from .spatial_input_plan import bounded_input


CALIBRATION_GEOMETRY = 336
CALIBRATION_OBSERVATION_MULTIPLIER = 14
PREVIOUS_ORDINARY_ROWS = 68038
BASE_EXPECTED = slot_query_qualification.EXPECTED
GUARDED_VISITS = dict(teacher=6684672000, fitting=7804747776, forced=11576279040,
                     calibration=1207959552, gates=125829120, head_probes=352321536)


def geometry(prompt, *, dense):
    if not dense:
        return {}
    return dict(native_canvases=1, slot_attention_mask_elements=36*(prompt+8)**2,
                slot_geometry_elements=148*8*4096, slot_port_calls=2)


def qualify(plan, budget):
    base = original_qualification(plan, budget, registrations=sys.modules[__name__])
    roster = bounded_input(plan["spatial_state"]["rosters"]["sequences"], budget)
    cases = [case for case in roster["cases"] if case["role"] == "heldout_sequence"]
    if len(cases) != 256 or len(FORCED) != 5:
        raise ValueError("all five profiles require the complete 256-sibling forced panel")
    aggregate = Counter(base["clean_evaluation"])
    geometry_total = Counter(base["geometry_aggregate"])
    scoped_geometry = {key: Counter(value) for key, value in base["geometry_scopes"].items()}
    jobs, scopes = {}, {key: Counter(value) for key, value in base["scopes"].items()}
    for job, profile in FORCED.items():
        native = profile.endswith("-native")
        amounts, physical = Counter(), Counter()
        for case in cases:
            prompt = case["variants"]["legacy"]["prompt_ids"]
            answer = case["row"]["answer_ids"]
            if (len(answer)+7)//8 != 6:
                raise ValueError("every held-out sibling must have exactly six true windows")
            for start in range(0, 48, 8):
                support = len(answer[start:start+8])
                source = len(prompt)+start+(8 if native else support-1)
                if not 1 <= support <= 8 or source > (129 if native else 127):
                    raise ValueError("a forced profile exceeds its true support or source geometry")
                amounts.update(passes=1, calls=1, source=source, answer=support, canvas=8 if native else 0)
                physical.update(geometry(len(prompt)+start, dense=native))
        if amounts["passes"] != 1536 or amounts["answer"] != 11776:
            raise ValueError("a forced profile changed its complete support or window count")
        jobs[job] = dict(amounts, geometry=dict(physical))
        aggregate.update(amounts)
        scopes.setdefault(SCOPES[job], Counter()).update(amounts)
        scoped_geometry.setdefault(SCOPES[job], Counter()).update(physical)
        geometry_total.update(physical)
    expected = dict(EXPECTED, source=EXPECTED_RESERVED_SOURCE)
    if dict(aggregate) != expected or sum(GUARDED_VISITS.values()) != 27751809024:
        raise ValueError("the full model-work census differs from the independently accepted plan")
    caps = plan["limits"]["extra"]
    for job, value in jobs.items():
        for key, amount in value["geometry"].items():
            if amount > caps[key]["per_attempt"]:
                raise ValueError("a forced job exceeds its actual physical-geometry counter")
    for scope, values in scoped_geometry.items():
        for key, amount in values.items():
            qualified = scope+"_"+key
            if qualified in caps and amount > caps[qualified]["aggregate"]:
                raise ValueError("a complete predictive role exceeds its physical-geometry allowance")
    if any(amount > caps[key]["aggregate"] for key, amount in geometry_total.items()):
        raise ValueError("the full forced and ordinary geometry exceeds its enclosing allowance")
    if (caps["predictive_vector_elements"] != dict(per_attempt=4000000000, aggregate=30000000000)
            or caps["predictive_cpu_vector_elements"] != dict(per_attempt=4000000000, aggregate=16000000000)
            or caps["predictive_gradient_probes"]["aggregate"] != 224
            or sum(GUARDED_VISITS.values()) > caps["predictive_vector_elements"]["aggregate"]):
        raise ValueError("the fixed capture, fit, replay and gradient work requires complete finite funding")
    return dict(base, jobs={**base["jobs"], **jobs},
        scopes={key: dict(value) for key, value in scopes.items()},
        clean_evaluation=dict(aggregate), registered_evaluation_envelope=EXPECTED,
        source_reservation_slack=EXPECTED["source"]-aggregate["source"],
        geometry_scopes={key: dict(value) for key, value in scoped_geometry.items()},
        geometry_aggregate=dict(geometry_total), guarded_visits=GUARDED_VISITS,
        cpu_preparation=dict(invocations=4, vector_visits=16000000000, scalar_operations=64000000000),
        cpu_recount=dict(invocations=7, vector_visits=70000000000, scalar_operations=280000000000),
        all_alignment=dict(vector_visits=116000000000, scalar_operations=984000000000),
        forced_diagnostic_passes=7680, all_fresh_passes=40360,
        original_qwen_ordinary_reuses=1642, original_qwen_fresh_forced_windows=1536,
        native_targets_enter_after_forward=True, teacher_within_window_history_privilege=True,
        selected_gradient_delivery=dict(calibration_vector_reads=9*311542432,
            scalar_reductions=16*311542432, observation_counter="state_observation_elements"))
