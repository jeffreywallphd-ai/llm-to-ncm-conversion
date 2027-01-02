"""Closed CPU verification of slot work, full exports and regenerated results."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
from types import FunctionType

from . import short_goal_audit as previous
from .prefix_diagnostics import condition_record
from .short_goal_audit_statistics import VerifiedBootstrap, operation_recount, require
from .slot_query_comparison import CAPS, POLICY, SEED, comparison
from .slot_query_evaluation import assemble
from .slot_query_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, JOBS, SCOPES, limits
from .slot_query_training import METRIC_TRACE_BYTES
from .spatial_state_audit import diagnostics, fitted_exports
from .spatial_state_evaluation import evaluation_inputs
from .structured_eval.runtime import Phase, canonical, checked, raw, reference, source_identity, write


GIB, MIB = 1024**3, 1024**2


def physical_native(prompt, count):
    return dict(canvases=count, original_layers=36*count, backward_original_layers=0,
        answer_row_layers=288*count, backward_answer_row_layers=0, compact_cells=184*count,
        hierarchy_updates=32*count,
        dense_attention_cells=36*sum((prompt+8*index+8)**2 for index in range(count)))


def physical_work(prompt, count, native):
    commit = 8 if native else 1
    positions = count*(prompt+(8 if native else 0))+commit*count*(count-1)//2
    return dict(backbone_calls=count, source_positions=positions,
                hierarchy_updates=32*count if native else 0), positions


def slot_work(work, prompt, count, mode, condition="intact", *, folded=False):
    require(mode in ("early", "late") and all(type(value) is int and value >= 0
        for values in (work["actual"], work["reserved"]) for value in values.values()),
        "slot work requires its registered placement and nonnegative integer observations")
    expected = Counter()
    if not folded:
        expected.update(slot_attention_mask_elements=36*sum((prompt+8*index+8)**2 for index in range(count)),
            slot_geometry_elements=148*8*4096*count, slot_port_calls=2*count,
            slot_port_gradient_calls=0, state_observation_elements=0)
    require(Counter(work["actual"]) == expected == Counter(work["reserved"]),
            "independent child mask, residual or port work differs from its precharged geometry")
    ports = work["ports"]
    require(len(ports) == (0 if folded else 2*count), "a frozen child canvas omitted a port")
    effective_mode = ("late" if mode == "early" else "early") if condition == "crossover" else mode
    for index, port in enumerate(ports):
        site = "entry" if index % 2 == 0 else "late"
        active = "entry" if effective_mode == "early" else "late"
        gate = int(site == active and condition != "zero")
        require(port == dict(site=site, mode=effective_mode, condition=condition, gate=gate, relative_offset_norm=None),
                "a frozen port changed its placement, condition, gate or observation policy")


def generation_slot_work(body, case, profile):
    generation = body["generation"]
    variant, = case["variants"].values()
    slot_work(generation["slot_query_work"], len(variant["prompt_ids"]), generation["backbone_calls"],
              profile["slot_queries"]["mode"])


def fitted_slot_work(root, run, plan, *, arms=None, modes=None, max_trace_bytes=METRIC_TRACE_BYTES):
    from .short_goal_io import read_index

    records = {row["id"]: row for row in read_index(plan["corpus"], budget=run)["records"]}
    draws = checked(plan["draws"], run)
    arms = ARMS if arms is None else tuple(arms)
    modes = {arm: arm.removeprefix("slot") for arm in arms} if modes is None else modes
    require(set(modes) == set(arms) and all(value in ("early", "late") for value in modes.values()),
            "every fitted role requires its explicit registered slot placement")
    result = {}
    for arm in arms:
        totals = Counter()
        for path in sorted((root/"attempts"/("train_"+arm)).glob("*/metrics.jsonl")):
            for line in raw(path, limit=max_trace_bytes, budget=run).splitlines():
                metric = json.loads(line)
                batch = draws[metric["step"]-1]
                observed = metric["spatial_state_training"]
                work = observed["slot_query_work"]
                expected = dict(slot_attention_mask_elements=36*sum(
                    (len(records[draw["id"]]["prompt_ids"])+draw["start"]+8)**2 for draw in batch),
                    slot_geometry_elements=150*8*4096*8, slot_port_calls=16,
                    slot_port_gradient_calls=16, state_observation_elements=131088*8)
                mode = modes[arm]
                require(work["actual"] == work["reserved"] == expected and work["placement"] == mode,
                        "the actual fitting masks, residuals or gradient ports differ from their eight views")
                for site in ("entry", "late"):
                    port = work["ports"][site]
                    norms = port["relative_offset_norms"]
                    require(port["gate"] == int(site == ("entry" if mode == "early" else "late"))
                        and len(norms) == 8 and all(math.isfinite(value) and value >= 0 for value in norms),
                        "a fitted port omitted a finite input norm or changed its registered gate")
                require(observed["native_work"]["actual"]["answer_row_layers"] == 8*288
                    and observed["slot_parameter_change_norm"] >= 0
                    and math.isfinite(observed["slot_parameter_change_norm"])
                    and math.isfinite(observed["slot_parameter_norm"]),
                    "fitted row geometry or learned child norms differ")
                totals.update(expected)
                totals.update(executed_updates=1)
        result[arm] = dict(totals)
    return result


def children(root, run, plan, stages, context, tokenizer, attempts, *, pass_counts=None):
    from .spatial_state_evaluation import profiles
    from .structured_eval.execution import validate_generation
    from .prefix_scoring import score

    measured = {}
    cases = [case for case in context.sequences["cases"] if case["role"] == "heldout_sequence"]
    counts = CHILDREN if pass_counts is None else pass_counts
    for job, count in counts.items():
        arm, condition = job.removeprefix("children_").rsplit("_", 1)
        profile = profiles(plan, arm, stages["train_"+arm], run)[0]
        requests = [(case, None if condition == "freezero" else 8*view)
                    for case in cases for view in range(1 if condition == "freezero" else 6)]
        result = stages[job]
        require(result["raw_passes"] == len(result["cases"]) == count == len(requests),
                "the full child condition requires all fixed canvases or complete free sequences")
        totals = Counter()
        for (case, start), ref in zip(requests, result["cases"], strict=True):
            contract = canonical([run.plan_ref, profile, case, start, condition, "block8_slot_queries_v1"])
            body = condition_record(ref, run, contract=contract)
            require(body["profile"] == profile["id"] and body["record_id"] == case["id"]
                and body["root_id"] == case["root_id"] and body["condition"] == condition
                and body["start"] == start and body["weights_sha256"] == stages["train_"+arm]["weights_sha256"],
                "a raw child result changed its exact checkpoint, case or intervention")
            owner = body["execution_owner"]
            require(owner["stage"] == job and owner["plan"] == run.plan_ref and owner["attempt"] in attempts
                and attempts[owner["attempt"]]["job"] == job
                and owner["resource_receipt"] == reference(root/"attempts"/job/owner["attempt"]/"resource-policy.json", run),
                "a child condition changed its actual interrupted or successful execution owner")
            prompt = len(case["variants"]["legacy"]["prompt_ids"])
            if condition == "freezero":
                generation = body["generation"]
                eos = validate_generation(generation, profile, plan, case["cap"], False)
                text = tokenizer.inner.decode(generation["token_ids"], skip_special_tokens=True)
                require(body["text"] == text and body["score"] == score(case["row"], text, generation["token_ids"], eos, plan["eos_ids"]),
                        "the complete zero-offset sequence did not independently rescore")
                canvases = generation["backbone_calls"]
                require(generation["original_native_work"] == physical_native(prompt, canvases),
                        "the complete zero-offset native geometry differs")
                slot_work(generation["slot_query_work"], prompt, canvases, profile["slot_queries"]["mode"], "zero")
            else:
                prompt += start
                folded = condition == "folded"
                expected_native = previous.physical_native(prompt, 1) if folded else physical_native(prompt, 1)
                require(body["native_work"] == expected_native and body["source_positions"] == prompt+(4 if folded else 8)
                        and body["backbone_calls"] == 1 and body["hierarchy_updates"] == 32,
                        "the forced child source positions or physical native work differ")
                slot_work(body["slot_query_work"], prompt, 1, profile["slot_queries"]["mode"], condition, folded=folded)
                expected_rows = [4]*12+[5]*4+[6]*4+[7]*3+[8]*13 if folded else [8]*36
                require(body["actual_trace"] == [dict(block=index+1, answer_positions=rows, sequence_positions=prompt+rows)
                    for index, rows in enumerate(expected_rows)], "the actual child original-layer trace differs")
                require(body["alphabet"] == plan["slot_queries"]["diagnostic_alphabet"]
                    and set(body["witnesses"]) == {"entry", "layer8", "layer12", "before_update30", "after_update30"},
                    "the static diagnostic alphabet or required stage witnesses differ")
                labels = case["row"]["answer_ids"][start:start+8]
                require(body["reference_ids"] == labels and body["valid_positions"] == len(labels)
                    and len(body["predictions"]) == len(body["alphabet_logits"]) == 8
                    and all(type(token) is int and 0 <= token < tokenizer.vocab
                        and token not in tokenizer.blocked for token in body["predictions"])
                    and all(len(row) == len(body["alphabet"]) and all(math.isfinite(value) for value in row)
                            for row in body["alphabet_logits"]),
                    "a forced child result changed its supported labels, token suppression or finite logits")
                for name, witness in body["witnesses"].items():
                    rows = ({"entry": 4, "layer8": 4, "layer12": 4,
                             "before_update30": 7, "after_update30": 8}[name] if folded else 8)
                    tensor, norms = witness["tensor"], witness["pair_difference_norms"]
                    require(tensor["shape"] == [1, rows, 4096] and tensor["dtype"] == "torch.bfloat16"
                        and re.fullmatch("[0-9a-f]{64}", tensor["sha256"]) is not None
                        and (norms is None if rows != 8 else len(norms) == 1 and len(norms[0]) == 4
                            and all(math.isfinite(value) and value >= 0 for value in norms[0])),
                        "a registered child stage changed its actual tensor shape, hash or finite pair norms")
                canvases = 1
            totals.update(passes=1, canvases=canvases)
        measured[job] = dict(totals)
    return measured


def verify(output):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "the independent audit must be CPU-only")
    root = Path(output).resolve()
    plan_ref, guard = previous.closure(root, jobs=JOBS, max_services=8)
    resource.setrlimit(resource.RLIMIT_AS, (16*GIB,)*2)
    resource.setrlimit(resource.RLIMIT_CPU, (3550,3570))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16*MIB,)*2)
    def deadline(*_):
        raise TimeoutError("the finite independent slot raw-audit duration is exhausted")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(3600)
    with Phase(root, "evaluation_audit", canonical([plan_ref, guard, POLICY]), POLICY).open() as meter:
        import torch
        from .structured_eval.acceptance import validate
        from .structured_eval.profiles import RealTokenizer
        from ncm_lab.runtime.io import implementation_hash

        torch.set_num_threads(1)
        plan = checked(plan_ref, meter)
        binding_ref = reference(root/"audit-binding.json", meter)
        binding = checked(binding_ref, meter)
        source = implementation_hash()
        require(plan["limits"] == limits() and binding["plan"] == plan_ref
            and binding["source_sha256"] == source == checked(plan["initial_executor"], meter)["sha256"],
            "the independent audit requires its exact qualified scientific source")
        for ref in binding["dependencies"]:
            require(reference(ref["manifest"], meter) == ref, "a registered audit dependency changed")
        validate(checked(binding["software_acceptance"], meter), source_identity())
        old, dependencies = previous.helpers(plan, meter)
        require(all(ref in binding["dependencies"] for ref in dependencies), "the independent raw helpers were not preregistered")
        old.ROOT, old.CAPS = root, CAPS
        old.physical_work = physical_work
        run = old.Audit(meter, plan_ref)
        run.bootstrap_seed = SEED
        run.resampling = VerifiedBootstrap(run, seed=SEED)
        run.paired_statistics = lambda left, right, metadata, **options: run.resampling.paired(
            left, right, metadata, **dict(options, seed=SEED, resamples=5000))
        stages, attempts, services = previous.owners(root, run, plan, source, jobs=JOBS, scopes=SCOPES, max_workers=96)
        run.id = stages["compare"]["attempt"]
        owners, consumed = previous.counters(root, run, plan, attempts, cold_files=4096, cold_bytes=96*GIB, slot_geometry=True)
        exports = fitted_exports(root, run, plan, stages, old, source)
        training = previous.training_recount(root, run, plan, stages, arms=ARMS,
            trace_key="spatial_state_training", learning_rates=(2e-6,2e-5,.003,.003), expected_exposure=(63224,4800),
            max_trace_bytes=METRIC_TRACE_BYTES)
        slot_training = fitted_slot_work(root, run, plan)
        calibration = stages["calibrate"]
        require(calibration["status"] == "passed" and calibration["calibration_views"] == 40
            and calibration["optimizer_updates"] == 0 and calibration["dense_roles_mutually_exact"]
            and calibration["exact_causal_parity"] and calibration["initial_fingerprint"] == calibration["final_fingerprint"],
            "the actual full-size zero-update placement qualifications differ")
        require(len(calibration["artifacts"]) == 5, "all baseline, numerical and nonzero placement proofs are required")
        for arm in ARMS:
            proof_ref, = [ref for ref in calibration["artifacts"]
                          if Path(ref["manifest"]).name == "zero-numerics-"+arm+".json"]
            proof = checked(proof_ref, run)
            require(proof["status"] == "passed" and proof["arm"] == arm and proof["exact_causal_parity"]
                and math.isfinite(proof["offset_gradient_norm"]) and proof["offset_gradient_norm"] > 0,
                "a complete zero-offset proof or nonzero learned-offset gradient is missing")
            for value in (proof["comparison"], proof["comparison"]["inference"]):
                require(value["supported_positions"] > 0 and .95 <= value["greedy_agreement"] <= 1
                    and abs(value["pooled_ce_drift"]) <= .10, "the deployed zero-offset numerical tolerance differs")
            require(set(proof["comparison"]["shared_gradients"]) == {"all", "backbone", "hierarchy", "spatial"}
                and all(.90 <= value["cosine"] <= 1.00000001 and .75 <= value["norm_ratio"] <= 4/3
                    for value in proof["comparison"]["shared_gradients"].values()),
                "the deployed zero-offset shared-gradient tolerance differs")
        run.charge(asset_read_bytes=128*MIB, files=128)
        tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"], settings=plan["inputs"]["settings"]))
        require(tokenizer.identity() == plan["tokenizer"], "the actual pinned scoring tokenizer differs")
        tokenizer.vocab = len(tokenizer.inner)
        tokenizer.blocked = set(tokenizer.inner.all_special_ids)-set(tokenizer.eos_ids)
        fresh, ordinary = previous.raw_outcomes(root, run, plan, stages, old, tokenizer, attempts,
            pass_counts=EVALUATIONS, inputs=evaluation_inputs,
            extra_replay_fields=("spatial_state", "slot_queries"), physical=physical_native)
        context = assemble(run, plan, run)
        tagged = diagnostics(root, run, plan, stages, context, old, tokenizer, attempts,
                             pass_counts=DIAGNOSTICS, physical=physical_native, native_extra=generation_slot_work)
        child_checks = children(root, run, plan, stages, context, tokenizer, attempts)
        for body in fresh.values():
            if body["profile"].endswith("-native"):
                case = context.all_cases[body["record_id"]]
                profile = next(value for value in ("slotlate", "slotearly") if body["profile"] == value+"-native")
                mode = plan["slot_queries"]["models"][profile]["mode"]
                work = body["generation"]["slot_query_work"] if body["kind"] == "free" else body["work"]["slot_queries"]
                slot_work(work, len(case["variants"][body["encoding"]]["prompt_ids"]), body["work"]["backbone_calls"], mode)
        def readonly_save(path, value, replace=False):
            require(Path(path).exists() and checked(reference(path, run), run) == json.loads(json.dumps(value, allow_nan=False)),
                    "the independent read-only slot report regeneration differs")
        run.save = readonly_save
        recount = FunctionType(comparison.__code__, dict(comparison.__globals__, assemble=lambda *_: context), comparison.__name__)
        regenerated = recount(run, plan, run)
        require(regenerated == {key: value for key, value in stages["compare"].items() if key != "attempt"},
                "the complete independently regenerated slot comparison publication differs")
        report = checked(stages["compare"]["report"], run)
        operation_checks = {key.removeprefix("operations/"): operation_recount(
            context.rows[key.removeprefix("operations/")], context.operation,
            previous.read_result(ref, run), plan["eos_ids"]) for key, ref in report["summaries"].items()
            if key.startswith("operations/")}
        require(report["new_passes"] == len(fresh) == 9852 and report["diagnostic_passes"] == 22828
            and report["raw_passes"] == 68038 and report["base_qwen"]["reused_passes"] == 1642
            and report["base_qwen"]["fresh_passes"] == 0 and not report["architecture_attribution"]
            and not report["independent_confirmation"] and not report["decisions"]["scaling_authorized"]
            and not torch.cuda.is_initialized() and previous.closure(root, run, jobs=JOBS, max_services=8) == (plan_ref, guard),
            "the closed census, base control, device or scaling status differs")
        result = write(root/"evaluation-audit.json", dict(status="passed", plan=plan_ref, report=stages["compare"]["report"],
            guard=guard, binding=binding_ref, source_sha256=source, helper_dependencies=dependencies,
            owners=attempts, services=services, counter_owners={key: dict(value) for key, value in owners.items()},
            counters=consumed, exports=exports, training=training, slot_training=slot_training, fresh_measurements=ordinary,
            diagnostic_measurements=tagged, child_measurements=child_checks, independent_operation_recounts=operation_checks,
            base_qwen=report["base_qwen"], new_passes=9852, diagnostic_passes=22828,
            model_calls=0, generated_code_executions=0, independent_confirmation=False, actual=dict(meter.used)), budget=run)
        meter.record["result"] = result
        meter.durable()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.output)))


if __name__ == "__main__":
    main()
