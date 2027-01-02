"""CPU-only reconstruction of closed predictive transfer and raw state streams."""

import argparse
import json
import math
import os
from pathlib import Path
import resource
import signal

from . import short_goal_audit as previous
from .predictive_state_comparison import (
    CAPS, SEED, VECTOR_POLICY, assemble, comparison,
)
from .predictive_state_plan import ARMS, CHILDREN, DIAGNOSTICS, EVALUATIONS, FORCED, JOBS, SCOPES, limits
from .short_goal_audit_statistics import VerifiedBootstrap, operation_recount, require
from .slot_query_audit import (
    children, fitted_slot_work, generation_slot_work, physical_native, physical_work, slot_work,
)
from .spatial_state_audit import diagnostics, fitted_exports
from .spatial_state_evaluation import evaluation_inputs
from .structured_eval.runtime import Phase, canonical, checked, reference, source_identity, write


GIB, MIB = 1024**3, 1024**2
POLICY = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2*value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=14400)


def calibration(stages, plan, budget):
    result = stages["calibrate"]
    require(result["status"] == "passed" and result["zero_coefficient_exact"]
        and result["fixed_initial_outputs"] and result["live_targets_reach_selected_parameters"]
        and result["artifacts"] == [result["qualification"]],
        "the full-size predictive and no-loss qualification is incomplete")
    proof = checked(result["qualification"], budget)
    require(proof["status"] == "passed" and proof["source"] == plan["initial_executor"]
        and proof["selected_parameters"] == 311542432 and proof["total_parameters"] == 8250619557
        and proof["disposable_optimizer_updates"] == 1 and proof["fixed_fitting_steps_per_role"] == 1280
        and not proof["full_8b_optimizer_proven"], "the actual calibration inventory or update count differs")
    evidence = proof["evidence"]
    for name in ("geometry_training", "geometry_inference"):
        row = evidence[name]
        require(row["supported_positions"] == 204 and .95 <= row["greedy_agreement"] <= 1
            and abs(row["pooled_ce_drift"]) <= .10, "the no-loss G geometry drift exceeded registration")
    gradients = evidence["geometry_training"]["shared_gradients"]
    require(evidence["exact_causal_parity"]
        and math.isfinite(evidence["geometry_training"]["offset_gradient_norm"])
        and evidence["geometry_training"]["offset_gradient_norm"] > 0,
        "the exact causal parity or zero-offset gradient witness differs")
    require(set(gradients) == {"all", "backbone", "hierarchy", "spatial"}
        and all(.90 <= value["cosine"] <= 1.00000001 and .75 <= value["norm_ratio"] <= 4/3
                for value in gradients.values()), "full-size geometry gradient tolerances differ")
    zero, live = evidence["zero_coefficient"], evidence["live_coefficient"]
    require(set(zero) == set(live) == set(ARMS)
        and zero[ARMS[0]]["selected_gradient"] == zero[ARMS[1]]["selected_gradient"]
        and live[ARMS[0]]["selected_gradient"] != live[ARMS[1]]["selected_gradient"],
        "the contextual and token-mean targets changed their exact no-loss or distinct live delivery")
    for arm in ARMS:
        row = zero[arm]
        require(row["status"] == "passed" and row["windows"] == 32 and row["supported"] > 0
            and row["unchanged_native_states"] and row["unchanged_existing_losses"] and row["unchanged_rng"],
            "the zero-coefficient prediction, loss, gradient or RNG witness differs")
        delivery = live[arm]["selected_gradient_delivery"]
        require(live[arm]["parameter_tensors"] == 205 and live[arm]["unchanged_preupdate_outputs"]
            and live[arm]["selected_gradient"] != row["selected_gradient"]
            and set(delivery) == {"all", "backbone", "hierarchy", "spatial", "slot"}
            and all(math.isfinite(value["base_norm"]) and math.isfinite(value["auxiliary_increment_norm"])
                    for value in delivery.values())
            and delivery["all"]["auxiliary_increment_norm"] > 0 and delivery["slot"]["auxiliary_increment_norm"] > 0,
            "the live predictive objective missed the selected parameters or learned slot offsets")
    first = evidence["frozen_y_first_update"]
    require(first["status"] == "passed" and first["original_gate"] == plan["predictive_state"]["no_loss_gate"]
        and first["model_optimizer_rng_and_buffers_exact"] and first["calibration_owner_restored"]
        and first["before"] == checked(first["original_gate"], budget)["result"]["before"],
        "the no-loss selected first update or untouched calibration owner differs")
    return proof


def verify(output, *, mode="formal"):
    require(mode in ("development", "formal") and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "the registered independent audit must run explicitly CPU-only")
    root = Path(output).resolve()
    plan_ref, guard = previous.closure(root, jobs=JOBS, max_services=8)
    resource.setrlimit(resource.RLIMIT_AS, (16*GIB,)*2)
    resource.setrlimit(resource.RLIMIT_CPU, (3550, 3570))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16*MIB,)*2)

    def deadline(*_):
        raise TimeoutError("the finite predictive-state raw-audit duration is exhausted")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(3600)
    with Phase(root, "predictive_"+mode+"_audit", canonical([plan_ref, guard]), POLICY).open() as meter:
        with Phase(root, "predictive_vector_recount", canonical(plan_ref), VECTOR_POLICY).open() as vectors:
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
                "the raw audit requires the complete same-source scientific executor")
            for ref in binding["dependencies"]:
                require(reference(ref["manifest"], meter) == ref, "a registered audit dependency changed")
            validate(checked(binding["software_acceptance"], meter), source_identity())
            old, dependencies = previous.helpers(plan, meter)
            require(all(ref in binding["dependencies"] for ref in dependencies), "raw helper dependencies were not frozen")
            old.ROOT, old.CAPS, old.physical_work = root, CAPS, physical_work
            run = old.Audit(meter, plan_ref)
            original_charge, original_check = run.charge, run.check

            def charge(**amounts):
                vector_work = {key: value for key, value in amounts.items() if key.startswith("predictive_recount_")}
                if vector_work:
                    vectors.charge(**vector_work)
                ordinary = {key: value for key, value in amounts.items() if key not in vector_work}
                if ordinary:
                    original_charge(**ordinary)

            def check():
                vectors.check()
                original_check()

            run.charge, run.check, run.is_independent_audit = charge, check, True
            run.bootstrap_seed = SEED
            run.resampling = VerifiedBootstrap(run, seed=SEED)
            run.paired_statistics = lambda left, right, metadata, **options: run.resampling.paired(
                left, right, metadata, **dict(options, seed=SEED, resamples=5000))
            stages, attempts, services = previous.owners(root, run, plan, source, jobs=JOBS, scopes=SCOPES, max_workers=112)
            run.id = stages["compare"]["attempt"]
            owners, consumed = previous.counters(root, run, plan, attempts,
                cold_files=4096, cold_bytes=96*GIB, slot_geometry=True)
            exports = fitted_exports(root, run, plan, stages, old, source)
            training = previous.training_recount(root, run, plan, stages, arms=ARMS,
                trace_key="spatial_state_training", learning_rates=(2e-6, 2e-5, .003, .003),
                expected_exposure=(63224, 4800), max_trace_bytes=48*MIB)
            slot_training = fitted_slot_work(root, run, plan, arms=ARMS,
                modes=dict.fromkeys(ARMS, "late"), max_trace_bytes=48*MIB)
            calibrated = calibration(stages, plan, run)
            run.charge(asset_read_bytes=128*MIB, files=128)
            tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"], settings=plan["inputs"]["settings"]))
            require(tokenizer.identity() == plan["tokenizer"], "the raw scoring tokenizer changed")
            tokenizer.vocab = len(tokenizer.inner)
            tokenizer.blocked = set(tokenizer.inner.all_special_ids)-set(tokenizer.eos_ids)
            fresh, ordinary = previous.raw_outcomes(root, run, plan, stages, old, tokenizer, attempts,
                pass_counts=EVALUATIONS, inputs=evaluation_inputs,
                extra_replay_fields=("spatial_state", "slot_queries"), physical=physical_native)
            context = assemble(run, plan, run)
            tagged = diagnostics(root, run, plan, stages, context, old, tokenizer, attempts,
                pass_counts=DIAGNOSTICS, physical=physical_native, native_extra=generation_slot_work)
            child_checks = children(root, run, plan, stages, context, tokenizer, attempts, pass_counts=CHILDREN)
            for body in fresh.values():
                if body["profile"].endswith("-native"):
                    case = context.all_cases[body["record_id"]]
                    work = body["generation"]["slot_query_work"] if body["kind"] == "free" else body["work"]["slot_queries"]
                    slot_work(work, len(case["variants"][body["encoding"]]["prompt_ids"]),
                              body["work"]["backbone_calls"], "late")

            def readonly_save(path, value, replace=False):
                require(Path(path).exists() and checked(reference(path, run), run) == json.loads(json.dumps(value, allow_nan=False)),
                        "the independently reconstructed predictive report differs")

            run.save = readonly_save
            regenerated = comparison(run, plan, run, context=context)
            require(regenerated == {key: value for key, value in stages["compare"].items() if key != "attempt"},
                    "the complete read-only comparison publication changed")
            report = checked(stages["compare"]["report"], run)
            operation_checks = {key.removeprefix("operations/"): operation_recount(
                context.rows[key.removeprefix("operations/")], context.operation,
                previous.read_result(ref, run), plan["eos_ids"])
                for key, ref in report["summaries"].items() if key.startswith("operations/")}
            forced = previous.read_result(report["summaries"]["predictive_state/forced"], run)
            require(report["new_passes"] == len(fresh) == 9852 and report["diagnostic_passes"] == 30508
                and report["all_fresh_outcome_passes"] == 40360 and report["raw_passes"] == 77890
                and report["base_qwen"]["reused_passes"] == 1642 and report["base_qwen"]["fresh_passes"] == 0
                and report["original_qwen_fresh_forced_windows"] == 1536
                and set(forced["profiles"]) == set(FORCED.values()) and forced["five_way_key_equality"]
                and forced["unique_row_keys_per_profile"] == 11776
                and not report["architecture_attribution"] and not report["independent_confirmation"]
                and not report["decisions"]["scaling_authorized"] and not torch.cuda.is_initialized()
                and previous.closure(root, run, jobs=JOBS, max_services=8) == (plan_ref, guard),
                "the complete census, original baseline, source, device or scale status differs")
            destination = root/"evaluation-audit.json" if mode == "formal" else root/"audit-development"/meter.path.stem/"outcome.json"
            result = write(destination, dict(status="passed", mode=mode, plan=plan_ref,
                report=stages["compare"]["report"], guard=guard, binding=binding_ref,
                source_sha256=source, software_acceptance=binding["software_acceptance"],
                helper_dependencies=dependencies, owners=attempts, services=services,
                counter_owners={key: dict(value) for key, value in owners.items()}, counters=consumed,
                exports=exports, training=training, slot_training=slot_training, calibration=calibrated,
                fresh_measurements=ordinary, diagnostic_measurements=tagged, child_measurements=child_checks,
                independent_operation_recounts=operation_checks, predictive_states=report["summaries"]["predictive_state/forced"],
                original_qwen_ordinary_reused=1642, original_qwen_fresh_forced_windows=1536,
                new_passes=9852, diagnostic_passes=30508, all_fresh_outcome_passes=40360,
                model_calls=0, generated_code_executions=0, independent_confirmation=False,
                actual=dict(meter.used), vector_actual=dict(vectors.used)), budget=run)
            vectors.record.update(result=result, scientific_model_calls=0)
            vectors.durable()
            if mode == "formal":
                write(root/"operation-audit.json", dict(status="passed", mode=mode,
                    plan=plan_ref, outcome_audit=result, source_sha256=source,
                    software_acceptance=binding["software_acceptance"], CPU_only=True,
                    model_calls=0, generated_code_executions=0), budget=run)
            meter.record["result"] = result
            meter.durable()
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("development", "formal"), default="formal")
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.output, mode=args.mode)))


if __name__ == "__main__":
    main()
