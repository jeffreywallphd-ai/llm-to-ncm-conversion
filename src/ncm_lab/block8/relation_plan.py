"""Seal a matched learned-operation fit and finite evaluation contracts."""

from copy import deepcopy
from pathlib import Path

from ncm_lab.embedded.relations import LearnedRelations, SPEC
from . import panel_evaluation as panels
from .interface_plan import GIB, MIB
from .relation_preparation import DATA_SOURCE
from .spatial_input_plan import INITIAL_FREE, RESERVE, bounded_input, limits as parent_limits
from .structured_eval.runtime import Phase, canonical, checked, source_identity, write


SCHEMA = "block8_learned_relations_v1"
JOBS = ("targets", "gate_exposure", "restore_exposure", "retire_gate_exposure",
        "train_exposure", "retire_train_exposure", "eval_candidate_legacy", "eval_candidate_added",
        "eval_candidate_graphs", "eval_control_graphs", "eval_original_graphs", "diagnostics", "compare")
PASS_COUNTS = dict(eval_candidate_legacy=1260, eval_candidate_added=1266, eval_candidate_graphs=192,
                   eval_control_graphs=192, eval_original_graphs=64)
MODEL_SCOPES = {name: "candidate" for name in JOBS}
MODEL_SCOPES.update(eval_control_graphs="exposure_control", eval_original_graphs="original", compare="comparison")
WRITE_LIMITS = dict(candidate=224 * GIB, exposure_control=16 * GIB, original=8 * GIB, comparison=256 * MIB)
PER_MODEL = {
    "candidate": dict(asset_read_bytes=(512 * GIB, 4096 * GIB), metadata_reads=(8 * GIB, 96 * GIB),
                      metadata_files=(64000, 640000), evaluation_passes=(1266, 2974),
                      evaluation_model_loads=(1, 6), evaluation_calls=(90000, 170000),
                      evaluation_source_positions=(65000000, 95000000)),
    "exposure_control": dict(asset_read_bytes=(512 * GIB, 512 * GIB), metadata_reads=(8 * GIB, 16 * GIB),
                             metadata_files=(64000, 64000), evaluation_passes=(192, 384),
                             evaluation_model_loads=(1, 2), evaluation_calls=(10000, 10000),
                             evaluation_source_positions=(5000000, 5000000)),
    "original": dict(asset_read_bytes=(512 * GIB, 512 * GIB), metadata_reads=(8 * GIB, 8 * GIB),
                     metadata_files=(64000, 64000), evaluation_passes=(64, 128),
                     evaluation_model_loads=(1, 2), evaluation_calls=(10000, 10000),
                     evaluation_source_positions=(5000000, 5000000)),
}
CPU_CAPS = dict(read_bytes=GIB, write_bytes=128 * MIB, retained_bytes=128 * MIB,
                files=32768, solver_nodes=1, candidates=1, tokenizer_positions=1)


def limits():
    result = parent_limits()
    old_prefixes = ("candidate_", "exposure_control_", "original_")
    extra = {key: value for key, value in result["extra"].items() if not key.startswith(old_prefixes)}
    counters = dict(teacher_calls=(48, 96), evaluation_passes=(1266, 3230),
                    evaluation_model_loads=(1, 10), evaluation_calls=(90000, 175000),
                    evaluation_source_positions=(65000000, 100000000),
                    sandbox_calls=(96, 192), trusted_fixture_calls=(4, 8),
                    bootstrap_draws=(200000000, 400000000), solver_nodes=(40000000, 80000000),
                    diagnostic_calls=(790, 1580), diagnostic_source_positions=(4000000, 8000000),
                    diagnostic_model_loads=(1, 2), gate_native_calls=(32, 72),
                    gate_anchor_calls=(24, 64), gate_backward_calls=(24, 64),
                    gate_source_positions=(200000, 400000),
                    fit_relation_canvases=(4887, 7000), gate_relation_canvases=(32, 64),
                    evaluation_relation_canvases=(8416, 16000), diagnostic_relation_canvases=(790, 1580))
    units = dict(canvases=1, rounds=64, node_rounds=64 * 71, arc_rounds=64 * 140,
                 transition_entries=71**2, address_steps=95, slot_projections=8,
                 dense_terms=5 * 71**2 * 64 + 95 * 71**2)
    counters.update({"relation_" + key: (8416 * value, 25000 * value) for key, value in units.items()})
    for scope, values in PER_MODEL.items():
        counters.update({scope + "_" + key: value for key, value in values.items()})
    extra.update({key: dict(per_attempt=attempt, aggregate=total) for key, (attempt, total) in counters.items()})
    result.update(extra=extra, aggregate_writes=256 * GIB, per_model_writes=224 * GIB)
    return result


def mixed_gate(parent, rows, draws):
    mixed = deepcopy(parent["goal_state"]["mixed_gate"])
    candidates = [draw for batch in draws for draw in batch]
    graph = next(draw for draw in candidates if rows[draw["id"]]["family"] == "graph")
    longest = max((draw for draw in candidates if rows[draw["id"]]["family"] == "maze"),
                  key=lambda draw: (len(rows[draw["id"]]["prompt_ids"]), draw["id"], draw["start"]))
    terminal = next(draw for draw in candidates if rows[draw["id"]]["family"] == "maze"
                    and draw["length"] == 1 and draw != longest)
    mixed[2], mixed[4], mixed[7] = graph, terminal, longest
    if len({canonical(draw) for draw in mixed}) != 8:
        raise ValueError("the active-before-save gate must retain eight distinct source views")
    return mixed


def prepare(data_ref, decision_ref, proposal_ref, output):
    output = Path(output).resolve()
    identity = canonical([SCHEMA, data_ref, decision_ref, proposal_ref])
    policy = dict(attempts=2, per_attempt=CPU_CAPS,
                  aggregate={key: 2 * value for key, value in CPU_CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(output, "resolve", identity, policy).open() as budget:
        data = checked(data_ref, budget)
        parent_ref = data["parent"]
        parent = bounded_input(parent_ref, budget)
        if (data["model_calls"] or data["optimizer_updates"] or data["decision"] != decision_ref
                or data["proposal"] != proposal_ref
                or data["data_source"] != {key: source_identity()[key] for key in DATA_SOURCE}):
            raise ValueError("the independent preparation and exact data implementation must remain bound")
        corpus = bounded_input(parent["corpus"], budget)["records"]
        draws = bounded_input(parent["draws"], budget)
        rows = {row["id"]: row for row in corpus}
        module = LearnedRelations(SPEC)
        additions = {"relations." + name: parameter for name, parameter in module.named_parameters()}
        if len(additions) != 5 or sum(value.numel() for value in additions.values()) != 4135:
            raise ValueError("the exact FP32 processor inventory differs")
        from .latent_weight_recovery import fingerprint_tree

        initialized = fingerprint_tree(additions, budget.check)
        inventory = deepcopy(parent["inventory"])
        inventory["joint_names"] = sorted([*inventory["joint_names"], *additions])
        inventory["joint_parameters"] += 4135
        inventory["total_parameters"] += 4135
        inventory["weights_bytes"] += 4 * 4135
        inventory["fp32_selected_parameters"] = 4135
        inventory["static_joint_bytes"] = inventory["weights_bytes"] + 10 * inventory["joint_parameters"] + 2 * 4135
        inventory["raw_recovery_bytes"] = inventory["weights_bytes"] + 8 * inventory["joint_parameters"]
        executor = panels.snapshot(output)
        budget.charge(read_bytes=16 * MIB, write_bytes=16 * MIB, retained_bytes=16 * MIB, files=1536)
        contract = dict(model=SPEC, training_labels=data["training_labels"],
                        evaluation_labels=data["evaluation_labels"], directed_switches=data["directed_switches"],
                        preparation=data_ref, parent=parent_ref, parent_audit=data["parent_audit"],
                        coefficient=0.25, learning_rate=0.003, initialized_parameters=initialized,
                        mixed_gate=mixed_gate(parent, rows, draws),
                        expected_fresh_passes=2974, exact_core_reuses=3368,
                        historical_context_reuses=13310, diagnostic_canvases=790,
                        inference_extension="learned_relations_public_prompt_soft_read_v1")
        excluded = {"identity", "inputs_identity", "decision", "initial_executor", "source_only_preparation_rebind"}
        plan = {key: value for key, value in parent.items() if key not in excluded}
        plan.update(schema=SCHEMA, inputs_identity=identity, decision=decision_ref, proposal=proposal_ref,
                    initial_executor=executor, learned_relations=contract, inventory=inventory,
                    selected_recovery_bytes=10 * parent["inventory"]["joint_parameters"] + 12 * 4135,
                    limits=limits(), reserve_free_bytes=RESERVE, admission_free_bytes=INITIAL_FREE,
                    write_scopes=MODEL_SCOPES, scope_write_limits=WRITE_LIMITS)
        plan["identity"] = canonical(plan)
        result = write(output / "plan.json", plan, budget=budget)
        budget.record.update(result=result, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
