"""Resolve both matched routes, executable leases and shared finite budgets."""

from copy import deepcopy
import ast
from pathlib import Path

from ncm_lab.embedded.prefix_scan import PrefixScan, specification
from . import panel_evaluation as panels
from .interface_plan import GIB, MIB, fitting_numerics
from .latent_weight_recovery import fingerprint_tree
from .prefix_data import SEED
from .prefix_preparation import CAPS as PREPARATION_CAPS
from .prefix_preparation import DATA_SOURCE, SCHEMA, reserve_census
from .prefix_work import UNITS
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import Phase, canonical, checked, reference, source_identity, write


ARMS = ("local", "prefix")
FITTING = tuple(job for arm in ARMS for job in (
    "gate_" + arm, "restore_" + arm, "retire_gate_" + arm, "train_" + arm, "retire_train_" + arm))
PASS_COUNTS = {f"eval_{arm}_{panel}": count for arm in ARMS for panel, count in (
    ("legacy", 1260), ("added", 1266), ("graphs", 192), ("sequences", 864))}
PASS_COUNTS.update(eval_control_sequences=864, eval_original_sequences=288)
JOBS = ("targets", *FITTING[:5], "share_local", *FITTING[5:], *PASS_COUNTS,
        "diagnostics_local", "diagnostics_prefix", "compare")
SCOPES = {job: next((arm for arm in ARMS if job.endswith("_" + arm) or job.startswith("eval_" + arm + "_")), "shared")
          for job in JOBS}
SCOPES.update(eval_control_sequences="control", eval_original_sequences="original", compare="comparison")
WRITES = dict(local=208 * GIB, prefix=208 * GIB, control=12 * GIB, original=12 * GIB,
              shared=39 * GIB, comparison=GIB)
INTAKE = dict(per_invocation=256 * MIB, aggregate=20 * GIB, max_invocations=80, ledger_bytes=131072)
CPU_CAPS = dict(read_bytes=64 * MIB, write_bytes=32 * MIB, retained_bytes=16 * MIB,
                files=8192, candidates=1, tokenizer_positions=1, check_operations=100000)


def scope_caps(scope):
    fitted = scope in ARMS
    return dict(asset_read_bytes=(512 * GIB, (4096 if fitted else 1024) * GIB),
                metadata_reads=(8 * GIB, (96 if fitted else 16) * GIB),
                metadata_files=(96000, 750000 if fitted else 192000),
                evaluation_passes=(1266, 3900 if fitted else 1050 if scope == "control" else 400),
                evaluation_model_loads=(1, 8 if fitted else 2),
                evaluation_calls=(90000, 185000 if fitted else 32000 if scope == "control" else 26000),
                evaluation_source_positions=(65000000, 70000000 if fitted else 10000000 if scope == "control" else 6000000),
                charged_steps=(100000, 250000 if fitted else 40000),
                charged_source=(65000000, 100000000 if fitted else 12000000),
                charged_answer_canvas=(400000, 1400000 if fitted else 200000),
                gate_updates=(3, 10), fit_native_calls=(6144, 7680), fit_anchor_calls=(6144, 7680),
                fit_backward_calls=(6144, 7680), fit_canvas_positions=(49152, 61440),
                fit_source_positions=(4000000, 12000000), diagnostic_calls=(1280, 2560),
                diagnostic_model_loads=(1, 2), diagnostic_head_applications=(6144, 7776),
                fitting_model_loads=(1, 4), gate_native_calls=(32, 128), gate_anchor_calls=(24, 96),
                gate_backward_calls=(24, 96), gate_source_positions=(200000, 800000),
                prefix_canvases=(40000, 51000), fit_prefix_canvases=(6144, 7680),
                gate_prefix_canvases=(32, 128), evaluation_prefix_canvases=(40000, 40000),
                diagnostic_prefix_canvases=(1280, 2560))


PER_MODEL = {scope: scope_caps(scope) for scope in (*ARMS, "control", "original")}


def limits():
    counters = dict(asset_read_bytes=(512 * GIB, 12288 * GIB), metadata_reads=(8 * GIB, 300 * GIB),
                    metadata_files=(96000, 2254240), teacher_calls=(552, 1104), target_model_loads=(2, 4),
                    evaluation_passes=(1266, 9000), evaluation_model_loads=(1, 20),
                    evaluation_calls=(90000, 420000), evaluation_source_positions=(65000000, 160000000),
                    sandbox_calls=(96, 256), trusted_fixture_calls=(4, 12),
                    bootstrap_draws=(200000000, 800000000), solver_nodes=(40000000, 160000000),
                    diagnostic_head_applications=(6144, 15552), diagnostic_calls=(1280, 5120),
                    diagnostic_source_positions=(250000, 1000000), diagnostic_model_loads=(1, 4),
                    fitting_model_loads=(1, 12), total_model_loads=(2, 48),
                    export_model_loads=(1, 4), export_shards=(1024, 2048),
                    gate_updates=(3, 20), fit_native_calls=(6144, 15360), fit_anchor_calls=(6144, 15360),
                    fit_backward_calls=(6144, 15360), fit_canvas_positions=(49152, 122880),
                    fit_source_positions=(4000000, 24000000), teacher_source_positions=(100000, 200000),
                    gate_native_calls=(32, 256), gate_anchor_calls=(24, 192),
                    gate_backward_calls=(24, 192), gate_source_positions=(200000, 1600000),
                    local_updates=(768, 960), prefix_updates=(768, 960),
                    charged_steps=(100000, 600000), charged_source=(65000000, 240000000),
                    charged_answer_canvas=(400000, 3600000), fit_prefix_canvases=(6144, 15360),
                    gate_prefix_canvases=(32, 256), evaluation_prefix_canvases=(40000, 80000),
                    diagnostic_prefix_canvases=(1280, 5120))
    counters.update(training_original_forward_layers=(2 * 36 * 6144, 2 * 36 * (15360 + 192)),
                    training_original_backward_replay_layers=(2 * 36 * 6144, 2 * 36 * (15360 + 192)))
    for key, unit in UNITS.items():
        counters["prefix_" + key] = (40000 * unit, 102000 * unit)
    counters.update(prefix_backward_matmul_terms=(3 * 6144 * UNITS["matmul_terms"], 3 * 15552 * UNITS["matmul_terms"]),
                    prefix_backward_affine_coordinates=(3 * 6144 * UNITS["affine_coordinates"],
                                                        3 * 15552 * UNITS["affine_coordinates"]))
    for scope, values in PER_MODEL.items():
        counters.update({scope + "_" + key: value for key, value in values.items()})
    return dict(per_attempt_calls=100000, per_model_calls=250000, aggregate_calls=600000,
                per_attempt_source_positions=65000000, per_model_source_positions=100000000,
                aggregate_source_positions=240000000, per_attempt_answer_canvas=400000,
                per_model_answer_canvas=1400000, aggregate_answer_canvas=3600000,
                per_attempt_storage=34000000000, per_model_storage=35000000000,
                aggregate_storage=36000000000, per_attempt_writes=112 * GIB,
                per_model_writes=208 * GIB, aggregate_writes=480 * GIB, max_worker_log_bytes=16 * MIB,
                extra={key: dict(per_attempt=a, aggregate=b) for key, (a, b) in counters.items()})


def gate_batches(parent, records, draws):
    rows = {row["id"]: row for row in records}
    fresh = [draw for batch in draws for draw in batch if rows[draw["id"]].get("bank")]
    all_draws = [draw for batch in bounded_input(parent["draws"]) for draw in batch]
    current = [draw for batch in draws for draw in batch]
    sort = next(draw for draw in fresh if rows[draw["id"]]["family"] == "sort16" and draw["start"] == 0)
    move = next(draw for draw in fresh if rows[draw["id"]]["family"] == "move_copy" and draw["start"] == 0)
    partial = next(draw for draw in fresh if 1 < draw["length"] < 8)
    terminal = next(draw for draw in fresh if draw["length"] == 1)
    graph = next(draw for draw in current if rows[draw["id"]]["family"] == "graph")
    maze = next(draw for draw in current if rows[draw["id"]]["family"] == "maze")
    short = next(draw for draw in current if draw["pool"] == "short")
    long = next(draw for draw in current if draw["pool"] == "long")
    mixed = [sort, move, partial, terminal, graph, maze, short, long]
    scheduled = max(current, key=lambda draw: (len(rows[draw["id"]]["prompt_ids"]) + draw["start"] + 8, draw["id"]))
    stress = max(all_draws, key=lambda draw: (len(rows[draw["id"]]["prompt_ids"]) + draw["start"] + 8, draw["id"]))
    if (len(rows[scheduled["id"]]["prompt_ids"]) + scheduled["start"] + 8,
            len(rows[stress["id"]]["prompt_ids"]) + stress["start"] + 8) != (2313, 2329):
        raise ValueError("the scheduled and separately labeled original stress geometries differ")
    largest = [stress, scheduled, *mixed[:6]]
    if len({canonical(draw) for draw in largest}) != 8 or len({canonical(draw) for draw in mixed}) != 8:
        raise ValueError("continuation proofs require eight distinct valid views per batch")
    return mixed, largest


def preparation_source(data, output, budget):
    current = {name: source_identity()[name] for name in DATA_SOURCE}
    if data["data_source"] == current:
        return None
    changed = {name for name in current if data["data_source"].get(name) != current[name]}
    name = "block8/prefix_preparation.py"
    previous = reference(output / "preparation-source-before-cleanup.py", budget)
    if changed != {name} or previous["sha256"] != data["data_source"][name]:
        raise ValueError("the preparation source changed beyond its preserved unused-import cleanup")
    before = ast.parse(Path(previous["manifest"]).read_text())
    after = ast.parse((Path(__file__).resolve().parents[1] / name).read_text())
    removed = 0
    for node in before.body:
        if isinstance(node, ast.ImportFrom) and node.module == "structured_eval.runtime" and node.level == 1:
            removed += sum(alias.name == "checked" for alias in node.names)
            node.names = [alias for alias in node.names if alias.name != "checked"]
    if removed != 1 or ast.dump(before, include_attributes=False) != ast.dump(after, include_attributes=False):
        raise ValueError("the preparation cleanup changed executable data logic")
    return write(output / "preparation-source-qualification.json", dict(
        previous=previous, previous_source=data["data_source"], current_source=current,
        allowed_change="Remove one unused checked import", executable_ast_unchanged=True,
        data_artifacts_unchanged=True, model_calls=0, optimizer_updates=0), budget=budget)


def preparation_receipts(output, data_ref, budget=None):
    paths = sorted((Path(output) / "ledgers/sequence_preparation").glob("attempt-*.json"))
    if not 1 <= len(paths) <= 2:
        raise ValueError("one or two owned preparation attempts are required")
    totals = {key: 0 for key in PREPARATION_CAPS}
    refs, successful = [], []
    for index, path in enumerate(paths):
        ref = reference(path, budget)
        value = checked(ref, budget)
        if (value["status"] not in ("completed", "failed") or value["prior_attempts"] != index
                or value["prior_used"] != totals or set(value["used"]) != set(totals)
                or any(type(count) is not int or not 0 <= count <= PREPARATION_CAPS[key]
                       for key, count in value["used"].items())):
            raise ValueError("the complete closed preparation charges and attempt order are required")
        totals = {key: totals[key] + value["used"][key] for key in totals}
        if any(totals[key] > 2 * PREPARATION_CAPS[key] for key in totals):
            raise ValueError("the enclosing preparation allowance was exceeded")
        refs.append(ref)
        if value["status"] == "completed" and value.get("result") == data_ref:
            successful.append(ref)
    if not successful:
        raise ValueError("the exact prepared data lacks a successful owned receipt")
    return dict(successful=successful[-1], attempts=refs, total_used=totals)


def prepare(data_ref, output):
    output = Path(output).resolve()
    identity = canonical([SCHEMA, data_ref])
    policy = dict(attempts=2, per_attempt=CPU_CAPS, aggregate={key: 2 * value for key, value in CPU_CAPS.items()},
                  wall_seconds=3600, stall_seconds=14400)
    with Phase(output, "resolve", identity, policy).open() as budget:
        data = checked(data_ref, budget)
        if data["schema"] != SCHEMA or data["model_calls"] or data["optimizer_updates"]:
            raise ValueError("the exact closed model-free sequence preparation is required")
        source_qualification = preparation_source(data, output, budget)
        preparation = preparation_receipts(output, data_ref, budget)
        for key, cap in (("read_bytes", 4 * GIB), ("write_bytes", 512 * MIB),
                         ("retained_bytes", 512 * MIB), ("files", 131072)):
            if preparation["total_used"][key] + 2 * CPU_CAPS[key] > cap:
                raise ValueError("the combined prospective CPU preparation allowance is unavailable")
        parent = bounded_input(data["parent"], budget)
        records = bounded_input(data["corpus"], budget)["records"]
        draws = bounded_input(data["draws"], budget)
        mixed, stress = gate_batches(parent, records, draws)
        module = PrefixScan(4096, specification("local"))
        added = {"prefix_scan." + name: value for name, value in module.named_parameters()}
        count = sum(value.numel() for value in added.values())
        if len(added) != 11 or count != 2165760:
            raise ValueError("the exact eleven-tensor full-size affine inventory is required")
        inventory = deepcopy(parent["inventory"])
        inventory["joint_names"] = sorted([*inventory["joint_names"], *added])
        inventory["joint_parameters"] += count
        inventory["total_parameters"] += count
        inventory["weights_bytes"] += 4 * count
        inventory["fp32_selected_parameters"] = count
        inventory["static_joint_bytes"] = inventory["weights_bytes"] + 10 * inventory["joint_parameters"] + 2 * count
        inventory["raw_recovery_bytes"] = inventory["weights_bytes"] + 8 * inventory["joint_parameters"]
        if (inventory["joint_parameters"], inventory["total_parameters"], len(inventory["joint_names"])) != (817005600, 8252766240, 262):
            raise ValueError("the actual selected and full parameter inventories differ")
        relation = bounded_input(data["relation_parent"], budget)
        rosters = dict(legacy=parent["spatial_input"]["core"], added=parent["spatial_input"]["added"],
                       graphs=relation["learned_relations"]["directed_switches"], sequences=data["roster"])
        reservation = {name: reserve_census(bounded_input(ref, budget)["cases"], (8, 8, 1))
                       for name, ref in rosters.items()}
        combined = {key: 2 * sum(value[key] for value in reservation.values())
                    + data["reservations"]["new_adapted"][key] + data["reservations"]["new_qwen"][key]
                    for key in ("passes", "calls", "source", "answer", "canvas")}
        if combined != dict(passes=8316, calls=341152, source=100598344, answer=792960, canvas=516352):
            raise ValueError("the complete executable outcome lease matrix differs from its accepted census")
        omitted = {"identity", "inputs_identity", "decision", "initial_executor", "source_only_preparation_rebind",
                   "recovery_proof", "carried_target_cache"}
        plan = {key: value for key, value in parent.items() if key not in omitted}
        budget.charge(read_bytes=16 * MIB, write_bytes=16 * MIB, retained_bytes=9 * MIB, files=1536)
        executor = panels.snapshot(output)
        spec = dict(preparation=data_ref, preparation_source_qualification=source_qualification,
                    preparation_receipts=preparation,
                    parent=data["parent"], parent_audit=data["parent_audit"],
                    relation_parent=data["relation_parent"], relation_audit=data["relation_audit"],
                    models={arm: specification(arm) for arm in ARMS}, initialized_parameters=fingerprint_tree(added, budget.check),
                    rosters=rosters, overlay=data["overlay"], alignment=data["alignment"],
                    diagnostic_alphabet=data["diagnostic_alphabet"], mixed_gate=mixed, stress_gate=stress,
                    reservations=combined, per_panel_reservations=reservation,
                    expected_fresh_passes=8316, diagnostic_canvases=2560, original_qwen_reused=906,
                    original_qwen_fresh=288, inference_extension="parallel_affine_prefix_128_pre_norm_v1")
        optimization = dict(parent["optimization"], steps=768, checkpoint_interval=192, validation_interval=192)
        plan.update(schema=SCHEMA, inputs_identity=identity, decision=data["decision"], proposal=data["proposal"],
                    prefix_scan=spec, checkpoint=data["endpoint"], expected_initial_fingerprint=data["expected_initial_fingerprint"],
                    initial_executor=executor, inventory=inventory, optimization=optimization,
                    corpus=data["corpus"], draws=data["draws"], draw_audit=data["draw_audit"],
                    selected_recovery_bytes=8174387520, limits=limits(), fitting_numerics=fitting_numerics(),
                    reserve_free_bytes=30000000000, admission_free_bytes=67500000000,
                    write_scopes=SCOPES, scope_write_limits=WRITES,
                    metadata_admission=INTAKE, metadata_recovery_reserve=8, seed=parent["seed"],
                    module_seed=SEED, remaining_worker_attempts=3)
        plan["identity"] = canonical(plan)
        result = write(output / "plan.json", plan, budget=budget)
        budget.record.update(result=result, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
