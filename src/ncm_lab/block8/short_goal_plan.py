"""Register the complete fixed distant, nearer-goal and causal experiment."""

from pathlib import Path

from . import panel_evaluation as panels
from .concentration_plan import owned
from .interface_plan import fitting_numerics, parameter_inventory
from .prefix_preparation import reserve_census
from .short_goal_io import read_index
from .short_goal_graph import SEED
from .short_goal_preparation import DATA_SOURCE, SCHEMA
from .short_goal_schedule import matched_census, operation_view
from .short_goal_training import ARMS
from .spatial_input_plan import bounded_input
from .structured_eval.runtime import Phase, canonical, reference, source_identity, write
from ncm_lab.runtime.io import implementation_hash


GIB, MIB = 1024**3, 1024**2
PANELS = dict(legacy=1260, added=1266, graphs=192, sequences=864, operation=1344)
PASS_COUNTS = {f"eval_{arm}_{panel}": count for arm in ARMS for panel, count in PANELS.items()}
PASS_COUNTS.update(eval_control_operation=1344, eval_original_operation=448)
JOBS = ("targets_9", "targets_13", "targets", "calibrate",
        *(job for arm in ARMS for job in ("gate_" + arm, "restore_" + arm, "retire_gate_" + arm)),
        *(job for arm in ARMS for job in ("train_" + arm, "retire_train_" + arm, "share_" + arm)),
        *PASS_COUNTS, "compare")
SCOPES = {job: next((arm for arm in ARMS if job.endswith("_" + arm) or job.startswith("eval_" + arm + "_")),
                   "shared") for job in JOBS}
SCOPES.update(eval_control_operation="control", eval_original_operation="original", compare="comparison")
WRITES = dict(direct=240 * GIB, short_goal=240 * GIB, causal=240 * GIB,
              shared=80 * GIB, control=12 * GIB, original=12 * GIB, comparison=8 * GIB)
INTAKE = dict(per_invocation=512 * MIB, aggregate=48 * GIB, max_invocations=96, ledger_bytes=131072)


def scope_caps(scope):
    fitted = scope in ARMS
    return dict(asset_read_bytes=(512 * GIB, (5120 if fitted else 1024) * GIB),
        metadata_reads=(12 * GIB, (128 if fitted else 32) * GIB),
        metadata_files=(262144, 1250000 if fitted else 250000),
        charged_steps=(100000, 300000 if fitted else 50000),
        charged_source=(65000000, 110000000 if fitted else 24000000),
        charged_answer_canvas=(400000, 1600000 if fitted else 200000),
        evaluation_passes=(1344, 5400 if fitted else 2688 if scope == "control" else 896),
        evaluation_calls=(90000, 210000 if fitted else 35840 if scope == "control" else 28672),
        evaluation_source_positions=(65000000, 80000000 if fitted else 20000000 if scope == "control" else 16000000),
        evaluation_answer_canvas=(400000, 1000000 if fitted else 144000 if scope == "control" else 32000),
        evaluation_native_leases=(20000, 48000 if fitted else 8000),
        evaluation_model_loads=(1, 10 if fitted else 2), sandbox_calls=(96, 128),
        fitting_model_loads=(1, 6), fit_model_loads=(1, 2), gate_model_loads=(1, 4),
        export_model_loads=(1, 2), export_shards=(1024, 2048),
        gate_updates=(3, 10), gate_native_calls=(32, 128), gate_anchor_calls=(24, 96),
        gate_backward_calls=(24, 96), gate_source_positions=(200000, 800000),
        gate_answer_canvas=(1024, 4096), fit_native_calls=(10240, 12288),
        fit_anchor_calls=(10240, 12288), fit_backward_calls=(10240, 12288),
        fit_canvas_positions=(81920, 98304), fit_source_positions=(7000000, 9000000),
        diagnostic_head_applications=(10240, 12384))


PER_MODEL = {scope: scope_caps(scope) for scope in (*ARMS, "control", "original")}


class TargetVerification:
    """Use the existing CPU target verifier under the preparation's own ledger."""

    def __init__(self, root, budget):
        self.path, self.meter = root, budget

    def reserve(self, key, count):
        aliases = dict(asset_read_bytes="read_bytes", metadata_reads="read_bytes", metadata_files="files")
        if key not in aliases:
            raise ValueError("CPU target qualification cannot reserve model work")
        self.meter.charge(**{aliases[key]: count})


def family_qualification(families, eos_ids):
    from collections import Counter
    from .maze_orientation_data import topology
    from .short_goal_graph import cell_board
    from .spatial_input_serialization import parse_table
    from .structured_eval.scoring import shortest_path

    seen, counts, changed = set(), Counter(), Counter()
    for family in families:
        if set(family["board_keys"]) & seen:
            raise ValueError("a public topology is shared across operation families or splits")
        seen.update(family["board_keys"])
        expected_boards = [cell_board(family["size"], family[key]) for key in ("tree", "parent")]
        expected_boards.extend(member["board"] for member in family["members"])
        if family["split"] == "dev":
            expected_boards.append(family["neutral"]["board"])
        if {topology(board) for board in expected_boards} != set(family["board_keys"]):
            raise ValueError("the equivalence family omitted a parent, sibling or neutral topology")
        counts[family["split"], family["size"], family["distance"], family["non_toward"]] += 1
        left, right = [member["full"]["variants"]["legacy"]["prompt_ids"] for member in family["cases"]]
        if len(left) != len(right) or sum(a != b for a, b in zip(left, right, strict=True)) != 4:
            raise ValueError("the nonlocal sibling questions must change exactly four public port-token IDs")
        for member in family["cases"]:
            full = member["full"]["variants"]["legacy"]
            for case in (member["full"], *member["near"].values()):
                variant, truth = case["variants"]["legacy"], case["row"]["truth"]
                if (parse_table(variant["prompt"]) != (truth["maze"], truth["start"], truth["goal"])
                        or topology(truth["maze"]) not in family["board_keys"]
                        or shortest_path(truth["maze"], truth["start"], truth["goal"]) != case["row"]["reference"].split(",")
                        or len(variant["prompt_ids"]) != len(full["prompt_ids"])
                        or variant["answer_ids"][-1] not in eos_ids
                        or any(token in eos_ids for token in variant["answer_ids"][:-1])
                        or len(variant["answer_ids"]) != truth["distance"] + 1):
                    raise ValueError("an independently reconstructed contextual question changed")
                changed[str(family["size"])] += 1
        if family["split"] == "dev":
            case = family["nuisance_case"]
            source = family["cases"][family["neutral"]["member"]]["full"]
            variant, original = case["variants"]["legacy"], source["variants"]["legacy"]
            truth = case["row"]["truth"]
            if (parse_table(variant["prompt"]) != (truth["maze"], truth["start"], truth["goal"])
                    or shortest_path(truth["maze"], truth["start"], truth["goal"]) != case["row"]["reference"].split(",")
                    or variant["answer_ids"] != original["answer_ids"]
                    or len(variant["prompt_ids"]) != len(original["prompt_ids"])
                    or sum(a != b for a, b in zip(variant["prompt_ids"], original["prompt_ids"], strict=True)) != 4):
                raise ValueError("the neutral edit changed its independently certified answer or public edit geometry")
    expected = {(split, size, distance, kind): (8 if split == "dev" else 32)
                for split in ("dev", "train") for size in (9, 13) for distance in (10, 12) for kind in (False, True)}
    if dict(counts) != expected or len(families) != 320 or sum(changed.values()) != 3200:
        raise ValueError("the complete operation-family and contextual-question census changed")
    return dict(status="passed", families=320, contextual_questions=3200, neutral_questions=64,
                four_changed_port_ids_per_pair=True, split_topology_keys=len(seen), model_calls=0)


def limits():
    counters = dict(asset_read_bytes=(512 * GIB, 20 * 1024 * GIB),
        metadata_reads=(12 * GIB, 512 * GIB), metadata_files=(262144, 6000000),
        total_model_loads=(2, 68), target_model_loads=(2, 8), teacher_calls=(1310, 5240),
        codec_calls=(1320, 5280), teacher_source_positions=(700000, 2800000),
        evaluation_passes=(1344, 19784), evaluation_model_loads=(1, 34),
        evaluation_calls=(90000, 694512), evaluation_source_positions=(65000000, 276000000),
        evaluation_answer_canvas=(400000, 3176000), evaluation_native_leases=(20000, 152000),
        sandbox_calls=(96, 384), trusted_fixture_calls=(4, 16),
        fitting_model_loads=(1, 18), fit_model_loads=(1, 6), gate_model_loads=(1, 12),
        export_model_loads=(1, 6), export_shards=(1024, 3072),
        calibration_model_loads=(1, 2), calibration_native_calls=(160, 320),
        calibration_anchor_calls=(160, 320), calibration_backward_calls=(128, 256),
        calibration_head_applications=(128, 256),
        calibration_source_positions=(1000000, 2000000), calibration_answer_canvas=(6144, 12288),
        gate_updates=(3, 30), gate_native_calls=(32, 384), gate_anchor_calls=(24, 288),
        gate_backward_calls=(24, 288), gate_source_positions=(200000, 2400000),
        gate_answer_canvas=(1024, 12288), fit_native_calls=(10240, 24576),
        fit_anchor_calls=(10240, 36864), fit_backward_calls=(10240, 36864),
        fit_canvas_positions=(81920, 196608), fit_source_positions=(7000000, 27000000),
        diagnostic_head_applications=(10240, 38400),
        charged_steps=(100000, 1000000), charged_source=(65000000, 360000000),
        charged_answer_canvas=(400000, 5000000),
        training_original_forward_layers=(36 * 20480, 36 * (24576 + 36864 + 384 + 288 + 640)),
        training_original_backward_replay_layers=(36 * 20480, 36 * (24576 + 36864 + 384 + 288 + 640)),
        geometry_canvases=(160, 704), geometry_original_layers=(36 * 160, 36 * 704),
        geometry_refinements=(32 * 160, 32 * 704),
        geometry_mask_cells=(160 * (36 * 4096**2 + 434 * 4096 + 1415),
                             704 * (36 * 4096**2 + 434 * 4096 + 1415)),
        native_canvases=(48000, 180000), native_original_layers=(36 * 48000, 36 * 180000),
        native_backward_original_layers=(36 * 10240, 36 * (24576 + 384 + 320)),
        native_answer_row_layers=(217 * 48000, 217 * 180000),
        native_backward_answer_row_layers=(217 * 10240, 217 * (24576 + 384 + 320)),
        native_compact_cells=(184 * 48000, 184 * 180000),
        native_hierarchy_updates=(32 * 48000, 32 * 180000),
        native_dense_attention_cells=(48000 * (36 * 4096**2 + 434 * 4096 + 1415),
                                      180000 * (36 * 4096**2 + 434 * 4096 + 1415)),
        cache_admission_calls=(2, 68), cache_advised_bytes=(64 * GIB, 4352 * GIB),
        cache_advised_files=(2048, 139264),
        bootstrap_draws=(400000000, 1600000000), solver_nodes=(80000000, 320000000),
        scalar_reductions=(2000000000, 8000000000))
    for arm in ARMS:
        counters[arm + "_updates"] = (1280, 1536)
    for scope, values in PER_MODEL.items():
        counters.update({scope + "_" + key: value for key, value in values.items()})
    return dict(per_attempt_calls=100000, per_model_calls=300000, aggregate_calls=1000000,
        per_attempt_source_positions=65000000, per_model_source_positions=110000000,
        aggregate_source_positions=360000000, per_attempt_answer_canvas=400000,
        per_model_answer_canvas=1600000, aggregate_answer_canvas=5000000,
        per_attempt_storage=27000000000, per_model_storage=27000000000,
        aggregate_storage=80000000000, per_attempt_writes=128 * GIB,
        per_model_writes=240 * GIB, aggregate_writes=832 * GIB, max_worker_log_bytes=16 * MIB,
        extra={key: dict(per_attempt=a, aggregate=b) for key, (a, b) in counters.items()})


def operation_gate(families):
    family = min((value for value in families if value["split"] == "train"
                  and (value["size"], value["distance"]) == (13, 12)),
                 key=lambda value: canonical(value["id"]))
    return {arm: [operation_view(family, member, code, arm, 0)[1]
                  for code in range(4, 8) for member in (0, 1)]
            for arm in ("direct", "short_goal")}


def prepare(acceptance_ref, output):
    output = Path(output).resolve()
    preparation_ref = reference(output / "operation-preparation.json")
    identity = canonical([SCHEMA, acceptance_ref, preparation_ref])
    path = output / "plan.json"
    if path.exists():
        previous = bounded_input(reference(path))
        if (previous["inputs_identity"] != identity or previous["schema"] != SCHEMA
                or bounded_input(previous["initial_executor"])["sha256"] != implementation_hash()):
            raise ValueError("the frozen plan inputs or scientific executor changed")
        return reference(path)
    caps = dict(read_bytes=8 * GIB, write_bytes=64 * MIB, retained_bytes=32 * MIB,
                files=65536, check_operations=100000000)
    policy = dict(attempts=2, per_attempt=caps, aggregate={key: 2 * value for key, value in caps.items()},
                  wall_seconds=1800, stall_seconds=14400)
    with Phase(output, "plan_preparation", identity, policy).open() as budget:
        acceptance, data = bounded_input(acceptance_ref, budget), bounded_input(preparation_ref, budget)
        source = source_identity()
        if (data["schema"] != SCHEMA or data["acceptance"] != acceptance_ref or data["fixture"]
                or data["model_calls"] or data["optimizer_updates"]
                or data["data_source"] != {name: source[name] for name in DATA_SOURCE}):
            raise ValueError("the complete unchanged model-free data preparation is required")
        predecessor = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        if audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]:
            raise ValueError("the closed independently audited predecessor is required")
        prefix = bounded_input(data["prefix"], budget)
        rows = read_index(data["corpus"], budget=budget)["records"]
        families = read_index(data["families"], "families", budget)["records"]
        budget.charge(check_operations=10000000)
        qualification = family_qualification(families, predecessor["eos_ids"])
        qualification_ref = write(output / "operation-family-qualification.json", qualification, budget=budget)
        streams = {arm: bounded_input(ref, budget) for arm, ref in data["draws"].items()}
        census = matched_census(rows, streams["direct"], streams["short_goal"], predecessor["eos_ids"])
        if census != bounded_input(data["census"], budget):
            raise ValueError("the independent normal-reader dose census differs")
        inventory = parameter_inventory(data["checkpoint"], budget)
        if (inventory != predecessor["inventory"] or data["checkpoint"] != predecessor["checkpoint"]
                or data["expected_initial_fingerprint"] != predecessor["expected_initial_fingerprint"]):
            raise ValueError("all three fits must start from the same complete original P endpoint")
        folder = Path(acceptance["predecessor"]["manifest"]).parent
        from .separation_training import targets as verify_inherited

        budget.charge(read_bytes=64 * MIB, files=8192)
        inherited = verify_inherited(TargetVerification(output, budget), predecessor)
        target_qualification = write(output / "inherited-target-qualification.json", dict(
            status="passed", source_plan=acceptance["predecessor"],
            source_publication=reference(folder / "results-targets.json", budget),
            targets=2199, targets_sha256=canonical(inherited["targets"]),
            scales_sha256=canonical(inherited["scales"]), teacher_frozen=True, codec_frozen=True,
            model_calls=0, optimizer_updates=0), budget=budget)
        fits = {arm: owned(acceptance["predecessor"], predecessor, "train_" + arm,
            reference(folder / ("results-train_" + arm + ".json"), budget), budget) for arm in ("tied", "early")}
        overlays = {size: read_index(ref, budget=budget)["records"] for size, ref in data["overlays"].items()}
        if any(len(values) != 1280 for values in overlays.values()) or sum(map(len, overlays.values())) != 2560:
            raise ValueError("the two complete contextual-target overlays are required")
        operation = operation_gate(families)
        operation["causal"] = operation["short_goal"]
        draws = dict(data["draws"], causal=data["draws"]["short_goal"])
        audits = dict(census["arms"], causal=census["arms"]["short_goal"])
        rosters = dict(prefix["prefix_scan"]["rosters"], operation=data["roster"])
        reservations = {name: reserve_census(bounded_input(ref, budget)["cases"], (8, 8, 1))
                        for name, ref in rosters.items()}
        fresh = {key: 3 * sum(value[key] for name, value in reservations.items() if name != "operation")
                 + 4 * reservations["operation"][key] + data["reservations"]["qwen"][key]
                 for key in ("passes", "calls", "source", "answer", "canvas")}
        if (fresh["passes"] != 16570 or fresh["calls"] != 535536
                or fresh["source"] > 189585900 or fresh["answer"] != 1265216 or fresh["canvas"] != 833920):
            raise ValueError("the complete old and new inference reservation matrix differs")
        excluded = {"identity", "inputs_identity", "schema", "initial_executor", "early_separation",
                    "decision", "proposal", "metadata_recovery_reserve"}
        plan = {key: value for key, value in predecessor.items() if key not in excluded}
        budget.charge(read_bytes=16 * MIB, write_bytes=16 * MIB, retained_bytes=9 * MIB, files=1536)
        executor = panels.snapshot(output)
        spec = dict(predecessor=acceptance["predecessor"], predecessor_audit=acceptance["predecessor_audit"],
            preparation=preparation_ref, original_target_publication=reference(folder / "results-targets.json", budget),
            family_qualification=qualification_ref, inherited_target_qualification=target_qualification,
            original_target_plan=acceptance["predecessor"], families=data["families"], corpus=data["corpus"],
            overlays=data["overlays"], alignment=data["alignment"], draws=draws, draw_audit=audits,
            rosters=rosters, census=data["census"], reservations=fresh, per_panel_reservations=reservations,
            new_qwen_reservation=data["reservations"]["qwen"],
            mixed_gate=predecessor["early_separation"]["mixed_gate"],
            stress_gate=predecessor["early_separation"]["stress_gate"], operation_gate=operation,
            closed_cache_exports=[*predecessor["early_separation"]["closed_cache_exports"],
                                  fits["tied"]["export"], fits["early"]["export"]],
            fixed_roles=dict(direct="F", short_goal="H", causal="A"),
            bootstrap_seed=SEED, bootstrap_draws=5000, calibration_views=32,
            original_qwen_reused=1194, original_qwen_fresh=448, exact_current_control_reuses=19104,
            historical_context_reuses=12660, independent_confirmation=False, architecture_attribution=False)
        optimization = dict(predecessor["optimization"], steps=1280, checkpoint_interval=256, validation_interval=256)
        plan.update(schema=SCHEMA, inputs_identity=identity, acceptance=acceptance_ref,
            decision=acceptance["decision"], proposal=acceptance["proposal"], short_goal=spec,
            corpus=data["corpus"], draws=data["draws"]["direct"], draw_audit=audits["direct"],
            inventory=inventory, initial_executor=executor, selected_recovery_bytes=8148398400,
            selected_recovery_bytes_by_arm=dict(direct=8148398400, short_goal=8148398400, causal=7549747200),
            optimization=optimization, limits=limits(), fitting_numerics=fitting_numerics(),
            admission_free_bytes=62000000000, reserve_free_bytes=30000000000,
            write_scopes=SCOPES, scope_write_limits=WRITES, metadata_admission=INTAKE,
            metadata_recovery_reserve=12, remaining_worker_attempts=2,
            seed=20261220, clock_policy="four-hour durable progress inactivity")
        from .short_goal_qualification import qualify

        spec["work_qualification"] = write(output / "work-qualification.json", qualify(plan, budget), budget=budget)
        plan["identity"] = canonical(plan)
        result = write(output / "plan.json", plan, budget=budget)
        budget.record.update(result=result, model_calls=0, optimizer_updates=0)
        budget.durable()
    return result
