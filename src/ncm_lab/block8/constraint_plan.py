"""Seal the matched projection and joint-legality Block8 contrast."""

from pathlib import Path

from . import panel_evaluation as panels
from .concentration_plan import SCHEMA as CONCENTRATION_SCHEMA
from .concentration_plan import owned
from .constraint_data import EXPECTED, FAMILIES, build_supports, view_key
from .constraint_loss import MODES
from .interface_plan import GIB, MIB, RETENTION_RESERVE, fitting_numerics
from .ordinary_supervision import source_inputs
from .structured_eval.profiles import RealTokenizer
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, raw, read, reference, write


SCHEMA = "block8_constraint_fit_v1"
JOBS = ("targets", *(f"{stage}_{arm}" for arm in MODES for stage in
                     ("gate", "restore", "retire_gate", "train", "retire_train", "eval")), "compare")
ADMISSION_FREE_BYTES = 86_000_000_000
ARM_COUNTERS = dict(asset_read_bytes=(420*GIB, 2048*GIB),
                    metadata_reads=(4*GIB, 24*GIB), metadata_files=(24_000, 150_000),
                    sandbox_calls=(96, 160), evaluation_model_loads=(1, 2), evaluation_passes=(648, 800))


def limits():
    counters = dict(asset_read_bytes=dict(per_attempt=420*GIB, aggregate=4096*GIB),
                    metadata_reads=dict(per_attempt=4*GIB, aggregate=48*GIB),
                    metadata_files=dict(per_attempt=24_000, aggregate=300_000),
                    bootstrap_draws=dict(per_attempt=8_000_000, aggregate=8_000_000),
                    sandbox_calls=dict(per_attempt=96, aggregate=320),
                    evaluation_model_loads=dict(per_attempt=1, aggregate=4),
                    evaluation_passes=dict(per_attempt=648, aggregate=1600))
    for arm in MODES:
        counters.update({
            arm+"_updates": dict(per_attempt=1250, aggregate=1250),
            arm+"_gate_updates": dict(per_attempt=3, aggregate=8),
            arm+"_constraint_tuples": dict(per_attempt=1_000_000, aggregate=1_000_000),
        })
        counters.update({arm+"_"+key: dict(per_attempt=pair[0], aggregate=pair[1])
                         for key, pair in ARM_COUNTERS.items()})
    return dict(per_attempt_calls=65_000, per_model_calls=125_000, aggregate_calls=250_000,
                per_attempt_source_positions=50_000_000, per_model_source_positions=120_000_000,
                aggregate_source_positions=240_000_000, per_attempt_answer_canvas=230_000,
                per_model_answer_canvas=650_000, aggregate_answer_canvas=1_300_000,
                per_attempt_storage=34_000_000_000, per_model_storage=34_000_000_000,
                aggregate_storage=56_000_000_000, per_attempt_writes=90*GIB,
                per_model_writes=150*GIB, aggregate_writes=300*GIB, extra=counters,
                max_worker_log_bytes=16*MIB)


def sources(plan, budget):
    parent = checked(plan["ordinary_supervision"]["copy_plan"], budget)
    settings, training = source_inputs(parent, budget)
    assay = checked(parent["baseline_plan"], budget)
    earlier = checked(assay["predecessor"], budget)
    original = checked(earlier["input_plan"], budget)
    dataset = checked(original["dataset"], budget)["records"]
    return settings, training, [row for row in dataset if row["split"] != "train"]


def mixed_gate(records, draws, supports, eos):
    rows = {row["id"]: row for row in records}
    all_draws = {view_key(draw): draw for batch in draws for draw in batch}
    anchors = [min((key for key, entry in supports.items() if entry["family"] == family),
                   key=lambda key: (-supports[key]["rows"], key)) for family in FAMILIES]
    anchors.append(next(key for key, draw in all_draws.items()
                        if draw["length"] < 8 and rows[draw["id"]]["answer_ids"][
                            draw["start"] + draw["length"] - 1] in eos and key not in anchors))
    anchors.append(next(key for key, draw in all_draws.items()
                        if rows[draw["id"]]["domain"] != "structured" and key not in anchors))
    anchors.extend(key for key in all_draws if key not in anchors)
    batch = [all_draws[key] for key in anchors[:8]]
    if len({view_key(draw) for draw in batch}) != 8:
        raise ValueError("the mixed gate must cover distinct real native views")
    return batch


def exposure(records, draws, constraints, gate):
    rows = {row["id"]: row for row in records}
    max_geometry, native_positions, scheduled_tuples = 0, 0, []
    for batch in draws:
        geometry = [len(rows[draw["id"]]["prompt_ids"])+draw["start"]+8 for draw in batch]
        max_geometry = max(max_geometry, *geometry)
        native_positions += sum(geometry)
        scheduled_tuples.append(sum(constraints[view_key(draw)]["rows"] for draw in batch
                                    if view_key(draw) in constraints))
    gate_tuples = sum(constraints[view_key(draw)]["rows"] for draw in gate if view_key(draw) in constraints)
    maximum_replay = max(sum(scheduled_tuples[start:start+250]) for start in range(751))
    if (max_geometry, native_positions) != (2329, 3955802) or sum(scheduled_tuples)+maximum_replay+8*gate_tuples > 1_000_000:
        raise ValueError("real support and schedule costs exceed the frozen fitting geometry or budgets")
    return dict(max_geometry=max_geometry, native_positions=native_positions,
                scheduled_tuples=sum(scheduled_tuples), replay_tuples=maximum_replay, mixed_gate_tuples=gate_tuples)


def prepare(parent_ref, decision, output, *, carry=None):
    output = Path(output).resolve()
    executor = panels.snapshot(output)
    parent_root = Path(parent_ref["manifest"]).parent
    audit_ref = reference(parent_root/"evaluation-audit.json")
    admission = canonical([SCHEMA, parent_ref, audit_ref, decision, executor, carry])
    path = output/"plan.json"
    if path.exists():
        if read(path)["inputs_identity"] != admission:
            raise ValueError("immutable constraint inputs changed")
        return reference(path)
    caps = dict(read_bytes=512*MIB, write_bytes=96*MIB, retained_bytes=64*MIB, files=16384,
                tokenizer_positions=2_000_000, solver_nodes=20_000_000, tuple_entries=1_000_000)
    if carry and (Path(carry["manifest"]).parents[3] != output.parent
                  or Path(carry["manifest"]).parents[2] == output
                  or Path(carry["manifest"]).name != "attempt-01.json"
                  or checked(carry).get("status") != "failed"):
        raise ValueError("constraint preparation retry requires the preserved failed sibling receipt")
    stage = Phase(output, "prepare", admission, dict(attempts=2, per_attempt=caps, aggregate=caps,
                  wall_seconds=1800, stall_seconds=14400), carry_receipts=([carry] if carry else ()))
    with stage.open() as budget:
        if Path(decision["manifest"]).parent != output or reference(decision["manifest"], budget) != decision:
            raise ValueError("the frozen constraint decision snapshot is required")
        raw(decision["manifest"], limit=64*1024, budget=budget)
        parent, audit = checked(parent_ref, budget), checked(audit_ref, budget)
        report = checked(audit["report"], budget)
        if (parent["schema"] != CONCENTRATION_SCHEMA or parent["origin"] != "real_model"
                or parent["optimization"]["steps"] != 1000 or parent["optimization"]["head_chunk"] != 8
                or parent["fitting_numerics"] != fitting_numerics() or audit["status"] != "passed"
                or audit["plan"] != parent_ref or (audit["new_passes"], audit["reused_passes"]) != (648, 3456)
                or report["primary_native_fit"] or report["native_transfer"]):
            raise ValueError("the constraint experiment requires the closed audited concentration contrast")
        refs = {name: reference(parent_root/f"results-{name}.json", budget)
                for name in ("targets", "train_joint_copy", "eval_concentrated", "compare")}
        frozen = {name: owned(parent_ref, parent, name, ref, budget) for name, ref in refs.items()}
        if frozen["compare"]["report"] != audit["report"]:
            raise ValueError("constraint controls require the exact audited scores")
        settings, raw_train, heldouts = sources(parent, budget)
        tokenizer = RealTokenizer(checked(settings, budget))
        if tokenizer.identity() != parent["tokenizer"]:
            raise ValueError("the constraint view requires the exact original tokenizer")
        corpus = checked(parent["corpus"], budget)
        roster = checked(parent["evaluation_roster"], budget)
        draws = checked(parent["draws"], budget)
        solving = WorkLease(budget)
        values = build_supports(corpus["records"], draws, raw_train, heldouts, roster["cases"], tokenizer, solving)
        budget.record["actual_solver_nodes"] = solving.actual["solver_nodes"]
        gate = mixed_gate(corpus["records"], draws, values["supports"], tokenizer.eos_ids)
        measured = exposure(corpus["records"], draws, values["supports"], gate)
        certificates = write(output/"constraint-supports.json", dict(values, corpus=parent["corpus"],
                             draws=parent["draws"], teacher=parent["teacher"], codec=parent["codec"]), budget=budget)
        inputs = dict(parent=parent_ref, audit=audit_ref, report=audit["report"], publications=refs,
                      supports=certificates, census=EXPECTED, exposure=measured,
                      mixed_gate=write(output/"constraint-mixed-gate.json", gate, budget=budget),
                      arms=list(MODES), new_passes=1296, reused_passes=4104)
        core = {key: value for key, value in parent.items() if key != "identity"}
        core.update(schema=SCHEMA, inputs_identity=admission, decision=decision, initial_executor=executor,
                    constraints=inputs, limits=limits(), admission_free_bytes=ADMISSION_FREE_BYTES,
                    reserve_free_bytes=RETENTION_RESERVE)
        core["identity"] = canonical(core)
        result = write(path, core, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
