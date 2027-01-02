"""Requalify unchanged roots and targets, then seal predictive training joins."""

from pathlib import Path

from .prefix_training import verify_target_tensor
from .predictive_state_data import training_views
from .predictive_state_targets import ROLES
from .short_goal_io import read_index
from .short_goal_plan import family_qualification
from .slot_query_preparation import preparation_phase
from .spatial_input_plan import bounded_input
from .spatial_state_preparation import progress
from .structured_eval.acceptance import validate
from .structured_eval.runtime import canonical, checked, reference, source_identity, write


GIB, MIB = 1024**3, 1024**2
CAPS = dict(read_bytes=16*GIB, asset_read_bytes=192*GIB, write_bytes=12*GIB,
    retained_bytes=8*GIB, files=262144, check_operations=8000000000,
    tokenizer_positions=100000000, solver_nodes=50000000)
POLICY = dict(attempts=12, per_attempt=CAPS, aggregate={key: 12*value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=3600)


def prepare(output, acceptance_ref, validation_ref):
    output = Path(output).resolve()
    with preparation_phase(output, "predictive_input_preparation", canonical(["data", acceptance_ref, validation_ref]), POLICY) as budget:
        source = source_identity()
        validate(checked(validation_ref, budget), source)
        acceptance = checked(acceptance_ref, budget)
        if (acceptance["schema"] != "block8_predictive_state_acceptance_v1"
                or acceptance["status"] != "accepted_for_implementation_and_bounded_qualification"
                or acceptance["arms"] != list(ROLES) or acceptance["fixed_optimizer_updates_per_arm"] != 1280):
            raise ValueError("the independently reviewed fixed predictive-state decision is required")
        previous = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        operation = bounded_input(acceptance["predecessor_operation_audit"], budget)
        if (audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]
                or operation["status"] != "passed" or operation["mode"] != "formal"
                or operation["outcome_audit"] != acceptance["predecessor_audit"]):
            raise ValueError("the closed R9 raw and repaired operational audits must certify the same result")
        for key in ("accepted_decision", "proposal", "results_review", "lead_reconciliation"):
            if reference(acceptance[key]["manifest"], budget) != acceptance[key]:
                raise ValueError("the reviewed scientific decision or its authenticated handoff changed")
        progress(output, "qualifying_unchanged_conversation_and_puzzle_roots", budget)
        records = read_index(previous["corpus"], budget=budget)["records"]
        families = read_index(previous["short_goal"]["families"], "families", budget)["records"]
        if len(records) != 4759:
            raise ValueError("the complete unchanged contextual corpus is required")
        budget.charge(solver_nodes=3000000, check_operations=100000000)
        family_proof = family_qualification(families, previous["eos_ids"])
        draws = bounded_input(previous["draws"], budget)
        joins = training_views(records, draws, previous["eos_ids"])
        expected = dict(views=4608, labels=33011, source=443101, terminals=1178, groups=544,
            distinct_views=4346, maximum_multiplicity=4,
            ordered_index_sha256="9a133588e5acb589a3981f4cf11c20c13e0da84070d638aa0db53ed392b137d9")
        if any(joins["census"][key] != value for key, value in expected.items()):
            raise ValueError("predictive supervision differs from the independently planned training-only census")
        known = {(entry["id"], entry["start"], len(entry["answer_ids"])) for entry in joins["entries"]}
        rows = {row["id"]: row for row in records}
        from .predictive_state_training import category
        from .predictive_state_targets import CATEGORIES

        gate_views = [*previous["short_goal"]["mixed_gate"], *previous["short_goal"]["stress_gate"],
                      *previous["short_goal"]["operation_gate"]["slotlate"]]
        if any(category(rows[draw["id"]], draw) in CATEGORIES
               and (draw["id"], draw["start"], draw["length"]) not in known for draw in gate_views):
            raise ValueError("a recovery witness needs a predictive view outside the frozen training cache")
        progress(output, "verifying_frozen_contextual_codec_targets", budget)
        targets_ref = previous["spatial_state"]["targets"]
        labels = bounded_input(targets_ref, budget)
        if (set(labels["targets"]) != set(rows) or set(labels["source_owners"]) != set(rows)
                or not labels["teacher_frozen"] or not labels["codec_frozen"]):
            raise ValueError("every unchanged row needs its complete frozen original teacher and codec owner")
        owners = {canonical(ref): ref for ref in labels["source_owners"].values()}
        if len(owners) > 32:
            raise ValueError("the frozen contextual target owner registry exceeds its bound")
        for ref in owners.values():
            bounded_input(ref, budget)
        target_bytes = 0
        for row in records:
            ref = labels["targets"][row["id"]]
            value = checked(ref, budget)
            size = Path(value["tensor"]["manifest"]).stat().st_size
            if not 0 < size <= MIB:
                raise ValueError("an original contextual target exceeds its bounded payload")
            budget.charge(asset_read_bytes=2*(size+1), read_bytes=16384, files=4, check_operations=1)
            verify_target_tensor(ref, row, previous, labels["source_owners"][row["id"]])
            target_bytes += size
            if target_bytes > 16*GIB:
                raise ValueError("the full contextual target reuse exceeds its registered asset bound")
        folder = output/"preparation-attempts"/budget.root.name/budget.path.stem
        index_ref = write(folder/"predictive-training-joins.json", dict(census=joins["census"],
            entries=joins["entries"], groups=joins["groups"], group_distinct_roots=joins["group_distinct_roots"],
            corpus=previous["corpus"], draws=previous["draws"], physical_slot_origin=0,
            teacher_prediction_index="prefix_length_minus_one_plus_label_index"), budget=budget)
        result = write(folder/"preparation.json", dict(schema="block8_predictive_state_preparation_v1",
            source=source, acceptance=acceptance_ref, validation=validation_ref,
            predecessor=acceptance["predecessor"], predecessor_audit=acceptance["predecessor_audit"],
            corpus=previous["corpus"], draws=previous["draws"], draw_audit=previous["draw_audit"],
            teacher_training_joins=index_ref, teacher_census=joins["census"],
            targets=targets_ref, reused_targets=4759, fresh_contextual_targets=0,
            actual_target_bytes=target_bytes, whole_family_qualification=family_proof,
            unchanged_split_registry=previous["short_goal"]["preparation"],
            all_recovery_views_covered=True, model_calls=0, optimizer_updates=0,
            teacher_codec_refit_updates=0, fixture=False), budget=budget)
        progress(output, "ready_for_frozen_teacher_construction", budget)
        budget.record["result"] = result
        budget.durable()
    return result
