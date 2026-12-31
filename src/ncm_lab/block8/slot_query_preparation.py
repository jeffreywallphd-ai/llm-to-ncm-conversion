"""CPU-only reuse qualification and immutable EOS-inclusive practice views."""

from contextlib import contextmanager
from pathlib import Path

from .prefix_training import verify_target_tensor
from .short_goal_io import read_index
from .short_goal_plan import family_qualification
from .slot_query_data import build
from .spatial_input_plan import bounded_input
from .spatial_state_preparation import progress
from .structured_eval.acceptance import validate
from .structured_eval.runtime import BudgetStop, Phase, canonical, checked, read, reference, source_identity, write


GIB, MIB = 1024**3, 1024**2
CAPS = dict(read_bytes=16*GIB, asset_read_bytes=128*GIB, write_bytes=GIB, retained_bytes=256*MIB,
            files=262144, solver_nodes=3000000, check_operations=500000000)


@contextmanager
def preparation_phase(output, kind, identity, policy):
    """Keep one finite preparation allowance across qualified source repairs."""
    from .panel_evaluation import kernel_lock

    output = Path(output)
    with kernel_lock(output/(kind+"-budget.lock")):
        directories = [output/"ledgers"/kind, *sorted((output/"ledgers").glob(kind+"_r*"))]
        paths = sorted(path for directory in directories for path in directory.glob("attempt-*.json"))
        if len(paths) >= policy["attempts"]:
            raise BudgetStop("the enclosing preparation attempt allowance is exhausted")
        refs = [reference(path) for path in paths]
        previous = [read(path) for path in paths]
        keys = set(policy["per_attempt"])
        if any(value["status"] not in ("completed", "failed") or set(value["used"]) != keys
               or any(type(amount) is not int or amount < 0 for amount in value["used"].values())
               for value in previous):
            raise ValueError("all prior preparation owners require closed complete work receipts")
        used = {key: sum(value["used"][key] for value in previous) for key in keys}
        remaining = {key: value-used[key] for key, value in policy["aggregate"].items()}
        if any(value <= 0 for value in remaining.values()):
            raise BudgetStop("the enclosing preparation work allowance is exhausted")
        limits = dict(policy, attempts=policy["attempts"]-len(previous), aggregate=remaining,
            per_attempt={key: min(value, remaining[key]) for key, value in policy["per_attempt"].items()})
        name = kind+"_r"+str(len(previous)+1)+"_"+identity[:12]
        with Phase(output, name, identity, limits).open() as budget:
            budget.charge(read_bytes=sum(path.stat().st_size for path in paths), files=len(paths))
            budget.record.update(enclosing_limits=policy, enclosing_prior_attempts=len(previous),
                                 enclosing_prior_used=used, prior_preparation_receipts=refs)
            budget.durable()
            yield budget


def prepare(output, acceptance_ref, validation_ref):
    output = Path(output).resolve()
    policy = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2*value for key, value in CAPS.items()},
                  wall_seconds=3600, stall_seconds=3600)
    with preparation_phase(output, "slot_training_preparation", canonical([acceptance_ref, validation_ref]), policy) as budget:
        source = source_identity()
        validate(checked(validation_ref, budget), source)
        acceptance = checked(acceptance_ref, budget)
        if (acceptance["schema"] != "block8_slot_query_acceptance_v1"
                or acceptance["status"] != "accepted_for_implementation_and_bounded_qualification"
                or acceptance["arms"] != ["slotlate", "slotearly"]
                or acceptance["fixed_optimizer_updates_per_arm"] != 1280):
            raise ValueError("the accepted fixed early-versus-late slot decision is required")
        previous = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        if audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]:
            raise ValueError("the closed independently audited spatial parent is required")
        progress(output, "verifying_unchanged_corpus_and_families", budget)
        records = read_index(previous["corpus"], budget=budget)["records"]
        families = read_index(previous["short_goal"]["families"], "families", budget)["records"]
        budget.charge(solver_nodes=3000000, check_operations=100000000)
        family_proof = family_qualification(families, previous["eos_ids"])
        prior = bounded_input(previous["spatial_state"]["predecessor"], budget)
        original_ref = prior["short_goal"]["draws"]["short_goal"]
        original = bounded_input(original_ref, budget)
        state_preparation = bounded_input(previous["spatial_state"]["preparation"], budget)
        certificate = bounded_input(state_preparation["training_certificate"], budget)
        expected = bounded_input(acceptance["planner_verification"], budget)["authenticated_census"]
        draws, draw_audit, measured = build(records, original, certificate, previous["eos_ids"], expected)
        folder = output/"preparation-attempts"/budget.root.name/budget.path.stem
        draws_ref = write(folder/"draws.json", draws, budget=budget)
        if bounded_input(draws_ref, budget) != draws:
            raise ValueError("the complete immutable ordered practice views changed on disk")
        progress(output, "verifying_all_frozen_contextual_targets", budget)
        labels = bounded_input(previous["spatial_state"]["targets"], budget)
        if (set(labels["targets"]) != {row["id"] for row in records}
                or set(labels["source_owners"]) != set(labels["targets"])
                or not labels["teacher_frozen"] or not labels["codec_frozen"]):
            raise ValueError("all complete cached rows require their frozen original teacher and codec owners")
        owners = {canonical(ref): ref for ref in labels["source_owners"].values()}
        if len(owners) > 32:
            raise ValueError("the contextual target-owner registry exceeds its finite bound")
        for ref in owners.values():
            bounded_input(ref, budget)
        target_bytes = 0
        for row in records:
            ref = labels["targets"][row["id"]]
            target = checked(ref, budget)
            size = Path(target["tensor"]["manifest"]).stat().st_size
            if not 0 < size <= MIB:
                raise ValueError("a contextual target exceeds its finite tensor-file bound")
            budget.charge(asset_read_bytes=2*(size+1), read_bytes=16384, files=4, check_operations=1)
            verify_target_tensor(ref, row, previous, labels["source_owners"][row["id"]])
            target_bytes += size
            if target_bytes > 16*GIB:
                raise ValueError("the complete contextual target inventory exceeds its declared bound")
        targets_ref = write(folder/"verified-target-reuse.json", dict(labels,
            source_publication=previous["spatial_state"]["targets"], source_plan=acceptance["predecessor"],
            source_audit=acceptance["predecessor_audit"], reused_targets=4759, fresh_targets=0,
            teacher_calls=0, codec_calls=0, actual_target_bytes=target_bytes), budget=budget)
        result = write(folder/"preparation.json", dict(schema="block8_slot_query_preparation_v1",
            acceptance=acceptance_ref, validation=validation_ref, source=source,
            predecessor=acceptance["predecessor"], predecessor_audit=acceptance["predecessor_audit"],
            corpus=previous["corpus"], source_draws=original_ref, draws=draws_ref,
            training_certificate=state_preparation["training_certificate"], family_qualification=family_proof,
            targets=targets_ref, draw_audit=draw_audit, census=measured,
            unchanged_split_registry=previous["short_goal"]["preparation"],
            selected_rows_preserve_whole_training_owners=True, reused_targets=4759, fresh_targets=0,
            model_calls=0, teacher_calls=0, codec_calls=0, state_fit_updates=0, optimizer_updates=0, fixture=False), budget=budget)
        progress(output, "ready", budget)
        budget.record["result"] = result
        budget.durable()
    return result
