"""Separate train-only preparation and an isolated fixed-dose state-fit entry point."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys

from .concentration_plan import owned
from .short_goal_io import read_index
from .spatial_input_plan import bounded_input
from .structured_eval.acceptance import validate
from .structured_eval.runtime import Phase, WorkLease, canonical, checked, read, reference, source_identity, write


SCHEMA = "block8_spatial_state_study_v1"
GIB, MIB = 1024**3, 1024**2
PREPARATION_CAPS = dict(read_bytes=16*GIB, asset_read_bytes=128*GIB, write_bytes=GIB,
    retained_bytes=256*MIB, files=262144, tokenizer_positions=100000000,
    solver_nodes=200000000, check_operations=500000000)
FIT_CAPS = dict(read_bytes=4*GIB, write_bytes=256*MIB, retained_bytes=64*MIB, files=65536,
    state_node_visits=64000000, state_transition_steps=128, state_address_steps=512,
    state_location_scores=450000000, state_scalar_operations=30000000000)


def progress(output, stage, budget):
    value = dict(schema="block8_spatial_state_preparation_progress_v1",stage=stage)
    write(output/"preparation-progress.json",value,budget=budget,immutable=False)
    print(json.dumps(value),flush=True)


def limits(caps, attempts=2):
    return dict(attempts=attempts, per_attempt=caps,
                aggregate={key:attempts*value for key,value in caps.items()},
                wall_seconds=3600, stall_seconds=3600)


def stage_fit(output, certificate_ref, source, forbidden_paths, budget, *, fixture=False):
    """Copy only the selected training certificate and exact qualified code leaves."""
    output = Path(output).resolve()
    owner,code = output/"state-fit",output/"state-fit-code"
    if (type(fixture) is not bool or not 1<=len(forbidden_paths)<=32
            or len(set(forbidden_paths))!=len(forbidden_paths)):
        raise ValueError("an explicit finite distinct forbidden-file registry is required")
    certificate = checked(certificate_ref,budget)
    target = write(owner/"training-state-certificate.json",certificate,budget=budget)
    if target["sha256"]!=certificate_ref["sha256"]:
        raise ValueError("the train-only mount must preserve the complete original certificate bytes")
    package = Path(__file__).resolve().parents[1]
    if source_identity()!=source:
        raise ValueError("the qualified fitting code changed before its train-only snapshot")
    for name,digest in source.items():
        payload = (package/name).read_bytes()
        budget.charge(read_bytes=len(payload),write_bytes=len(payload),retained_bytes=len(payload),files=2)
        if sha256(payload).hexdigest()!=digest:
            raise ValueError("a fitting code leaf changed during its fixed snapshot")
        destination = code/"ncm_lab"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and destination.read_bytes()!=payload:
            raise ValueError("the immutable fitting code leaf differs")
        if not destination.exists():
            destination.write_bytes(payload)
    for name in ("LICENSE","NOTICE"):
        path = package.parents[1]/name
        if path.exists():
            payload = path.read_bytes()
            budget.charge(read_bytes=len(payload),write_bytes=len(payload),retained_bytes=len(payload),files=2)
            destination = code/name
            if destination.exists() and destination.read_bytes()!=payload:
                raise ValueError("the fitting snapshot license or notice changed")
            if not destination.exists():
                destination.write_bytes(payload)
    registration = write(owner/"fit-registration.json",dict(schema="block8_spatial_state_fit_registration_v1",
        certificate=target,source=source,source_root=str(code),heldout_rosters_mounted=False,
        host_namespaces={name:os.readlink("/proc/self/ns/"+name) for name in ("mnt","pid","net")},
        forbidden_paths=forbidden_paths,fixture=fixture),budget=budget)
    return dict(registration=registration,certificate=target,source_root=str(code),output=str(owner))


def _prepare(output, acceptance_ref, validation_ref):
    output = Path(output).resolve()
    identity = canonical([SCHEMA, acceptance_ref, validation_ref])
    with Phase(output, "state_training_preparation", identity, limits(PREPARATION_CAPS)).open() as budget:
        attempt_output = output/"preparation-attempts"/budget.path.stem
        budget.record["interrupted_predecessors"] = [reference(path,budget) for path in sorted(budget.root.glob("attempt-*.json"))
            if path!=budget.path and read(path,budget)["status"]=="running"]
        source = source_identity()
        validation = checked(validation_ref, budget)
        validate(validation, source)
        acceptance = checked(acceptance_ref, budget)
        if (acceptance["schema"] != "block8_spatial_state_acceptance_v1"
                or acceptance["status"] != "accepted_for_implementation_and_bounded_qualification"
                or acceptance["fixed_optimizer_updates_per_arm"] != 1280
                or acceptance["arms"] != ["interpolation", "spatial"]):
            raise ValueError("the accepted fixed two-arm spatial-state decision is required")
        predecessor = bounded_input(acceptance["predecessor"], budget)
        audit = bounded_input(acceptance["predecessor_audit"], budget)
        if audit["status"] != "passed" or audit["plan"] != acceptance["predecessor"]:
            raise ValueError("the complete predecessor raw audit is required")
        from .structured_eval.profiles import RealTokenizer
        from .spatial_state_fit import training_cases
        from .prefix_training import verify_target_tensor

        progress(output,"loading_pinned_tokenizer",budget)
        tokenizer = RealTokenizer(dict(asset_root=predecessor["asset_root"], settings=predecessor["inputs"]["settings"]))
        if tokenizer.identity() != predecessor["tokenizer"]:
            raise ValueError("the pinned training and deployment tokenizer changed")
        records = read_index(predecessor["corpus"], budget=budget)["records"]
        draws_ref = predecessor["short_goal"]["draws"]["direct"]
        if draws_ref["sha256"] != "e6f43cc44bd0b82cc4ad380bdd5abc7d251c3d07b12606c3ae5df6dcfbfb53d0":
            raise ValueError("the exact predecessor F stream is required")
        draws = bounded_input(draws_ref, budget)
        progress(output,"certifying_selected_training_graphs",budget)
        certificate = training_cases(records, draws, tokenizer, WorkLease(budget))
        if (len(records), len(draws), certificate["selected_records"], certificate["location_labels"],
                certificate["census"]) != (4759, 1280, 2333, 12010,
                                          dict(maze=832, graph=58, inactive=1443)):
            raise ValueError("the complete selected train-only state census differs")
        certificate_ref = write(attempt_output / "training-state-certificate.json", certificate, budget=budget)
        previous_root = Path(acceptance["predecessor"]["manifest"]).parent
        target_publication = reference(previous_root / "results-targets.json", budget)
        previous = owned(acceptance["predecessor"], predecessor, "targets", target_publication, budget)
        if (previous["targets"].keys() != {row["id"] for row in records}
                or previous["source_owners"].keys() != previous["targets"].keys()
                or not previous["teacher_frozen"] or not previous["codec_frozen"]):
            raise ValueError("all 4759 unchanged contextual targets require their exact completed owners")
        owner_refs = {canonical(ref):ref for ref in previous["source_owners"].values()}
        if len(owner_refs) > 32:
            raise ValueError("the bounded contextual target-source registry changed")
        for ref in owner_refs.values():
            bounded_input(ref, budget)
        progress(output,"verifying_frozen_contextual_targets",budget)
        actual_bytes = 0
        for row in records:
            ref = previous["targets"][row["id"]]
            target = checked(ref, budget)
            size = Path(target["tensor"]["manifest"]).stat().st_size
            if not 0 < size <= MIB:
                raise ValueError("the contextual target exceeds its finite tensor-file bound")
            budget.charge(asset_read_bytes=2*(size+1), read_bytes=16384, files=4, check_operations=1)
            verify_target_tensor(ref, row, predecessor, previous["source_owners"][row["id"]])
            actual_bytes += size
        targets_ref = write(attempt_output / "verified-target-reuse.json", dict(previous,
            source_publication=target_publication, source_plan=acceptance["predecessor"],
            source_audit=acceptance["predecessor_audit"], fresh_targets=0, reused_targets=4759,
            teacher_calls=0, codec_calls=0, actual_target_bytes=actual_bytes,
            ownership_verification="All complete original row contracts and actual FP32 tensors."), budget=budget)
        forbidden = [str(previous_root),str(output/"accepted.json"),str(output/"plan.json"),
                     *[ref["manifest"] for ref in predecessor["short_goal"]["rosters"].values()]]
        isolated = stage_fit(attempt_output,certificate_ref,source,list(dict.fromkeys(forbidden)),budget)
        result = write(attempt_output / "state-preparation.json", dict(schema=SCHEMA, acceptance=acceptance_ref,
            validation=validation_ref, source=source, predecessor=acceptance["predecessor"],
            corpus=predecessor["corpus"], draws=draws_ref, tokenizer=predecessor["tokenizer"],
            training_certificate=certificate_ref, targets=targets_ref,
            isolated_fit=isolated,
            selected_records=2333, active_maze_records=832, active_directed_records=58,
            location_labels=12010, heldout_answers_used_for_state_fitting=0,
            teacher_calls=0, codec_calls=0, optimizer_updates=0, fixture=False), budget=budget)
        progress(output,"ready",budget)
        budget.record["result"] = result
        budget.durable()
    return result


def prepare(output, acceptance_ref, validation_ref):
    from .panel_evaluation import kernel_lock

    output = Path(output).resolve()
    with kernel_lock(output/"preparation-session.lock"):
        paths = sorted((output/"ledgers/state_training_preparation").glob("attempt-*.json"))
        if len(paths)>2:
            raise ValueError("the finite training-preparation attempt allowance is exceeded")
        complete = [(path,read(path)) for path in paths]
        complete = [(path,value) for path,value in complete if value["status"]=="completed"]
        if len(complete)>1:
            raise ValueError("training preparation requires one authoritative completed owner")
        if complete:
            path,owner = complete[0]
            result = owner["result"]
            prepared = checked(result)
            if (prepared["acceptance"]!=acceptance_ref or prepared["validation"]!=validation_ref
                    or prepared["source"]!=source_identity() or prepared["schema"]!=SCHEMA or prepared["fixture"] is not False
                    or owner["identity"]!=canonical([SCHEMA,acceptance_ref,validation_ref])
                    or Path(result["manifest"])!=output/"preparation-attempts"/path.stem/"state-preparation.json"):
                raise ValueError("completed preparation has different qualified inputs")
            return result
        return _prepare(output,acceptance_ref,validation_ref)


def closed_fit_proofs(output, budget=None):
    """Only a complete immutable phase owner can publish a fitting result."""
    output = Path(output).resolve()
    registration_ref = reference(output/"fit-registration.json",budget)
    registration = checked(registration_ref,budget)
    paths = sorted((output/"ledgers/state_fit").glob("attempt-*.json"))
    if len(paths)>3:
        raise ValueError("the complete fixed CPU fitting attempt allowance is exceeded")
    result = {}
    for path in paths:
        owner = read(path,budget)
        if owner["status"]!="completed":
            continue
        ref = owner["result"]
        expected = output/"fit-attempts"/path.stem/"proof.json"
        proof = checked(ref,budget)
        role = "replay" if proof["fresh_replay"] else "fit"
        if (Path(ref["manifest"])!=expected or expected!=expected.resolve()
                or owner["identity"]!=canonical(registration) or proof["registration"]!=registration_ref
                or proof["schema"]!="block8_spatial_state_fit_proof_v1" or type(proof["fresh_replay"]) is not bool
                or proof["fixture"] is not registration["fixture"]
                or proof["training_certificate"]!=registration["certificate"]
                or proof["source"]!=registration["source"] or role in result
                or owner["used"]["state_transition_steps"]!=128 or owner["used"]["state_address_steps"]!=512):
            raise ValueError("the exact unique completed fixed-dose CPU fit owner is required")
        result[role] = ref
    if "replay" in result and ("fit" not in result
            or checked(result["replay"],budget)["result"]["sha256"]!=checked(result["fit"],budget)["result"]["sha256"]):
        raise ValueError("the completed fresh replay must reproduce the original complete fixed fit")
    return result


def fit_worker(output, certificate_ref, *, replay=False):
    """This entry point receives a train-only certificate in a restricted mount."""
    from .spatial_state_fit import fit
    from .panel_evaluation import kernel_lock
    import numpy as np

    output = Path(output).resolve()
    registration = checked(reference(output / "fit-registration.json"))
    namespaces = {name:os.readlink("/proc/self/ns/"+name) for name in ("mnt", "pid", "net")}
    if (registration["certificate"] != certificate_ref or registration["source"] != source_identity()
            or registration["schema"] != "block8_spatial_state_fit_registration_v1"
            or registration["heldout_rosters_mounted"] is not False
            or any(namespaces[name] == registration["host_namespaces"][name] for name in namespaces)
            or not 1 <= len(registration["forbidden_paths"]) <= 32
            or any(Path(path).exists() for path in registration["forbidden_paths"])):
        raise ValueError("the isolated fitting source and train-only input binding changed")
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!=""
            or any(os.environ.get(name)!="1" for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"))):
        raise ValueError("the fixed CPU-only single-thread fitting environment is required")
    with kernel_lock(output/"fitting-session.lock"):
        completed = closed_fit_proofs(output)
        role = "replay" if replay else "fit"
        if role in completed:
            return completed[role]
        if replay and "fit" not in completed:
            raise ValueError("fresh replay requires the completed fixed original fit owner")
        interrupted = [reference(path) for path in sorted((output/"ledgers/state_fit").glob("attempt-*.json"))
                       if read(path)["status"]=="running"]
        with Phase(output, "state_fit", canonical(registration), limits(FIT_CAPS, 3)).open() as budget:
            budget.record["interrupted_predecessors"] = interrupted
            certificate = checked(certificate_ref, budget)
            result = fit(certificate, budget)
            folder = output/"fit-attempts"/budget.path.stem
            if replay:
                original = checked(checked(completed["fit"],budget)["result"],budget)
                if canonical(result) != canonical(original):
                    raise ValueError("fresh CPU state fitting did not reproduce every final value and diagnostic")
            result_ref = write(folder/"learned-state.json",result,budget=budget)
            proof = write(folder/"proof.json", dict(
                schema="block8_spatial_state_fit_proof_v1", result=result_ref,
                training_certificate=certificate_ref, registration=reference(output / "fit-registration.json", budget),
                source=source_identity(), fresh_replay=replay, fixed_initialization=True,
                transition_steps=128, address_steps=512, heldout_rosters_mounted=False,
                actual_namespaces=namespaces, forbidden_paths_absent=registration["forbidden_paths"],
                actual_resource_limits={name:list(resource.getrlimit(kind)) for name,kind in
                    (("address_space",resource.RLIMIT_AS),("cpu_seconds",resource.RLIMIT_CPU),("file_size",resource.RLIMIT_FSIZE))},
                runtime=dict(python=sys.version,numpy=np.__version__,thread_environment={name:os.environ.get(name) for name in
                    ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")),
                fixture=registration["fixture"],
                scientific_selection="One fixed learned state, shared by both text fits."), budget=budget)
            budget.record["result"] = proof
            budget.durable()
        return proof


def isolated_fit_command(output, source_root, certificate_ref, *, replay=False):
    """Mount the fit owner, code and interpreter dependencies at their bound paths."""
    output, source_root = Path(output).resolve(), Path(source_root).resolve()
    if output.is_relative_to(source_root) or source_root.is_relative_to(output):
        raise ValueError("the fit output and frozen source must be separate leaves")
    if Path(certificate_ref["manifest"]).parent != output:
        raise ValueError("only the owned train-only certificate can enter state fitting")
    executable = Path(sys.executable)
    environment = dict(CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(source_root),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    command = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--proc", "/proc",
               "--dev", "/dev", "--tmpfs", "/tmp"]
    for source, target, writable in ((executable.parent.parent, executable.parent.parent, False),
                                      (source_root, source_root, False), (output, output, True)):
        command.extend(["--bind" if writable else "--ro-bind", str(source), str(target)])
    for name, value in environment.items():
        command.extend(["--setenv", name, value])
    command.extend(["--chdir", str(output), str(executable), "-m", "ncm_lab.block8.spatial_state_preparation",
                    "--fit-worker", "--output", str(output), "--certificate", certificate_ref["manifest"], "--execute"])
    if replay:
        command.append("--replay")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--certificate", type=Path)
    parser.add_argument("--fit-worker", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        print("spatial-state preparation planned")
        return 0
    for kind,maximum in ((resource.RLIMIT_AS,16*GIB),(resource.RLIMIT_CPU,3300),
                         (resource.RLIMIT_FSIZE,256*MIB)):
        inherited = [value for value in resource.getrlimit(kind) if value!=resource.RLIM_INFINITY]
        effective = min([maximum,*inherited])
        resource.setrlimit(kind,(effective,effective))
    if args.fit_worker:
        if args.certificate is None:
            parser.error("the isolated fit requires its bound training certificate")
        result = fit_worker(args.output, reference(args.certificate), replay=args.replay)
    else:
        if args.acceptance is None or args.validation is None or args.replay:
            parser.error("preparation requires its accepted decision and same-source validation")
        result = prepare(args.output, reference(args.acceptance), reference(args.validation))
    print(result, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
