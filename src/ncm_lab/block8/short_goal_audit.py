"""CPU-only audit of closed source, owners, raw outcomes and report reductions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
from types import FunctionType

from .short_goal_audit_statistics import VerifiedBootstrap, operation_recount, require
from .short_goal_plan import ARMS, JOBS, PASS_COUNTS, SCOPES, limits
from .structured_eval.runtime import Phase, canonical, checked, raw, read, reference, write


MIB, GIB = 1024**2, 1024**3
CAPS = dict(read_bytes=16 * GIB, asset_read_bytes=96 * GIB, write_bytes=384 * MIB,
            retained_bytes=128 * MIB, files=262144, solver_nodes=80000000,
            bootstrap_draws=400000000, scalar_reductions=2000000000)
POLICY = dict(attempts=2, per_attempt=CAPS, aggregate={key: 2 * value for key, value in CAPS.items()},
              wall_seconds=3600, stall_seconds=14400)


def closure(root, budget=None, *, jobs=JOBS, max_services=4):
    from .short_goal_study import publication

    ref = reference(root / "plan.json", budget)
    plan, status = checked(ref, budget), read(root / "status.json", budget)
    require(status["plan"] == ref and status["status"] == "completed" and status["stage"] == "compare"
        and status["completed"][-1:] == ["compare"], "the complete guarded workflow must close before audit")
    completed = status["completed"]
    require(len(completed) == len(set(completed)) and completed == [job for job in jobs if job in completed],
            "the resumed controller has an invalid completed suffix")
    for job in jobs:
        require(publication(root, job, plan, budget) is not None, "a required owned publication is incomplete")
    services = sorted((root / "operations").glob("attempt-*"))
    require(1 <= len(services) <= max_services, "the finite service inventory differs")
    guard_ref = reference(services[-1] / "guard/completed.json", budget)
    guard = checked(guard_ref, budget)
    require(guard["status"] == "completed" and guard["reason"] == "worker_stopped"
        and guard["unit_status"]["MainPID"] == "0" and guard["unit_status"]["Result"] == "success"
        and guard["unit_status"]["ActiveState"] == "inactive", "the bound final guardian must close successfully")
    return ref, guard_ref


def helpers(plan, budget):
    predecessor_audit = checked(plan["short_goal"]["predecessor_audit"], budget)
    ref = predecessor_audit["driver"]
    payload = raw(ref["manifest"], limit=256 * 1024, budget=budget)
    from hashlib import sha256

    require(sha256(payload).hexdigest() == ref["sha256"], "the authoritative closed audit helper changed")
    spec = importlib.util.spec_from_file_location("closed_short_goal_audit_dependencies", ref["manifest"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous, path = module.helper()
    return previous, [ref, reference(path, budget)]


def owners(root, run, plan, source, *, jobs=JOBS, scopes=SCOPES, max_workers=80):
    from . import panel_evaluation as panels
    from .short_goal_study import publication

    resources, services, polls = set(), [], 0
    for number, path in enumerate(sorted((root / "operations").glob("attempt-*")), 1):
        resource_ref = reference(path / "resource.json", run)
        policy, launch = checked(resource_ref, run), read(path / "launch.json", run)
        admission, guard = read(path / "launch-reservation.json", run), read(path / "guard/completed.json", run)
        required = {"--property=" + value for value in ("MemoryHigh=36G", "MemoryMax=40G", "MemorySwapMax=0",
            "AppArmorProfile=chatgpt", "OOMPolicy=stop", "TimeoutStopSec=30",
            "BindsTo=" + launch["guardian"], "After=" + launch["guardian"])}
        require(policy["plan"] == launch["plan"] == admission["plan"] == run.plan_ref
            and policy["source_sha256"] == source and launch["resource"] == resource_ref
            and policy["cuda_ceiling_bytes"] == 56 * GIB and policy["cpu_cgroup_bytes"] == 40 * GIB
            and policy["worker_swap_bytes"] == 0 and admission["attempt"] == number
            and required <= set(admission["worker"])
            and policy["thresholds"] == dict(available_floor_bytes=12 * GIB, emergency_floor_bytes=8 * GIB,
                warning_floor_bytes=16 * GIB, consecutive_low_samples=2)
            and "--setenv=PYTHONPATH=" + str(root / "executors" / source) in admission["worker"],
            "a measured service changed its memory, guardian, source or ownership contract")
        guard_policy = read(path / "guard-policy.json", run)
        require(guard_policy["unit"] == guard["unit"] == launch["worker"]
            and guard_policy["resource"] == resource_ref and guard_policy["poll_seconds"] == 1
            and 0 < guard["polls"] <= 240000, "guardian binding or observation allowance differs")
        polls += guard["polls"]
        resources.add(canonical(resource_ref))
        services.append(dict(resource=resource_ref, launch=reference(path / "launch.json", run),
                             guard=reference(path / "guard/completed.json", run)))
    require(polls <= 600000, "enclosing guardian observations exceeded")
    stages, attempts = {}, {}
    budgets = [asdict(panels.phase_budget(plan, value)) for value in (False, True)]
    for job in jobs:
        result = publication(root, job, plan, run)
        require(result is not None, "the final stage owner is incomplete")
        stages[job] = result
        paths = sorted((root / "attempts" / job).glob("*"))
        require(1 <= len(paths) <= 2, "the stage retry allowance changed")
        completed = 0
        for path in paths:
            receipt_ref = reference(path / "receipt.json", run)
            value = checked(receipt_ref, run)
            completed += value["status"] == "completed"
            require(value["attempt"] == path.name and value["name"] == job and value["plan"] == run.plan_ref
                and value["receipt_reserved"] and value["write_reservations_retained"] and not value["cleanup_errors"]
                and value["charged_work"][0] == value["charged_work"][1]
                and not value["wall_policy"]["numeric_wall_limits_active"]
                and canonical(read(path / "resource-policy.json", run)) in resources
                and read(path / "resolved_config.json", run) == dict(plan=run.plan_ref, name=job,
                    executor_sha256=source, budgets=budgets), "worker receipt, resource or resolved identity differs")
            if value["status"] == "completed":
                require(result["attempt"] == path.name
                    and value["result"] == reference(root / ("results-" + job + ".json"), run)
                    and reference(path / "publication.json", run)["sha256"] == value["result"]["sha256"],
                    "the final publication differs from its successful owner")
            attempts[path.name] = dict(job=job, scope=scopes[job], receipt=receipt_ref,
                                      status=value["status"], work=value["charged_work"][0])
        require(completed == 1, "each stage needs exactly one completed owner")
    require(len(attempts) <= max_workers, "aggregate worker attempts exceeded")
    return stages, attempts, services


def counters(root, run, plan, attempts, *, cold_files=2048, cold_bytes=64*GIB, slot_geometry=False):
    by_owner, totals = defaultdict(Counter), {}
    for key, caps in plan["limits"]["extra"].items():
        path = root / "ledgers" / (key + ".json")
        if not path.exists():
            continue
        value = read(path, run)
        require(value["caps"] == caps and set(value["attempts"]) <= attempts.keys()
            and sum(value["attempts"].values()) == value["total"] <= caps["aggregate"]
            and all(type(n) is int and 0 <= n <= caps["per_attempt"] for n in value["attempts"].values()),
            "counter caps, charges or owner inventory differ")
        for owner, amount in value["attempts"].items():
            by_owner[owner][key] = amount
        totals[key] = value["total"]
    for owner, entry in attempts.items():
        own, work = by_owner[owner], entry["work"]
        require(own["charged_steps"] == work["steps"] and own["charged_source"] == work["source_tokens"]
            and own["charged_answer_canvas"] == work["answer_positions"] + work["canvas_positions"],
            "a receipt differs from its shared primary work counters")
        n = own["native_canvases"]
        expected_rows = 217*n
        if slot_geometry:
            require("slot_queries" in plan, "expanded row accounting requires its registered model extension")
            expected_rows = (217 if entry["job"].startswith("children_") and entry["job"].endswith("_folded") else 288)*n
            if entry["job"] == "calibrate":
                expected_rows = own["native_answer_row_layers"]
                require(217*n <= expected_rows <= 288*n and (expected_rows-217*n) % 71 == 0,
                        "mixed calibration row layers require complete folded or dense canvases")
        load_names = ("evaluation", "fitting", "target", "calibration", "export")
        if "predictive_state" in plan:
            load_names = (*load_names, "predictive_teacher")
        require(own["native_original_layers"] == 36 * n and own["native_answer_row_layers"] == expected_rows
            and own["native_compact_cells"] == 184 * n and own["native_hierarchy_updates"] == 32 * n
            and own["total_model_loads"] == sum(own[name + "_model_loads"] for name in load_names),
            "actual physical work or load census differs")
        cold = sorted((root / "attempts" / entry["job"] / owner).glob("cold-load-*.json"))
        require(len(cold) == own["cache_admission_calls"], "cold-load admission inventory differs")
        for path in cold:
            packet = read(path, run)
            require(not packet["file_contents_changed"] and len(packet["advised"]) <= cold_files
                and sum(item["bytes"] for item in packet["advised"]) <= cold_bytes
                and packet["elapsed_seconds"] <= 300, "read-only cold-load envelope differs")
            if entry["status"] == "completed":
                observed = packet["observations"][-1]
                require(packet["status"] == "passed" and min(observed["MemFree"], observed["cuda_free"]) >= 40 * GIB
                        and observed["MemAvailable"] >= 64 * GIB, "successful load lacks actual physical admission")
        if entry["scope"] == "causal" and entry["job"].startswith(("train_", "gate_", "restore_")):
            require(n == 0 and own["fit_native_calls"] == own["gate_native_calls"] == 0,
                    "independent causal training invoked a native canvas")
    for scope in ("all", *plan["scope_write_limits"]):
        chosen = [entry for entry in attempts.values() if scope == "all" or entry["scope"] == scope]
        expected = Counter()
        for entry in chosen:
            expected.update(entry["work"])
        paths = list((root / "ledgers" / scope).glob("panel-*.json"))
        require(len(paths) == 1 and read(paths[0], run)["charges"] == dict(expected), "aggregate phase work differs")
        writer = read(root / "ledgers" / (scope + "-writes.json"), run)
        cap = plan["limits"]["aggregate_writes"] if scope == "all" else plan["scope_write_limits"][scope]
        require(not writer["reservations"] and sum(writer["attempts"].values()) == writer["written_bytes"] <= cap,
                "write reservation closure or aggregate writes differ")
    return by_owner, totals


def physical_native(prompt, count):
    lengths = [prompt + 8 * index for index in range(count)]
    return dict(canvases=count, original_layers=36 * count, backward_original_layers=0,
        answer_row_layers=217 * count, backward_answer_row_layers=0, compact_cells=184 * count,
        hierarchy_updates=32 * count,
        dense_attention_cells=sum(36 * n * n + 434 * n + 1415 for n in lengths))


def raw_outcomes(root, run, plan, stages, old, tokenizer, attempts, *, pass_counts=PASS_COUNTS,
                 inputs=None, extra_replay_fields=(), physical=physical_native):
    from .ordinary_evaluation import collect
    from .short_goal_evaluation import evaluation_inputs

    inputs = evaluation_inputs if inputs is None else inputs

    original_replay, measurements, fresh = old.replay, {}, {}

    def replay(body, variant, branch, token):
        require(not branch and body["work"]["original_native"] == physical(
            len(variant["prompt_ids"]), len(body["views"])), "replay original-route observation differs")
        clean = dict(body, work={key: value for key, value in body["work"].items()
                                if key not in ("original_native",*extra_replay_fields)})
        return original_replay(clean, variant, branch, token)

    old.replay = replay
    try:
        for job, expected in pass_counts.items():
            profiles, cases = inputs(root, plan, job, run)
            result = stages[job]
            require(result["raw_passes"] == len(result["cases"]) == expected
                and result["arms"] == [profile["id"] for profile in profiles], "fresh complete matrix differs")
            values = collect(run.plan_ref, result["cases"], profiles, cases, run)
            measured, arithmetic = old.raw_matrix(plan, profiles, cases, list(values.values()), tokenizer)
            by_id = {case["id"]: case for case in cases}
            for key, body in measured.items():
                owner = body["execution_owner"]
                require(owner["stage"] == job and owner["plan"] == run.plan_ref
                    and owner["attempt"] in attempts and attempts[owner["attempt"]]["job"] == job
                    and owner["resource_receipt"] == reference(root / "attempts" / job / owner["attempt"] / "resource-policy.json", run),
                    "a case changed its actual stage, interrupted owner or resource provenance")
                if key[0].endswith("-native") and key[3] == "free":
                    variant = by_id[key[1]]["variants"][key[2]]
                    require(body["generation"]["original_native_work"] == physical(
                        len(variant["prompt_ids"]), body["work"]["backbone_calls"]), "free original-route observation differs")
            require(not fresh.keys() & measured.keys(), "fresh publications duplicate an actual profile question")
            fresh.update(measured)
            measurements[job] = arithmetic
    finally:
        old.replay = original_replay
    require(len(fresh) == sum(pass_counts.values()), "the complete registered fresh census differs")
    return fresh, measurements


def fitted_exports(root, run, plan, stages, old, source):
    parent = checked(plan["checkpoint"], run)
    parent_tree, _, _ = old.shard_layout(checked(parent["weights"], run), "native_inference_v1")
    layout = {key: (item["shape"], item["dtype"]) for key, item in parent_tree["model"].items()}
    require(len(layout) == 578 and sum(math.prod(shape) for shape, _ in layout.values()) == 8250600480,
            "the complete original 8B tensor layout differs")
    result = {}
    for arm in ARMS:
        fitted = stages["train_" + arm]
        export_ref = fitted["export"]
        expected = root / "attempts" / ("train_" + arm) / fitted["attempt"] / "exports/step-000001280/manifest.json"
        require(Path(export_ref["manifest"]) == expected == expected.resolve()
            and fitted["completed_steps"] == 1280 and fitted["selection"] == "fixed endpoint", "endpoint ownership or selection differs")
        export = checked(export_ref, run)
        meta = export["metadata"]
        require(meta["training_arm"] == arm and meta["initial"] == plan["checkpoint"]
            and meta["implementation_sha256"] == source and meta["interface_plan"] == run.plan_ref
            and meta["architecture"] == parent["metadata"]["architecture"]
            and meta["selected_step"] == export["selected_step"] == 1280
            and export["identity"] == canonical(meta) and not export["teacher_codec_or_verifier_required"],
            "the fitted export changed architecture, selection or scientific source")
        manifest = checked(export["weights"], run)
        tree, size, wire = old.shard_layout(manifest, "native_inference_v1")
        require(size == 16501200960 and tree["metadata"] == meta
            and {key: (item["shape"], item["dtype"]) for key, item in tree["model"].items()} == layout,
            "a full export adds, drops or changes a parameter")
        payloads = {Path(export["weights"]["manifest"]).parent / key: value for key, value in manifest["files"].items()}
        for key, digest in export["tokenizer_files"].items():
            path = expected.parent / "tokenizer" / key
            require(path == path.resolve() and Path(key).name == key, "an export tokenizer path is redirected")
            payloads[path] = dict(bytes=path.stat().st_size, sha256=digest)
        run.charge(asset_read_bytes=sum(value["bytes"] + 1 for value in payloads.values()), files=len(payloads))
        names = set(plan["inventory"]["causal_names" if arm == "causal" else "joint_names"])
        fingerprint, frozen = old.stream_weights(run, tree["model"], payloads, export["weights"], names)
        require(fingerprint == fitted["weights_sha256"], "the complete endpoint weight fingerprint differs")
        result[arm] = dict(export=export_ref, weights=export["weights"], fingerprint=fingerprint,
                           frozen_fingerprint=frozen, raw_bytes=size, wire_bytes=wire)
        warm, cold = stages["gate_" + arm], stages["restore_" + arm]
        require(cold["exact_continuation"] and warm["before"] == cold["before"]
            and warm["continuation"] == cold["continuation"] and cold["optimizer_parameters"] == len(names),
            "the full-size warm versus fresh restoration differs")
        for kind in ("gate", "train"):
            owner = stages[kind + "_" + arm]
            ref = owner["checkpoint" if kind == "gate" else "recovery"]
            saved = checked(ref, run)
            payload, raw_bytes, _ = old.shard_layout(saved, "native_recovery_v1")
            selected = payload["metadata"]
            require(selected["arm"] == arm and selected["plan"] == run.plan_ref
                and selected["draws"] == plan["short_goal"]["draws"][arm]
                and selected["corpus"] == plan["corpus"] and selected["gate"] == (kind == "gate")
                and selected["selected_state"]["frozen_fingerprint"] == frozen
                and selected["selected_state"]["base_fingerprint"] == plan["expected_initial_fingerprint"]
                and set(payload["model"]) == set(payload["optimizer"]["state"]) == names
                and plan["selected_recovery_bytes_by_arm"][arm] <= raw_bytes <= plan["selected_recovery_bytes_by_arm"][arm] + 128 * MIB,
                "the selected recovery changed its role, corpus, frozen subset or byte inventory")
            from .interface_retention import verify_retirement

            verify_retirement(root, run, stages, kind, arm)
        sharing = checked(stages["share_" + arm]["sharing"], run)
        require(sharing["byte_equality_verified"] and sharing["manifests_unchanged"]
            and all(Path(link["source"]).samefile(link["target"]) for link in sharing["links"]),
            "a closed export sharing proof or its current inode identities differ")
    return result


def training_recount(root, run, plan, stages, *, arms=ARMS, trace_key="short_goal_training",
                     learning_rates=(2e-6,2e-5), expected_exposure=(65468,2752), max_trace_bytes=16*MIB):
    from .short_goal_io import read_index
    from ncm_lab.stage3.schedule import Schedule

    rows = {row["id"]: row for row in read_index(plan["corpus"], budget=run)["records"]}
    results = {}
    for arm in arms:
        draws = checked(plan["short_goal"]["draws"][arm], run)
        metrics, executed_work = {}, Counter()
        for path in sorted((root / "attempts" / ("train_" + arm)).glob("*/metrics.jsonl")):
            for line in raw(path, limit=max_trace_bytes, budget=run).splitlines():
                value = json.loads(line)
                step, observed = value["step"], value[trace_key]
                require(type(step) is int and 1 <= step <= 1280, "an unregistered fitting step was recorded")
                if step in metrics:
                    require({k: v for k, v in value.items() if k != "progress"}
                        == {k: v for k, v in metrics[step].items() if k != "progress"}, "replayed scientific update differs")
                metrics[step] = value
                batch = draws[step - 1]
                native = arm != "causal"
                require(value["scheduler"] == Schedule(1280, 20).state(list(learning_rates), step)
                    and value["commit_tokens"] == (8 if native else 1) and len(observed["views"]) == len(batch) == 8
                    and observed["original_layer_execution"] == dict(forward=[16 if native else 8] * 36,
                        backward=[16 if native else 8] * 36), "schedule, commitment or all-layer execution differs")
                losses, norms = value["losses"], value["gradient_norm_by_group"]
                expected_loss = (losses["text_ce"] + .1 * losses["latent_loss"] + .1 * losses["ar_ce"]
                                 if native else losses["causal_ce"])
                predictive = "predictive_state" in plan
                if predictive:
                    expected_loss += losses["predictive_applied_loss"]
                require(math.isclose(losses["objective"], expected_loss, rel_tol=2e-6, abs_tol=2e-6)
                    and all(math.isfinite(number) and number >= (-2e-6 if predictive and key.startswith("predictive_") else 0)
                            for key, number in losses.items())
                    and all(math.isfinite(number) and number >= 0 for number in norms.values())
                    and math.isclose(math.hypot(*norms.values()), value["gradient_norm"], rel_tol=1e-9, abs_tol=1e-10),
                    "objective or gradient-group arithmetic differs")
                source = labels_count = 0
                auxiliary = 0.
                for draw, view in zip(batch, observed["views"], strict=True):
                    row = rows[draw["id"]]
                    labels = row["answer_ids"][draw["start"]:draw["start"] + draw["length"]]
                    require(view["id"] == draw["id"] and view["root"] == row["group_id"]
                        and view["family"] == row["family"] and view["operation"] == draw.get("operation")
                        and view["start"] == draw["start"] and view["true_parent_length"] == len(row["answer_ids"])
                        and view["valid_positions"] == len(labels) == len(view["predictions"]) == len(view["ce_by_slot"])
                        and view["correct"] == [a == b for a, b in zip(view["predictions"], labels, strict=True)]
                        and view["terminal"] == (labels[-1] in plan["eos_ids"]), "actual contextual view or true terminal support differs")
                    prompt = len(row["prompt_ids"]) + draw["start"]
                    source += prompt + len(labels) - 1 + (prompt + 8 if native else 0)
                    labels_count += len(labels)
                    if predictive:
                        from .predictive_state_targets import CATEGORIES
                        from .predictive_state_training import category

                        if category(row, draw) in CATEGORIES:
                            recorded = view["predictive_state"]
                            target = "contextual" if arm == "trajctx" else "average"
                            require(recorded["category"] == category(row, draw) and recorded["role"] == arm
                                and recorded["supported"] == len(labels)
                                and all(len(recorded[key]) == len(labels) and all(
                                    math.isfinite(value) and -2e-6 <= value <= 2.000002 for value in recorded[key])
                                    for key in ("contextual", "average")),
                                "a predictive objective changed its true supported view or assigned target")
                            auxiliary += math.fsum(recorded[target])
                        else:
                            require("predictive_state" not in view,
                                    "an ineligible puzzle view received predictive supervision")
                if predictive:
                    require(math.isclose(losses["predictive_applied_loss"], auxiliary/labels_count,
                        rel_tol=2e-6, abs_tol=2e-6), "the predictive objective changed its all-label update denominator")
                executed_work.update(steps=24 if native else 16, source_tokens=source,
                    answer_positions=labels_count * (2 if native else 1), canvas_positions=64 if native else 0)
        require(set(metrics) == set(range(1, 1281)), "all 1280 completed fitting steps are required")
        labels_count = terminals = 0
        pools = Counter()
        for step in range(1, 1281):
            for draw in draws[step - 1]:
                labels = rows[draw["id"]]["answer_ids"][draw["start"]:draw["start"] + draw["length"]]
                labels_count += len(labels)
                terminals += labels[-1] in plan["eos_ids"]
                pools[draw["pool"]] += 1
            require(metrics[step]["supervised_positions"] == labels_count
                and metrics[step]["terminal_anchors"] == terminals, "cumulative fitting exposure differs")
        require((labels_count, terminals) == expected_exposure
            and stages["train_" + arm]["exposures"] == dict(step=1280, views=dict(pools),
                supervised_positions=labels_count, terminal_anchors=terminals,
                scheduler=Schedule(1280, 20).state(list(learning_rates), 1280)), "the fixed endpoint state differs from its full draw stream")
        results[arm] = dict(steps=1280, views=sum(pools.values()), labels=labels_count, terminals=terminals,
                           executed_work=dict(executed_work), trace_sha256=canonical(metrics))
    return results


def verify(output):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "explicit CPU-only audit execution is required")
    root = Path(output).resolve()
    plan_ref, guard = closure(root)
    identity = canonical([plan_ref, guard, POLICY])
    resource.setrlimit(resource.RLIMIT_AS, (16 * GIB,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (3550, 3570))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * MIB,) * 2)

    def deadline(*_):
        raise TimeoutError("the bounded raw-audit duration is exhausted")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(3600)
    with Phase(root, "evaluation_audit", identity, POLICY).open() as meter:
        import torch
        from .short_goal_comparison import comparison
        from .short_goal_evaluation import assemble
        from .short_goal_targets import merge
        from .structured_eval.acceptance import validate
        from .structured_eval.profiles import RealTokenizer
        from .structured_eval.runtime import source_identity
        from ncm_lab.runtime.io import implementation_hash

        torch.set_num_threads(1)
        plan = checked(plan_ref, meter)
        binding_ref = reference(root / "audit-binding.json", meter)
        binding = checked(binding_ref, meter)
        source = implementation_hash()
        require(plan["limits"] == limits() and binding["plan"] == plan_ref and binding["source_sha256"] == source,
                "the audit, scientific source or complete registration differs")
        for ref in binding["dependencies"]:
            require(reference(ref["manifest"], meter) == ref, "a preregistered audit dependency changed")
        validate(checked(binding["software_acceptance"], meter), source_identity())
        old, dependency_refs = helpers(plan, meter)
        require(all(ref in binding["dependencies"] for ref in dependency_refs), "the exact closed helper dependencies were not frozen")
        old.ROOT, old.CAPS = root, CAPS
        run = old.Audit(meter, plan_ref)
        run.bootstrap_seed = 20261228
        run.resampling = VerifiedBootstrap(run)
        run.paired_statistics = lambda left, right, metadata, **options: run.resampling.paired(
            left, right, metadata, **dict(options, seed=run.bootstrap_seed, resamples=5000))
        stages, attempts, services = owners(root, run, plan, source)
        run.id = stages["compare"]["attempt"]
        counter_owners, consumed = counters(root, run, plan, attempts)
        exports = fitted_exports(root, run, plan, stages, old, source)
        training = training_recount(root, run, plan, stages)
        for arm, value in training.items():
            actual = Counter()
            for entry in attempts.values():
                if entry["job"] == "train_" + arm:
                    actual.update(entry["work"])
            residual = {key: actual[key] - value["executed_work"][key] for key in actual}
            ceilings = dict(steps=16 if arm == "causal" else 24, source_tokens=40000,
                            answer_positions=64 if arm == "causal" else 128,
                            canvas_positions=0 if arm == "causal" else 64)
            require(all(0 <= number <= ceilings[key] for key, number in residual.items()),
                    "charged work exceeds the retained traces and one interrupted update")
            value["interrupted_update_residual"] = residual
        targets = merge(run, plan)
        require(targets == {key: value for key, value in stages["targets"].items() if key != "attempt"},
                "the complete contextual frozen target map does not reproduce")
        calibration = stages["calibrate"]
        require(calibration["status"] == "passed" and calibration["actual_views"] == 32
            and calibration["objectives"] == 2 and calibration["instrumented_comparisons"] == 8
            and calibration["optimizer_updates"] == 0
            and calibration["initial_fingerprint"] == calibration["final_fingerprint"] == plan["expected_initial_fingerprint"],
            "full-size zero-update qualification differs")
        run.charge(asset_read_bytes=128 * MIB, files=128)
        tokenizer = RealTokenizer(dict(asset_root=plan["asset_root"], settings=plan["inputs"]["settings"]))
        require(tokenizer.identity() == plan["tokenizer"], "the pinned tokenizer identity differs")
        tokenizer.vocab = len(tokenizer.inner)
        tokenizer.blocked = set(tokenizer.inner.all_special_ids) - set(tokenizer.eos_ids)
        fresh, raw_measurements = raw_outcomes(root, run, plan, stages, old, tokenizer, attempts)
        context = assemble(run, plan, run)

        def readonly_save(path, value, replace=False):
            require(Path(path).exists() and checked(reference(path, run), run) == value,
                    "read-only report regeneration differs from an authoritative artifact")

        run.save = readonly_save
        recount = FunctionType(comparison.__code__, dict(comparison.__globals__, assemble=lambda *_: context),
                               comparison.__name__)
        regenerated = recount(run, plan, run)
        require(regenerated == {key: value for key, value in stages["compare"].items() if key != "attempt"},
                "the complete comparison publication differs from raw regeneration")
        report = checked(stages["compare"]["report"], run)
        operation_checks = {}
        for name in ("direct", "short_goal", "causal", "spatial_input", "original"):
            for mode in (("causal",) if name == "original" else ("native", "causal")):
                profile = name + "-" + mode
                saved = read_result(report["summaries"]["operations/" + profile], run)
                operation_checks[profile] = operation_recount(context.rows[profile], context.operation, saved, plan["eos_ids"])
        require(report["base_qwen"]["reused_passes"] == 1194 and report["base_qwen"]["fresh_passes"] == 448
            and report["new_passes"] == len(fresh) == 16570 and report["raw_passes"] == 48334
            and not report["architecture_attribution"] and not report["independent_confirmation"]
            and not report["decisions"]["scaling_authorized"] and not torch.cuda.is_initialized()
            and closure(root, run) == (plan_ref, guard), "closure, base control, scope or scaling status differs")
        result = write(root / "evaluation-audit.json", dict(status="passed", plan=plan_ref, report=stages["compare"]["report"],
            guard=guard, binding=binding_ref, source_sha256=source, helper_dependencies=dependency_refs,
            owners=attempts, services=services, counter_owners={key: dict(value) for key, value in counter_owners.items()},
            counters=consumed, exports=exports, training=training, fresh_measurements=raw_measurements,
            independent_operation_recounts=operation_checks, base_qwen=report["base_qwen"],
            new_passes=16570, model_calls=0, generated_code_executions=0,
            independent_confirmation=False, actual=dict(meter.used)), budget=run)
        meter.record["result"] = result
        meter.durable()
        return result


def read_result(ref, budget, *, depth=0):
    if depth > 16:
        raise ValueError("result-part recursion exceeds its finite limit")
    value = checked(ref, budget)
    if not isinstance(value, dict) or value.get("schema") != "block8_result_parts_v1":
        return value
    parts = [read_result(part, budget, depth=depth + 1) for part in value["parts"]]
    kind = value["kind"]
    if kind == "mapping_value":
        result = {value["key"]: parts[0]}
    elif kind == "list_value":
        result = [parts[0]]
    elif kind == "mapping":
        result = {}
        for part in parts:
            require(not result.keys() & part.keys(), "a result-part index duplicates a mapping key")
            result.update(part)
    elif kind == "list":
        result = [item for part in parts for item in part]
    else:
        raise ValueError("unknown result-part kind")
    require(len(result) == value["entries"] and canonical(result) == value["content_sha256"],
            "a complete result-part index changed its ordered content")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.output) if args.execute else dict(status="planned", model_work=False, policy=POLICY)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
