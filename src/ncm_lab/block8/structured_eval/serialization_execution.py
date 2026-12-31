"""Run and resume the frozen answer serialization assay."""

import os
from pathlib import Path

from .execution import validate_acceptance, validate_generation
from .profiles import RealBackend
from .runtime import InferenceLease, Phase, canonical, checked, read, reference, source_identity, write
from .serialization_data import score_output
from .serialization_plan import GIB, SCHEMA
from .serialization_results import summarize


def gold_prefix(backend, variant, cap, context_limit):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from ncm_lab.block8.commitment_inference import backbone_calls, require_frozen
    from ncm_lab.block8.mechanism import parameter_stamp
    from ncm_lab.block8.opd_training import physical_updates
    from ncm_lab.block8.transfer_evaluation import logits_measure
    from ncm_lab.block8.relation_work import observed as relation_observed
    from ncm_lab.block8.prefix_work import evaluation_observed as prefix_observed
    from ncm_lab.block8.separation_work import evaluation_observed as separation_observed
    from ncm_lab.block8.short_goal_work import evaluation_observed as original_observed

    torch, model = backend.torch, backend.model
    prompt, answer = variant["prompt_ids"], variant["answer_ids"]
    if not 0 < len(answer) <= cap or len(prompt)+cap > context_limit:
        raise ValueError("gold-prefix case exceeds its frozen budget")
    stamp, views, positions = parameter_stamp(model), [], 0
    lease = InferenceLease(backend.budget, len(prompt), cap, 8)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), original_observed(backend) as original_work, separation_observed(backend) as separation_work, prefix_observed(backend) as prefix_work, relation_observed(
            backend, prompt, (len(answer) + 7) // 8) as operation_work:
        require_frozen(model)
        for start in range(0, len(answer), 8):
            prefix = torch.tensor([prompt+answer[:start]], device=next(model.parameters()).device)
            lease.charge(source=prefix.shape[1]+8, answer=8, canvas=8, steps=1)
            with physical_updates(model), backbone_calls(model) as observed:
                output = model(prefix, torch.ones_like(prefix, dtype=torch.bool))
            if (output.answer_states.shape[:2] != (1, 8) or len(output.trace) != 36
                    or observed["calls"] != 1):
                raise ValueError("one full original traversal and eight slots required")
            logits = model.backbone.lm_head(output.answer_states)[0]
            measured = logits_measure(logits, answer[start:start+8], backend.blocked)
            views.append(dict(start=start, **measured))
            positions += observed["first_layer_query_positions"]
    if parameter_stamp(model) != stamp:
        raise ValueError("correct-prefix diagnostic changed frozen weights")
    work = dict(backbone_calls=len(views), source_positions=positions, hierarchy_updates=32*len(views))
    if getattr(model, "relations", None) is not None:
        work["relations"] = dict(operation_work)
    if getattr(model, "prefix_scan", None) is not None:
        work["prefix_scan"] = dict(prefix_work)
    if getattr(model, "answer_separation", None) is not None:
        work["answer_separation"] = dict(separation_work)
    if original_work is not None:
        work["original_native"] = dict(original_work["actual"])
        if "spatial_state" in original_work:
            work["spatial_state"] = original_work["spatial_state"]
        if "slot_queries" in original_work:
            work["slot_queries"] = original_work["slot_queries"]
    return dict(views=views, work=work)


def free_generation(backend, plan, profile, case, encoding, variant, budget):
    from ncm_lab.block8.curriculum_training import score_answer

    generation = backend.generate(variant["prompt_ids"], case["cap"])
    eos = validate_generation(generation, profile, plan, case["cap"], False)
    text = backend.decode(generation["token_ids"])
    if case["suite"] == "sequence":
        from ncm_lab.block8.prefix_scoring import score

        result = score(case["row"], text, generation["token_ids"], eos, plan["tokenizer"]["eos_ids"])
    elif case["suite"] == "language":
        scored = score_answer(text, case["row"], plan["sandbox"],
                              lambda *, steps: budget.charge(sandbox_calls=steps))
        result = dict(complete=scored["task_correct"] and eos, genuine_eos=eos, **scored)
    else:
        result = score_output(case["row"], text, eos, encoding)
    return dict(text=text, generation=generation, score=result,
                work=dict(backbone_calls=generation["backbone_calls"],
                          source_positions=generation["actual_first_layer_query_positions"],
                          hierarchy_updates=generation["hierarchy_updates"]))


def case_tasks(plan_ref, profile, roster, output, budget):
    jobs = []
    for case in roster["cases"]:
        for encoding, variant in case["variants"].items():
            for kind in ("free", "gold_prefix") if profile["mode"] == "native" else ("free",):
                key = canonical([case["id"], case["root_id"], encoding, kind])
                path = output / "cases" / profile["id"] / (key+".json")
                contract = canonical([plan_ref, profile["id"], key, canonical(case)])
                identity = dict(profile=profile["id"], weights_sha256=profile["fingerprint"],
                                record_id=case["id"], root_id=case["root_id"], suite=case["suite"],
                                role=case["role"], difficulty=case["difficulty"], encoding=encoding, kind=kind)
                if any(key in profile for key in ("relation_module","prefix_scan","answer_separation","spatial_state",
                                                  "slot_queries")):
                    identity["inference_extension"] = profile["inference_extension"]
                cached = None
                if path.exists():
                    value = read(path, budget)
                    cached = value["body"]
                    if (value["contract"] != contract or value["sha256"] != canonical(cached)
                            or any(cached.get(k) != v for k, v in identity.items())):
                        raise ValueError("committed assay case digest or scientific identity differs")
                jobs.append((case, variant, path, contract, identity, cached))
    return jobs


def run_profiles(plan_ref, plan, roster, output, budget):
    results, refs, backends = [], [], None
    total, since_progress = plan["upper_bound"]["cases"], 0
    execution_owner = None
    if "short_goal" in plan:
        execution_owner = dict(stage=budget.run.name, attempt=budget.run.id, plan=budget.run.plan_ref,
            resource_receipt=reference(budget.run.path / "resource-policy.json", budget))
    try:
        for profile in plan["profiles"]:
            jobs = case_tasks(plan_ref, profile, roster, output, budget)
            pending = any(cached is None for _, _, _, _, _, cached in jobs)
            if pending:
                if backends is None or backends.profile["kind"] != profile["kind"]:
                    if backends is not None:
                        backends.close()
                        backends = None
                    budget.charge(model_loads=1)
                    backends = RealBackend(profile, plan, budget)
                    write(output / "initializations" / f"{budget.path.stem}-{profile['kind']}.json",
                          dict(profile=profile["id"], weights_sha256=backends.fingerprint,
                               elapsed_seconds=backends.load_seconds), budget=budget)
                else:
                    if backends.profile["export"] != profile["export"] or backends.fingerprint != profile["fingerprint"]:
                        raise ValueError("shared native/causal backend checkpoint differs")
                    backends.profile = profile
            for case, variant, path, contract, identity, cached in jobs:
                if cached is None:
                    budget.charge(cases=1)
                    context = case.get("context", plan["language_context_tokens"]
                                       if case["suite"] == "language" else plan["max_context_tokens"])
                    backends.plan = dict(plan, max_context_tokens=context)
                    if identity["kind"] == "free":
                        value = free_generation(backends, backends.plan, profile, case, identity["encoding"], variant, budget)
                    else:
                        value = gold_prefix(backends, variant, case["cap"], context)
                    cached = dict(identity, **value)
                    if execution_owner is not None:
                        cached["execution_owner"] = execution_owner
                    ref = write(path, dict(contract=contract, body=cached, sha256=canonical(cached)), budget=budget)
                    budget.durable()
                    since_progress += 1
                else:
                    ref = reference(path, budget)
                refs.append(ref)
                results.append(cached)
                if since_progress == 50 or len(results) == total:
                    progress(output, profile["id"], len(results), total, budget)
                    since_progress = 0
    finally:
        if backends is not None:
            backends.close()
    if len(results) != total:
        raise ValueError("incomplete assay outcome matrix")
    return results, refs


def progress(output, profile, completed, total, budget):
    event = dict(status="running", profile=profile, completed=completed, total=total,
                 attempt=budget.path.stem)
    write(output / "status.json", event, immutable=False, budget=budget)
    print(event, flush=True)


def execute(plan_ref, output, acceptance_ref, resource_policy):
    plan = checked(plan_ref)
    if (plan["schema"] != SCHEMA or plan["fixture"] is not False or plan["source"] != source_identity()
            or plan["identity"] != canonical({k: v for k, v in plan.items() if k != "identity"})):
        raise ValueError("exact admitted assay source and plan are required")
    validate_acceptance(acceptance_ref, plan["source"])
    output = Path(output).resolve()
    if Path(plan_ref["manifest"]).parent != output:
        raise ValueError("assay execution must use its original owned plan directory")
    completed = output / "completed.json"
    if completed.exists():
        result = read(completed)
        if result["plan"] != plan_ref or checked(result["owner"])["status"] != "completed":
            raise ValueError("completed assay has no matching owner")
        checked(result["report"])
        return result
    os.environ["NCM_REPO_ROOT"] = plan["asset_root"]
    phase = Phase(output, "assay", plan["identity"], plan["limits"])
    with phase.open() as budget:
        if reference(plan["decision"]["manifest"], budget) != plan["decision"]:
            raise ValueError("accepted Experimental Decision Record changed")
        roster = checked(plan["roster"], budget)
        budget.record["resource_policy"] = resource_policy
        budget.persist()
        validate_resource_policy(resource_policy, plan_ref)
        progress(output, plan["profiles"][0]["id"], 0, plan["upper_bound"]["cases"], budget)
        results, refs = run_profiles(plan_ref, plan, roster, output, budget)
        report = dict(plan=plan_ref, cases=refs, optimizer_updates=0,
                      summaries=summarize(plan, results, budget),
                      scope="Paired development tracking, frozen weights and identical root roster")
        report_ref = write(output / "report.json", report, budget=budget)
        budget.record["result"] = report_ref
        budget.durable()
    result = dict(status="completed", plan=plan_ref, report=report_ref, owner=reference(phase.path))
    write(completed, result)
    write(output / "status.json", result, immutable=False)
    return result


def validate_resource_policy(ref, plan_ref, *, schema="ncm_block8_serialization_resource_v1"):
    from ncm_lab.runtime.memory_guard import Thresholds, UserService
    from dataclasses import asdict
    import subprocess
    import time

    policy = checked(ref)
    worker = UserService(policy["worker_unit"])
    guard = UserService(policy["guard_unit"])
    state, guard_state = worker.status(), guard.status()
    bindings = subprocess.check_output(
        ["systemctl", "--user", "show", worker.name, "--property=BindsTo", "--value"],
        text=True, timeout=5,
    ).split()
    worker_group = Path("/sys/fs/cgroup") / state["ControlGroup"].lstrip("/")
    actual_group = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::")
    guard_folder = Path(ref["manifest"]).parent / "guard"
    ready = read(guard_folder / "ready.json")
    guardian = read(guard_folder / "latest.json") if (guard_folder / "latest.json").exists() else ready
    if (policy["schema"] != schema or policy["plan"] != plan_ref
            or policy["cuda_ceiling_bytes"] != 56*GIB or policy["cpu_cgroup_bytes"] != 40*GIB
            or policy["worker_swap_bytes"] != 0 or policy["thresholds"] != asdict(Thresholds())
            or not worker.running(state) or not guard.running(guard_state) or guard.name not in bindings
            or state["ControlGroup"] != actual_group or (guard_folder / "completed.json").exists()
            or ready["unit"] != worker.name or ready["thresholds"] != policy["thresholds"]
            or not 0 <= time.time()-guardian["time"] <= 120
            or (worker_group / "memory.max").read_text().strip() != str(40*GIB)
            or (worker_group / "memory.swap.max").read_text().strip() != "0"
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != "expandable_segments:True"):
        raise ValueError("owned bound memory guardian and declared CUDA/cgroup limits required")
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    fraction = policy["cuda_ceiling_bytes"]/total
    if not 0 < fraction < 1:
        raise ValueError("unsupported CUDA allocator ceiling")
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    if abs(torch.cuda.get_per_process_memory_fraction(0)-fraction) > 1e-6:
        raise ValueError("CUDA allocator ceiling verification failed")
