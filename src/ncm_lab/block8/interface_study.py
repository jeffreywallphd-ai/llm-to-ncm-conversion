"""Owned, restartable Block8 copy-supervision study."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

from ncm_lab.block8 import panel_evaluation as panels
from ncm_lab.block8.commitment_study import Run
from ncm_lab.block8.coverage_scaling_study import metadata_admission
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.interface_plan import SCHEMA, SUITES, prepare
from ncm_lab.block8.interface_supervision import ARMS
from ncm_lab.block8.structured_eval.acceptance import validate
from ncm_lab.block8.structured_eval.runtime import checked, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read


MODULE = "ncm_lab.block8.interface_study"
JOBS = ("targets", "gate_causal_copy", "restore_causal_copy", "gate_joint_copy", "restore_joint_copy",
        "train_causal_copy", "train_joint_copy", "eval_causal_copy", "eval_joint_copy", "compare")
RESOURCE_SCHEMA = "ncm_block8_copy_training_resource_v1"


def load_plan(output):
    output = Path(output).resolve()
    metadata_admission(output)
    path = output/"plan.json"
    plan = panels.small_json(path)
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model"
            or plan.get("remaining_worker_attempts", 2) not in (1, 2)
            or canonical_hash({k: v for k, v in plan.items() if k != "identity"}) != plan["identity"]):
        raise ValueError("immutable admitted copy-training plan required")
    verified_executor(output, plan["initial_executor"])
    for key in ("corpus", "draws", "evaluation_roster", "decision", "checkpoint", "baseline"):
        panels.checked(plan[key])
    if "carried_target_cache" in plan:
        carried = checked(plan["carried_target_cache"])
        if (len(carried["targets"]) > 1255 or checked(carried["failure"])["status"] != "failed"
                or carried["corpus"] != plan["corpus"] or carried["teacher"] != plan["teacher"]
                or carried["codec"] != plan["codec"]):
            raise ValueError("carried target cache must match the frozen inputs and failed attempt")
    return path, plan, SimpleNamespace(max_stall_seconds=14400)


def published(root, name, plan):
    path = root/f"results-{name}.json"
    if not path.exists():
        return None
    value = read(path)
    result = value["result"]
    if value["plan_identity"] != plan["identity"] or canonical_hash(result) != value["sha256"]:
        raise ValueError("copy study stage publication changed")
    receipt = root/"attempts"/name/result["attempt"]/"receipt.json"
    if not receipt.is_file():
        return None
    owner = read(receipt)
    if owner["status"] != "completed":
        return None
    if owner["result"] != reference(path) or owner["plan"] != reference(root/"plan.json"):
        raise ValueError("copy study result has no matching completed stage owner")
    for artifact in result["artifacts"]:
        panels.checked(artifact)
    return result


def trusted_code_probe(run, plan):
    from ncm_lab.block8.probe_quality import isolated_function_check

    fence = chr(96)*3
    answer = fence+"python\ndef solve(x):\n    return x + 1\n"+fence
    result = isolated_function_check(answer, plan["sandbox"], "solve", [dict(args=[1], expected=2)],
                                     lambda *, steps: run.reserve("sandbox_calls", steps))
    run.save(run.path/"trusted-code-probe.json", result)
    if result.get("status") != "passed" or result.get("tests") != 1:
        raise ValueError("trusted isolated code probe failed in the actual worker service")


def work(run, plan, job):
    if job == "targets":
        from ncm_lab.block8.curriculum_training import targets

        trusted_code_probe(run, plan)
        run.reserve("asset_read_bytes", 128*1024**3)
        rows = checked(plan["corpus"])["records"]
        ids = [max((row for row in rows if row["family"] == suite), key=lambda row: len(row["answer_ids"]))["id"]
               for suite in SUITES]
        carried = checked(plan["carried_target_cache"])["targets"] if "carried_target_cache" in plan else None
        return targets(run, plan, alignment_ids=ids, carried_targets=carried)
    if job == "compare":
        from ncm_lab.block8.interface_evaluation import compare

        report = compare(run, plan, [published(run.root, f"eval_{arm}", plan) for arm in ARMS])
        report_path = run.root/"report.json"
        if report_path.exists():
            if read(report_path) != report:
                raise ValueError("copy report differs from a preserved recount")
        else:
            run.save(report_path, report)
        return dict(report=reference(report_path), artifacts=[reference(report_path)])
    action, arm = job.split("_", 1)
    if action == "eval":
        from ncm_lab.block8.interface_evaluation import evaluate

        return evaluate(run, plan, published(run.root, f"train_{arm}", plan))
    from ncm_lab.block8.curriculum_training import prune_recoveries
    from ncm_lab.block8.interface_training import fit, recovery_gate, setup

    labels = published(run.root, "targets", plan)
    target_ref = reference(run.root/"results-targets.json")
    alignment = labels["independent_prefix_alignment"].values()
    if (not labels["teacher_frozen"] or not labels["codec_frozen"] or len(alignment) != 4
            or any(row["policy"] != "same_geometry_causal_alignment_v1" or not row["cache_exact"]
                   for row in alignment)):
        raise ValueError("verified frozen teacher and codec target publication required")
    draws = checked(plan["draws"])
    if action == "train":
        for other in ARMS:
            gate = published(run.root, f"restore_{other}", plan)
            if not gate["exact_continuation"]:
                raise ValueError("both guarded full-weight recovery checks must pass")
            prune_recoveries(run, f"gate_{other}", retire=reference(run.root/f"results-restore_{other}.json"))
    context = setup(run, plan, arm)
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    earlier = None if action == "gate" else published(run.root, f"gate_{arm}", plan)
    return recovery_gate(run, context, draws, labels, target_ref, earlier)


def worker(output, job):
    from ncm_lab.block8.structured_eval.serialization_execution import validate_resource_policy

    if job not in JOBS:
        raise ValueError("registered interface study job required")
    with panels.kernel_lock(Path(output)/"worker.lock"):
        path, plan, _ = load_plan(output)
        root = path.parent
        if implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("copy study worker must use its sealed executor")
        acceptance = reference(os.environ["NCM_COPY_ACCEPTANCE"])
        validate(checked(acceptance), source_identity())
        if published(root, job, plan):
            return 0
        if any(published(root, prior, plan) is None for prior in JOBS[:JOBS.index(job)]):
            raise ValueError("earlier exact copy study stages must have completed")
        if len(list((root/"attempts"/job).glob("*"))) >= plan.get("remaining_worker_attempts", 2):
            raise BudgetStop("finite diagnosed copy study retry already spent")
        run = Run(root, job, plan)
        status, value = "failed", None
        try:
            run.start()
            resources = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
            run.save(run.path/"resource-policy.json", resources)
            if job != "compare":
                validate_resource_policy(resources, run.plan_ref, schema=RESOURCE_SCHEMA)
            value = dict(work(run, plan, job), attempt=run.id)
            wrapper = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path/"publication.json", wrapper)
            result = root/f"results-{job}.json"
            run.save(result, wrapper, replace=result.exists())
            status = "completed"
        except BaseException as error:
            status = "budget_stopped" if isinstance(error, BudgetStop) else "failed"
            value = dict(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()[-16000:])
            print(json.dumps(value), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dict(status="planned", study=SCHEMA, model_work=False, downloads=False)))
        return 0
    if args.worker:
        return worker(args.output, args.worker)
    if args.prepare_from:
        if args.decision is None:
            parser.error("preparation requires an accepted decision snapshot")
        print(json.dumps(prepare(reference(args.prepare_from), reference(args.decision), args.output)))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires exact-source acceptance and the bound guard policy")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    result = panels.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
