"""Owned, restartable Block8 copy-supervision study."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import traceback

from ncm_lab.block8 import panel_evaluation as panels
from ncm_lab.block8.commitment_study import Run
from ncm_lab.block8.concentration_plan import SCHEMA as CONCENTRATION_SCHEMA
from ncm_lab.block8.concentration_plan import limits as concentration_limits
from ncm_lab.block8.constraint_loss import MODES
from ncm_lab.block8.constraint_plan import ARM_COUNTERS
from ncm_lab.block8.constraint_plan import JOBS as CONSTRAINT_JOBS
from ncm_lab.block8.constraint_plan import SCHEMA as CONSTRAINT_SCHEMA
from ncm_lab.block8.constraint_plan import limits as constraint_limits
from ncm_lab.block8.coverage_scaling_study import metadata_admission
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.interface_plan import SCHEMA, SUITES, fitting_numerics, prepare
from ncm_lab.block8.interface_supervision import ARMS
from ncm_lab.block8.goal_state_data import ARMS as GOAL_ARMS
from ncm_lab.block8.goal_state_plan import CONTROL_EVALUATIONS as GOAL_CONTROLS
from ncm_lab.block8.goal_state_plan import JOBS as GOAL_JOBS
from ncm_lab.block8.goal_state_plan import PER_ARM as GOAL_COUNTERS
from ncm_lab.block8.goal_state_plan import SCHEMA as GOAL_SCHEMA
from ncm_lab.block8.goal_state_plan import limits as goal_limits
from ncm_lab.block8.maze_orientation_data import ARMS as ORIENTATION_ARMS
from ncm_lab.block8.maze_orientation_plan import CONTROL_EVALUATIONS as ORIENTATION_CONTROLS
from ncm_lab.block8.maze_orientation_plan import JOBS as ORIENTATION_JOBS
from ncm_lab.block8.maze_orientation_plan import PER_ARM as ORIENTATION_COUNTERS
from ncm_lab.block8.maze_orientation_plan import SCHEMA as ORIENTATION_SCHEMA
from ncm_lab.block8.maze_orientation_plan import limits as orientation_limits
from ncm_lab.block8.ordinary_evaluation import EVALUATIONS
from ncm_lab.block8.ordinary_plan import SCHEMA as ORDINARY_SCHEMA
from ncm_lab.block8.ordinary_plan import limits as ordinary_limits
from ncm_lab.block8.structured_eval.acceptance import validate
from ncm_lab.block8.structured_eval.runtime import checked, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read


MODULE = "ncm_lab.block8.interface_study"
JOBS = ("targets", "gate_causal_copy", "restore_causal_copy", "gate_joint_copy", "restore_joint_copy",
        "train_causal_copy", "train_joint_copy", "eval_causal_copy", "eval_joint_copy", "eval_original_fit", "compare")
ORDINARY_JOBS = ("targets", "gate_causal_copy", "restore_causal_copy", "retire_gate_causal_copy",
                 "gate_joint_copy", "restore_joint_copy", "retire_gate_joint_copy", "train_causal_copy",
                 "retire_train_causal_copy", "train_joint_copy", "retire_train_joint_copy", *EVALUATIONS, "compare")
CONCENTRATION_JOBS = ("targets", "gate_joint_copy", "restore_joint_copy", "retire_gate_joint_copy",
                      "train_joint_copy", "retire_train_joint_copy", "eval_concentrated", "compare")
RESOURCE_SCHEMA = "ncm_block8_copy_training_resource_v1"
PROOF_RUNTIME_PATHS = {"block8/interface_evaluation.py", "block8/interface_plan.py", "block8/interface_study.py"}


class CopyRun(Run):
    def __init__(self, root, name, plan):
        super().__init__(root, name, plan)
        if plan["schema"] == CONSTRAINT_SCHEMA:
            self.budget_scope = next((arm for arm in MODES if name.endswith("_"+arm)), name)
        elif plan["schema"] == ORIENTATION_SCHEMA:
            self.budget_scope = next((arm for arm in ORIENTATION_ARMS if name.endswith("_"+arm)), name)
        elif plan["schema"] == GOAL_SCHEMA:
            self.budget_scope = next((arm for arm in GOAL_ARMS if name.endswith("_"+arm)), name)

    def storage(self, additional):
        if shutil.disk_usage(self.root).free < self.plan["reserve_free_bytes"] + additional:
            raise BudgetStop("copy study free-space reserve would be exceeded")
        if self.budget_scope != self.name:
            fitting = sum(panels.tree_bytes(self.root/"attempts"/job) for job in jobs_for(self.plan)
                          if job.endswith("_"+self.budget_scope))
            evaluation = panels.tree_bytes(self.root/"evaluations"/self.budget_scope)
            evaluation += panels.tree_bytes(self.root/"diagnostics"/self.budget_scope)
            if fitting + evaluation + additional + 65536 > self.plan["limits"]["per_model_storage"]:
                raise BudgetStop("finite constraint arm retained storage exhausted")
        super().storage(additional)

    def reserve(self, key, count):
        orientation = self.plan["schema"] == ORIENTATION_SCHEMA
        goal = self.plan["schema"] == GOAL_SCHEMA
        counters = {GOAL_SCHEMA: GOAL_COUNTERS, ORIENTATION_SCHEMA: ORIENTATION_COUNTERS}.get(self.plan["schema"], ARM_COUNTERS)
        if self.budget_scope != self.name and key in counters:
            super().reserve(self.budget_scope+"_"+key, count)
        if orientation and self.name in ORIENTATION_CONTROLS and key in ("evaluation_passes", "evaluation_model_loads"):
            super().reserve("control_"+key, count)
        if goal and self.name in GOAL_CONTROLS and key in ("evaluation_passes", "evaluation_model_loads"):
            super().reserve("control_"+key, count)
        super().reserve(key, count)


def verified_recovery_proof(plan):
    ref = plan["recovery_proof"]
    proof = checked(ref)
    frozen = checked(proof["plan"])
    old = checked(frozen["parent"])
    inputs = ("checkpoint", "corpus", "draws", "optimization", "inventory", "teacher", "codec",
              "eos_ids", "evaluation_roster", "baseline", "baseline_plan", "tokenizer",
              "sandbox", "inference_policy", "original_dataset", "seed", "asset_root", "inputs",
              "expected_initial_fingerprint", "draw_audit", "max_context_tokens", "language_context_tokens")
    if (proof["status"] != "completed" or proof["targets"] != frozen["verified_targets"]
            or proof["fitting_numerics"] != plan.get("fitting_numerics")
            or any(plan[key] != old[key] for key in inputs)):
        raise ValueError("recovery proof must bind the identical copy study and CUDA policy")
    accepted = dict(checked(frozen["validated_source"])["source"])
    training_path = "block8/interface_training.py"
    old_executor = verified_executor(Path(frozen["parent"]["manifest"]).parent, old["initial_executor"])
    old_training = (Path(old_executor["source_root"])/"ncm_lab"/training_path).read_bytes()
    old_prune = b"            prune_recoveries(run, arm, current=recovery)\n"
    new_prune = b"            prune_recoveries(run, run.name, current=recovery)\n"
    if sha256(old_training).hexdigest() != accepted[training_path] or old_training.count(old_prune) != 1:
        raise ValueError("the proof's original fitting source differs")
    accepted[training_path] = sha256(old_training.replace(old_prune, new_prune)).hexdigest()
    actual = source_identity()
    if any(actual.get(path) != accepted.get(path) for path in (actual.keys() | accepted.keys()) - PROOF_RUNTIME_PATHS):
        raise ValueError("source beyond the copy controller changed since exact continuation was measured")
    for arm, expected_tensors in (("causal_copy", 72), ("joint_copy", 251)):
        evidence = proof["arms"][arm]
        warm, fresh = checked(evidence["warm"]), checked(evidence["fresh"])
        for stage in ("warm", "fresh"):
            owner = checked(evidence[f"{stage}_owner"])
            if owner["status"] != "completed" or owner["result"] != evidence[stage] or owner["plan"] != proof["plan"]:
                raise ValueError("CUDA continuation proof has no matching completed owner")
        if (not fresh["exact_continuation"] or fresh["active_tensors"] != expected_tensors
                or warm["flags"] != proof["fitting_numerics"] or fresh["flags"] != warm["flags"]
                or warm["before"] != fresh["before"]
                or warm["continuation"] != fresh["continuation"]
                or [step["step"] for step in fresh["continuation"]] != [2, 3]):
            raise ValueError("both arms require owned exact warm and fresh GPU continuation")
    return proof


def configure_fitting(plan):
    import torch

    workspace = plan["fitting_numerics"]["cuda_workspace"]
    if (plan["fitting_numerics"] != fitting_numerics()
            or torch.cuda.is_initialized()
            or os.environ.get("CUBLAS_WORKSPACE_CONFIG", workspace) != workspace):
        raise ValueError("the sealed CUDA workspace and fitting runtime are required")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def jobs_for(plan):
    if plan.get("schema") == GOAL_SCHEMA:
        return GOAL_JOBS
    if plan.get("schema") == ORIENTATION_SCHEMA:
        return ORIENTATION_JOBS
    if plan.get("schema") == CONSTRAINT_SCHEMA:
        return CONSTRAINT_JOBS
    if plan.get("schema") == CONCENTRATION_SCHEMA:
        return CONCENTRATION_JOBS
    if plan.get("schema") == ORDINARY_SCHEMA:
        return ORDINARY_JOBS
    if "recovery_proof" in plan:
        return tuple(name for name in JOBS if not name.startswith(("gate_", "restore_")))
    if "fitting_numerics" not in plan:
        return tuple(name for name in JOBS if name != "eval_original_fit")
    return JOBS


def load_plan(output):
    output = Path(output).resolve()
    metadata_admission(output)
    path = output/"plan.json"
    plan = panels.small_json(path)
    selected_recovery = {CONCENTRATION_SCHEMA: concentration_limits, CONSTRAINT_SCHEMA: constraint_limits,
                         ORIENTATION_SCHEMA: orientation_limits, GOAL_SCHEMA: goal_limits}
    if (plan["schema"] not in (SCHEMA, ORDINARY_SCHEMA, *selected_recovery) or plan["origin"] != "real_model"
            or plan.get("remaining_worker_attempts", 2) not in (1, 2)
            or canonical_hash({k: v for k, v in plan.items() if k != "identity"}) != plan["identity"]):
        raise ValueError("immutable admitted copy-training plan required")
    if plan["schema"] == ORDINARY_SCHEMA and (plan["limits"] != ordinary_limits()
            or "recovery_proof" in plan or "carried_target_cache" in plan):
        raise ValueError("ordinary supervision requires its own exact-source budgets and recovery proof")
    if plan["schema"] in selected_recovery and (plan["limits"] != selected_recovery[plan["schema"]]()
            or plan["selected_recovery_bytes"] != 10*plan["inventory"]["joint_parameters"]
            or "recovery_proof" in plan or "carried_target_cache" in plan):
        raise ValueError("this fitting study requires its own base-bound recovery policy")
    if plan["schema"] not in selected_recovery and "selected_recovery_bytes" in plan:
        raise ValueError("base-bound selected recovery requires a registered fitting contract")
    verified_executor(output, plan["initial_executor"])
    metadata_cap = (16 if plan["schema"] == GOAL_SCHEMA else 8) * 1024**2
    for key in ("corpus", "draws", "evaluation_roster", "decision", "checkpoint", "baseline"):
        panels.checked(plan[key], maximum=metadata_cap)
    if plan["schema"] == GOAL_SCHEMA:
        state = plan["goal_state"]
        if (plan["optimization"]["steps"] != 1500
                or state["relation_coefficients"] != dict(exposure=0.0, state_supervised=0.05)):
            raise ValueError("the exact matched goal-state intervention is required")
        for key in ("overlay", "panel", "selection", "states", "probes", "original_target_corpus", "original_targets"):
            panels.checked(state[key], maximum=metadata_cap)
    if plan["schema"] == ORIENTATION_SCHEMA:
        orientation = plan["orientation"]
        training = orientation["training"]
        if set(training) != set(ORIENTATION_ARMS) or plan["draws"] != training[ORIENTATION_ARMS[0]]["draws"]:
            raise ValueError("sealed orientation fitting schedules required")
        for ref in (orientation["assignment"], orientation["overlay"], orientation["panel"],
                    *(item["draws"] for item in training.values())):
            panels.checked(ref)
    if "carried_target_cache" in plan:
        carried = checked(plan["carried_target_cache"])
        if (len(carried["targets"]) > 1255 or checked(carried["failure"])["status"] != "failed"
                or carried["corpus"] != plan["corpus"] or carried["teacher"] != plan["teacher"]
                or carried["codec"] != plan["codec"]):
            raise ValueError("carried target cache must match the frozen inputs and failed attempt")
    if "recovery_proof" in plan:
        verified_recovery_proof(plan)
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


def reuse_proven_targets(run, plan):
    proof = verified_recovery_proof(plan)
    previous = checked(proof["plan"])["parent"]
    source_dir = Path(previous["manifest"]).parent
    if reference(source_dir/"results-targets.json") != proof["targets"]:
        raise ValueError("the proven target publication changed")
    labels = published(source_dir, "targets", checked(previous))
    return dict(verify_reused_targets(run, plan, labels), reused_exact_target_contract=proof["targets"])


def verify_reused_targets(run, plan, labels):
    rows = checked(plan["corpus"])["records"]
    if labels is None or len(rows) != 1255 or set(labels["targets"]) != {row["id"] for row in rows}:
        raise ValueError("the complete proven frozen targets are required")
    run.reserve("asset_read_bytes", 2*1024**3)
    for row in rows:
        value = checked(labels["targets"][row["id"]])
        contract = canonical_hash([plan["corpus"], row, plan["codec"], plan["teacher"]])
        tensor = value["tensor"]
        if (value["contract"] != contract or value["positions"] != len(row["answer_ids"])
                or not value["teacher_frozen"] or not value["codec_frozen"]
                or Path(tensor["manifest"]).stat().st_size > 1024**2):
            raise ValueError("a reused target differs from the proven row contract")
        panels.checked(tensor)
    return labels


def reuse_concentration_targets(run, plan):
    from ncm_lab.block8.concentration_plan import owned

    lock = plan["concentration"]
    parent_ref = lock["parent"]
    parent = checked(parent_ref)
    if any(plan[key] != parent[key] for key in ("corpus", "teacher", "codec")):
        raise ValueError("concentrated fitting must use the exact ordinary target inputs")
    target_ref = lock["publications"]["targets"]
    labels = owned(parent_ref, parent, "targets", target_ref)
    return dict(verify_reused_targets(run, plan, labels), reused_exact_target_contract=target_ref)


def ordinary_retirement(run, plan, stage):
    from ncm_lab.block8.interface_retention import retire_checkpoint
    from ncm_lab.block8.long8_training import verify_export

    action, arm = stage.split("_", 1)
    source = published(run.root, stage, plan)
    if action == "gate":
        restored = published(run.root, f"restore_{arm}", plan)
        if (not restored["exact_continuation"] or restored["before"] != source["before"]
                or restored["continuation"] != source["continuation"]
                or restored["checkpoint"] != source["checkpoint"] or restored["gate_geometry"] != 2329):
            raise ValueError("retirement requires the matching completed warm/fresh gate")
        checkpoint = source["checkpoint"]
        witness = reference(run.root/f"results-restore_{arm}.json")
    else:
        if (source["completed_steps"] != plan["optimization"]["steps"]
                or source["artifacts"] != [source["export"]]):
            raise ValueError("retirement requires the completed fixed endpoint")
        run.reserve("asset_read_bytes", 17_000_000_000)
        verification = verify_export(run, source["export"])
        if verification != source["export_verification"]:
            raise ValueError("final export verification changed before retirement")
        checkpoint = source["recovery"]
        witness = dict(export=source["export"], verification=verification)
        if "spatial_state" in plan:
            reloaded = published(run.root,"reload_"+arm,plan)
            if (reloaded is None or not reloaded["normal_loader_verified"]
                    or reloaded["export"] != source["export"]
                    or reloaded["weights_sha256"] != source["weights_sha256"]):
                raise ValueError("final hot retirement requires its independent complete normal reload")
            witness["normal_reload"] = reference(run.root/("results-reload_"+arm+".json"))
    run.charge_logical(65536)
    receipt = retire_checkpoint(run.root, stage, checkpoint, witness, run.meter.check,
                                lambda count: run.reserve("asset_read_bytes", count))
    return dict(retirement=receipt, artifacts=[receipt])


def report_stage(run, report):
    report_path = run.root/"report.json"
    if report_path.exists():
        if read(report_path) != report:
            raise ValueError("interface report differs from a preserved recount")
    else:
        run.save(report_path, report)
    ref = reference(report_path)
    return dict(report=ref, artifacts=[ref])


def work(run, plan, job):
    concentrated = plan["schema"] == CONCENTRATION_SCHEMA
    constrained = plan["schema"] == CONSTRAINT_SCHEMA
    orientation = plan["schema"] == ORIENTATION_SCHEMA
    goal = plan["schema"] == GOAL_SCHEMA
    ordinary = plan["schema"] in (ORDINARY_SCHEMA, CONCENTRATION_SCHEMA, CONSTRAINT_SCHEMA, ORIENTATION_SCHEMA, GOAL_SCHEMA)
    if job == "targets":
        from ncm_lab.block8.curriculum_training import targets

        trusted_code_probe(run, plan)
        if goal:
            from ncm_lab.block8.goal_state_training import goal_targets

            return goal_targets(run, plan)
        if orientation:
            from ncm_lab.block8.maze_orientation_training import orientation_targets

            return orientation_targets(run, plan)
        if concentrated or constrained:
            return reuse_concentration_targets(run, plan)
        if "recovery_proof" in plan:
            return reuse_proven_targets(run, plan)
        run.reserve("asset_read_bytes", 128*1024**3)
        rows = checked(plan["corpus"])["records"]
        ids = [max((row for row in rows if row["family"] == suite), key=lambda row: len(row["answer_ids"]))["id"]
               for suite in SUITES]
        carried = checked(plan["carried_target_cache"])["targets"] if "carried_target_cache" in plan else None
        return targets(run, plan, alignment_ids=ids, carried_targets=carried)
    if ordinary and job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if goal and (job == "compare" or job.startswith(("eval_", "probe_"))):
        from ncm_lab.block8 import goal_state_evaluation as evaluation

        if job.startswith("probe_"):
            from ncm_lab.block8.goal_state_diagnostics import diagnose

            arm = job.removeprefix("probe_")
            return diagnose(run, plan, arm, published(run.root, "train_"+arm, plan))
        if job != "compare":
            arm = job.removeprefix("eval_")
            fitted = published(run.root, "train_"+arm, plan) if arm in GOAL_ARMS else None
            return evaluation.evaluate(run, plan, job, fitted)
        fits = {arm: published(run.root, "train_"+arm, plan) for arm in GOAL_ARMS}
        measurements = {name: published(run.root, name, plan) for name in evaluation.PASS_COUNTS}
        probes = {arm: published(run.root, "probe_"+arm, plan) for arm in GOAL_ARMS}
        return report_stage(run, evaluation.compare(run, plan, fits, measurements, probes))
    if orientation and (job == "compare" or job.startswith("eval_")):
        from ncm_lab.block8 import maze_orientation_evaluation as evaluation

        if job != "compare":
            arm = job.removeprefix("eval_")
            fitted = published(run.root, "train_"+arm, plan) if arm in ORIENTATION_ARMS else None
            return evaluation.evaluate(run, plan, job, fitted)
        fits = {arm: published(run.root, "train_"+arm, plan) for arm in ORIENTATION_ARMS}
        evaluations = {name: published(run.root, name, plan) for name in evaluation.PASS_COUNTS}
        return report_stage(run, evaluation.compare(run, plan, fits, evaluations))
    if constrained and job == "compare":
        from ncm_lab.block8.constraint_evaluation import compare

        fits = {arm: published(run.root, "train_"+arm, plan) for arm in MODES}
        measurements = {arm: published(run.root, "eval_"+arm, plan) for arm in MODES}
        return report_stage(run, compare(run, plan, fits, measurements))
    if concentrated and job in ("eval_concentrated", "compare"):
        from ncm_lab.block8 import concentration_evaluation as evaluation

        fitted = published(run.root, "train_joint_copy", plan)
        if job == "eval_concentrated":
            return evaluation.evaluate(run, plan, fitted)
        measured = published(run.root, "eval_concentrated", plan)
        return report_stage(run, evaluation.compare(run, plan, fitted, measured))
    if ordinary and not constrained and (job == "compare" or job in EVALUATIONS):
        from ncm_lab.block8 import ordinary_evaluation as evaluation

        training = {arm: published(run.root, f"train_{arm}", plan) for arm in ARMS}
        if job != "compare":
            return evaluation.evaluate(run, plan, job, training)
        measured = {name: published(run.root, name, plan) for name in EVALUATIONS}
        return report_stage(run, evaluation.compare(run, plan, training, measured))
    if job == "compare":
        from ncm_lab.block8.interface_evaluation import compare

        report = compare(run, plan, [published(run.root, f"eval_{arm}", plan) for arm in ARMS],
                         published(run.root, "eval_original_fit", plan))
        return report_stage(run, report)
    if job == "eval_original_fit":
        from ncm_lab.block8.interface_evaluation import evaluate_heldin_qwen

        return evaluate_heldin_qwen(run, plan)
    action, arm = job.split("_", 1)
    if action == "eval":
        from ncm_lab.block8.interface_evaluation import evaluate

        return evaluate(run, plan, published(run.root, f"train_{arm}", plan))
    from ncm_lab.block8.curriculum_training import prune_recoveries
    from ncm_lab.block8.interface_training import fit, recovery_gate, setup

    labels = published(run.root, "targets", plan)
    target_ref = reference(run.root/"results-targets.json")
    alignment = labels["independent_prefix_alignment"].values()
    expected_alignment = 8 if goal else 4
    if (not labels["teacher_frozen"] or not labels["codec_frozen"] or len(alignment) != expected_alignment
            or any(row["policy"] != "same_geometry_causal_alignment_v1" or not row["cache_exact"]
                   for row in alignment)):
        raise ValueError("verified frozen teacher and codec target publication required")
    draws_ref = plan["orientation"]["training"][arm]["draws"] if orientation else plan["draws"]
    draws = checked(draws_ref)
    if action == "train" and "recovery_proof" not in plan and not ordinary:
        for other in ARMS:
            gate = published(run.root, f"restore_{other}", plan)
            if not gate["exact_continuation"]:
                raise ValueError("both guarded full-weight recovery checks must pass")
            prune_recoveries(run, f"gate_{other}", retire=reference(run.root/f"results-restore_{other}.json"))
    staging_copies = {"train": 2, "restore": 0, "gate": 1}[action] if ordinary else 2
    if ordinary and action == "train" and (run.root/f"recovery-{arm}.json").exists():
        staging_copies = 1
    context = setup(run, plan, arm, staging_copies=staging_copies)
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    earlier = None if action == "gate" else published(run.root, f"gate_{arm}", plan)
    if ordinary:
        from ncm_lab.block8.interface_training import ordinary_recovery_gate

        return ordinary_recovery_gate(run, context, draws, labels, target_ref, earlier)
    return recovery_gate(run, context, draws, labels, target_ref, earlier)


def worker(output, job):
    from ncm_lab.block8.structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output)/"worker.lock"):
        path, plan, _ = load_plan(output)
        jobs = jobs_for(plan)
        if job not in jobs:
            raise ValueError("registered interface study job required")
        root = path.parent
        if implementation_hash() != checked(plan["initial_executor"])["sha256"]:
            raise ValueError("copy study worker must use its sealed executor")
        acceptance = reference(os.environ["NCM_COPY_ACCEPTANCE"])
        validate(checked(acceptance), source_identity())
        if published(root, job, plan):
            return 0
        if any(published(root, prior, plan) is None for prior in jobs[:jobs.index(job)]):
            raise ValueError("earlier exact copy study stages must have completed")
        if len(list((root/"attempts"/job).glob("*"))) >= plan.get("remaining_worker_attempts", 2):
            raise BudgetStop("finite diagnosed copy study retry already spent")
        run = CopyRun(root, job, plan)
        status, value = "failed", None
        try:
            run.start()
            if "fitting_numerics" in plan and job.startswith(("gate_", "restore_", "train_")):
                configure_fitting(plan)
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
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--ordinary", action="store_true", help="prepare matched ordinary-solution supervision")
    preparation.add_argument("--concentration", action="store_true", help="prepare fixed-budget concentration")
    preparation.add_argument("--constraints", action="store_true", help="prepare projection versus joint legality")
    preparation.add_argument("--maze-orientation", action="store_true", help="prepare the matched maze orientation study")
    preparation.add_argument("--goal-state", action="store_true", help="prepare dense paired-goal and verified-state supervision")
    parser.add_argument("--carry-preparation", type=Path, action="append", help="preserved failed preparation receipt")
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--resource-policy", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", choices=sorted(set(
        JOBS+ORDINARY_JOBS+CONCENTRATION_JOBS+CONSTRAINT_JOBS+ORIENTATION_JOBS+GOAL_JOBS)),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.carry_preparation is not None and (not (args.constraints or args.maze_orientation or args.goal_state) or args.prepare_from is None):
        parser.error("preparation carry requires a registered retryable preparation")
    if args.constraints and args.carry_preparation and len(args.carry_preparation) != 1:
        parser.error("constraint preparation carries exactly one failed receipt")
    if not args.execute:
        choices = ((args.goal_state, GOAL_SCHEMA), (args.maze_orientation, ORIENTATION_SCHEMA),
                   (args.constraints, CONSTRAINT_SCHEMA), (args.concentration, CONCENTRATION_SCHEMA),
                   (args.ordinary, ORDINARY_SCHEMA), (True, SCHEMA))
        study = next(schema for enabled, schema in choices if enabled)
        print(json.dumps(dict(status="planned", study=study, model_work=False, downloads=False)))
        return 0
    if args.worker:
        return worker(args.output, args.worker)
    if args.prepare_from:
        if args.decision is None:
            parser.error("preparation requires an accepted decision snapshot")
        prepare_study = prepare
        if args.goal_state:
            from ncm_lab.block8.goal_state_plan import prepare as prepare_study
        elif args.maze_orientation:
            from ncm_lab.block8.maze_orientation_plan import prepare as prepare_study
        elif args.constraints:
            from ncm_lab.block8.constraint_plan import prepare as prepare_study
        elif args.concentration:
            from ncm_lab.block8.concentration_plan import prepare as prepare_study
        elif args.ordinary:
            from ncm_lab.block8.ordinary_plan import prepare as prepare_study

        carry = {}
        if args.carry_preparation:
            receipts = [reference(path) for path in args.carry_preparation]
            carry["carry"] = receipts if args.maze_orientation or args.goal_state else receipts[0]
        print(json.dumps(prepare_study(reference(args.prepare_from), reference(args.decision), args.output, **carry)))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires exact-source acceptance and the bound guard policy")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, plan, _ = load_plan(args.output)
    initial_free = plan.get("admission_free_bytes", 0)
    if plan["schema"] == GOAL_SCHEMA:
        initial_free = plan["reserve_free_bytes"] + max(0, plan["limits"]["aggregate_storage"] - panels.tree_bytes(args.output))
    if (plan["schema"] in (ORDINARY_SCHEMA, CONCENTRATION_SCHEMA, CONSTRAINT_SCHEMA, ORIENTATION_SCHEMA, GOAL_SCHEMA)
            and not (args.output/"attempts"/"targets").exists()
            and shutil.disk_usage(args.output).free < initial_free):
        raise BudgetStop("ordinary supervision requires the registered initial free disk allowance")
    result = panels.supervise(args.output, loader=load_plan, jobs=jobs_for(plan), worker_module=MODULE)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
