"""Owned learned-operation fitting, frozen controls and diagnostic workflow."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import traceback

from . import panel_evaluation as panels
from .coverage_scaling_study import metadata_admission
from .coverage_seed_study import verified_executor
from .interface_plan import fitting_numerics
from .interface_study import RESOURCE_SCHEMA, configure_fitting, ordinary_retirement, published, report_stage, trusted_code_probe
from .mechanism import Run as TensorRun
from .relation_plan import INITIAL_FREE, JOBS, MODEL_SCOPES, PASS_COUNTS, PER_MODEL, SCHEMA, WRITE_LIMITS, limits, prepare
from .spatial_input_plan import PASS_COUNTS as OLD_PASSES
from .spatial_input_plan import bounded_input
from .spatial_input_study import INTAKE_CAPS, Intake, SpatialRun
from .structured_eval.acceptance import validate
from .structured_eval.runtime import checked, raw, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.relation_study"


class RelationRun(SpatialRun):
    scopes, jobs, per_model = MODEL_SCOPES, JOBS, PER_MODEL
    tensor = TensorRun.tensor

    def reserve(self, key, count):
        if key == "relation_canvases":
            category = "gate" if self.name in ("gate_exposure", "restore_exposure") else (
                "fit" if self.name == "train_exposure" else "diagnostic" if self.name == "diagnostics" else "evaluation")
            super().reserve(category + "_relation_canvases", count)
        super().reserve(key, count)

    def charge(self, **work):
        if self.name in PASS_COUNTS and self.name not in OLD_PASSES:
            self.reserve("evaluation_calls", work.get("steps", 0))
            self.reserve("evaluation_source_positions", work.get("source", 0))
        if self.name == "diagnostics":
            self.reserve("diagnostic_source_positions", work.get("source", 0))
        if self.name in ("gate_exposure", "restore_exposure"):
            self.reserve("gate_source_positions", work.get("source", 0))
            if work.get("canvas"):
                self.reserve("gate_native_calls", work.get("steps", 0))
            elif work.get("source"):
                self.reserve("gate_anchor_calls", work.get("steps", 0))
            elif work.get("steps"):
                self.reserve("gate_backward_calls", work["steps"])
        super().charge(**work)

    def storage(self, additional):
        if self.budget_scope == "candidate":
            diagnostic = panels.tree_bytes(self.root / "diagnostics")
            if diagnostic + additional > self.plan["limits"]["per_model_storage"]:
                raise BudgetStop("the candidate diagnostic storage allowance is exhausted")
        super().storage(additional)


def _operational_view(path, name):
    module = ast.parse(Path(path).read_text())
    if name.endswith("relation_study.py"):
        helpers = {"_operational_view", "_executor_changes", "selected_executor",
                   "_recovery_metadata", "_admit_metadata", "recovery_jobs"}
        module.body = [node for node in module.body
                       if not (isinstance(node, ast.FunctionDef) and node.name in helpers)
                       and not (isinstance(node, ast.Import) and [alias.name for alias in node.names] == ["ast"])
                       and not (isinstance(node, ast.ImportFrom) and node.module == "hashlib")]
    else:
        helper = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "prediction_tensors"]
        if helper and (len(helper) != 1 or sha256(ast.dump(helper[0], include_attributes=False).encode()).hexdigest()
                       != "69a8dc45c3ad529a3978fb3d3295868d0ca3a5c2c58016f5035b5a4789efb6b3"):
            raise ValueError("unreviewed diagnostic tensor capture")
        module.body = [node for node in module.body if node not in helper]

    class Normalize(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "selected_executor":
                return ast.parse('plan["initial_executor"]', mode="eval").body
            if isinstance(node.func, ast.Name) and node.func.id == "_admit_metadata":
                return ast.parse("metadata_admission(root, caps=INTAKE_CAPS)", mode="eval").body
            if isinstance(node.func, ast.Name) and node.func.id == "recovery_jobs":
                return ast.Name(id="JOBS", ctx=ast.Load())
            if isinstance(node.func, ast.Name) and node.func.id == "prediction_tensors":
                return ast.parse(
                    '{key: getattr(operation, key).detach().cpu().contiguous() for key in ('
                    '"reach_logits", "relation_logits", "reach", "relations", "addresses", "read")}', mode="eval").body
            if isinstance(node.func, ast.Attribute) and node.func.attr == "supervise":
                node.keywords = [keyword for keyword in node.keywords if keyword.arg != "executor_selector"]
            return self.generic_visit(node)

    return ast.dump(Normalize().visit(module), include_attributes=False)


def _executor_changes(root, previous, executor):
    before, after = verified_executor(root, previous), verified_executor(root, executor)
    if set(before["files"]) != set(after["files"]):
        raise ValueError("diagnostic recovery cannot add or remove implementation files")
    changes = {name: dict(before=before["files"][name], after=value)
               for name, value in after["files"].items() if value != before["files"][name]}
    if set(changes) != {"ncm_lab/block8/relation_study.py", "ncm_lab/block8/relation_diagnostics.py"}:
        raise ValueError("only diagnostic capture and its recovery dispatch may change")
    for name in changes:
        if _operational_view(Path(before["source_root"]) / name, name) != _operational_view(
                Path(after["source_root"]) / name, name):
            raise ValueError("diagnostic recovery changed model, fitting or outcome measurement logic")
    return changes


def selected_executor(root, plan):
    root = Path(root)
    pointer = root / "executor-current.json"
    if not pointer.exists():
        return plan["initial_executor"]
    descriptor = checked(panels.small_json(pointer))
    if (descriptor["schema"] != SCHEMA + "_diagnostic_recovery"
            or descriptor["plan"] != reference(root / "plan.json")
            or descriptor["scientific_identity"] != plan["identity"]
            or descriptor["remaining_jobs"] != ["diagnostics", "compare"]
            or descriptor["metadata_admission"] != _recovery_metadata(root)
            or not descriptor["reason"].strip()
            or descriptor["changes"] != _executor_changes(root, plan["initial_executor"], descriptor["executor"])
            or any(published(root, job, plan) is None for job in JOBS[:JOBS.index("diagnostics")])):
        raise ValueError("the exact closed-outcome diagnostic recovery contract is required")
    return descriptor["executor"]


def _recovery_metadata(root):
    return dict(root="diagnostic-recovery", prior=reference(Path(root) / "metadata-read-reservations.json"),
                caps=dict(per_invocation=128 * 1024**2, aggregate=1024**3,
                          max_invocations=8, ledger_bytes=65536))


def _admit_metadata(root):
    if (Path(root) / "executor-current.json").exists():
        contract = _recovery_metadata(root)
        metadata_admission(Path(root) / contract["root"], caps=contract["caps"])
    else:
        metadata_admission(root, caps=INTAKE_CAPS)


def recovery_jobs(root):
    return JOBS[JOBS.index("diagnostics"):] if (Path(root) / "executor-current.json").exists() else JOBS


def load_plan(output):
    root = Path(output).resolve()
    _admit_metadata(root)
    budget = Intake()
    path = root / "plan.json"
    plan = panels.small_json(path)
    spec = plan["learned_relations"]
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["fitting_numerics"] != fitting_numerics() or plan["optimization"]["steps"] != 1500
            or plan["selected_recovery_bytes"] != 8148448020 or plan["inventory"]["fp32_selected_parameters"] != 4135
            or plan["goal_state"]["relation_coefficients"] != dict(exposure=0.0)
            or plan["write_scopes"] != MODEL_SCOPES or plan["scope_write_limits"] != WRITE_LIMITS
            or spec["expected_fresh_passes"] != 2974 or spec["diagnostic_canvases"] != 790
            or any(key in plan for key in ("recovery_proof", "carried_target_cache", "source_only_preparation_rebind"))):
        raise ValueError("the complete immutable learned-operation policy is required")
    verified_executor(root, selected_executor(root, plan))
    for key in ("corpus", "draws", "evaluation_roster", "checkpoint", "baseline"):
        bounded_input(plan[key], budget)
    raw(plan["decision"]["manifest"], limit=64 * 1024)
    raw(plan["proposal"]["manifest"], limit=128 * 1024)
    if reference(plan["decision"]["manifest"], budget) != plan["decision"] or reference(
            plan["proposal"]["manifest"], budget) != plan["proposal"]:
        raise ValueError("the accepted registration changed")
    for key in ("training_labels", "evaluation_labels", "directed_switches", "preparation", "parent", "parent_audit"):
        bounded_input(spec[key], budget)
    for key in ("core", "added", "switches", "fit_pairs", "overlay"):
        bounded_input(plan["spatial_input"][key], budget)
    return path, plan, SimpleNamespace(max_stall_seconds=14400)


def work(run, plan, job):
    if job == "targets":
        from .relation_training import targets

        run.reserve("trusted_fixture_calls", 1)
        trusted_code_probe(run, plan)
        return targets(run, plan)
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    fitted = published(run.root, "train_exposure", plan) if job in (*PASS_COUNTS, "diagnostics", "compare") else None
    if job in PASS_COUNTS:
        from .relation_evaluation import evaluate

        return evaluate(run, plan, job, fitted)
    if job == "diagnostics":
        from .relation_diagnostics import execute

        return execute(run, plan, fitted)
    if job == "compare":
        from .relation_comparison import compare

        return report_stage(run, compare(run, plan, fitted,
            {name: published(run.root, name, plan) for name in PASS_COUNTS}, published(run.root, "diagnostics", plan)))
    from .interface_training import fit, ordinary_recovery_gate, setup

    labels = published(run.root, "targets", plan)
    action, arm = job.split("_", 1)
    if arm != "exposure":
        raise ValueError("the separately owned learned-operation fit is required")
    copies = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root / "recovery-exposure.json").exists():
        copies = 1
    context = setup(run, plan, arm, staging_copies=copies)
    draws = bounded_input(plan["draws"])
    target_ref = reference(run.root / "results-targets.json")
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    earlier = published(run.root, "gate_exposure", plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, earlier)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output) / "worker.lock"):
        path, plan, _ = load_plan(output)
        if job not in JOBS or implementation_hash() != checked(selected_executor(path.parent, plan))["sha256"]:
            raise ValueError("the worker must execute its registered job and exact frozen source")
        validate(checked(reference(os.environ["NCM_COPY_ACCEPTANCE"])), source_identity())
        if published(path.parent, job, plan):
            return 0
        if any(published(path.parent, earlier, plan) is None for earlier in JOBS[:JOBS.index(job)]):
            raise ValueError("every preceding owned stage must complete")
        if len(list((path.parent / "attempts" / job).glob("*"))) >= 2:
            raise BudgetStop("the diagnosed stage retry is exhausted")
        run, status, value = RelationRun(path.parent, job, plan), "failed", None
        try:
            run.start()
            if job.startswith(("gate_", "restore_", "train_")):
                configure_fitting(plan)
            resources = reference(os.environ["NCM_COPY_RESOURCE_POLICY"])
            run.save(run.path / "resource-policy.json", resources)
            if job != "compare":
                validate_resource_policy(resources, run.plan_ref, schema=RESOURCE_SCHEMA)
            value = dict(work(run, plan, job), attempt=run.id)
            wrapper = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path / "publication.json", wrapper)
            result = run.root / f"results-{job}.json"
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
    parser.add_argument("--prepare-data", type=Path)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--proposal", type=Path)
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
    if args.prepare_data:
        if args.decision is None or args.proposal is None:
            parser.error("preparation requires the bound accepted decision and proposal")
        print(json.dumps(prepare(reference(args.prepare_data), reference(args.decision), reference(args.proposal), args.output)))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires same-source software acceptance and the bound guardian policy")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, _, _ = load_plan(args.output)
    if not (args.output / "attempts" / "targets").exists() and shutil.disk_usage(args.output).free < INITIAL_FREE:
        raise BudgetStop("the complete prospective learned-relation storage envelope is required")
    result = panels.supervise(args.output, loader=load_plan, jobs=recovery_jobs(args.output), worker_module=MODULE,
                             executor_selector=selected_executor)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
