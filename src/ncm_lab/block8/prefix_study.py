"""Matched warm local/prefix continuation with owned resumable stage publications."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
import traceback

from . import panel_evaluation as panels
from .commitment_study import Run
from .concentration_plan import owned
from .coverage_scaling_study import metadata_admission
from .coverage_seed_study import verified_executor
from .curriculum import MeterView
from .interface_plan import fitting_numerics
from .interface_study import RESOURCE_SCHEMA, configure_fitting, ordinary_retirement, trusted_code_probe
from .mechanism import Run as TensorRun
from .prefix_plan import ARMS, INTAKE, JOBS, PASS_COUNTS, PER_MODEL, SCHEMA, SCOPES, WRITES, limits, prepare
from .prefix_storage import admission as disk_admission
from .spatial_input_plan import bounded_input
from .structured_eval.acceptance import validate
from .structured_eval.runtime import checked, raw, reference, source_identity
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash


MODULE = "ncm_lab.block8.prefix_study"
MODEL_LOADS = ("evaluation_model_loads", "diagnostic_model_loads", "fitting_model_loads",
               "target_model_loads", "export_model_loads")


class Intake:
    def __init__(self):
        self.bytes, self.files = 8 * 1024**2, 512

    def charge(self, *, read_bytes, files):
        self.bytes += read_bytes
        self.files += files
        if self.bytes > INTAKE["per_invocation"] or self.files > 3072:
            raise BudgetStop("finite prefix-study metadata intake exhausted")


def publication(root, name, plan, budget=None):
    """Verify the publication and closed owner before skipping a completed stage.

    Raw cases and tensors retain their bound native references. Consumers and
    the final audit verify payloads under their separately metered allowances.
    """
    root = Path(root)
    path = root / f"results-{name}.json"
    if not path.exists():
        return None
    ref = reference(path, budget)
    value = checked(ref, budget)["result"]
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", value["attempt"]):
        raise ValueError("an owned stage attempt identifier is required")
    owner = root / "attempts" / name / value["attempt"] / "receipt.json"
    if not owner.exists() or json.loads(raw(owner, budget=budget))["status"] != "completed":
        return None
    return owned(reference(root / "plan.json", budget), plan, name, ref, budget)


def _operational_view(path, name):
    module = ast.parse(Path(path).read_text())
    if name.endswith("interface_training.py"):
        before = ast.parse("metadata_cap = (16 if arm in GOAL_ARMS else 8) * 1024**2").body[0]
        after = ast.parse('metadata_cap = (16 if arm in GOAL_ARMS or "prefix_scan" in plan else 8) * 1024**2').body[0]
        sites = [node for node in ast.walk(module) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "metadata_cap" for target in node.targets)]
        if len(sites) != 1 or ast.dump(sites[0]) not in (ast.dump(before), ast.dump(after)):
            raise ValueError("the corpus-reader repair must retain its exact bounded admission")
        sites[0].value = before.value
    else:
        helpers = {"_operational_view", "_executor_changes", "selected_executor"}
        module.body = [node for node in module.body
                       if not (isinstance(node, ast.FunctionDef) and node.name in helpers)
                       and not (isinstance(node, ast.Import) and [alias.name for alias in node.names] == ["ast"])]

        class Normalize(ast.NodeTransformer):
            def visit_Call(self, node):
                if isinstance(node.func, ast.Name) and node.func.id == "selected_executor":
                    return ast.parse('plan["initial_executor"]', mode="eval").body
                if isinstance(node.func, ast.Attribute) and node.func.attr == "supervise":
                    node.keywords = [keyword for keyword in node.keywords if keyword.arg != "executor_selector"]
                return self.generic_visit(node)

        module = Normalize().visit(module)
    return ast.dump(module, include_attributes=False)


def _executor_changes(root, previous, executor):
    before, after = verified_executor(root, previous), verified_executor(root, executor)
    if set(before["files"]) != set(after["files"]):
        raise ValueError("corpus-reader recovery cannot add or remove implementation files")
    changes = {name: dict(before=before["files"][name], after=value)
               for name, value in after["files"].items() if value != before["files"][name]}
    if set(changes) != {"ncm_lab/block8/interface_training.py", "ncm_lab/block8/prefix_study.py"}:
        raise ValueError("only the bounded corpus reader and its recovery dispatch may change")
    for name in changes:
        if _operational_view(Path(before["source_root"]) / name, name) != _operational_view(
                Path(after["source_root"]) / name, name):
            raise ValueError("the reader repair changed model, data, optimization or measurements")
    return changes


def selected_executor(root, plan):
    root = Path(root)
    pointer = root / "executor-current.json"
    if not pointer.exists():
        return plan["initial_executor"]
    descriptor = checked(panels.small_json(pointer))
    failed = checked(descriptor["failed_gate"])
    if (descriptor["schema"] != SCHEMA + "_corpus_reader_recovery_v1"
            or descriptor["plan"] != reference(root / "plan.json")
            or descriptor["scientific_identity"] != plan["identity"]
            or descriptor["targets"] != reference(root / "results-targets.json")
            or publication(root, "targets", plan) is None
            or failed["status"] != "failed" or failed["name"] != "gate_local"
            or failed["plan"] != descriptor["plan"]
            or any(work["steps"] for work in failed["charged_work"])
            or failed["result"]["error"] != "ValueError: changed or over-budget panel dependency"
            or Path(descriptor["failed_gate"]["manifest"]).resolve()
                != root / "attempts/gate_local" / failed["attempt"] / "receipt.json"
            or not descriptor["reason"].strip()
            or descriptor["changes"] != _executor_changes(root, plan["initial_executor"], descriptor["executor"])):
        raise ValueError("the closed targets and diagnosed zero-update reader recovery are required")
    return descriptor["executor"]


class PrefixRun(Run):
    tensor = TensorRun.tensor

    def __init__(self, root, name, plan):
        super().__init__(root, name, plan)
        self.budget_scope = SCOPES[name]

    def start(self):
        panels.PanelRun.start(self)
        self.plan_ref = reference(self.root / "plan.json")
        self.meter = MeterView(self)

    def reserve(self, key, count):
        if key == "prefix_canvases":
            category = "fit" if self.name.startswith("train_") else (
                "gate" if self.name.startswith(("gate_", "restore_")) else
                "diagnostic" if self.name.startswith("diagnostics_") else "evaluation")
            self.reserve(category + "_prefix_canvases", count)
        if key in MODEL_LOADS:
            super().reserve("total_model_loads", count)
        if key in PER_MODEL.get(self.budget_scope, {}):
            super().reserve(self.budget_scope + "_" + key, count)
        super().reserve(key, count)

    def charge(self, **work):
        self.reserve("charged_steps", work.get("steps", 0))
        self.reserve("charged_source", work.get("source", 0))
        self.reserve("charged_answer_canvas", work.get("answer", 0) + work.get("canvas", 0))
        if self.name in PASS_COUNTS:
            self.reserve("evaluation_calls", work.get("steps", 0))
            self.reserve("evaluation_source_positions", work.get("source", 0))
        if self.name.startswith("diagnostics_"):
            self.reserve("diagnostic_source_positions", work.get("source", 0))
        if self.name == "targets":
            self.reserve("teacher_source_positions", work.get("source", 0))
        if self.name.startswith(("train_", "gate_", "restore_")):
            category = "fit" if self.name.startswith("train_") else "gate"
            self.reserve(category + "_source_positions", work.get("source", 0))
            if work.get("canvas"):
                self.reserve(category + "_native_calls", work.get("steps", 0))
                if category == "fit":
                    self.reserve("fit_canvas_positions", work["canvas"])
            elif work.get("source"):
                self.reserve(category + "_anchor_calls", work.get("steps", 0))
            elif work.get("steps"):
                self.reserve(category + "_backward_calls", work["steps"])
        panels.PanelRun.charge(self, **work)

    def storage(self, additional):
        for meter in self.meters:
            meter.check()
        disk_admission(self.root, self.plan, additional + 65536)
        own = panels.tree_bytes(self.path)
        scope = sum(panels.tree_bytes(self.root / "attempts" / job) for job in JOBS if SCOPES[job] == self.budget_scope)
        scope += sum(panels.tree_bytes(self.root / "evaluations" / job) for job in PASS_COUNTS if SCOPES[job] == self.budget_scope)
        if self.budget_scope == "shared":
            scope += panels.tree_bytes(self.root / "targets")
        if self.budget_scope in ARMS:
            scope += panels.tree_bytes(self.root / "diagnostics" / self.budget_scope)
        if (own + additional + 65536 > self.plan["limits"]["per_attempt_storage"]
                or scope + additional + 65536 > self.plan["limits"]["per_model_storage"]):
            raise BudgetStop("finite prefix-study attempt or scope storage allowance exhausted")


def load_plan(output):
    root = Path(output).resolve()
    ledger = root / "metadata-read-reservations.json"
    prior = json.loads(raw(ledger)) if ledger.exists() else dict(attempts={})
    if len(prior["attempts"]) >= 72:
        recovery = checked(reference(root / "recovery-intake.json"))
        if recovery["plan"] != reference(root / "plan.json") or recovery["normal_invocation_cap"] != 72:
            raise ValueError("the last eight intake invocations require an owned diagnosed recovery")
    metadata_admission(root, caps=INTAKE)
    budget = Intake()
    path = root / "plan.json"
    plan = json.loads(raw(path, budget=budget))
    if (plan["schema"] != SCHEMA or plan["origin"] != "real_model" or plan["limits"] != limits()
            or canonical_hash({key: value for key, value in plan.items() if key != "identity"}) != plan["identity"]
            or plan["fitting_numerics"] != fitting_numerics() or plan["optimization"]["steps"] != 768
            or plan["optimization"]["checkpoint_interval"] != 192 or plan["selected_recovery_bytes"] != 8174387520
            or plan["inventory"]["fp32_selected_parameters"] != 2165760
            or plan["write_scopes"] != SCOPES or plan["scope_write_limits"] != WRITES
            or plan["metadata_admission"] != INTAKE
            or any(key in plan for key in ("recovery_proof", "carried_target_cache", "source_only_preparation_rebind"))):
        raise ValueError("the complete immutable matched prefix-study contract is required")
    verified_executor(root, selected_executor(root, plan))
    for key in ("corpus", "draws", "checkpoint", "baseline", "baseline_plan"):
        bounded_input(plan[key], budget)
    for key in ("parent", "parent_audit", "relation_parent", "relation_audit", "preparation", "overlay"):
        bounded_input(plan["prefix_scan"][key], budget)
    for ref in plan["prefix_scan"]["rosters"].values():
        bounded_input(ref, budget)
    for key in ("decision", "proposal"):
        if reference(plan[key]["manifest"], budget) != plan[key]:
            raise ValueError("the frozen scientific registration changed")
    return path, plan, SimpleNamespace(max_stall_seconds=14400, intake=budget)


def remaining_jobs(root, plan, budget):
    complete = [publication(root, job, plan, budget) is not None for job in JOBS]
    first = next((index for index, done in enumerate(complete) if not done), len(JOBS))
    if any(complete[first:]):
        raise ValueError("an out-of-order publication cannot authorize resumed dispatch")
    return JOBS[first:]


def work(run, plan, job):
    if job == "targets":
        from .prefix_training import targets

        run.reserve("trusted_fixture_calls", 1)
        trusted_code_probe(run, plan)
        run.reserve("target_model_loads", 2)
        return targets(run, plan)
    if job.startswith("retire_"):
        return ordinary_retirement(run, plan, job.removeprefix("retire_"))
    if job == "share_local":
        from .prefix_storage import share_local

        return share_local(run, plan, publication(run.root, "train_local", plan),
                           publication(run.root, "retire_train_local", plan))
    if job in PASS_COUNTS:
        from .prefix_evaluation import evaluate

        if job.endswith("legacy"):
            run.reserve("trusted_fixture_calls", 1)
            trusted_code_probe(run, plan)
        return evaluate(run, plan, job)
    if job.startswith("diagnostics_"):
        from .prefix_diagnostics import execute

        return execute(run, plan, job.removeprefix("diagnostics_"),
                       publication(run.root, "train_" + job.removeprefix("diagnostics_"), plan))
    if job == "compare":
        from .prefix_comparison import compare

        return compare(run, plan)
    from .interface_training import fit, ordinary_recovery_gate, setup

    action, arm = job.split("_", 1)
    if arm not in ARMS or action not in ("gate", "restore", "train"):
        raise ValueError("a fixed separately owned fitting route is required")
    labels = publication(run.root, "targets", plan)
    if (labels["fresh_targets"], labels["reused_targets"], len(labels["targets"])) != (512, 1687, 2199):
        raise ValueError("both fits require the identical complete frozen target mapping")
    staging = dict(gate=1, restore=0, train=2)[action]
    if action == "train" and (run.root / ("recovery-" + arm + ".json")).exists():
        staging = 1
    run.reserve("fitting_model_loads", 1)
    context = setup(run, plan, arm, staging_copies=staging)
    draws = bounded_input(plan["draws"])
    target_ref = reference(run.root / "results-targets.json")
    if action == "train":
        return dict(fit(run, context, draws, labels, target_ref), training_arm=arm)
    predecessor = publication(run.root, "gate_" + arm, plan) if action == "restore" else None
    return ordinary_recovery_gate(run, context, draws, labels, target_ref, predecessor)


def worker(output, job):
    from .structured_eval.serialization_execution import validate_resource_policy

    with panels.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if job not in JOBS or implementation_hash() != checked(selected_executor(path.parent, plan))["sha256"]:
            raise ValueError("the worker must execute its registered job and exact frozen source")
        validate(checked(reference(os.environ["NCM_COPY_ACCEPTANCE"])), source_identity())
        budget = policy.intake
        if publication(path.parent, job, plan, budget):
            return 0
        if any(publication(path.parent, name, plan, budget) is None for name in JOBS[:JOBS.index(job)]):
            raise ValueError("every preceding owned stage must complete before the next begins")
        if len(list((path.parent / "attempts" / job).glob("*"))) >= 2:
            raise BudgetStop("the single diagnosed stage retry is exhausted")
        run, status, value = PrefixRun(path.parent, job, plan), "failed", None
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
            result_path = run.root / ("results-" + job + ".json")
            run.save(result_path, wrapper, replace=result_path.exists())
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
        print(json.dumps(prepare(reference(args.prepare_from), args.output)))
        return 0
    if args.acceptance is None or args.resource_policy is None:
        parser.error("execution requires same-source validation and the bound independent guardian")
    os.environ["NCM_COPY_ACCEPTANCE"] = str(args.acceptance.resolve())
    os.environ["NCM_COPY_RESOURCE_POLICY"] = str(args.resource_policy.resolve())
    _, plan, policy = load_plan(args.output)
    if not (args.output / "storage-baseline.json").exists() or shutil.disk_usage(args.output).free < 30000000000:
        raise BudgetStop("the sealed physical storage admission and free reserve are required")
    pending = remaining_jobs(args.output, plan, policy.intake)
    if not pending:
        print(json.dumps(dict(status="completed", plan=reference(args.output / "plan.json"),
                              completed=list(JOBS), model_work=0)))
        return 0
    result = panels.supervise(args.output, loader=load_plan, jobs=pending,
                              worker_module=MODULE, storage_check=disk_admission, executor_selector=selected_executor)
    print(json.dumps(result))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
