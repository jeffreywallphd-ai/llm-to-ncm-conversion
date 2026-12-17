"""Gated complete-answer learning and controlled native block curriculum."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import traceback

from ncm_lab.block8 import mechanism as shared
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.curriculum_data import build_corpus, draw_plan, validate_corpus
from ncm_lab.block8.config import Training
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = "block8_complete_answer_curriculum_v1"
MODULE = "ncm_lab.block8.curriculum"
JOBS = ("targets", "gate", "baseline", "direct", "curriculum", "compare")


@dataclass(frozen=True)
class Policy:
    gate_steps: int = 400
    steps: int = 500
    gate_interval: int = 25
    validation_interval: int = 125
    checkpoint_interval: int = 100
    gate_checkpoint_interval: int = 50
    curriculum_first: int = 200
    curriculum_second: int = 350
    blocks_per_update: int = 4
    train_per_family: int = 32
    dev_per_family: int = 8
    intermediate_dev: int = 32
    generation_cap: int = 128
    minimum_gate: int = 15
    require_all_code: bool = True
    consecutive_gate: int = 2
    seed: int = 20261203
    bootstrap_resamples: int = 10000
    shard_bytes: int = 67108864
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "require_all_code":
                if type(value) is not bool:
                    raise ValueError("explicit code gate required")
            elif type(value) is not int or value < (0 if key == "minimum_gate" else 1):
                raise ValueError("finite curriculum policy required")
        if (self.gate_steps > 400 or self.steps > 500 or self.generation_cap > 128 or self.generation_cap % 8
                or self.blocks_per_update > 4 or self.train_per_family > 32 or self.dev_per_family > 8
                or self.intermediate_dev > 32 or not 0 < self.curriculum_first <= self.curriculum_second <= self.steps
                or self.minimum_gate > 16 or self.max_attempts > 2 or self.max_stall_seconds > 14400
                or self.bootstrap_resamples > 10000 or not 1024 <= self.shard_bytes <= 67108864):
            raise ValueError("curriculum policy exceeds reviewed bounds")

    def optimization(self, gate=False):
        total = self.gate_steps if gate else self.steps
        return Training(steps=total, accumulation=self.blocks_per_update,
            learning_rate=1e-5 if gate else 2e-6, new_learning_rate=1e-4 if gate else 2e-5,
            warmup_steps=min(20 if gate else 50, total - 1),
            checkpoint_interval=self.gate_checkpoint_interval if gate else self.checkpoint_interval,
            validation_interval=self.gate_interval if gate else self.validation_interval, shard_bytes=self.shard_bytes)


class MultiWrites:
    def __init__(self, writers):
        self.writers = writers

    @contextmanager
    def account(self, path, estimate):
        with ExitStack() as stack:
            for writer in self.writers:
                stack.enter_context(writer.account(path, estimate))
            yield


class MeterView:
    def __init__(self, run):
        self.run = run
        self.budget = run.meters[0].budget
        self.write_meter = MultiWrites(run.writers)

    def check(self):
        for meter in self.run.meters:
            meter.check()

    def check_disk(self, additional=0):
        self.run.storage(additional)

    def charge(self, **work):
        self.run.charge(**work)


class Run(shared.Run):
    def start(self):
        super().start()
        self.plan_ref = reference(self.root / "plan.json")
        self.meter = MeterView(self)

    def charge_logical(self, size):
        for writer in self.writers:
            runtime.logical_write(writer, size)

    def save_json(self, path, value):
        self.save(path, value)


def make_plan(parent, output, policy=Policy(), fixture_corpus=None):
    from ncm_lab.block8.opd import load_plan as old_plan
    from ncm_lab.block8.probe_quality import sandbox_identity
    from ncm_lab.teacher.model import load_tokenizer
    parent, output = Path(parent).resolve(), Path(output).resolve()
    _, prior, _ = old_plan(parent)
    settings = read(runtime.checked(prior["parent_settings"]))
    fixture = settings["model"].get("fixture", False)
    if not fixture and (policy != Policy() or fixture_corpus):
        raise ValueError("real gate and experiment policy cannot be weakened")
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, old, _ = load_plan(output)
            if old["inputs"]["parent"] != reference(parent / "plan.json") or old["policy"] != asdict(policy):
                raise ValueError("immutable curriculum inputs changed")
            return path
        corpus = read(fixture_corpus) if fixture_corpus else build_corpus(load_tokenizer(settings["model"]),
            prior["eos_ids"][0], train_per_family=policy.train_per_family,
            dev_per_family=policy.dev_per_family, seed=policy.seed, fixture=fixture)
        validate_corpus(corpus)
        if bool(corpus["fixture"]) != bool(fixture):
            raise ValueError("fixture tasks cannot enter a research run")
        if corpus["template_sha256"] != read(runtime.checked(prior["dataset"]))["template_sha256"]:
            raise ValueError("original model chat template required")
        corpus_path = output / "corpus.json"
        write_json(corpus_path, corpus, exclusive=True)
        core = dict(inputs=dict(parent=reference(parent / "plan.json"), settings=prior["parent_settings"]),
            checkpoint=prior["checkpoint"], codec=prior["codec"], original_dataset=prior["dataset"],
            teacher=prior["teacher"], corpus=reference(corpus_path), eos_ids=prior["eos_ids"],
            asset_root=prior["asset_root"], origin="software_fixture" if fixture else "algorithmic_complete_answer_study",
            initial_executor=runtime.snapshot(output), policy=asdict(policy), jobs=list(JOBS),
            draws=draw_plan(corpus, policy.steps, policy.seed, blocks_per_update=policy.blocks_per_update),
            gate_draws=draw_plan(corpus, policy.gate_steps, policy.seed + 1, True, policy.blocks_per_update),
            sandbox=sandbox_identity(), reserve_free_bytes=1 if fixture else 50000000000,
            retention=dict(latest_full_recoveries_per_active_stage=1, retire_optimizer_after_successful_export=True,
                preserve_failed_attempts=True, scope="Only obsolete recoveries created by this new experiment; never earlier runs."),
            supervision=dict(native="Hard CE on committed prefix; all8slots and32updates physical",
                latent="Pointwise frozen teacher causal P-1+j states through original FP32 codec; all16 losses on valid committed positions",
                ar="0.1 reference causal CE; latent coefficient0.1; per-gold-position normalization",
                pairing="Same parent/block and absolute supervised token positions per optimizer update; terminal EOS matched exactly",
                curriculum="2tokens for200updates,4through350,8through500; direct arm8throughout",
                targets_outside_forward=True, teacher_forced_training=True, evaluation="Prompt-only full-answer greedy rollouts"),
            clock_policy="Four-hour durable-progress inactivity with elapsed observations, no absolute-hour cutoff",
            limits=dict(per_attempt_calls=200000, per_model_calls=400000, aggregate_calls=1000000,
                per_attempt_source_positions=150000000, per_model_source_positions=300000000, aggregate_source_positions=800000000,
                per_attempt_answer_canvas=3000000, per_model_answer_canvas=6000000, aggregate_answer_canvas=15000000,
                per_attempt_storage=340000000000, per_model_storage=680000000000, aggregate_storage=380000000000,
                per_attempt_writes=1200000000000, per_model_writes=2400000000000, aggregate_writes=4000000000000,
                max_worker_log_bytes=32 * 1024**2))
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema=SCHEMA + "_resolved", **core), exclusive=True)
        value = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        value["identity"] = canonical_hash(value)
        write_json(output / "plan.json", value, exclusive=True)
        return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("curriculum plan changed")
    core = {k: v for k, v in raw.items() if k not in {"schema", "resolved_config"}}
    if read(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA + "_resolved", **core):
        raise ValueError("resolved curriculum configuration changed")
    for ref in [*plan["inputs"].values(), plan["checkpoint"], plan["codec"], plan["original_dataset"],
                plan["corpus"], plan["initial_executor"]]:
        runtime.checked(ref)
    policy = Policy(**plan["policy"])
    corpus = read(runtime.checked(plan["corpus"]))
    validate_corpus(corpus)
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    if bool(settings["model"].get("fixture")) != bool(corpus["fixture"]):
        raise ValueError("fixture and real corpus scope differ")
    if plan["origin"] != "software_fixture" and corpus["counts"] != dict(train=512, dev=128, gate=16):
        raise ValueError("real corpus counts differ")
    if plan["jobs"] != list(JOBS) or (plan["origin"] != "software_fixture" and policy != Policy()):
        raise ValueError("curriculum semantics changed")
    if plan["draws"] != draw_plan(corpus, policy.steps, policy.seed, blocks_per_update=policy.blocks_per_update):
        raise ValueError("paired draw schedule changed")
    if plan["gate_draws"] != draw_plan(corpus, policy.gate_steps, policy.seed + 1, True, policy.blocks_per_update):
        raise ValueError("held-in draw schedule changed")
    return path, plan, policy


def result(root, name, plan):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    value = runtime.small_json(path)
    if value["plan_identity"] != plan["identity"] or canonical_hash(value["result"]) != value["sha256"]:
        raise ValueError("curriculum result changed")
    for ref in value["result"].get("artifacts", []):
        runtime.checked(ref)
    return value["result"]


def _operational_view(path, name):
    """Require all scientific code to remain identical across this recovery patch."""
    import ast
    allowed = {
        "ncm_lab/block8/panel_evaluation.py": {"tree_bytes"},
        "ncm_lab/block8/curriculum.py": {
            "_operational_view", "_executor_changes", "selected_executor", "update_executor", "execute_job", "main"},
    }
    module = ast.parse(Path(path).read_text())
    nodes = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in allowed[name]:
            continue
        if name.endswith("panel_evaluation.py") and isinstance(node, ast.Import):
            node.names = [alias for alias in node.names if alias.name != "stat"]
            if not node.names:
                continue
        nodes.append(node)
    module.body = nodes
    return ast.dump(module, include_attributes=False)


def _executor_changes(previous, executor):
    before = runtime.small_json(runtime.checked(previous))
    after = runtime.small_json(runtime.checked(executor))
    if set(before["files"]) != set(after["files"]):
        raise ValueError("recovery executor cannot add or remove scientific source files")
    changed = {name: dict(before=before["files"][name], after=sha)
               for name, sha in after["files"].items() if sha != before["files"][name]}
    allowed = {"ncm_lab/block8/panel_evaluation.py", "ncm_lab/block8/curriculum.py"}
    if not set(changed) <= allowed:
        raise ValueError("recovery executor changed code outside the reviewed bookkeeping/dispatch correction")
    for name in changed:
        paths = [Path(value["source_root"]) / name for value in (before, after)]
        if any(runtime.digest(p) != value["files"][name] for p, value in zip(paths, (before, after), strict=True)):
            raise ValueError("reviewed executor source changed")
        if _operational_view(paths[0], name) != _operational_view(paths[1], name):
            raise ValueError("recovery executor changed scientific configuration or model logic")
    return changed


def selected_executor(root, plan):
    pointer = Path(root) / "executor-current.json"
    if not pointer.exists():
        return plan["initial_executor"]
    value = runtime.small_json(runtime.checked(read(pointer)))
    if (value.get("schema") != SCHEMA + "_operational_recovery"
            or value["plan"] != reference(Path(root) / "plan.json") or not value["reason"].strip()
            or value["changes"] != _executor_changes(plan["initial_executor"], value["executor"])):
        raise ValueError("reviewed recovery executor differs from the immutable scientific contract")
    runtime.checked(value["previous"])
    return value["executor"]


def update_executor(output, reason):
    if not reason.strip():
        raise ValueError("specific operational recovery reason required")
    with runtime.kernel_lock(Path(output) / "writer.lock"), runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, _ = load_plan(output)
        previous = selected_executor(path.parent, plan)
        executor = runtime.snapshot(path.parent)
        changes = _executor_changes(plan["initial_executor"], executor)
        if executor == previous:
            return previous
        sha = read(runtime.checked(executor))["sha256"]
        destination = path.parent / "executor-revisions" / (sha + ".json")
        value = dict(schema=SCHEMA + "_operational_recovery", plan=reference(path), previous=previous,
            executor=executor, reason=reason, changes=changes,
            scope="Bookkeeping and recovery dispatch only; immutable policy, data, model, optimizer, scorer, budgets and outcomes preserved.")
        if destination.exists():
            if read(destination) != value:
                raise ValueError("immutable executor recovery revision already exists")
        else:
            write_json(destination, value, exclusive=True)
        from ncm_lab.runtime.io import atomic_json
        atomic_json(path.parent / "executor-current.json", reference(destination))
        return reference(destination)


def gate_hook(root, name, plan):
    if name == "gate" and not result(root, name, plan)["gate_passed"]:
        return dict(status="gate_failed", reason="Complete-answer gate did not pass within fixed updates; arms remain unlaunched.")


def monitor(output, max_polls=100000):
    """Bounded polling, emitting only changed stages/work/optimizer steps."""
    import time
    from ncm_lab.monitoring.step_progress import format_step
    root = Path(output)
    marker, read_bytes, printed = None, 0, 0
    for _ in range(max_polls):
        path = root / "status.json"
        if not path.exists():
            value = dict(status="not_started")
        else:
            read_bytes += path.stat().st_size
            value = runtime.small_json(path)
        stage = value.get("stage")
        path = root / f"progress-{stage}.json"
        progress = runtime.small_json(path) if path.exists() else {}
        read_bytes += path.stat().st_size if path.exists() else 0
        signature = canonical_hash([value, progress])
        if signature != marker:
            marker = signature
            if progress.get("event") == "optimizer_step":
                metric_path = root / "attempts" / stage / progress["attempt"] / "metrics.jsonl"
                with metric_path.open("rb") as stream:
                    stream.seek(max(0, metric_path.stat().st_size - 65536))
                    data = stream.read()
                read_bytes += len(data)
                metric = json.loads(data.splitlines()[-1])
                text = format_step(stage, metric, progress["target"], attempt=progress["attempt"])
            else:
                text = json.dumps(dict(status=value["status"], stage=stage, **{k: v for k, v in progress.items()
                    if k in {"event", "step", "completed", "total", "commit_tokens", "passed", "consecutive", "summary"}}))
            printed += len(text.encode())
            if read_bytes > 1024**3 or printed > 16 * 1024**2:
                raise BudgetStop("finite monitor read/output allowance exhausted")
            print(text, flush=True)
        if read_bytes > 1024**3:
            raise BudgetStop("finite monitor read allowance exhausted")
        if value["status"] in {"completed", "gate_failed", "failed", "budget_stopped"}:
            return value
        time.sleep(5)
    raise BudgetStop("finite monitor poll allowance exhausted")


def execute_job(output, name):
    from ncm_lab.block8.curriculum_training import targets, train, baseline, compare
    if name not in JOBS:
        raise ValueError("known bounded curriculum job required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(selected_executor(path.parent, plan)))["sha256"]:
            raise ValueError("use frozen curriculum executor")
        if result(path.parent, name, plan):
            return 0
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite curriculum attempts exhausted")
        if name in {"baseline", "direct", "curriculum", "compare"}:
            gate = result(path.parent, "gate", plan)
            if not gate or not gate["gate_passed"]:
                raise ValueError("complete-answer gate must pass before arm work")
        run = Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            if name == "targets":
                value = targets(run, plan)
            elif name in {"gate", "direct", "curriculum"}:
                value = train(run, plan, policy, name)
            elif name == "baseline":
                value = baseline(run, plan, policy)
            else:
                value = compare(run, plan, policy)
            run.save(path.parent / f"results-{name}.json", dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-policy", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-corpus", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--update-executor", metavar="REASON", help="Register a reviewed bookkeeping-only recovery patch")
    args = parser.parse_args(argv)
    try:
        if args.monitor:
            monitor(args.output)
            return 0
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.parent:
            make_plan(args.parent, args.output, Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy(), args.fixture_corpus)
        else:
            load_plan(args.output)
        if args.update_executor:
            print(json.dumps(dict(executor_revision=update_executor(args.output, args.update_executor))), flush=True)
        if not args.execute:
            print(json.dumps(dict(status="planned", model_work_started=False)))
            return 0
        value = runtime.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE,
                                  completion_hook=gate_hook, executor_selector=selected_executor)
        return 0 if value["status"] in {"completed", "gate_failed"} else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
