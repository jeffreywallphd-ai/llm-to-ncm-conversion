"""Separate immutable development-panel evaluation; planning never loads a model."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
import uuid

from ncm_lab.block8.panel_statistics import DOMAINS, MODELS, analyze
from ncm_lab.block8.config import BLOCK_CONTRACT
from ncm_lab.config.architecture import Architecture
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import atomic_json, canonical_hash, digest, implementation_hash, read, reference, write_json
from ncm_lab.stage1.io import WriteMeter

SCHEMA = "block8_expanded_panel_plan_v1"
EXPORT = "hierarchical_block8_generator_export_v1"
JOBS = (*MODELS, "compare")
MAX_INPUT_BYTES = 64 * 1024**2
RECEIPT_BYTES = 65536


@dataclass(frozen=True)
class PanelPolicy:
    cases_per_domain: int = 256
    max_new_tokens: int = 1024
    bootstrap_resamples: int = 10000
    seed: int = 20261202
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("positive finite panel policy required")
        if (self.cases_per_domain > 256 or self.max_new_tokens > 1024 or self.max_new_tokens % 8
                or self.bootstrap_resamples > 10000 or self.max_attempts > 2 or self.max_stall_seconds > 14400):
            raise ValueError("panel policy exceeds finite limits")


@contextmanager
def kernel_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(event="waiting_for_panel_writer", lock=str(path))), flush=True)
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class KernelMeter(Meter):
    @contextmanager
    def transaction(self):
        with kernel_lock(self.lock):
            state = read(self.path) if self.path.exists() else {}
            yield state
            atomic_json(self.path, state)


class KernelWrites(WriteMeter):
    @contextmanager
    def transaction(self):
        with kernel_lock(self.path.with_suffix(".lock")):
            state = read(self.path) if self.path.exists() else dict(schema="stage1_write_ledger_v1",
                caps=self.settings, attempts={}, reservations={}, written_bytes=0)
            if state["caps"] != self.settings:
                raise ValueError("panel write caps changed")
            yield state
            atomic_json(self.path, state)


def small_json(path, maximum=4 * 1024**2):
    path = Path(path)
    if path.stat().st_size > maximum:
        raise ValueError("panel metadata exceeds input byte cap")
    return json.loads(path.read_text())


def checked(ref, maximum=8 * 1024**2):
    if not isinstance(ref, dict) or ref.get("schema") != "native_reference_v1":
        raise ValueError("explicit immutable manifest reference required; no pending/fallback models")
    path = Path(ref["manifest"])
    if not path.is_absolute() or path.stat().st_size > maximum or digest(path) != ref["sha256"]:
        raise ValueError("changed or over-budget panel dependency")
    return path


def _tokens(value, maximum, vocab):
    if (not isinstance(value, list) or not 1 <= len(value) <= maximum
            or any(type(t) is not int or not 0 <= t < vocab for t in value)):
        raise ValueError("actual nonempty bounded token IDs required")


def load_panel(path, settings, policy, vocab):
    """Hash every linked small artifact; reconstruct selected parents without opening test/SQLite."""
    path = Path(path).resolve()
    panel = small_json(path)
    if (panel.get("schema") != "block8_expanded_development_panel_v1"
            or panel.get("locked_test_used") is not False or panel.get("model_outputs_consulted") is not False
            or panel.get("references_are_independent_verified_gold") is not False
            or panel.get("cases") != 3 * policy.cases_per_domain):
        raise ValueError("frozen development-only panel required")
    artifacts = panel["artifacts"]
    if set(artifacts) != {"selection_policy", "cases", "prompts", "references", "inspection_ledger"}:
        raise ValueError("complete panel artifact set required")
    total = 0
    for ref in artifacts.values():
        p = Path(ref["path"]).resolve()
        size = p.stat().st_size
        total += size
        if (not p.is_relative_to(path.parent) or size != ref["bytes"] or size > 16 * 1024**2
                or total > MAX_INPUT_BYTES or digest(p) != ref["sha256"]):
            raise ValueError("changed or over-budget linked panel artifact")

    def rows(name):
        result = [json.loads(line) for line in Path(artifacts[name]["path"]).read_text().splitlines()]
        if len(result) != panel["cases"] or len({r["case_id"] for r in result}) != len(result):
            raise ValueError("panel case count/identity differs")
        return result

    cases, prompts, references = rows("cases"), rows("prompts"), rows("references")
    prompt_map, refs = {r["case_id"]: r for r in prompts}, {r["case_id"]: r for r in references}
    if set(prompt_map) != set(refs) or set(refs) != {c["case_id"] for c in cases}:
        raise ValueError("prompt/reference alignment differs")
    if len({c["group_id"] for c in cases}) != len(cases) or len({c["prompt_sha256"] for c in cases}) != len(cases):
        raise ValueError("duplicate conversation/prompt in panel")
    dataset = small_json(checked(panel["source_dataset"]))
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    limits = settings["data"]
    if any(type(limits[key]) is not int or not 1 <= limits[key] <= maximum for key, maximum in
           (("max_prompt_tokens", 512), ("max_answer_tokens", 1024), ("max_context_tokens", 1536))):
        raise ValueError("bounded prompt/reference/context limits required")
    coverage = dict(math_scalar_reference_agreement_eligible=0, python_syntax_eligible=0)
    for case in cases:
        key = case["case_id"]
        if not isinstance(key, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key) is None:
            raise ValueError("safe panel case identifier required")
        prompt, ref = prompt_map[key], refs[key]
        if set(prompt) != {"case_id", "prompt_ids"} or not ref.get("scoring_only") or not ref.get("never_pass_to_generator_forward"):
            raise ValueError("separate prompt-only and scoring-only artifacts required")
        ids, answer = prompt["prompt_ids"], ref["answer_ids"]
        _tokens(ids, limits["max_prompt_tokens"], vocab)
        _tokens(answer, limits["max_answer_tokens"], vocab)
        if (len(ids) != case["prompt_tokens"] or len(answer) != case["reference_tokens"]
                or len(ids) + max(len(answer), policy.max_new_tokens) > limits["max_context_tokens"]
                or answer[-1] not in eos or any(t in eos for t in answer[:-1])
                or canonical_hash(ids) != case["prompt_sha256"]
                or case["domain"] not in DOMAINS or case["length_band"] not in {"short", "medium", "long"}
                or case["model_template_sha256"] != dataset["template_sha256"]
                or ref["provenance"]["template_sha256"] != dataset["template_sha256"]):
            raise ValueError("panel lengths/EOS/template/identity differ")
        parent = dict(original_id=case["original_id"], group_id=case["group_id"], split="dev",
            source_type=case.get("source_type", "reference"), prompt_ids=ids, answer_ids=answer,
            eos_genuine=True, censored=False, provenance=ref["provenance"], schema="native_answer_example_v1")
        if canonical_hash(parent) != case["record_sha256"]:
            raise ValueError("panel selected parent record changed")
        scope = case["scoring_scope"]
        if any(scope.get(k) is not False for k in ("independently_verified_math_gold", "trusted_code_unit_tests", "instruction_rubric")):
            raise ValueError("unsupported independent quality labels")
        scalar, syntax = scope["math_scalar_reference_agreement"], scope["python_syntax"]
        if (type(scalar) is not bool or (syntax is not None and type(syntax) is not bool)
                or (case["domain"] == "code" and type(syntax) is not bool)
                or (scalar and case["domain"] != "math") or (syntax and case["domain"] != "code")):
            raise ValueError("outcome-independent scoring scope differs")
        coverage["math_scalar_reference_agreement_eligible"] += scalar
        coverage["python_syntax_eligible"] += bool(syntax)
    if (coverage != panel["coverage"] or any(sum(c["domain"] == d for c in cases) != policy.cases_per_domain for d in DOMAINS)
            or panel["counts"]["domain"] != {d: policy.cases_per_domain for d in DOMAINS}):
        raise ValueError("panel domain quotas/metric coverage differ")
    if not settings["model"].get("fixture") and (policy.cases_per_domain != 256 or policy.max_new_tokens != 1024
            or coverage != dict(math_scalar_reference_agreement_eligible=207, python_syntax_eligible=174)):
        raise ValueError("real expanded panel must preserve768 cases,1024 cap and207/174 eligibility")
    return panel, cases, prompt_map, refs


def validate_models(models_path, settings, panel_path, policy):
    value = small_json(models_path)
    if value.get("schema") != "block8_panel_models_v1" or set(value.get("models", {})) != set(MODELS):
        raise ValueError("explicit original20k/offline500/onpolicy500 export references required")
    models = value["models"]
    metadata, manifests = {}, {}
    for name in MODELS:
        manifest = small_json(checked(models[name]))
        meta = manifest["metadata"]
        arch = Architecture(**meta["architecture"])
        config = meta["backbone_config"]
        if (manifest.get("schema") != EXPORT or meta.get("model_family") != EXPORT
                or canonical_hash(meta) != manifest["identity"] or arch.canvas != 8
                or len(arch.resolutions) != 32 or arch.blocks != 36 or meta["architecture"] != settings["architecture"]
                or meta["block_contract"] != BLOCK_CONTRACT
                or meta["dtype"] != settings["dtype"] or not 1 <= config["vocab_size"] <= 200000
                or not 1 <= config["hidden_size"] <= 8192 or config["num_hidden_layers"] != 36
                or config.get("model_type") != "qwen3" or config["max_position_embeddings"] < settings["data"]["max_context_tokens"]
                or meta["model_spec"].get("fixture", False) != settings["model"].get("fixture", False)):
            raise ValueError("bounded matching native export geometry/dtype/vocabulary required")
        if settings["model"].get("fixture"):
            if (settings["device"] != "cpu" or config["hidden_size"] > 128
                    or config["intermediate_size"] > 512 or config["vocab_size"] > 1024):
                raise ValueError("software fixtures must be tiny CPU models")
        elif (meta["model_spec"]["model_id"] != "Qwen/Qwen3-8B"
              or tuple(config.get(k) for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size"))
              != (4096, 12288, 36, 32, 8, 128, 151936)):
            raise ValueError("this protocol requires the bounded original Qwen3-8B backbone")
        weights = checked(manifest["weights"])
        if not weights.resolve().is_relative_to(checked(models[name]).parent.resolve()):
            raise ValueError("model weights escape export")
        metadata[name], manifests[name] = meta, manifest
    anchor = metadata["original20k"]
    for key in ("model_id", "revision", "tokenizer_revision", "fixture", "thinking", "eos_ids"):
        if anchor["model_spec"].get(key) != settings["model"].get(key):
            raise ValueError("settings/model identity or EOS differ")
    for name in MODELS:
        if any(metadata[name][k] != anchor[k] for k in ("architecture", "model_spec", "template_sha256", "dtype", "backbone_config", "block_contract")) or manifests[name]["tokenizer_files"] != manifests["original20k"]["tokenizer_files"]:
            raise ValueError("models must share tokenizer,backbone,template,dtype and native geometry")
    if not settings["model"].get("fixture"):
        if len({m["sha256"] for m in models.values()}) != 3 or anchor["selected_step"] != 20000:
            raise ValueError("three distinct fixed original20k/500 exports required")
        for name, arm in (("offline500", "offline"), ("onpolicy500", "onpolicy")):
            meta = metadata[name]
            if (meta["selected_step"] != 500 or meta["base_completed_steps"] != 20000
                    or meta["cumulative_completed_steps"] != 20500 or meta["training_arm"] != arm
                    or meta["parent_checkpoint"] != models["original20k"]):
                raise ValueError("continuation export lineage/fixed500 identity differs")
        if metadata["offline500"]["opd_plan"] != metadata["onpolicy500"]["opd_plan"]:
            raise ValueError("continuation arms came from different recipes")
    panel, cases, prompts, refs = load_panel(panel_path, settings, policy, anchor["backbone_config"]["vocab_size"])
    dataset = small_json(checked(panel["source_dataset"]))
    if anchor["template_sha256"] != dataset["template_sha256"] or dataset["architecture"] != anchor["architecture"]:
        raise ValueError("model/panel template or architecture differs")
    for key in ("model_id", "revision", "tokenizer_revision", "fixture", "thinking", "eos_ids"):
        if dataset["model"].get(key) != anchor["model_spec"].get(key):
            raise ValueError("panel source model/tokenizer identity differs")
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    if any(type(t) is not int or not 0 <= t < anchor["backbone_config"]["vocab_size"] for t in eos) or not eos:
        raise ValueError("bounded genuine EOS IDs required")
    return models, dataset, (panel, cases, prompts, refs)


def snapshot(output):
    package = Path(__file__).resolve().parents[1]
    sha = implementation_hash()
    target = Path(output) / "executors" / sha
    files = sorted(package.rglob("*.py"))
    if sum(p.stat().st_size for p in files) > 16 * 1024**2 or len(files) > 2000:
        raise BudgetStop("finite executor snapshot allowance exhausted")
    names = {}
    for source in files:
        relative = Path("ncm_lab") / source.relative_to(package)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and digest(destination) != digest(source):
            raise ValueError("executor snapshot changed")
        if not destination.exists():
            shutil.copy2(source, destination)
        names[str(relative)] = digest(destination)
    for name in ("LICENSE", "NOTICE"):
        source = package.parents[1] / name
        if source.exists():
            shutil.copy2(source, target / name)
            names[name] = digest(target / name)
    path = target / "manifest.json"
    value = dict(schema="block8_panel_executor_v1", sha256=sha, source_root=str(target.resolve()), files=names)
    if path.exists():
        if read(path) != value:
            raise ValueError("executor snapshot manifest changed")
    else:
        write_json(path, value, exclusive=True)
    return reference(path)


def make_plan(panel, models, settings, output, policy=PanelPolicy(), asset_root=None):
    output = Path(output).resolve()
    settings_value = small_json(settings)
    model_refs, _, panel_data = validate_models(models, settings_value, panel, policy)
    inputs = dict(panel=reference(panel), models=reference(models), settings=reference(settings))
    if (output / "plan.json").exists():
        _, existing, _ = load_plan(output)
        if existing["inputs"] != inputs or existing["policy"] != asdict(policy):
            raise ValueError("sealed panel plan inputs/policy changed")
        return output / "plan.json"
    output.mkdir(parents=True, exist_ok=True)
    with kernel_lock(output / "writer.lock"):
        source = snapshot(output)
        core = dict(inputs=inputs, models=model_refs, dataset=panel_data[0]["source_dataset"],
            policy=asdict(policy), initial_executor=source, asset_root=str(Path(asset_root or Path.cwd()).resolve()),
            origin="software_fixture" if settings_value["model"].get("fixture") else "real_model",
            clock_policy="fullBlock8 elapsed observations plus four-hour durable-progress inactivity; no fixed hour cutoff",
            limits=dict(per_attempt_calls=250000, per_model_calls=500000, aggregate_calls=1500000,
                per_attempt_source_positions=300000000, per_model_source_positions=600000000,
                aggregate_source_positions=1800000000, per_attempt_answer_canvas=1000000,
                per_model_answer_canvas=2000000, aggregate_answer_canvas=6000000,
                per_attempt_storage=256 * 1024**2, per_model_storage=512 * 1024**2,
                aggregate_storage=1536 * 1024**2, per_attempt_writes=512 * 1024**2,
                per_model_writes=1024**3, aggregate_writes=2 * 1024**3, max_worker_log_bytes=8 * 1024**2))
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema="block8_panel_resolved_config_v1", **core), exclusive=True)
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        plan["identity"] = canonical_hash(plan)
        write_json(output / "plan.json", plan, exclusive=True)
    return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = small_json(path)
    content = dict(plan)
    identity = content.pop("identity")
    if plan["schema"] != SCHEMA or canonical_hash(content) != identity:
        raise ValueError("immutable expanded-panel plan changed")
    core = {k: v for k, v in content.items() if k not in {"schema", "resolved_config"}}
    if small_json(checked(plan["resolved_config"])) != dict(schema="block8_panel_resolved_config_v1", **core):
        raise ValueError("resolved panel configuration changed")
    for ref in plan["inputs"].values():
        checked(ref)
    checked(plan["initial_executor"])
    policy = PanelPolicy(**plan["policy"])
    models, _, _ = validate_models(checked(plan["inputs"]["models"]), small_json(checked(plan["inputs"]["settings"])),
                                  checked(plan["inputs"]["panel"]), policy)
    if models != plan["models"]:
        raise ValueError("frozen models changed")
    return path, plan, policy


def phase_budget(plan, model=False):
    limits = plan["limits"]
    prefix = "per_model" if model else "aggregate"
    return Budget(phase_id="panel-" + plan["identity"][:20] + ("-model" if model else "-all"),
        enforce_wall_time_limits=False, max_wall_seconds=43200, max_phase_wall_seconds=129600,
        max_steps=limits["per_attempt_calls"], max_phase_steps=limits[prefix + "_calls"],
        max_source_tokens=limits["per_attempt_source_positions"], max_phase_source_tokens=limits[prefix + "_source_positions"],
        max_answer_positions=limits["per_attempt_answer_canvas"], max_phase_answer_positions=limits[prefix + "_answer_canvas"],
        max_canvas_positions=limits["per_attempt_answer_canvas"], max_phase_canvas_positions=limits[prefix + "_answer_canvas"],
        max_storage_bytes=limits["per_attempt_storage"], max_phase_storage_bytes=limits[prefix + "_storage"])


def writers(root, name, plan, attempt):
    limits = plan["limits"]
    scope = plan.get("write_scopes", {}).get(name, name)
    scope_cap = plan.get("scope_write_limits", {}).get(scope, limits["per_model_writes"])
    if type(scope_cap) is not int or not 0 < scope_cap <= limits["per_model_writes"]:
        raise ValueError("finite enclosing per-scope write allowance required")
    return [KernelWrites(dict(ledger=str(Path(root) / "ledgers" / (key + "-writes.json")),
                max_run_bytes=limits["per_attempt_writes"], max_phase_bytes=cap), attempt)
            for key, cap in (("all", limits["aggregate_writes"]), (scope, scope_cap))]


def logical_write(writer, size):
    with writer.transaction() as state:
        active = sum(v["bytes"] for v in state["reservations"].values())
        own = state["attempts"].get(writer.attempt, 0)
        if own + size > writer.settings["max_run_bytes"] or state["written_bytes"] + active + size > writer.settings["max_phase_bytes"]:
            raise BudgetStop("finite panel write allowance exhausted")
        state["attempts"][writer.attempt] = own + size
        state["written_bytes"] += size


def tree_bytes(folder):
    """Count a live tree using one stat per entry; atomic renames can remove names.

    A vanished name contributes no observed storage. Other I/O errors still fail
    closed. Write reservations and per-write storage admission remain independent
    of this live-tree observation.
    """
    total = 0
    for path in folder.rglob("*"):
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
    return total


class PanelRun:
    def __init__(self, root, name, plan):
        self.root, self.name, self.plan = Path(root), name, plan
        self.budget_scope = name
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        self.path = self.root / "attempts" / name / self.id
        # Construction acquires no resources: start() belongs inside the caller's cleanup boundary.
        self.meters, self.writers = [], []
        self.receipt_reserved = False
        self.sequence = 0
        self.shared_sizes = {}

    def start(self):
        self.path.mkdir(parents=True)
        # Append each successful acquisition before attempting the next one.
        self.meters.append(KernelMeter(phase_budget(self.plan), self.path, self.root / "ledgers" / "all"))
        self.meters.append(KernelMeter(phase_budget(self.plan, True), self.path, self.root / "ledgers" / self.budget_scope))
        self.writers = writers(self.root, self.budget_scope, self.plan, self.id)
        self.storage(0)
        # A partial reservation is retained, but cannot authorize a receipt against an exhausted other cap.
        for writer in self.writers:
            logical_write(writer, RECEIPT_BYTES)
        self.receipt_reserved = True
        self.save(self.path / "resolved_config.json", dict(plan=reference(self.root / "plan.json"), name=self.name,
            executor_sha256=implementation_hash(), budgets=[asdict(m.budget) for m in self.meters]))

    def finish(self, status, result, plan_path):
        cleanup_errors = []
        for index, meter in enumerate(self.meters):
            try:
                meter.close()
            except BaseException as exc:
                cleanup_errors.append(dict(meter=index, error=f"{type(exc).__name__}: {exc}"[:2048]))
        if cleanup_errors:
            status = "failed"
        receipt = dict(schema="block8_panel_attempt_v1", status=status, name=self.name, plan=reference(plan_path),
            attempt=self.id, result=result if status != "completed" else reference(self.root / f"results-{self.name}.json"),
            charged_work=[m.used for m in self.meters], receipt_reserved=self.receipt_reserved,
            cleanup_errors=cleanup_errors, write_reservations_retained=True)
        if self.meters:
            receipt["elapsed_seconds"] = self.meters[0].elapsed_seconds()
            try:
                receipt["wall_policy"] = self.meters[0].wall_report()
            except BaseException as exc:
                cleanup_errors.append(dict(wall_report_error=f"{type(exc).__name__}: {exc}"[:2048]))
                status = receipt["status"] = "failed"
        if not self.receipt_reserved:
            # No uncharged fallback file: admission itself may have exhausted a write/storage cap.
            print(json.dumps(dict(event="terminal_receipt_unavailable", status=status, attempt=self.id,
                attempt_directory=str(self.path), receipt_reserved=False, cleanup_errors=cleanup_errors,
                error=str((result or {}).get("error", ""))[:2048],
                reason="Initial terminal-receipt capacity was not fully reserved; caps were not bypassed.")), flush=True)
            return "failed" if status == "completed" else status
        if len(json.dumps(receipt, indent=2).encode()) + 1 > RECEIPT_BYTES:
            # Bounded summary remains useful even for enormous/Unicode exception strings or ledger reports.
            receipt = dict(schema="block8_panel_attempt_v1", status=status, name=self.name, attempt=self.id,
                plan_identity=self.plan["identity"], receipt_reserved=True, receipt_compacted=True,
                charged_work=[m.used for m in self.meters], cleanup_error_count=len(cleanup_errors),
                error=str((result or {}).get("error", ""))[:512],
                details="Terminal details exceeded the reserved receipt size; attempts and budget ledgers are preserved.")
        if len(json.dumps(receipt, indent=2).encode()) + 1 > RECEIPT_BYTES:
            raise BudgetStop("bounded terminal summary exceeds its reservation; no receipt was written")
        try:
            # Both write ledgers already conservatively charged RECEIPT_BYTES; never charge a second time.
            write_json(self.path / "receipt.json", receipt, exclusive=True)
        except OSError as exc:
            print(json.dumps(dict(event="terminal_receipt_write_failed", attempt=self.id,
                error=f"{type(exc).__name__}: {exc}", receipt_reserved=True)), flush=True)
            return "failed"
        return status

    def charge(self, **work):
        for meter in self.meters:
            meter.charge(**work)

    def storage(self, additional):
        for meter in self.meters:
            meter.check_disk(additional + 65536)  # Retain the terminal receipt reservation.
        own = tree_bytes(self.root / "cases" / self.name) + tree_bytes(self.root / "attempts" / self.name)
        if own + additional + 65536 > self.plan["limits"]["per_model_storage"] or tree_bytes(self.root) + additional + 65536 > self.plan["limits"]["aggregate_storage"]:
            raise BudgetStop("finite panel retained storage exhausted")

    def save(self, path, value, replace=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = len(json.dumps(value, indent=2).encode()) + 1
        self.storage(2 * size + 4096)
        previous = self.shared_sizes.get(str(path), 0)
        if sum(self.shared_sizes.values()) - previous + size > self.plan["limits"]["per_attempt_storage"]:
            raise BudgetStop("finite panel per-attempt shared storage exhausted")
        with self.writers[0].account(path, size + 4096), self.writers[1].account(path, size + 4096):
            if replace:
                atomic_json(path, value)
            else:
                temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
                write_json(temporary, value, exclusive=True)
                os.link(temporary, path)
                temporary.unlink()
                fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        self.shared_sizes[str(path)] = path.stat().st_size

    def event(self, event, **fields):
        self.sequence += 1
        value = dict(event=event, model=self.name, attempt=self.id, sequence=self.sequence,
                     charged_work=self.meters[0].used, **fields)
        self.save(self.root / f"progress-{self.name}.json", value, replace=True)
        print(json.dumps(value), flush=True)


def offsets(length):
    if type(length) is not int or length < 1:
        raise ValueError("genuine nonempty reference required")
    return sorted({0, min(8, (length - 1) // 8 * 8), ((length - 1) // 16) * 8, (length - 1) // 8 * 8})


def reference_probes(model, prompt, answer, charge):
    import torch
    from ncm_lab.training.losses import chunked_ce

    if torch.is_grad_enabled() or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("frozen inference context required for reference probes")
    views = []
    for start in offsets(len(answer)):
        context, truth = prompt + answer[:start], answer[start:start + 8]
        ids = torch.tensor([context], device=next(model.parameters()).device)
        charge(source=len(context) + 8, answer=len(truth), canvas=8, steps=1)
        output = model(ids, torch.ones_like(ids, dtype=torch.bool))
        if output.answer_states.shape[:2] != (1, 8) or len(output.trace) != 36:
            raise ValueError("actual native eight-position/36-layer geometry required")
        labels = torch.full((1, 8), -100, device=ids.device, dtype=torch.long)
        labels[0, :len(truth)] = torch.tensor(truth, device=ids.device)
        valid = labels.ne(-100)
        ce = chunked_ce(model.backbone.lm_head, output.answer_states, labels, valid, 8)
        logits = model.backbone.lm_head(output.answer_states)[0].float()
        if not bool(torch.isfinite(logits).all()) or not math.isfinite(float(ce)):
            raise ValueError("finite reference logits/loss required")
        logp = logits.log_softmax(-1)
        token_ce = [-float(logp[i, token]) for i, token in enumerate(truth)]
        views.append(dict(offset=start, context_tokens=len(context), valid_positions=len(truth),
            reference_ids=truth, valid_mask=valid[0].tolist(), predictions=logits.argmax(-1).tolist(),
            ce_by_position=token_ce, mean_ce=float(ce),
            correct_by_position=[int(logits[i].argmax()) == token for i, token in enumerate(truth)],
            backbone_answer_positions=[t["answer_positions"] for t in output.trace]))
    slots = []
    for slot in range(8):
        present = [v for v in views if v["valid_positions"] > slot]
        slots.append(dict(position=slot + 1, views=len(present),
            mean_ce=sum(v["ce_by_position"][slot] for v in present) / len(present) if present else None,
            accuracy=sum(v["correct_by_position"][slot] for v in present) / len(present) if present else None))
    return dict(views=views, slots=slots, mean_conversation_ce=sum(v["mean_ce"] for v in views) / len(views),
                mean_conversation_ce_definition="mean of fixed view means; conversations receive equal weight")


def case_contract(plan, name, case):
    return canonical_hash([plan["identity"], plan["models"][name], case["case_id"], case["record_sha256"]])


def checked_case(path, plan, name, case):
    saved = small_json(path)
    if saved["contract"] != case_contract(plan, name, case) or saved["sha256"] != canonical_hash(saved["row"]):
        raise ValueError("committed panel case changed")
    row = saved["row"]
    if row["case_id"] != case["case_id"] or row["group_id"] != case["group_id"]:
        raise ValueError("committed panel case identity changed")
    return row


def evaluate_model(run, plan, policy):
    import torch
    from ncm_lab.block8.model import generate
    from ncm_lab.block8.pilot import warm_model
    from ncm_lab.block8.pilot_data import number, python_blocks
    from ncm_lab.block8.inference_experiment import repetition

    settings = small_json(checked(plan["inputs"]["settings"]))
    meta = small_json(checked(plan["models"][run.name]))["metadata"]
    panel, cases, prompts, refs = load_panel(checked(plan["inputs"]["panel"]), settings, policy, meta["backbone_config"]["vocab_size"])
    # Revalidate the data-only scorer eligibility before loading any model.
    for case in cases:
        ref, scope = refs[case["case_id"]], case["scoring_scope"]
        if (scope["math_scalar_reference_agreement"] != (case["domain"] == "math" and number(ref["reference_text"]) is not None)
                or bool(scope["python_syntax"]) != (case["domain"] == "code" and python_blocks(ref["reference_text"]) is not None)
                or (case["domain"] == "math" and ref["extracted_scalar_reference"] != number(ref["reference_text"]))):
            raise ValueError("frozen scalar/syntax scorer eligibility differs")
    model, tokenizer, rows, case_refs = None, None, [], []
    eos = settings["model"].get("eos_ids", [2] if settings["model"].get("fixture") else [151645, 151643])
    try:
        for case in cases:
            key = case["case_id"]
            path = run.root / "cases" / run.name / (key + ".json")
            reused = path.exists()
            if reused:
                row = checked_case(path, plan, run.name, case)
            else:
                if model is None:
                    run.event("loading_model")
                    model, tokenizer = warm_model(dict(checkpoint=plan["models"][run.name], dataset=plan["dataset"]), settings)
                    model.requires_grad_(False).eval()
                    if len(tokenizer) > model.backbone.config.vocab_size or any(p.requires_grad or p.grad is not None for p in model.parameters()):
                        raise ValueError("frozen compatible inference model required")
                    suppressed = sorted((set(tokenizer.all_special_ids) | set(range(len(tokenizer), model.backbone.config.vocab_size))) - set(eos))
                updates = []

                def observe(level, slots, *_):
                    if slots != model.architecture.resolutions[level]:
                        raise ValueError("physical refinement geometry differs")
                    updates.append(level)

                model.diagnostic_observer = observe
                if settings["device"].startswith("cuda"):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                with torch.inference_mode():
                    result = generate(model, prompts[key]["prompt_ids"],
                        dict(max_new_tokens=policy.max_new_tokens, max_blocks=policy.max_new_tokens // 8,
                             max_evaluation_examples=len(cases)), eos,
                        max_context_tokens=settings["data"]["max_context_tokens"], suppressed_ids=suppressed, charge=run.charge)
                    if settings["device"].startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    generation_updates = len(updates)
                    if updates != list(range(32)) * result["blocks"]:
                        raise ValueError("generation must execute all32 physical refinements per block")
                    updates.clear()
                    probes = reference_probes(model, prompts[key]["prompt_ids"], refs[key]["answer_ids"], run.charge)
                    if updates != list(range(32)) * len(probes["views"]):
                        raise ValueError("reference probes must retain all32 physical refinements")
                model.diagnostic_observer = None
                tokens = result["token_ids"]
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                scope, ref = case["scoring_scope"], refs[key]
                row = dict(case_id=key, group_id=case["group_id"], model=run.name, model_export=plan["models"][run.name],
                    prompt_sha256=case["prompt_sha256"], record_sha256=case["record_sha256"],
                    token_ids=tokens, text=text, stop_reason=result["stop_reason"], cap=policy.max_new_tokens,
                    generation_elapsed_seconds=elapsed, peak_memory_bytes=torch.cuda.max_memory_allocated() if settings["device"].startswith("cuda") else None,
                    generation=result, generation_physical_refinements=generation_updates,
                    reference_probes=probes, **repetition(tokens),
                    reference_agreement=number(text) == ref["extracted_scalar_reference"] if scope["math_scalar_reference_agreement"] else None,
                    python_syntax=python_blocks(text) is not None if scope["python_syntax"] else None,
                    scoring_scope="scalar_reference_agreement_and_python_syntax_only; semantic/functional_correctness_unmeasured")
                run.save(path, dict(contract=case_contract(plan, run.name, case), row=row, sha256=canonical_hash(row)))
            rows.append(row)
            case_refs.append(reference(path))
            run.event("evaluation_case", completed=len(rows), total=len(cases), reused=reused)
        return dict(model=run.name, weights=plan["models"][run.name], panel=plan["inputs"]["panel"],
                    cases=len(rows), raw_cases=case_refs, coverage=panel["coverage"], inference_frozen=True,
                    hierarchy_updates_per_block=32, reference_ce_unit="conversation mean of deduplicated fixed-view means")
    finally:
        if model is not None:
            model.diagnostic_observer = None
        model = None


def published(root, name, plan, cases):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    saved = small_json(path)
    if saved["plan_identity"] != plan["identity"] or saved["sha256"] != canonical_hash(saved["result"]):
        raise ValueError("committed panel result changed")
    result = saved["result"]
    if name in MODELS:
        if result["weights"] != plan["models"][name] or len(result["raw_cases"]) != len(cases):
            raise ValueError("panel model result identities differ")
        for case, ref in zip(cases, result["raw_cases"], strict=True):
            checked_case(checked(ref), plan, name, case)
    return result


def execute_job(output, name):
    if name not in JOBS:
        raise ValueError("known finite panel job required")
    with kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        root = path.parent
        executor = small_json(checked(plan["initial_executor"]))
        if implementation_hash() != executor["sha256"]:
            raise ValueError("panel worker must use sealed executor snapshot")
        settings = small_json(checked(plan["inputs"]["settings"]))
        meta = small_json(checked(plan["models"]["original20k"]))["metadata"]
        _, cases, _, _ = load_panel(checked(plan["inputs"]["panel"]), settings, policy, meta["backbone_config"]["vocab_size"])
        if published(root, name, plan, cases):
            return 0
        if len(list((root / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite panel reviewed retry allowance exhausted")
        run = PanelRun(root, name, plan)
        status, result = "failed", None
        try:
            run.start()
            if name == "compare":
                rows = {}
                for model in MODELS:
                    result = published(root, model, plan, cases)
                    if not result:
                        raise ValueError("all three complete exports must be scored before planned analysis")
                    rows[model] = {case["case_id"]: checked_case(checked(ref), plan, model, case)
                                   for case, ref in zip(cases, result["raw_cases"], strict=True)}
                result = analyze(cases, rows, policy.bootstrap_resamples, policy.seed, run.charge, run.event)
            else:
                result = evaluate_model(run, plan, policy)
            run.save(root / f"results-{name}.json", dict(plan_identity=plan["identity"], result=result, sha256=canonical_hash(result)))
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            result = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        finally:
            status = run.finish(status, result, path)
        return 0 if status == "completed" else 2


def _stop(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGINT)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def supervise(output, *, loader=None, jobs=None, worker_module="ncm_lab.block8.panel_evaluation", executor_selector=None,
              completion_hook=None, storage_check=None):
    with kernel_lock(Path(output) / "writer.lock"):
        path, plan, policy = (loader or load_plan)(output)
        root = path.parent
        with kernel_lock(root / "worker.lock"):
            pass
        executor = small_json(checked(executor_selector(root, plan) if executor_selector else plan["initial_executor"]))
        for name, sha in executor["files"].items():
            source = (Path(executor["source_root"]) / name).resolve()
            if not source.is_relative_to(Path(executor["source_root"]).resolve()) or digest(source) != sha:
                raise ValueError("sealed panel executor changed")
        state = dict(status="running", plan=reference(path), completed=[])
        for name in jobs or JOBS:
            status_path = root / "status.json"
            write_meters = writers(root, name, plan, "controller-" + uuid.uuid4().hex)

            def save_status():
                additional = len(json.dumps(state, indent=2).encode()) + 65536
                if storage_check is not None:
                    storage_check(root, plan, additional)
                elif tree_bytes(root) + additional > plan["limits"]["aggregate_storage"]:
                    raise BudgetStop("finite panel controller storage exhausted")
                for writer in write_meters:
                    logical_write(writer, len(json.dumps(state).encode()) + 4096)
                atomic_json(status_path, state)

            state.update(stage=name)
            save_status()
            env = dict(os.environ, PYTHONPATH=executor["source_root"], NCM_REPO_ROOT=plan["asset_root"],
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            command = [sys.executable, "-u", "-m", worker_module, "--output", str(root), "--execute", "--worker", name]
            child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            marker, changed = None, time.monotonic()
            try:
                with (root / f"{name}.log").open("ab") as log, selectors.DefaultSelector() as selector:
                    initial_log_bytes = log.tell()
                    os.set_blocking(child.stdout.fileno(), False)
                    selector.register(child.stdout, selectors.EVENT_READ)
                    while selector.get_map() or child.poll() is None:
                        for key, _ in selector.select(timeout=2):
                            chunk = os.read(key.fd, 65536)
                            if not chunk:
                                selector.unregister(key.fileobj)
                                continue
                            if log.tell() + len(chunk) > plan["limits"]["max_worker_log_bytes"]:
                                raise BudgetStop("finite panel worker-log allowance exhausted")
                            invocation_cap = plan["limits"].get("max_worker_log_bytes_per_invocation")
                            if invocation_cap is not None and log.tell() - initial_log_bytes + len(chunk) > invocation_cap:
                                raise BudgetStop("finite panel per-invocation worker-log allowance exhausted")
                            if storage_check is not None:
                                storage_check(root, plan, len(chunk) + 65536)
                            elif tree_bytes(root) + len(chunk) + 65536 > plan["limits"]["aggregate_storage"]:
                                raise BudgetStop("finite panel aggregate log storage exhausted")
                            for writer in write_meters:
                                logical_write(writer, len(chunk))
                            log.write(chunk)
                            log.flush()
                            print(chunk.decode(errors="replace"), end="", flush=True)
                        progress = [root / f"progress-{name}.json", *list((root / "ledgers" / "all").glob("*.json"))]
                        now = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in progress if p.exists()]
                        if now != marker:
                            marker, changed = now, time.monotonic()
                        if time.monotonic() - changed >= policy.max_stall_seconds:
                            raise BudgetStop("panel four-hour durable-progress inactivity guard")
                code = child.wait()
                if code:
                    state.update(status="failed", error="panel worker failed; inspect preserved log/receipt")
                    save_status()
                    return state
            except BaseException as exc:
                state.update(status="budget_stopped" if isinstance(exc, BudgetStop) else "failed", error=f"{type(exc).__name__}: {exc}")
                save_status()
                raise
            finally:
                _stop(child)
                child.stdout.close()
            state["completed"].append(name)
            save_status()
            if completion_hook:
                update = completion_hook(root, name, plan)
                if update:
                    state.update(update)
                    save_status()
                    return state
        state.update(status="completed", automatic_winner=None)
        save_status()
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--fixture-policy", type=Path, help="Tiny CPU software fixtures only; rejected for real models")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit --execute")
            return execute_job(args.output, args.worker)
        if not (args.output / "plan.json").exists() or any((args.panel, args.models, args.settings)):
            if not all((args.panel, args.models, args.settings)):
                raise ValueError("new plans require --panel,--models and --settings; missing exports have no fallback")
            policy = PanelPolicy()
            if args.fixture_policy:
                if not small_json(args.settings)["model"].get("fixture"):
                    raise ValueError("fixture policy is forbidden for real models")
                policy = PanelPolicy(**small_json(args.fixture_policy))
            path = make_plan(args.panel, args.models, args.settings, args.output, policy, asset_root=args.asset_root)
        else:
            path, _, _ = load_plan(args.output)
        if args.execute:
            return 0 if supervise(args.output)["status"] == "completed" else 2
        print(json.dumps(dict(status="planned", plan=str(path), model_work_started=False)))
        return 0
    except (ValueError, BudgetStop, OSError, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
