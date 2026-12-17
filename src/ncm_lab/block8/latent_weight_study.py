"""Matched full-hierarchy latent-weight pilot with explicit preparation/recovery gates."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import traceback
import uuid

import torch

from ncm_lab.block8 import commitment_preparation as preparation
from ncm_lab.block8 import coverage_study as coverage
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8.commitment_data import inventory_rows
from ncm_lab.block8.commitment_study import Run, runtime_signature
from ncm_lab.block8.config import Training
from ncm_lab.block8.coverage_scaling_admission import STAGING, training_admission
from ncm_lab.block8.coverage_scaling_inference import POLICY as INFERENCE_POLICY
from ncm_lab.block8.coverage_scaling_study import metadata_admission
from ncm_lab.block8.coverage_seed_study import verified_executor
from ncm_lab.block8.latent_weight_data import RETENTION_POLICY, paired_draws, prepare, validate
from ncm_lab.block8.objective_diagnostic import small_ref
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import atomic_json, canonical_hash, implementation_hash, read, reference

SCHEMA = "block8_latent_weight_study_v1"
MODULE = "ncm_lab.block8.latent_weight_study"
ARMS = ("replay", "expanded")  # Existing shared trainer aliases: current and low latent weight.
JOBS = (
    "qa",
    "targets",
    "recovery_save",
    "recovery_restore",
    "recovery_retire",
    "initial",
    "replay",
    "expanded",
    "confirm_initial",
    "confirm_replay",
    "confirm_expanded",
    "causal_initial",
    "causal_replay",
    "causal_expanded",
    "oracle_initial",
    "oracle_replay",
    "oracle_expanded",
    "compare",
)


@dataclass(frozen=True)
class Policy:
    steps: int = 1000
    evaluation_interval: int = 250
    checkpoint_interval: int = 100
    confirm_per_family: int = 64
    retention_per_family: int = 16
    oracle_per_family: int = 8
    generation_cap: int = 128
    max_prompt_tokens: int = 256
    bootstrap_resamples: int = 5000
    seed: int = 20261212
    shard_bytes: int = 67108864
    max_attempts: int = 2
    max_stall_seconds: int = 14400
    latent_weight: float = 0.1

    def __post_init__(self):
        integers = {k: v for k, v in asdict(self).items() if k != "latent_weight"}
        if any(type(v) is not int or v < 1 for v in integers.values()):
            raise ValueError("finite positive latent pilot policy required")
        caps = dict(
            steps=1000,
            evaluation_interval=1000,
            checkpoint_interval=1000,
            confirm_per_family=64,
            retention_per_family=16,
            oracle_per_family=8,
            generation_cap=128,
            max_prompt_tokens=256,
            bootstrap_resamples=5000,
            shard_bytes=67108864,
            max_attempts=2,
            max_stall_seconds=14400,
        )
        if (
            any(getattr(self, k) > v for k, v in caps.items())
            or self.generation_cap % 8
            or self.steps < 2
            or self.shard_bytes < 1024
            or type(self.latent_weight) is not float
            or self.latent_weight not in (0.1, 0.01)
        ):
            raise ValueError("latent pilot exceeds reviewed policy")

    def optimization(self):
        return Training(
            steps=self.steps,
            accumulation=8,
            learning_rate=2e-6,
            new_learning_rate=2e-5,
            warmup_steps=min(20, self.steps - 1),
            validation_interval=self.evaluation_interval,
            checkpoint_interval=self.checkpoint_interval,
            shard_bytes=self.shard_bytes,
            auxiliary_weight=self.latent_weight,
        )


def limits():
    value = coverage.limits()
    value.update(
        per_attempt_storage=180000000000,
        per_model_storage=200000000000,
        aggregate_storage=200000000000,
        extra=dict(asset_read_bytes=dict(per_attempt=2 * 1024**4, aggregate=10 * 1024**4)),
    )
    return value


def basis(parent):
    parent = Path(parent).resolve()
    if parent.is_file():
        value = runtime.small_json(parent)
        settings = small_ref(value["settings"])
        export = small_ref(value["checkpoint"])
        if (
            value.get("schema") != "block8_latent_weight_fixture_basis_v1"
            or not settings["model"].get("fixture")
            or not export["metadata"]["model_spec"].get("fixture")
        ):
            raise ValueError("only explicit actual tiny-model fixtures may use a fixture basis")
        return value
    plan_ref = reference(parent / "plan.json")
    plan = small_ref(plan_ref)
    from ncm_lab.block8.objective_diagnostic import completed

    outcome = completed(parent, plan)
    proof = runtime.small_json(parent / "validation/completed-audit.json")
    if (
        not outcome
        or read(parent / "status.json")["status"] != "completed"
        or proof["plan"] != plan_ref
        or proof["result"] != reference(parent / "results-diagnostic.json")
        or proof["actual_controller_terminal_exit_code"] != 0
        or not proof["cohort_summary_recomputed"]
        or not outcome["full_parameter_fingerprint_unchanged"]
        or outcome["optimizer_updates"] != 0
    ):
        raise ValueError("completed independently audited fixed-weight diagnosis required")
    original = small_ref(plan["inputs"]["parent"])
    lineage = small_ref(original["inputs"]["lineage"])
    inputs = dict(
        parent=plan_ref,
        parent_completion=reference(parent / "results-diagnostic.json"),
        diagnosis_audit=reference(parent / "validation/completed-audit.json"),
        settings=plan["inputs"]["settings"],
        checkpoint=plan["inputs"]["checkpoint"],
        expected_initial_fingerprint=outcome["weights_sha256"],
        original_dataset=plan["inputs"]["original_dataset"],
        corpus=original["corpus"],
        target_source=plan["inputs"]["targets"],
        teacher=original["teacher"],
        codec=original["codec"],
        eos_ids=original["eos_ids"],
        asset_root=original["asset_root"],
        long_ids=original["arm_record_ids"]["expanded"],
        parent_draws=original["draws"]["expanded"],
        previous_corpora=lineage["inventories"],
        fixture=False,
    )
    if (
        inputs["expected_initial_fingerprint"]
        != "a7cb142a4d3b483a95dca60599760acab0bc35557ba719a7bdea9a58610c999f"
    ):
        raise ValueError("selected common broader checkpoint required")
    return inputs


def prepared(root, inputs):
    path = root / "results-author.json"
    if not path.exists():
        return None
    wrapper = runtime.small_json(path)
    value = wrapper["result"]
    if wrapper["plan_identity"] != inputs["identity"] or canonical_hash(value) != wrapper["sha256"]:
        raise ValueError("preparation publication changed")
    receipt = root / "attempts/author" / value["attempt"] / "receipt.json"
    if not receipt.exists() or read(receipt)["status"] != "completed":
        return None
    if read(receipt)["result"] != reference(path) or read(receipt)["plan"] != reference(
        root / "preparation-inputs.json"
    ):
        raise ValueError("preparation closure ownership changed")
    for ref in value["artifacts"]:
        runtime.checked(ref)
    return value


def prior_preparation(root, inputs, policy):
    """Bind one closed authoring failure; never reset its enclosing phase caps."""
    if root is None:
        return None
    root = Path(root).resolve()
    path = root / "preparation/preparation-inputs.json"
    spec = small_ref(reference(path))
    attempts = sorted((path.parent / "attempts/author").glob("*"))
    if (root / "plan.json").exists() or len(attempts) != 1 or spec.get("prior_preparation"):
        raise ValueError("only one closed preparation-only failure can precede the remaining author attempt")
    receipt_ref = reference(attempts[0] / "receipt.json")
    receipt = small_ref(receipt_ref)
    if (
        spec["schema"] != SCHEMA + "_preparation"
        or spec["basis"] != inputs
        or spec["policy"] != asdict(policy)
        or receipt["status"] != "failed"
        or receipt["plan"] != reference(path)
        or receipt["name"] != "author"
        or (path.parent / "results-author.json").exists()
    ):
        raise ValueError("closed same-basis failed preparation required for carry")
    preserved = reference(root / "validation/failed-preparation-source.json")
    frozen = small_ref(preserved)["source"]
    if small_ref(frozen)["sha256"] != spec["source"]:
        raise ValueError("failed preparation source snapshot changed")
    verified_executor(root, frozen)
    work = receipt["charged_work"][0]
    if receipt["charged_work"] != [work, work] or any(type(v) is not int or v < 0 for v in work.values()):
        raise ValueError("settled duplicate preparation meter charges required")
    prep_writes = reference(path.parent / "ledgers/all-writes.json")
    inventory = reference(path.parent / "ledgers/inventory-reads.json")
    main_writes = reference(root / "ledgers/all-writes.json")
    metadata = reference(root / "metadata-read-reservations.json")
    diagnosis_path = root / "validation/finite-pool-audit.json"
    diagnosis = reference(diagnosis_path) if diagnosis_path.exists() else None
    cpu = small_ref(diagnosis) if diagnosis else dict(work=0, reads=0)
    if not inputs["fixture"] and (not diagnosis or cpu["status"] != "completed"):
        raise ValueError("bounded actual finite-pool diagnosis required")
    if not inputs["fixture"]:
        exhausted = next(r for r in cpu["counts"] if r["family"] == "code_add")
        if (
            cpu["source"] != spec["source"]
            or cpu["preparation"] != reference(path)
            or exhausted["unique_candidate_parameter_keys"] != 88
            or exhausted["eligible_after_semantic_guard"] != 0
        ):
            raise ValueError("same-source finite code_add population exhaustion must be measured")
    if not 0 <= cpu["work"] <= 160000 or not 0 <= cpu["reads"] <= 32 * 1024**2:
        raise ValueError("prior CPU diagnosis exceeded its finite caps")
    retained = 32 * 1024**2
    if runtime.tree_bytes(root) > retained:
        raise ValueError("prior preparation metadata exceeds conservative retained carry")
    return dict(
        root=str(root),
        inputs=reference(path),
        receipt=receipt_ref,
        source_preservation=preserved,
        diagnosis=diagnosis,
        prep_writes=prep_writes,
        inventory=inventory,
        main_writes=main_writes,
        metadata=metadata,
        work=work,
        diagnostic_work=cpu["work"],
        inventory_bytes=small_ref(inventory)["total"] + cpu["reads"],
        prep_write_bytes=small_ref(prep_writes)["written_bytes"] + 1024**2,
        main_write_bytes=small_ref(main_writes)["written_bytes"],
        retained_bytes=retained,
        attempts=1,
        observed_elapsed_seconds=receipt["elapsed_seconds"],
        scope="Prior failed author/CPU diagnosis work, reads, writes, storage and used retry remain inside unchanged enclosing caps; elapsed preserved, no absolute-hour enforcement",
    )


def carry_main(output, carry):
    if carry is None:
        return
    for key in (
        "inputs",
        "receipt",
        "source_preservation",
        "prep_writes",
        "inventory",
        "main_writes",
        "metadata",
    ):
        small_ref(carry[key])
    coverage.seal(output / "prior-preparation-carry.json", carry)
    done = output / "prior-carry-charged.json"
    if done.exists():
        if read(done) != dict(carry=reference(output / "prior-preparation-carry.json")):
            raise ValueError("prior carry completion changed")
        return
    for writer in runtime.writers(output, "planning", dict(limits=limits()), "prior-preparation-carry"):
        runtime.logical_write(writer, carry["main_write_bytes"])
    path = output / "metadata-read-reservations.json"
    with runtime.kernel_lock(path.with_suffix(".lock")):
        value, old = read(path), small_ref(carry["metadata"])
        if value["caps"] != old["caps"]:
            raise ValueError("prior metadata caps differ")
        for key, amount in old["attempts"].items():
            tag = "prior-" + key
            if value["attempts"].get(tag, amount) != amount:
                raise ValueError("prior metadata reservation changed")
            value["attempts"][tag] = amount
        value["total"] = sum(value["attempts"].values())
        if (
            value["total"] > value["caps"]["aggregate"]
            or len(value["attempts"]) > value["caps"]["max_invocations"]
        ):
            raise BudgetStop("finite metadata allowance exhausted by prior carry")
        atomic_json(path, value)
    coverage.seal(done, dict(carry=reference(output / "prior-preparation-carry.json")))


def carry_author(run, carry):
    if carry is None:
        return None
    registry = Path(carry["root"]).parent / "preparation-successors" / (carry["receipt"]["sha256"] + ".json")
    claim = dict(prior_receipt=carry["receipt"], successor=str(run.root.parent.resolve()))
    with runtime.kernel_lock(registry.with_suffix(".lock")):
        if registry.exists() and read(registry) != claim:
            raise ValueError("failed preparation already has another bounded successor")
        if not registry.exists():
            for writer in run.writers:
                runtime.logical_write(writer, 4096)
            coverage.seal(registry, claim)
    work = carry["work"]
    run.charge(
        steps=work["steps"] + carry["diagnostic_work"],
        source=work["source_tokens"],
        answer=work["answer_positions"],
        canvas=work["canvas_positions"],
    )
    for writer in run.writers:
        runtime.logical_write(writer, carry["prep_write_bytes"])
    path = run.root / "ledgers/inventory-reads.json"
    value = dict(
        caps=run.plan["inventory_limits"],
        attempts={"prior-failed-author-and-diagnosis": carry["inventory_bytes"]},
        total=carry["inventory_bytes"],
    )
    if path.exists() or value["total"] > value["caps"]["aggregate_bytes"]:
        raise ValueError("prior inventory carry must initialize a fresh bounded successor")
    run.save(path, value)
    run.save(run.path / "prior-preparation-carry.json", carry)
    run.event(
        "prior_failed_preparation_carried",
        attempts=carry["attempts"],
        observed_prior_elapsed_seconds=carry["observed_elapsed_seconds"],
    )
    return reference(registry)


def prepare_inputs(parent, output, policy, execute, prior=None, *, basis_fn=None,
                   real_policy=None, preparation_schema=None):
    inputs = (basis_fn or basis)(parent)
    if not inputs["fixture"] and policy != (real_policy or Policy()):
        raise ValueError("real latent policy cannot be weakened")
    folder = output / "preparation"
    path = folder / "preparation-inputs.json"
    if path.exists() and prior is None:
        saved_prior = read(path).get("prior_preparation")
        prior = saved_prior["root"] if saved_prior else None
    carry = prior_preparation(prior, inputs, policy)
    if path.exists():
        saved = read(path)
        if (
            saved["basis"] != inputs
            or saved["policy"] != asdict(policy)
            or saved["source"] != implementation_hash()
            or saved.get("prior_preparation") != carry
            or saved.get("retention_policy") != RETENTION_POLICY
        ):
            raise ValueError("immutable preparation/source/selection changed; preserve and start a new plan")
        spec = saved
    else:
        refs = preparation.discover_inventories(
            output,
            dict(
                previous_corpora=inputs["previous_corpora"],
                corpus=inputs["corpus"],
                asset_root=inputs["asset_root"],
            ),
            inputs["fixture"],
        )
        refs = [r for r in refs if not Path(r["manifest"]).is_relative_to(output)]
        spec = dict(
            schema=preparation_schema or SCHEMA + "_preparation",
            basis=inputs,
            policy=asdict(policy),
            source=implementation_hash(),
            prior_preparation=carry,
            retention_policy=RETENTION_POLICY,
            sandbox=preparation.sandbox_identity(),
            inventories=refs,
            limits=preparation.limits(),
            reserve_free_bytes=1 if inputs["fixture"] else 30000000000,
            inventory_limits=dict(
                manifests=64,
                bytes_per_manifest=16 * 1024**2,
                bytes_per_attempt=1024**3,
                aggregate_bytes=2 * 1024**3,
            ),
        )
        # Candidate rejection plus encoding and isolated reference QA all share
        # this finite preparation allowance; no model work is performed here.
        spec["limits"].update(per_attempt_calls=500000, per_model_calls=1000000, aggregate_calls=1000000)
        if carry:
            for key in ("aggregate_storage", "per_model_storage"):
                spec["limits"][key] -= carry["retained_bytes"]
        spec["identity"] = canonical_hash(spec)
        coverage.seal(path, spec)
    carry_main(output, carry)
    value = prepared(folder, spec)
    if value or not execute:
        return spec, value
    if (
        len(list((folder / "attempts/author").glob("*"))) + (carry["attempts"] if carry else 0)
        >= policy.max_attempts
    ):
        raise BudgetStop("finite authoring retries exhausted")
    run = preparation.PreparationRun(folder, "author", spec)
    status, value = "failed", None
    try:
        from ncm_lab.teacher.model import load_tokenizer

        run.start()
        claim = carry_author(run, carry)
        run.event("preparation_stage", summary="authoring_fresh_confirmation_and_explicit_retention")
        previous = [row for ref in spec["inventories"] for row in inventory_rows(run.inventory_read(ref))]
        settings = small_ref(inputs["settings"])
        tokenizer = load_tokenizer(settings["model"])
        corpus = prepare(tokenizer, inputs["eos_ids"][0], previous, policy, inputs["fixture"], run.charge)
        corpus_path = folder / "corpus.json"
        if corpus_path.exists():
            if read(corpus_path) != corpus:
                raise ValueError("interrupted preparation corpus changed")
        else:
            run.save(corpus_path, corpus)
        qa = preparation.reference_qa(run, corpus, tokenizer, inputs["fixture"])
        run.save(run.path / "reference-qa.json", qa)
        value = dict(
            attempt=run.id,
            corpus=reference(folder / "corpus.json"),
            qa=reference(run.path / "reference-qa.json"),
            artifacts=[reference(folder / "corpus.json"), reference(run.path / "reference-qa.json")],
            model_calls=0,
            prior_preparation=carry,
            prior_successor_claim=claim,
        )
        if claim:
            value["artifacts"].append(claim)
        pub = dict(plan_identity=spec["identity"], result=value, sha256=canonical_hash(value))
        run.save(run.path / "publication.json", pub)
        run.save(folder / "results-author.json", pub, replace=(folder / "results-author.json").exists())
        status = "completed"
    except BaseException as exc:
        status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
        value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
        print(json.dumps(dict(stage="preparation", status=status, **value)), flush=True)
    finally:
        status = run.finish(status, value, path)
    if status != "completed":
        raise ValueError("preserved latent-weight preparation failure: " + str(run.path))
    return spec, prepared(folder, spec)


def core(output, spec, value, policy, executor):
    inputs = spec["basis"]
    corpus = small_ref(inputs["corpus"])
    draws, audit, long_ids = paired_draws(
        dict(
            records=corpus["records"], draws={"expanded": inputs["parent_draws"]}, long_ids=inputs["long_ids"]
        ),
        policy.steps,
    )
    confirm = small_ref(value["corpus"])
    previous = [r for ref in spec["inventories"] for r in inventory_rows(small_ref(ref))]
    from ncm_lab.teacher.model import load_tokenizer

    tokenizer = load_tokenizer(small_ref(inputs["settings"])["model"])
    validate(confirm, previous, policy, inputs["fixture"], tokenizer)
    oracle = []
    for family in sorted({r["family"] for r in corpus["records"] if r["split"] == "dev"}):
        candidates = sorted(
            (r for r in corpus["records"] if r["split"] == "dev" and r["family"] == family),
            key=lambda r: canonical_hash([policy.seed, r["id"]]),
        )
        if len(candidates) < policy.oracle_per_family:
            raise ValueError("fixed development oracle roster too small")
        oracle.extend(r["id"] for r in candidates[: policy.oracle_per_family])
    main_limits = limits()
    if spec.get("prior_preparation"):
        main_limits["aggregate_storage"] -= spec["prior_preparation"]["retained_bytes"]
    return dict(
        inputs=dict(
            settings=inputs["settings"],
            basis=inputs,
            preparation=reference(output / "preparation/preparation-inputs.json"),
            prepared_result=reference(output / "preparation/results-author.json"),
        ),
        checkpoint=inputs["checkpoint"],
        expected_initial_fingerprint=inputs["expected_initial_fingerprint"],
        corpus=inputs["corpus"],
        confirmation=value["corpus"],
        original_dataset=inputs["original_dataset"],
        target_source=inputs["target_source"],
        teacher=inputs["teacher"],
        codec=inputs["codec"],
        eos_ids=inputs["eos_ids"],
        asset_root=inputs["asset_root"],
        sandbox=spec["sandbox"],
        policy=asdict(policy),
        jobs=list(JOBS),
        draws=draws,
        draw_audit=audit,
        arm_record_ids={a: long_ids for a in ARMS},
        oracle_ids=oracle,
        initial_executor=executor,
        runtime=runtime_signature(),
        limits=main_limits,
        prior_preparation=spec.get("prior_preparation"),
        reserve_free_bytes=1 if inputs["fixture"] else 30000000000,
        staging_policy=STAGING,
        inference_policy=INFERENCE_POLICY,
        retention=coverage.retention_contract(),
        origin="software_fixture" if inputs["fixture"] else "matched_latent_weight_quality_pilot",
        design=dict(
            arm_labels=dict(replay="current_latent_0.1", expanded="low_latent_0.01"),
            latent_weights=dict(replay=0.1, expanded=0.01),
            practical_margin=0.05,
            retention_margin=0.05,
            primary="Low minus current latent weight on new strict complete native8 confirmation",
            initialization="Same verified broader parameters; fresh identical optimizers; feasibility gate discarded",
            selection="Two fixed1000 endpoints; development never selects",
            automatic_winner=None,
            retention_policy=RETENTION_POLICY,
            confirmation_composition=confirm["counts_by_origin"],
            fresh_short_cases=15 * policy.retention_per_family,
            reused_code_add_cases=policy.retention_per_family,
            paired_contrasts=16,
            transient_gate_retirement="Only after owned exact resident restore and continued update; preserve failed states",
        ),
        clock_policy="Four-hour durable-progress inactivity; observed elapsed; no absolute-hour cutoff",
    )


def seal_plan(path, value):
    """Keep large fixed draw banks inside the unchanged4MiB plan-reader cap."""
    import os

    if path.exists():
        if read(path) != value:
            raise ValueError("immutable latent plan changed")
        return
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if len(data) > 4 * 1024**2:
        raise BudgetStop("finite compact latent plan metadata exceeded")
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _operational_view(path, name):
    """Normalize only reviewed dispatch/admission/serialization and observations."""
    import ast
    import hashlib

    module = ast.parse(Path(path).read_text())
    observations = {
        "_gate_phase": "e59370eb68c9537176e598ced353105aa784912523d747ef38bf2b7805fd68b4",
        "_gate_diagnostics": "a6e919486800dae0ad718db41d63d06b2ec19a096cd198764a59f428e510c62b",
    }
    if name.endswith("latent_weight_recovery.py"):
        found = set()
        for node in module.body:
            if isinstance(node, ast.FunctionDef) and node.name in observations:
                actual = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
                if actual != observations[node.name] or node.name in found:
                    raise ValueError("unreviewed recovery observation helper")
                found.add(node.name)
        if found and found != set(observations):
            raise ValueError("incomplete reviewed recovery observations")
    helpers = (
        {"seal_plan", "_operational_view", "_executor_changes", "selected_executor", "update_executor"}
        if name.endswith("latent_weight_study.py")
        else {"restore_admission", *observations}
    )
    module.body = [n for n in module.body if not isinstance(n, ast.FunctionDef) or n.name not in helpers]
    reviewed = ast.parse(
        "if restore:\n restore_admission(run, configured, plan)\nelse:\n training_admission(run, configured, plan)"
    ).body[0]

    class Normalize(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(reviewed, include_attributes=False):
                return ast.parse("training_admission(run, configured, plan)").body[0]
            if (
                isinstance(node.test, ast.Attribute)
                and isinstance(node.test.value, ast.Name)
                and node.test.value.id == "args"
                and node.test.attr == "update_executor"
            ):
                return None
            return self.generic_visit(node)

        def visit_Expr(self, node):
            call = node.value
            if (
                name.endswith("latent_weight_recovery.py")
                and isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "_gate_phase"
                and not call.keywords
                and len(call.args) == 2
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "run"
                and isinstance(call.args[1], ast.Constant)
                and call.args[1].value in (
                    "warm_start_started", "warm_start_verified", "checkpoint_verify_started",
                    "checkpoint_verified", "model_restored", "optimizer_restore_started",
                    "optimizer_restored", "rng_restore_started", "rng_restored",
                    "cache_release_started", "cache_released", "resident_check_started",
                    "resident_check_completed",
                )
            ):
                return None
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "add_argument"
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == "--update-executor"
            ):
                return None
            return self.generic_visit(node)

        def visit_With(self, node):
            if name.endswith("latent_weight_recovery.py") and len(node.items) == 1:
                item = node.items[0]
                call = item.context_expr
                if (
                    item.optional_vars is None
                    and isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "_gate_diagnostics"
                    and not call.args
                    and not call.keywords
                ):
                    values = [self.visit(value) for value in node.body]
                    return [n for value in values for n in (value if isinstance(value, list) else [value]) if n is not None]
            return self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "selected_executor":
                return ast.parse('plan["initial_executor"]', mode="eval").body
            if isinstance(node.func, ast.Name) and node.func.id == "seal_plan":
                node.func = ast.parse("coverage.seal", mode="eval").body
            if isinstance(node.func, ast.Attribute) and node.func.attr == "supervise":
                node.keywords = [
                    kw
                    for kw in node.keywords
                    if not (
                        kw.arg == "executor_selector"
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id == "selected_executor"
                    )
                ]
            return self.generic_visit(node)

    return ast.dump(Normalize().visit(module), include_attributes=False)


def _executor_changes(root, previous, executor):
    before, after = verified_executor(root, previous), verified_executor(root, executor)
    if set(before["files"]) != set(after["files"]):
        raise ValueError("operational correction cannot add/remove scientific source files")
    changes = {
        name: dict(before=before["files"][name], after=sha)
        for name, sha in after["files"].items()
        if sha != before["files"][name]
    }
    allowed = {"ncm_lab/block8/latent_weight_study.py", "ncm_lab/block8/latent_weight_recovery.py"}
    if not set(changes) <= allowed:
        raise ValueError("executor changed outside reviewed restore admission/dispatch/JSON serialization")
    for name in changes:
        old, new = (Path(v["source_root"]) / name for v in (before, after))
        if _operational_view(old, name) != _operational_view(new, name):
            raise ValueError("operational executor changed scientific/model/optimizer/data logic")
    return changes


def selected_executor(root, plan):
    root = Path(root)
    pointer = root / "executor-current.json"
    if not pointer.exists():
        return plan["initial_executor"]
    descriptor = small_ref(read(pointer))
    if (
        descriptor["schema"] != SCHEMA + "_operational_recovery"
        or descriptor["plan"] != reference(root / "plan.json")
        or not descriptor["reason"].strip()
        or descriptor["scientific_identity"] != plan["identity"]
        or descriptor["changes"] != _executor_changes(root, plan["initial_executor"], descriptor["executor"])
    ):
        raise ValueError("reviewed operational executor differs from the immutable scientific contract")
    small_ref(descriptor["previous"])
    return descriptor["executor"]


def update_executor(output, reason):
    if not reason.strip():
        raise ValueError("specific reviewed operational correction reason required")
    root = Path(output).resolve()
    with runtime.kernel_lock(root / "writer.lock"), runtime.kernel_lock(root / "worker.lock"):
        path, plan, _ = load_plan(root)
        previous = selected_executor(root, plan)
        if implementation_hash() == small_ref(previous)["sha256"]:
            return previous
        revisions = root / "executor-revisions"
        if len(list(revisions.glob("*.json"))) >= 2:
            raise BudgetStop("finite operational executor revisions exhausted")
        for writer in runtime.writers(root, "operational-recovery", plan, "executor-" + uuid.uuid4().hex):
            runtime.logical_write(writer, 32 * 1024**2)
        executor = runtime.snapshot(root)
        changes = _executor_changes(root, plan["initial_executor"], executor)
        value = dict(
            schema=SCHEMA + "_operational_recovery",
            plan=reference(path),
            previous=previous,
            executor=executor,
            reason=reason,
            scientific_identity=plan["identity"],
            changes=changes,
            scope="Read-only gate restore disk admission, source dispatch and compact JSON only; full optimizer/gradient memory, model/data/objectives/budgets and all prior outcomes unchanged",
        )
        destination = revisions / (small_ref(executor)["sha256"] + ".json")
        coverage.seal(destination, value)
        atomic_json(root / "executor-current.json", reference(destination))
        return reference(destination)


def make_plan(parent, output, policy=Policy(), *, execute_preparation=False, prior=None):
    output = Path(output).resolve()
    metadata_admission(output)
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, plan, loaded = load_plan(output)
            if loaded != policy or basis(parent) != plan["inputs"]["basis"]:
                raise ValueError("cannot retarget sealed latent policy/basis")
            if prior is not None and (
                not plan.get("prior_preparation")
                or plan["prior_preparation"]["root"] != str(Path(prior).resolve())
            ):
                raise ValueError("cannot retarget sealed prior preparation carry")
            return path
        spec, value = prepare_inputs(parent, output, policy, execute_preparation, prior)
        if not value:
            return None
        ledger = output / "planning-attempts.json"
        attempts = read(ledger) if ledger.exists() else []
        if len(attempts) >= 2:
            raise BudgetStop("finite latent planning retries exhausted")
        owner = "planning-" + uuid.uuid4().hex
        for writer in runtime.writers(output, "planning", dict(limits=limits()), owner):
            runtime.logical_write(writer, 32 * 1024**2)
        attempts.append(dict(attempt=owner, source=implementation_hash()))
        atomic_json(ledger, attempts)
        value = core(output, spec, value, policy, runtime.snapshot(output))
        coverage.seal(output / "resolved_config.json", dict(schema=SCHEMA + "_resolved", **value))
        plan = dict(schema=SCHEMA, **value, resolved_config=reference(output / "resolved_config.json"))
        plan["identity"] = canonical_hash(plan)
        seal_plan(output / "plan.json", plan)
        return output / "plan.json"


def load_plan(output):
    root = Path(output).resolve()
    metadata_admission(root)
    path = root / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed latent plan changed")
    spec = small_ref(plan["inputs"]["preparation"])
    policy = Policy(**spec["policy"])
    if canonical_hash({k: v for k, v in spec.items() if k != "identity"}) != spec["identity"]:
        raise ValueError("sealed preparation inputs changed")
    if not spec["basis"]["fixture"] and policy != Policy():
        raise ValueError("real latent policy cannot be weakened")
    if spec["source"] != small_ref(plan["initial_executor"])["sha256"]:
        raise ValueError("preparation/executor source differs")
    if spec.get("retention_policy") != RETENTION_POLICY:
        raise ValueError("explicit finite-family retention contract required")
    carry = spec.get("prior_preparation")
    if carry != prior_preparation(carry["root"] if carry else None, spec["basis"], policy):
        raise ValueError("prior failed preparation accounting changed")
    carry_main(root, carry)
    if (
        basis(
            Path(spec["basis"]["parent"]["manifest"]).parent
            if not spec["basis"].get("schema")
            else Path(spec["basis"]["fixture_basis_path"])
        )
        != spec["basis"]
    ):
        raise ValueError("latent checkpoint/diagnostic basis changed")
    value = prepared(root / "preparation", spec)
    if not value:
        raise ValueError("closed reference preparation required")
    expected = core(root, spec, value, policy, plan["initial_executor"])
    if raw != dict(schema=SCHEMA, **expected, resolved_config=plan["resolved_config"]) or small_ref(
        plan["resolved_config"]
    ) != dict(schema=SCHEMA + "_resolved", **expected):
        raise ValueError("latent source/data/objective/draws/budgets/runtime changed")
    verified_executor(root, plan["initial_executor"])
    return path, plan, policy


def evaluation_rows(plan, panel):
    if panel not in ("confirm", "confirm_retention"):
        raise ValueError("new confirmation panel required")
    rows = [r for r in small_ref(plan["confirmation"])["records"] if r["split"] == panel]
    policy = Policy(**plan["policy"])
    expected = 8 * policy.confirm_per_family if panel == "confirm" else 16 * policy.retention_per_family
    if len(rows) != expected or len({r["group_id"] for r in rows}) != expected:
        raise ValueError("exact sealed new logical-group roster required")
    return rows


def result(root, name, plan):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    wrapper = runtime.small_json(path)
    value = wrapper["result"]
    if wrapper["plan_identity"] != plan["identity"] or canonical_hash(value) != wrapper["sha256"]:
        raise ValueError("latent publication changed")
    owner = value.get("attempt")
    if not isinstance(owner, str) or Path(owner).name != owner:
        raise ValueError("owning latent attempt required")
    receipt = Path(root) / "attempts" / name / owner / "receipt.json"
    if not receipt.exists() or read(receipt)["status"] != "completed":
        return None
    if read(receipt)["result"] != reference(path) or read(receipt)["plan"] != reference(
        Path(root) / "plan.json"
    ):
        raise ValueError("latent result/receipt ownership changed")
    for ref in value.get("artifacts", []):
        runtime.checked(ref)
    return value


def reuse_targets(run, plan):
    source = small_ref(plan["target_source"])
    labels = source["result"]
    if (
        canonical_hash(labels) != source["sha256"]
        or not labels["teacher_frozen"]
        or not labels["codec_frozen"]
    ):
        raise ValueError("original frozen teacher/codec cache required")
    rows = small_ref(plan["corpus"])["records"]
    for row in rows:
        target = small_ref(labels["targets"][row["id"]])
        fine = torch.load(runtime.checked(target["tensor"]), map_location="cpu", weights_only=True)["fine"]
        if (
            fine.requires_grad
            or fine.shape != (len(row["answer_ids"]), len(labels["scales"]["31"]))
            or not bool(fine.isfinite().all())
        ):
            raise ValueError("unaltered finite detached full-length fine codes required")
        run.charge(steps=1, answer=len(row["answer_ids"]))
    return dict(
        labels,
        reused_from=plan["target_source"],
        new_teacher_or_codec_updates=0,
        artifacts=[plan["target_source"]],
    )


def execute_job(output, name):
    if name not in JOBS:
        raise ValueError("registered latent pilot job required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != small_ref(selected_executor(path.parent, plan))["sha256"]:
            raise ValueError("use sealed latent executor")
        if result(path.parent, name, plan):
            return 0
        if any(not result(path.parent, n, plan) for n in JOBS[: JOBS.index(name)]):
            raise ValueError("earlier owned latent stages required")
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite latent worker retries exhausted")
        run = Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            run.reserve(
                "asset_read_bytes",
                (
                    2 * 1024**4
                    if name in ARMS
                    else 512 * 1024**3
                    if name in ("recovery_save", "recovery_restore")
                    else 128 * 1024**3
                ),
            )
            if name == "qa":
                prep = read(runtime.checked(plan["inputs"]["prepared_result"]))["result"]
                qa = small_ref(prep["qa"])
                value = dict(
                    reference_qa=prep["qa"],
                    conversations=qa["conversations"],
                    functional_tests=qa["functional_tests"],
                    artifacts=[prep["qa"]],
                    model_calls=0,
                )
            elif name == "targets":
                value = reuse_targets(run, plan)
            elif name in ("recovery_save", "recovery_restore"):
                from ncm_lab.block8.latent_weight_recovery import execute

                value = execute(run, plan, policy, name == "recovery_restore")
            elif name == "recovery_retire":
                from ncm_lab.block8.latent_weight_recovery import retire

                value = retire(run, plan)
            elif name == "initial":
                from ncm_lab.block8.coverage_evaluation import baseline

                value = baseline(run, plan, policy, "initial")
            elif name in ARMS:
                from ncm_lab.block8.coverage_training import train

                value = train(
                    run,
                    plan,
                    replace(policy, latent_weight=plan["design"]["latent_weights"][name]),
                    name,
                    admission_fn=training_admission,
                )
            else:
                from ncm_lab.block8.latent_weight_evaluation import execute

                value = execute(run, plan, policy, name)
            value = dict(value, attempt=run.id)
            pub = dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value))
            run.save(run.path / "publication.json", pub)
            destination = path.parent / f"results-{name}.json"
            run.save(destination, pub, replace=destination.exists())
            status = "completed"
        except BaseException as exc:
            status = "budget_stopped" if isinstance(exc, BudgetStop) else "failed"
            value = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-16000:])
            print(json.dumps(dict(stage=name, status=status, **value)), flush=True)
        finally:
            status = run.finish(status, value, path)
        return 0 if status == "completed" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-preparation", type=Path)
    parser.add_argument(
        "--update-executor",
        help="Register a reviewed operational correction without changing the scientific plan",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.update_executor:
            print(
                json.dumps(dict(executor_revision=update_executor(args.output, args.update_executor))),
                flush=True,
            )
            return 0
        if args.prior_preparation and not args.parent:
            raise ValueError("new prior-preparation selection requires --parent; resume uses sealed carry")
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.monitor:
            state = coverage.monitor(args.output)
        else:
            path = (
                make_plan(
                    args.parent, args.output, execute_preparation=args.execute, prior=args.prior_preparation
                )
                if args.parent
                else load_plan(args.output)[0]
            )
            if not args.execute:
                print(
                    json.dumps(
                        dict(status="planned" if path else "preparation_planned", model_work_started=False)
                    ),
                    flush=True,
                )
                return 0
            state = runtime.supervise(
                args.output,
                loader=load_plan,
                jobs=JOBS,
                worker_module=MODULE,
                executor_selector=selected_executor,
            )
        return 0 if state["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="failed", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
