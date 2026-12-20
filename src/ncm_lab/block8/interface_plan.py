"""Register selective Block8 copy training against exact audited inputs."""

from dataclasses import asdict
import math
from pathlib import Path
import re

from ncm_lab.block8 import panel_evaluation as panels
from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_data import SEED, SUITES, UPDATES, build_copy_bank, measure_schedule, paired_draws
from ncm_lab.block8.structured_eval.profiles import RealTokenizer
from ncm_lab.block8.structured_eval.runtime import Phase, canonical, checked, raw, read, reference, write
from ncm_lab.runtime.io import canonical_hash


SCHEMA = "block8_copy_supervision_v1"
GIB = 1024**3
MIB = 1024**2
ARM_UPDATES = 1250
RETENTION_RESERVE = 30_000_000_000
TRAINING = Training(steps=UPDATES, accumulation=8, learning_rate=2e-6, new_learning_rate=2e-5,
                    warmup_steps=20, validation_interval=250, checkpoint_interval=250)


def fitting_numerics():
    import torch

    return dict(torch=str(torch.__version__), deterministic=True, cudnn_deterministic=True,
                cudnn_benchmark=False, cuda_workspace=":4096:8", attention="registered_auto")


def parameter_inventory(export, budget):
    record = checked(export, budget)
    weights = checked(record["weights"], budget)
    fields = {key["value"]: value for key, value in weights["tree"]["items"]}
    inventory = {key["value"]: math.prod(value["shape"])
                 for key, value in fields["model"]["items"] if value["dtype"] == "bfloat16"}
    projections = {key for key in inventory if re.fullmatch(
        r"backbone\.model\.layers\.\d+\.self_attn\.[qv]_proj\.weight", key)}
    hierarchy = {key for key in inventory if not key.startswith("backbone.")}
    full = sum(inventory.values())
    causal = sum(inventory[key] for key in projections)
    joint = causal+sum(inventory[key] for key in hierarchy)
    if (full, len(projections), causal, len(hierarchy), joint) != (
        8_250_600_480, 72, 754_974_720, 179, 814_839_840
    ):
        raise ValueError("declared warm export does not match the selected Q/V and hierarchy inventory")
    return dict(total_parameters=full, causal_parameters=causal, joint_parameters=joint,
                causal_names=sorted(projections), joint_names=sorted(projections|hierarchy),
                weights_bytes=2*full, static_joint_bytes=2*full+10*joint,
                raw_recovery_bytes=2*full+8*joint)


def limits(audit, training, evaluation):
    max_context = max(len(case["variants"][name]["prompt_ids"])+case["cap"]
                      for case in evaluation for name in case["variants"])
    longest = max(len(row["prompt_ids"])+len(row["answer_ids"])+8 for row in training)
    # The gate uses the longest admitted geometry. Training may replay at most
    # 250 updates beyond the fixed schedule under the same active-set policy.
    views = ARM_UPDATES*TRAINING.accumulation
    source_train = max(sum(audit["source_positions"].values()), views*longest)
    evaluation_calls = sum(case["cap"]+2*(case["cap"]//8) for case in evaluation)
    work = max(3*views, evaluation_calls)
    source = max(2*source_train, evaluation_calls*max_context)
    answer = max(16*views, sum(3*case["cap"] for case in evaluation))
    return dict(
        per_attempt_calls=work+1024, per_model_calls=2*work+2048, aggregate_calls=10*work+16384,
        per_attempt_source_positions=source+longest*1024,
        per_model_source_positions=2*source+longest*2048,
        aggregate_source_positions=10*source+longest*16384,
        per_attempt_answer_canvas=answer+16384, per_model_answer_canvas=2*answer+32768,
        aggregate_answer_canvas=10*answer+262144,
        per_attempt_storage=80*GIB, per_model_storage=90*GIB, aggregate_storage=110*GIB,
        per_attempt_writes=160*GIB, per_model_writes=192*GIB, aggregate_writes=384*GIB,
        max_worker_log_bytes=16*MIB,
        extra=dict(asset_read_bytes=dict(per_attempt=384*GIB, aggregate=2*1024*GIB),
                   causal_copy_updates=dict(per_attempt=ARM_UPDATES, aggregate=ARM_UPDATES),
                   joint_copy_updates=dict(per_attempt=ARM_UPDATES, aggregate=ARM_UPDATES),
                   gate_updates=dict(per_attempt=2, aggregate=6),
                   metadata_reads=dict(per_attempt=2*GIB, aggregate=16*GIB),
                   metadata_files=dict(per_attempt=16000, aggregate=100000),
                   sandbox_calls=dict(per_attempt=96, aggregate=400),
                   bootstrap_draws=dict(per_attempt=2_000_000, aggregate=4_000_000),
                   evaluation_model_loads=dict(per_attempt=1, aggregate=4),
                   evaluation_passes=dict(per_attempt=576, aggregate=1440)),
    )


def evaluation_roster(roster, records):
    tracking = [dict(case, variants={k: v for k, v in case["variants"].items() if k != "compact"})
                for case in roster["cases"]]
    if len(tracking) != 168:
        raise ValueError("exact frozen legacy and language tracking roster required")
    roots = {
        suite: set(sorted({row["group_id"] for row in records if row["family"] == suite
                           and row["domain"] == "structured"},
                          key=lambda root: canonical_hash([SEED, "fit", suite, root]))[:4])
        for suite in SUITES
    }
    fit = [dict(id=row["id"], root_id=row["group_id"], suite=row["family"], role="fit",
                difficulty=row["difficulty"], cap=row["cap"], row=row["evaluation_row"],
                variants={"legacy": dict(prompt_ids=row["prompt_ids"], answer_ids=row["answer_ids"])})
           for row in records if row["domain"] == "structured" and row["group_id"] in roots[row["family"]]]
    if len(fit) != 24:
        raise ValueError("preselected held-in panel must contain four whole roots per suite")
    return tracking+fit


def prepare(assay, decision, output):
    output = Path(output).resolve()
    source = panels.snapshot(output)
    identity = canonical([SCHEMA, assay, decision, source])
    path = output/"plan.json"
    if path.exists():
        plan = read(path)
        if plan["inputs_identity"] != identity:
            raise ValueError("immutable copy-training plan inputs changed")
        return reference(path)
    caps = dict(read_bytes=192*MIB, write_bytes=96*MIB, retained_bytes=48*MIB,
                files=8192, tokenizer_positions=2_000_000)
    prep = Phase(output, "prepare", identity, dict(attempts=1, per_attempt=caps,
                 aggregate=caps, wall_seconds=1800, stall_seconds=14400))
    with prep.open() as budget:
        decision_path = Path(decision["manifest"])
        if reference(decision_path, budget) != decision or decision_path.parent != output:
            raise ValueError("accepted copy-study decision snapshot required")
        raw(decision_path, limit=64*1024, budget=budget)
        closure = checked(assay, budget)
        report = checked(closure["report"], budget)
        assay_plan = checked(closure["plan"], budget)
        assay_audit = read(Path(assay["manifest"]).with_name("audit.json"), budget)
        if (closure["status"] != "completed" or report["optimizer_updates"] != 0
                or assay_audit["status"] != "passed" or assay_audit["report"] != closure["report"]
                or assay_audit["case_records"] != 960):
            raise ValueError("completed independently recounted format assay required")
        old = checked(assay_plan["predecessor"], budget)
        structured_plan = checked(old["input_plan"], budget)
        admitted = checked(structured_plan["training"], budget)
        if admitted["fixture"] is not False or len(admitted["records"]) != 327:
            raise ValueError("the verified 327 training-only structured rows are required")
        structured = checked(structured_plan["dataset"], budget)
        evaluation = checked(assay_plan["roster"], budget)
        config = checked(structured_plan["config"], budget)
        tokenizer = RealTokenizer(config)
        if tokenizer.identity() != assay_plan["tokenizer"]:
            raise ValueError("assay and training tokenization differ")
        copy, excluded = build_copy_bank(structured, {row["id"] for row in admitted["records"]},
                                        evaluation["cases"], tokenizer, budget)
        prior = checked(assay_plan["core"], budget)
        rehearsal = checked(prior["corpus"], budget)
        rows, draws = paired_draws(copy, rehearsal, prior["draws"]["replay"], evaluation["cases"])
        measured = measure_schedule(rows, draws, tokenizer.eos_ids)
        if measured["views"] != dict(copy=5000, short=1500, long=1500):
            raise ValueError("fixed copy/rehearsal allocation differs")
        eval_cases = evaluation_roster(evaluation, rows)
        checkpoint = assay_plan["profiles"][0]["export"]
        inventory = parameter_inventory(checkpoint, budget)
        corpus = write(output/"corpus.json", dict(records=rows, template_sha256=tokenizer.identity()["template_sha256"],
                       fixture=False, excluded_copy_roots=excluded), budget=budget)
        assigned = write(output/"draws.json", draws, budget=budget)
        cases = write(output/"evaluation-roster.json", dict(cases=eval_cases, parent=assay_plan["roster"]), budget=budget)
        core = dict(schema=SCHEMA, inputs_identity=identity, decision=decision, checkpoint=checkpoint,
                    inputs=dict(assay=assay, settings=prior["inputs"]["settings"]),
                    expected_initial_fingerprint=assay_plan["profiles"][0]["fingerprint"],
                    original_dataset=prior["original_dataset"], teacher=prior["teacher"], codec=prior["codec"],
                    corpus=corpus, draws=assigned, draw_audit=measured, evaluation_roster=cases,
                    baseline=closure["report"], baseline_plan=closure["plan"], inventory=inventory,
                    optimization=asdict(TRAINING), initial_executor=source, asset_root=prior["asset_root"],
                    fitting_numerics=fitting_numerics(),
                    tokenizer=assay_plan["tokenizer"], eos_ids=tokenizer.eos_ids, sandbox=assay_plan["sandbox"],
                    reserve_free_bytes=RETENTION_RESERVE, inference_policy=assay_plan["inference_policy"],
                    max_context_tokens=4096, language_context_tokens=1536,
                    limits=limits(measured, rows, eval_cases), seed=SEED, origin="real_model",
                    retention=dict(latest_full_recoveries_per_active_stage=1, preserve_failed_attempts=True),
                    clock_policy="four-hour durable progress inactivity")
        core["identity"] = canonical_hash(core)
        result = write(path, core, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
