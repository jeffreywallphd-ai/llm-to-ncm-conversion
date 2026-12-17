"""Full eight-token complete-answer learnability on new longer tasks."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import traceback

from ncm_lab.block8 import curriculum as previous_study
from ncm_lab.block8 import panel_evaluation as runtime
from ncm_lab.block8 import transfer
from ncm_lab.block8.config import Training
from ncm_lab.block8.curriculum_data import draw_plan
from ncm_lab.block8.probe_quality import sandbox_identity
from ncm_lab.block8.transfer_data import LONG_FAMILIES, exclusion_key, long_task
from ncm_lab.data.tokenization import prompt_tokens
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, implementation_hash, read, reference, write_json

SCHEMA = "block8_long_complete_answer_gate_v1"
MODULE = "ncm_lab.block8.long8"
JOBS = ("targets", "gate", "report")


@dataclass(frozen=True)
class Policy:
    steps: int = 800
    train_per_family: int = 2
    dev_per_family: int = 2
    blocks_per_update: int = 4
    evaluation_interval: int = 50
    checkpoint_interval: int = 100
    minimum_gate: int = 15
    require_all_code: bool = True
    consecutive_gate: int = 2
    generation_cap: int = 128
    seed: int = 20261205
    shard_bytes: int = 67108864
    max_attempts: int = 2
    max_stall_seconds: int = 14400

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "require_all_code":
                if type(value) is not bool:
                    raise ValueError("explicit functional gate required")
            elif type(value) is not int or value < (0 if key == "minimum_gate" else 1):
                raise ValueError("finite long-answer gate policy required")
        if (
            self.steps > 800
            or self.train_per_family > 2
            or self.dev_per_family > 2
            or self.blocks_per_update > 4
            or self.minimum_gate > 8 * self.train_per_family
            or self.generation_cap > 128
            or self.generation_cap % 8
            or self.consecutive_gate > 2
            or not 1024 <= self.shard_bytes <= 67108864
            or self.max_attempts > 2
            or self.max_stall_seconds > 14400
        ):
            raise ValueError("long-answer gate exceeds reviewed bounds")

    def optimization(self):
        return Training(
            steps=self.steps,
            accumulation=self.blocks_per_update,
            learning_rate=1e-5,
            new_learning_rate=1e-4,
            warmup_steps=min(20, self.steps - 1),
            checkpoint_interval=self.checkpoint_interval,
            validation_interval=self.evaluation_interval,
            shard_bytes=self.shard_bytes,
        )


def prepare_corpus(tokenizer, eos, previous, policy, fixture=False):
    excluded = {exclusion_key(r) for r in previous}
    old_groups = {r["group_id"] for r in previous}
    seen, groups, rows = set(excluded), set(old_groups), []
    for family in LONG_FAMILIES:
        selected = 0
        for index in range(10000):
            raw = long_task(family, index, policy.seed)
            key = exclusion_key(raw)
            group = "algorithmic:" + raw["semantic_key"]
            if key in seen or group in groups:
                continue
            prompt = prompt_tokens(tokenizer, raw["prompt"])
            answer = tokenizer.encode(raw["answer"], add_special_tokens=False) + [eos]
            if (
                not prompt
                or len(prompt) > 256
                or not 1 <= len(answer) <= 128
                or eos in answer[:-1]
                or (not fixture and len(answer) < 32)
            ):
                raise ValueError("bounded genuine long complete answers required")
            train = selected < policy.train_per_family
            rows.append(
                dict(
                    id=f"long8-{family}-{index}",
                    split="train" if train else "dev",
                    gate=train,
                    group_id=group,
                    exclusion_key=key,
                    prompt_ids=prompt,
                    answer_ids=answer,
                    **raw,
                )
            )
            seen.add(key)
            groups.add(group)
            selected += 1
            if selected == policy.train_per_family + policy.dev_per_family:
                break
        else:
            raise ValueError("finite new long-task generation allowance exhausted")
    value = dict(
        schema=SCHEMA + "_corpus",
        records=rows,
        fixture=fixture,
        seed=policy.seed,
        eos_ids=[eos],
        template_sha256=canonical_hash(tokenizer.chat_template),
        excluded_prior_keys=sorted(excluded),
        counts=dict(
            train=8 * policy.train_per_family, dev=8 * policy.dev_per_family, gate=8 * policy.train_per_family
        ),
        scope="Held-in complete long-answer learnability; separate shared-family parameter dev instances, not broad quality.",
        preparation_limits=dict(
            candidate_attempts=80000, metadata_read_bytes=128 * 1024**2, output_bytes=16 * 1024**2
        ),
    )
    validate_corpus(value, previous, policy, fixture)
    if len(json.dumps(value).encode()) > 16 * 1024**2:
        raise BudgetStop("finite long-task metadata allowance exhausted")
    return value


def validate_corpus(value, previous, policy, fixture):
    rows = value["records"]
    excluded = {exclusion_key(r) for r in previous}
    old_groups = {r["group_id"] for r in previous}
    if (
        value["schema"] != SCHEMA + "_corpus"
        or bool(value["fixture"]) != bool(fixture)
        or value["seed"] != policy.seed
        or value["excluded_prior_keys"] != sorted(excluded)
        or len(rows) > 32
        or len({r["id"] for r in rows}) != len(rows)
        or len({r["group_id"] for r in rows}) != len(rows)
        or len({r["exclusion_key"] for r in rows}) != len(rows)
    ):
        raise ValueError("disjoint long-answer corpus required")
    for row in rows:
        if (
            row["family"] not in LONG_FAMILIES
            or row["split"] not in ("train", "dev")
            or row["gate"] != (row["split"] == "train")
            or row["group_id"] in old_groups
            or row["exclusion_key"] in excluded
            or row["exclusion_key"] != exclusion_key(row)
            or row["group_id"] != "algorithmic:" + row["semantic_key"]
            or not row["prompt_ids"]
            or len(row["prompt_ids"]) > 256
            or not 1 <= len(row["answer_ids"]) <= 128
            or row["answer_ids"][-1] not in value["eos_ids"]
            or any(t in value["eos_ids"] for t in row["answer_ids"][:-1])
            or (not fixture and len(row["answer_ids"]) < 32)
        ):
            raise ValueError("long-answer split/identity/length/EOS contract changed")
    counts = dict(
        train=8 * policy.train_per_family, dev=8 * policy.dev_per_family, gate=8 * policy.train_per_family
    )
    if value["counts"] != counts:
        raise ValueError("long-answer counts changed")
    for family in LONG_FAMILIES:
        for split, count in [("train", policy.train_per_family), ("dev", policy.dev_per_family)]:
            if sum(r["family"] == family and r["split"] == split for r in rows) != count:
                raise ValueError("balanced separate train/dev instances required")


def parent_inputs(parent):
    path, prior, _ = transfer.load_plan(parent)
    status = Path(parent) / "status.json"
    if (
        not transfer.result(parent, "compare", prior)
        or not status.exists()
        or read(status).get("status") != "completed"
    ):
        raise ValueError("completed transfer diagnostic required")
    old = previous_study.load_plan(Path(prior["inputs"]["parent"]["manifest"]).parent)[1]
    previous = [
        *read(runtime.checked(prior["previous_corpus"]))["records"],
        *read(runtime.checked(prior["cohort"]))["records"],
    ]
    return path, prior, old, previous


def make_plan(parent, output, policy=Policy(), fixture_corpus=None):
    from ncm_lab.teacher.model import load_tokenizer

    parent, output = Path(parent).resolve(), Path(output).resolve()
    parent_path, prior, old, previous = parent_inputs(parent)
    settings = read(runtime.checked(prior["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    if not fixture and (policy != Policy() or fixture_corpus):
        raise ValueError("real long gate cannot be weakened")
    with runtime.kernel_lock(output / "writer.lock"):
        if (output / "plan.json").exists():
            path, saved, _ = load_plan(output)
            if saved["inputs"]["parent"] != reference(parent_path) or saved["policy"] != asdict(policy):
                raise ValueError("sealed long-gate inputs changed")
            return path
        value = (
            read(fixture_corpus)
            if fixture_corpus
            else prepare_corpus(
                load_tokenizer(settings["model"]), prior["eos_ids"][0], previous, policy, fixture
            )
        )
        validate_corpus(value, previous, policy, fixture)
        corpus_path = output / "corpus.json"
        write_json(corpus_path, value, exclusive=True)
        core = dict(
            inputs=dict(
                parent=reference(parent_path),
                comparison=reference(parent / "results-compare.json"),
                settings=prior["inputs"]["settings"],
            ),
            checkpoint=prior["models"]["direct500"],
            expected_initial_fingerprint=prior["expected_fingerprints"]["direct500"],
            original_dataset=prior["dataset"],
            codec=prior["codec"],
            teacher=old["teacher"],
            corpus=reference(corpus_path),
            previous_corpora=[prior["previous_corpus"], prior["cohort"]],
            eos_ids=prior["eos_ids"],
            asset_root=prior["asset_root"],
            initial_executor=runtime.snapshot(output),
            policy=asdict(policy),
            jobs=list(JOBS),
            draws=draw_plan(value, policy.steps, policy.seed, True, policy.blocks_per_update),
            sandbox=sandbox_identity(),
            origin="software_fixture" if fixture else "long_complete_answer_learnability",
            reserve_free_bytes=1 if fixture else 50000000000,
            design=dict(
                commit_tokens=8,
                physical_canvas=8,
                hierarchy_updates=32,
                initialization="Direct+500 parameter warm start, fresh optimizer; not a resumed AdamW trajectory",
                supervision="Hard committed8 CE +0.1 pointwise original frozen codec all16 cumulative losses +0.1 causal CE; targets and future references outside native forward",
                gate="At least15/16 complete correct including genuineEOS, with all8 code cases complete/functional, on two consecutive scheduled held-in checks; dev never decides gate",
                selection="Prespecified held-in stopping criterion or fixed800 endpoint, no dev checkpoint selection",
                next="Broader controlled coherent block8 coverage only after successful learnability; no broad generalization claim from gate",
            ),
            retention=dict(
                latest_full_recoveries_per_active_stage=1,
                retire_optimizer_after_successful_export=True,
                preserve_failed_attempts=True,
                scope="New experiment only; never earlier runs.",
            ),
            clock_policy="Four-hour durable-progress inactivity and elapsed observations; no absolute-hour cutoff",
            limits=dict(
                per_attempt_calls=120000,
                per_model_calls=240000,
                aggregate_calls=300000,
                per_attempt_source_positions=80000000,
                per_model_source_positions=160000000,
                aggregate_source_positions=200000000,
                per_attempt_answer_canvas=1000000,
                per_model_answer_canvas=2000000,
                aggregate_answer_canvas=3000000,
                per_attempt_storage=200000000000,
                per_model_storage=280000000000,
                aggregate_storage=280000000000,
                per_attempt_writes=1200000000000,
                per_model_writes=2400000000000,
                aggregate_writes=2500000000000,
                max_worker_log_bytes=16 * 1024**2,
            ),
        )
        resolved = output / "resolved_config.json"
        write_json(resolved, dict(schema=SCHEMA + "_resolved", **core), exclusive=True)
        plan = dict(schema=SCHEMA, **core, resolved_config=reference(resolved))
        plan["identity"] = canonical_hash(plan)
        write_json(output / "plan.json", plan, exclusive=True)
        return output / "plan.json"


def load_plan(output):
    path = Path(output).resolve() / "plan.json"
    plan = runtime.small_json(path)
    raw = {k: v for k, v in plan.items() if k != "identity"}
    if plan["schema"] != SCHEMA or canonical_hash(raw) != plan["identity"]:
        raise ValueError("sealed long-gate plan changed")
    core = {k: v for k, v in raw.items() if k not in ("schema", "resolved_config")}
    if read(runtime.checked(plan["resolved_config"])) != dict(schema=SCHEMA + "_resolved", **core):
        raise ValueError("long-gate resolved settings changed")
    _, prior, old, previous = parent_inputs(Path(runtime.checked(plan["inputs"]["parent"])).parent)
    if (
        plan["checkpoint"] != prior["models"]["direct500"]
        or plan["expected_initial_fingerprint"] != prior["expected_fingerprints"]["direct500"]
        or plan["codec"] != prior["codec"]
        or plan["teacher"] != old["teacher"]
        or plan["original_dataset"] != prior["dataset"]
        or plan["inputs"]["settings"] != prior["inputs"]["settings"]
        or plan["previous_corpora"] != [prior["previous_corpus"], prior["cohort"]]
        or plan["eos_ids"] != prior["eos_ids"]
        or plan["asset_root"] != prior["asset_root"]
        or plan["jobs"] != list(JOBS)
    ):
        raise ValueError("long-gate parent/model/teacher/codec identity changed")
    for ref in [*plan["inputs"].values(), plan["initial_executor"], plan["checkpoint"]]:
        runtime.checked(ref)
    policy = Policy(**plan["policy"])
    settings = read(runtime.checked(plan["inputs"]["settings"]))
    fixture = settings["model"].get("fixture", False)
    value = read(runtime.checked(plan["corpus"]))
    validate_corpus(value, previous, policy, fixture)
    if (not fixture and policy != Policy()) or (plan["origin"] == "software_fixture") != bool(fixture):
        raise ValueError("long-gate real policy/scope changed")
    if value["template_sha256"] != read(runtime.checked(plan["original_dataset"]))["template_sha256"]:
        raise ValueError("original prompt template required")
    if plan["draws"] != draw_plan(value, policy.steps, policy.seed, True, policy.blocks_per_update):
        raise ValueError("long-gate draw schedule changed")
    return path, plan, policy


def result(root, name, plan):
    path = Path(root) / f"results-{name}.json"
    if not path.exists():
        return None
    value = runtime.small_json(path)
    if value["plan_identity"] != plan["identity"] or canonical_hash(value["result"]) != value["sha256"]:
        raise ValueError("long-gate result changed")
    for ref in value["result"].get("artifacts", []):
        runtime.checked(ref)
    return value["result"]


def execute_job(output, name):
    from ncm_lab.block8.curriculum_training import targets
    from ncm_lab.block8.long8_training import train, report

    if name not in JOBS:
        raise ValueError("known long-answer job required")
    with runtime.kernel_lock(Path(output) / "worker.lock"):
        path, plan, policy = load_plan(output)
        if implementation_hash() != read(runtime.checked(plan["initial_executor"]))["sha256"]:
            raise ValueError("use sealed long-gate executor")
        if result(path.parent, name, plan):
            return 0
        if len(list((path.parent / "attempts" / name).glob("*"))) >= policy.max_attempts:
            raise BudgetStop("finite long-gate attempts exhausted")
        run = previous_study.Run(path.parent, name, plan)
        status, value = "failed", None
        try:
            run.start()
            value = (
                targets(run, plan)
                if name == "targets"
                else train(run, plan, policy)
                if name == "gate"
                else report(run, plan, policy)
            )
            run.save(
                path.parent / f"results-{name}.json",
                dict(plan_identity=plan["identity"], result=value, sha256=canonical_hash(value)),
            )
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
    args = parser.parse_args(argv)
    try:
        if args.monitor:
            state = previous_study.monitor(args.output)
            if state["status"] != "completed":
                print(json.dumps(state), flush=True)
            return 0 if state["status"] == "completed" else 2
        if args.worker:
            if not args.execute:
                raise ValueError("worker requires explicit execution")
            return execute_job(args.output, args.worker)
        if args.parent:
            make_plan(
                args.parent,
                args.output,
                Policy(**read(args.fixture_policy)) if args.fixture_policy else Policy(),
                args.fixture_corpus,
            )
        else:
            load_plan(args.output)
        if not args.execute:
            print(json.dumps(dict(status="planned", model_work_started=False)))
            return 0
        state = runtime.supervise(args.output, loader=load_plan, jobs=JOBS, worker_module=MODULE)
        return 0 if state["status"] == "completed" else 2
    except (ValueError, OSError, BudgetStop, KeyError, TypeError) as exc:
        print(json.dumps(dict(status="blocked", error=f"{type(exc).__name__}: {exc}")), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
