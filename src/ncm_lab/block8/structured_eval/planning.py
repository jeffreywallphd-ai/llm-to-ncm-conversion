"""Metadata-only readiness, then explicit immutable tokenizer/context admission."""

from collections import Counter
from pathlib import Path

from .data import validate_dataset
from .preparation import training_export, validate_config
from .profiles import RealTokenizer, resolve
from .runtime import Phase, canonical, checked, read, reference, source_identity, write


def tokenize(dataset, tokenizer, policy, budget):
    encoded, rejected = {}, {}
    for row in dataset["records"]:
        prompt = tokenizer.prompt(row["prompt"])
        answer = tokenizer.answer(row["reference"])
        budget.charge(tokenizer_positions=len(prompt)+len(answer), cases=1)
        if (not prompt or not answer or answer[-1] not in tokenizer.eos_ids
                or any(t in tokenizer.eos_ids for t in answer[:-1])):
            raise ValueError("actual reference tokenization must contain exactly one terminal EOS")
        encoded[row["id"]] = dict(prompt_ids=prompt, reference_ids=answer)
        if len(answer) + policy["answer_margin_tokens"] > policy["max_generation_tokens"]:
            rejected[row["root_id"]] = "reference_plus_margin_exceeds_answer_cap"
    caps = {}
    for suite in ("sudoku", "graph", "maze", "conceptarc"):
        lengths = [len(encoded[r["id"]]["reference_ids"]) for r in dataset["records"]
                   if r["suite"] == suite and r["root_id"] not in rejected]
        if not lengths:
            raise ValueError("suite has no answer-admitted roots: " + suite)
        cap = max(policy["min_generation_tokens"], max(lengths)+policy["answer_margin_tokens"])
        caps[suite] = (cap+7)//8*8
        if caps[suite] > policy["max_generation_tokens"]:
            raise ValueError("rounded answer cap exceeds declared ceiling")
    for row in dataset["records"]:
        if len(encoded[row["id"]]["prompt_ids"]) + caps[row["suite"]] > policy["max_context_tokens"]:
            rejected[row["root_id"]] = "prompt_plus_common_suite_cap_exceeds_context"
    admitted = [r for r in dataset["records"] if r["root_id"] not in rejected]
    for suite in caps:
        for split in ("train", "dev", "test"):
            if not any(r["suite"] == suite and r["split"] == split for r in admitted):
                raise ValueError("suite/split has no admitted whole roots: " + suite + "/" + split)
    return dict(records={r["id"]: encoded[r["id"]] for r in admitted}, suite_generation_caps=caps,
                admitted_ids=[r["id"] for r in admitted],
                excluded_roots=[dict(root_id=k, reason=v) for k, v in sorted(rejected.items())],
                selection="Whole-root token/context admission before model outcomes; ConceptARC subset explicitly reported",
                admitted_suite_split=dict(Counter(r["suite"]+":"+r["split"] for r in admitted)))


def plan(config_path, dataset_ref, output, *, execute=False, tokenizer_factory=RealTokenizer,
         profile_resolver=resolve, allow_fixture=False):
    config = read(config_path)
    validate_config(config)
    prepared = checked(dataset_ref)
    owner = checked(prepared["owner"])
    if (owner.get("status") != "completed" or owner.get("result") != prepared["dataset"]
            or owner.get("identity") != prepared["identity"]):
        raise ValueError("prepared dataset lacks matching closed ownership")
    dataset = checked(prepared["dataset"])
    validate_dataset(dataset, allow_fixture=allow_fixture)
    if bool(dataset["fixture"]) != bool(allow_fixture):
        raise ValueError("real/fixture plan scope differs")
    profiles, pending = profile_resolver(config)
    if pending:
        return dict(status="pending", required_models=pending, model_work_started=False,
                    network_work_started=False, current_experiment_changed=False)
    if not execute:
        return dict(status="ready_to_tokenize", model_work_started=False,
                    network_work_started=False, profiles=[p["id"] for p in profiles],
                    note="Explicit --execute seals actual tokenizer lengths/context admission; no models loaded")
    output = Path(output).resolve()
    source = source_identity()
    identity = canonical([reference(config_path), dataset_ref, profiles, source])
    if (output / "plan.json").exists():
        value = read(output / "plan.json")
        if value["inputs_identity"] != identity:
            raise ValueError("immutable comparison plan inputs changed")
        checked(value["tokenization"])
        return reference(output / "plan.json")
    with Phase(output, "plan", identity, config["budgets"]["plan"]).open() as budget:
        # All required completed owners are resolved and metered again before
        # tokenization; no partial endpoint can become a silent substitute.
        profiles2, pending = profile_resolver(config, budget)
        if pending or profiles2 != profiles:
            raise ValueError("checkpoint readiness changed while sealing plan")
        tokenizer = tokenizer_factory(config)
        if bool(tokenizer.fixture) != bool(allow_fixture):
            raise ValueError("fixture tokenizer cannot produce a real plan")
        tokenization = tokenize(dataset, tokenizer, config["evaluation"], budget)
        token_ref = write(output / "tokenization.json", tokenization, budget=budget)
        rows = {r["id"]: r for r in dataset["records"]}
        training = [dict(row, **tokenization["records"][row["id"]])
                    for row in training_export([rows[k] for k in tokenization["admitted_ids"]])]
        training_ref = write(output / "admitted-training.json",
            dict(schema="ncm_structured_training_data_v1", fixture=allow_fixture,
                 dataset=dataset_ref, records=training, excluded_roots=tokenization["excluded_roots"]), budget=budget)
        for profile in profiles:
            if profile.get("task_adaptation_proven"):
                if checked(profile["training_dataset"], budget) != checked(training_ref, budget):
                    raise ValueError("claimed task adaptation used a different admitted training corpus")
        adoption = write(output / "next-training-contract.json", dict(
            schema="ncm_structured_next_training_contract_v1", fixture=allow_fixture,
            admitted_training=training_ref, evaluation_dataset=dataset_ref,
            heldout_root_ids=sorted({r["root_id"] for r in dataset["records"] if r["split"] != "train"}),
            initializer_candidates=[p["export"] for p in profiles if p["mode"] == "native"],
            required_export_metadata=dict(structured_training=training_ref),
            required_controls="Original Qwen AR plus matched task-adapted AR/native; fixed endpoints and paired exposures",
            status="Available data contract; no task-adaptation training has been launched",
            current_profiles_are_task_adapted=all(p.get("task_adaptation_proven", False)
                                                 for p in profiles if p["kind"] != "original")), budget=budget)
        tests = [rows[k] for k in tokenization["admitted_ids"]
                 if rows[k]["split"] == "test" or rows[k].get("role") == "format_admission"]
        calls = positions = 0
        for profile in profiles:
            for row in tests:
                cap = tokenization["suite_generation_caps"][row["suite"]]
                prompt = len(tokenization["records"][row["id"]]["prompt_ids"])
                commit = profile["commit_tokens"]
                count = cap//commit
                calls += count
                positions += count*(prompt + (8 if profile["mode"] == "native" else 0)) + commit*count*(count-1)//2
        limits = config["budgets"]["evaluate"]["per_attempt"]
        if (calls > limits["model_calls"] or positions > limits["source_positions"]
                or len(tests)*len(profiles) > limits["cases"]):
            raise ValueError("planned worst-case model calls/positions/cases exceed evaluation admission")
        value = dict(schema="ncm_structured_comparison_plan_v1", fixture=allow_fixture,
            inputs_identity=identity, config=reference(config_path, budget), prepared=dataset_ref,
            dataset=prepared["dataset"], tokenization=token_ref, training=training_ref,
            next_training_contract=adoption,
            profiles=profiles, tokenizer=tokenizer.identity(), source=source,
            asset_root=config["asset_root"], inference_policy=config["evaluation"]["inference_policy"],
            max_context_tokens=config["evaluation"]["max_context_tokens"],
            policy=config["evaluation"], limits=config["budgets"]["evaluate"],
            upper_bound=dict(cases=len(tests)*len(profiles), model_calls=calls,
                             processed_positions=positions),
            scope="Software fixture only" if allow_fixture else
                  "Four structured task suites; original/adapted AR and native capability/recipe comparisons, not isolated hierarchy causality or broad LLM equivalence")
        value["identity"] = canonical(value)
        result = write(output / "plan.json", value, budget=budget)
        budget.durable()
        return result
