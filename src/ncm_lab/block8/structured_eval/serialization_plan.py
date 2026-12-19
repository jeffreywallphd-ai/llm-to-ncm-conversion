"""Freeze paired serialization and language tracking rosters before inference."""

from collections import defaultdict
from pathlib import Path

from .profiles import POLICY, RealTokenizer
from .runtime import Phase, canonical, checked, read, reference, source_identity, write
from .serialization_data import structured_pairs


SCHEMA = "ncm_block8_serialization_assay_v1"
SEED = 20261219
PROFILES = ("uniform_content_ce-native", "uniform_content_ce-causal", "original-causal")
GIB = 1024**3
MIB = 1024**2
PREPARE_CAPS = dict(read_bytes=128*MIB, write_bytes=64*MIB, retained_bytes=32*MIB,
                    files=8192, tokenizer_positions=1024*1024)
ATTEMPT_CAPS = dict(
    read_bytes=512*MIB, write_bytes=4*GIB, retained_bytes=4*GIB, files=40000,
    model_calls=100000, source_positions=410000000, answer_positions=170000,
    canvas_positions=85000, cases=1000, asset_read_bytes=256*GIB,
    bootstrap_draws=1000000, sandbox_calls=100, model_loads=2,
)
AGGREGATE_CAPS = dict(
    ATTEMPT_CAPS, read_bytes=800*MIB, write_bytes=8*GIB, retained_bytes=8*GIB,
    files=80000, model_calls=110000, source_positions=451000000,
    answer_positions=187000, canvas_positions=93500, cases=1100, asset_read_bytes=512*GIB,
    bootstrap_draws=2000000, sandbox_calls=120, model_loads=4,
)
EVALUATION_LIMITS = dict(attempts=2, per_attempt=ATTEMPT_CAPS, aggregate=AGGREGATE_CAPS,
                         wall_seconds=None, stall_seconds=14400)


def balanced_language(rows, number, seed):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    for group in by_family.values():
        group.sort(key=lambda row: canonical([seed, row["group_id"]]))
    ordered = [by_family[name][index] for index in range(max(map(len, by_family.values())))
               for name in sorted(by_family) if index < len(by_family[name])]
    if len(ordered) < number:
        raise ValueError("language tracking quota exhausted")
    return ordered[:number]


def language_rows(confirmation, eos):
    reference_eos = confirmation["eos_ids"]
    if confirmation.get("fixture") is not False or not reference_eos or not set(reference_eos) <= set(eos):
        raise ValueError("real frozen confirmation and compatible reference EOS required")
    records = [row for row in confirmation["records"] if row["origin"] == "fresh_parameters"]
    long = [row for row in records if row["split"] == "confirm"]
    short = [row for row in records if row["split"] == "confirm_retention"]
    selected = (
        balanced_language([row for row in long if row["family"] == "sort16"], 32, SEED)
        + balanced_language([row for row in long if row["domain"] == "code"], 16, SEED)
        + balanced_language([row for row in long if row["domain"] != "code" and row["family"] != "sort16"], 16, SEED)
        + balanced_language([row for row in short if row["domain"] == "code"], 16, SEED)
        + balanced_language([row for row in short if row["domain"] != "code"], 16, SEED)
    )
    if (len({row["group_id"] for row in selected}) != 96
            or len({row["id"] for row in selected}) != 96):
        raise ValueError("one tracking row per distinct language root required")
    output = []
    for row in selected:
        prompt, answer = row["prompt_ids"], row["answer_ids"]
        if not prompt or not answer or answer[-1] not in reference_eos or any(t in eos for t in answer[:-1]):
            raise ValueError("sealed language reference EOS differs")
        if len(prompt)+128 > 1536 or len(answer) > 128:
            raise ValueError("sealed language context or answer horizon differs")
        output.append(dict(id=row["id"], root_id=row["group_id"], suite="language", role=row["split"],
                           difficulty=row["family"], cap=128, row=row,
                           variants={"tracking": dict(prompt_ids=prompt, answer_ids=answer)}))
    return output


def bounds(cases):
    work = dict(cases=0, model_calls=0, source_positions=0, answer_positions=0,
                canvas_positions=0, sandbox_calls=0)
    for case in cases:
        cap = case["cap"]
        for variant in case["variants"].values():
            prompt = len(variant["prompt_ids"])
            for commit in (8, 1, 1, 8):
                calls = cap//commit
                work["cases"] += 1
                work["model_calls"] += calls
                work["source_positions"] += calls*(prompt+(8 if commit == 8 else 0)) + commit*calls*(calls-1)//2
                work["answer_positions"] += cap
                work["canvas_positions"] += cap if commit == 8 else 0
            work["sandbox_calls"] += 3 if case["suite"] == "language" and case["row"]["domain"] == "code" else 0
    exceeded = {key: amount for key, amount in work.items() if amount > ATTEMPT_CAPS[key]}
    if exceeded:
        raise ValueError(f"actual roster exceeds frozen inference admission: {exceeded}")
    return work


def seal(predecessor, decision, output, *, prior_preparation=()):
    output = Path(output).resolve()
    source = source_identity()
    identity = canonical([predecessor, decision, source, SCHEMA, SEED, list(prior_preparation)])
    path = output / "plan.json"
    if path.exists():
        plan = read(path)
        if plan["inputs_identity"] != identity:
            raise ValueError("immutable serialization assay inputs changed")
        checked(plan["roster"])
        return reference(path)
    limits = dict(attempts=4, per_attempt=PREPARE_CAPS, aggregate={k: 4*v for k, v in PREPARE_CAPS.items()},
                  wall_seconds=1800, stall_seconds=14400)
    phase = Phase(output, "prepare", identity, limits, carry_receipts=prior_preparation)
    with phase.open() as budget:
        audit = checked(predecessor, budget)
        if audit.get("status") != "passed" or audit.get("raw_cases_rehashed") != 3164:
            raise ValueError("closed independently audited predecessor required")
        previous = checked(audit["input_plan"], budget)
        position_root = Path(audit["input_plan"]["manifest"]).parents[2]
        closure = read(position_root / "workflow-status.json", budget)
        if (closure["status"] != "completed" or closure["structured_plan"] != audit["input_plan"]
                or previous["inference_policy"] != POLICY):
            raise ValueError("closed predecessor and registered inference policy required")
        core_ref = reference(position_root / "plan.json", budget)
        core = checked(core_ref, budget)
        core_audit = audit["core_language_code_retention_within_block"]["reference"]
        checked(dict(schema="native_reference_v1", **core_audit), budget)
        config = checked(previous["config"], budget)
        dataset = checked(previous["dataset"], budget)
        tokenization = checked(previous["tokenization"], budget)
        tokenizer = RealTokenizer(config)
        identity_tokens = tokenizer.identity()
        if identity_tokens != previous["tokenizer"]:
            raise ValueError("tokenizer identity differs from the audited study")
        profiles_by_name = {item["id"]: item for item in previous["profiles"]}
        profiles = [dict(profiles_by_name[name], fingerprint=audit["summaries"][name]["weights_sha256"])
                    for name in PROFILES]
        if profiles[0]["export"] != profiles[1]["export"] or profiles[0]["fingerprint"] != profiles[1]["fingerprint"]:
            raise ValueError("native and causal controls must share the completed adapted checkpoint")
        checked(profiles[0]["export"], budget)
        checked(profiles[0]["owner"], budget)
        records, exclusions = structured_pairs(dataset, set(tokenization["admitted_ids"]), tokenizer, SEED, budget)
        confirmation = checked(core["confirmation"], budget)
        if (confirmation["template_sha256"] != identity_tokens["template_sha256"]
                or core["eos_ids"] != tokenizer.eos_ids):
            raise ValueError("language tracking template differs from current prompt policy")
        language = language_rows(confirmation, tokenizer.eos_ids)
        cases = records + language
        work = bounds(cases)
        if len(records) != 72 or len(language) != 96 or work["cases"] != 960:
            raise ValueError("registered roster size differs")
        roster = write(output / "roster.json", dict(cases=cases, excluded_roots=exclusions), budget=budget)
        value = dict(schema=SCHEMA, inputs_identity=identity, fixture=False, predecessor=predecessor,
                     decision=decision, source=source, roster=roster, profiles=profiles,
                     tokenizer=identity_tokens, max_context_tokens=4096, language_context_tokens=1536,
                     inference_policy=POLICY, asset_root=previous["asset_root"], core=core_ref,
                     sandbox=core["sandbox"], limits=EVALUATION_LIMITS, upper_bound=work,
                     seed=SEED, bootstrap_resamples=1000, optimizer_updates=0)
        value["identity"] = canonical(value)
        result = write(path, value, budget=budget)
        budget.record["result"] = result
        budget.durable()
    return result
