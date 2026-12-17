"""Conversation-paired, bounded development statistics; no model dependencies."""

from collections import defaultdict
import math
import random
import statistics

MODELS = ("original20k", "offline500", "onpolicy500")
DOMAINS = ("math", "code", "instruction")
CONTRASTS = (("offline500", "original20k"), ("onpolicy500", "original20k"),
             ("onpolicy500", "offline500"))
BINARY = {"run32", "eos", "capped", "empty", "reference_agreement", "python_syntax"}


def mcnemar(new, removed):
    if any(type(x) is not int or x < 0 for x in (new, removed)):
        raise ValueError("nonnegative discordant counts required")
    n = new + removed
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(new, removed) + 1)) / 2**n) if n else 1.0


def holm(values):
    result, previous = {}, 0.0
    for rank, key in enumerate(sorted(values, key=values.get)):
        previous = min(1.0, max(previous, (len(values) - rank) * values[key]))
        result[key] = previous
    return result


def wilson(successes, n, level=0.95):
    if not n:
        return None
    z = statistics.NormalDist().inv_cdf((1 + level) / 2)
    p, z2 = successes / n, z * z
    center = (p + z2 / (2 * n)) / (1 + z2 / n)
    radius = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    index = probability * (len(values) - 1)
    lower = int(index)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (index - lower)


def metrics(row):
    return dict(run32=int(row["longest_identical_run"] >= 32),
                eos=int(row["stop_reason"] == "eos"), capped=int(row["stop_reason"] != "eos"),
                empty=int(not row["text"].strip()), reference_agreement=row["reference_agreement"],
                python_syntax=row["python_syntax"], reference_ce=row["reference_probes"]["mean_conversation_ce"],
                output_tokens=len(row["token_ids"]), longest_run=row["longest_identical_run"],
                adjacent_duplicate_pairs=row["adjacent_duplicate_pairs"], dominant_token_fraction=row["dominant_token_fraction"])


def analyze(cases, outputs, resamples=10000, seed=20261202, charge=None, emit=None):
    """One shared stratified set of draws; all views stay inside their conversation."""
    if type(resamples) is not int or not 1 <= resamples <= 10000 or not 1 <= len(cases) <= 768:
        raise ValueError("finite panel/bootstrap limits required")
    if set(outputs) != set(MODELS):
        raise ValueError("all three fixed model outputs required")
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids) or len({c["group_id"] for c in cases}) != len(cases):
        raise ValueError("distinct conversation groups required")
    if any(set(outputs[m]) != set(ids) for m in MODELS):
        raise ValueError("paired panel measurements incomplete")
    values = {m: [metrics(outputs[m][key]) for key in ids] for m in MODELS}
    strata = defaultdict(list)
    for i, case in enumerate(cases):
        strata[(case["domain"], case["length_band"])].append(i)
    if set(c["domain"] for c in cases) != set(DOMAINS):
        raise ValueError("all three panel domains required")
    # The sealed real panel has equal domain counts; unequal panels need a new estimand.
    if len(set(sum(c["domain"] == d for c in cases) for d in DOMAINS)) != 1:
        raise ValueError("equal-domain panel required")
    summaries = {}
    for model in MODELS:
        summaries[model] = {}
        for domain in ("all", *DOMAINS):
            indices = [i for i, c in enumerate(cases) if domain == "all" or c["domain"] == domain]
            summary = {}
            for metric in values[model][0]:
                sample = [values[model][i][metric] for i in indices if values[model][i][metric] is not None]
                summary[metric] = dict(n=len(sample), mean=statistics.mean(sample) if sample else None,
                    median=statistics.median(sample) if sample and metric not in BINARY else None,
                    wilson95=wilson(sum(sample), len(sample)) if metric in BINARY else None)
            summary["slots"] = []
            for slot in range(8):
                entries = [outputs[model][ids[i]]["reference_probes"].get("slots", []) for i in indices]
                present = [s[slot] for s in entries if len(s) == 8 and s[slot]["mean_ce"] is not None]
                summary["slots"].append(dict(position=slot + 1, conversations=len(present),
                    mean_conversation_ce=statistics.mean(s["mean_ce"] for s in present) if present else None,
                    mean_conversation_accuracy=statistics.mean(s["accuracy"] for s in present) if present else None))
            summaries[model][domain] = summary
    contrasts, draws = {}, {}
    for candidate, base in CONTRASTS:
        name = candidate + "-minus-" + base
        contrasts[name] = {}
        for metric in values[base][0]:
            valid = [i for i in range(len(cases)) if values[base][i][metric] is not None]
            if any((values[candidate][i][metric] is None) != (i not in valid) for i in range(len(cases))):
                raise ValueError("outcome-independent metric eligibility differs across models")
            difference = {i: float(values[candidate][i][metric]) - float(values[base][i][metric]) for i in valid}
            contrasts[name][metric] = dict(n=len(valid), difference=statistics.mean(difference.values())
                                            if valid else None, exploratory=metric != "run32" or base != "original20k")
            draws[(name, metric)] = (difference, [])
        new = sum(values[candidate][i]["run32"] == 1 and values[base][i]["run32"] == 0
                  for i in range(len(cases)))
        removed = sum(values[candidate][i]["run32"] == 0 and values[base][i]["run32"] == 1
                      for i in range(len(cases)))
        both = sum(values[candidate][i]["run32"] == values[base][i]["run32"] == 1
                   for i in range(len(cases)))
        contrasts[name]["run32"].update(table=dict(both_runs=both, new_runs=new, removed_runs=removed,
            neither_run=len(cases) - both - new - removed), discordant=new + removed,
            nominal_exact_mcnemar_p=mcnemar(new, removed))
        tables = {}
        for stratum, indices in sorted(strata.items()):
            new_s = sum(values[candidate][i]["run32"] == 1 and values[base][i]["run32"] == 0 for i in indices)
            removed_s = sum(values[candidate][i]["run32"] == 0 and values[base][i]["run32"] == 1 for i in indices)
            both_s = sum(values[candidate][i]["run32"] == values[base][i]["run32"] == 1 for i in indices)
            tables["/".join(stratum)] = dict(n=len(indices), both_runs=both_s, new_runs=new_s,
                removed_runs=removed_s, neither_run=len(indices) - both_s - new_s - removed_s)
        contrasts[name]["run32"]["stratum_tables"] = tables
    if charge:
        charge(steps=resamples)  # Reserve the entire finite CPU resampling work before doing it.
    rng = random.Random(seed)
    for draw in range(resamples):
        indices = [rng.choice(group) for _, group in sorted(strata.items()) for _ in group]
        for difference, sample in draws.values():
            selected = [difference[i] for i in indices if i in difference]
            if selected:
                sample.append(statistics.mean(selected))
        if emit and (draw + 1) % 100 == 0:
            emit("bootstrap_resamples", completed=draw + 1, total=resamples)
    for (name, metric), (difference, sample) in draws.items():
        primary = metric == "run32" and name.endswith("minus-original20k")
        alpha = 0.025 if primary else 0.05
        interval = [percentile(sample, alpha / 2), percentile(sample, 1 - alpha / 2)] if sample else None
        if metric in BINARY and difference and all(v == 0 for v in difference.values()):
            # Conservative union bound over the fixed sampling strata; no false zero-width CI.
            eligible_strata = [[i for i in group if i in difference] for group in strata.values()]
            eligible_strata = [group for group in eligible_strata if group]
            bound = sum(len(group) / len(difference) * (1 - (alpha / len(eligible_strata)) ** (1 / len(group)))
                        for group in eligible_strata)
            interval = [-bound, bound]
        contrasts[name][metric].update(interval=interval, interval_level=1 - alpha,
            interval_method="stratified conversation percentile bootstrap; zero discordance uses conservative stratum binomial bounds",
            usable_resamples=len(sample))
    adjusted = holm({name: contrasts[name]["run32"]["nominal_exact_mcnemar_p"]
                     for name in contrasts if name.endswith("minus-original20k")})
    for name, value in adjusted.items():
        contrasts[name]["run32"]["holm_p_two_primary_contrasts"] = value
    return dict(schema="block8_expanded_panel_analysis_v1", conversations=len(cases), summaries=summaries,
        paired_contrasts=contrasts, resamples=resamples, seed=seed, shared_resamples=True,
        resampling_unit="whole conversation triplet within domain/reference-length strata",
        stratum_counts={"/".join(k): len(v) for k, v in sorted(strata.items())},
        automatic_winner=None, development_only=True, training_runs_per_recipe=1,
        limitations=["Operational degeneration proxy is not semantic failure or correctness.",
            "Reference agreement is not verified math correctness; AST syntax is not functional correctness.",
            "Exact McNemar assumes independent exchangeable pairs under its conditional null; heterogeneity matters.",
            "Intervals are approximate; inspect discordant counts, coverage and stratum composition.",
            "Two-test adjustment does not erase prior development looks or future method selection.",
            "Conversation resampling does not measure training-seed variation or architecture benefit."])
