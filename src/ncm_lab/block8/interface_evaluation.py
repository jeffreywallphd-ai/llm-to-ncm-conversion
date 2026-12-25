"""Legacy copy/solve and language replay on owned, fixed training exports."""

from .structured_eval.execution import paired
from .structured_eval.runtime import checked
from .structured_eval.serialization_data import SUITES
from .structured_eval.serialization_execution import run_profiles
from .structured_eval.serialization_results import oracle_summary, structured_summary


class EvaluationMeter:
    """Charge the shared study ledger for the existing serialization executor."""

    def __init__(self, run):
        self.run, self.path = run, run.path

    def check(self):
        self.run.meter.check()

    def charge(self, **amounts):
        work = dict(model_calls="steps", source_positions="source", answer_positions="answer",
                    canvas_positions="canvas")
        counters = {"read_bytes": "metadata_reads", "files": "metadata_files", "sandbox_calls": "sandbox_calls",
                    "bootstrap_draws": "bootstrap_draws", "model_loads": "evaluation_model_loads",
                    "asset_read_bytes": "asset_read_bytes", "cases": "evaluation_passes"}
        model = {work[k]: value for k, value in amounts.items() if k in work}
        if model:
            self.run.charge(**model)
        for key, value in amounts.items():
            if key in counters:
                self.run.reserve(counters[key], value)
            elif key == "write_bytes":
                self.run.charge_logical(value)
            elif key == "retained_bytes":
                self.run.storage(value)
            elif key not in work:
                raise ValueError("undeclared evaluation work: "+key)

    def durable(self):
        self.check()

    def reserve_relations(self, prompt_ids, canvases):
        from .relation_work import reserve

        reserve(self.run, prompt_ids, canvases)


def evaluate(run, plan, trained):
    roster = checked(plan["evaluation_roster"])
    parent = checked(plan["baseline_plan"])
    originals = parent["profiles"][:2]
    if [profile["mode"] for profile in originals] != ["native", "causal"]:
        raise ValueError("uniform reference profile order differs from the audited assay")
    arm = trained["training_arm"]
    profiles = [dict(profile, id=f"{arm}-{profile['mode']}", export=trained["export"],
                     fingerprint=trained["weights_sha256"]) for profile in originals]
    cases = 3*sum(len(case["variants"]) for case in roster["cases"])
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=cases))
    output = run.root/"evaluations"/arm
    values, refs = run_profiles(run.plan_ref, configured, roster, output, EvaluationMeter(run))
    return dict(cases=refs, arms=[profile["id"] for profile in profiles], raw_passes=len(values),
                artifacts=refs)


def evaluate_heldin_qwen(run, plan):
    parent = checked(plan["baseline_plan"])
    profile, = [row for row in parent["profiles"] if row["kind"] == "original"]
    roster = checked(plan["evaluation_roster"])
    cases = [case for case in roster["cases"] if case["role"] == "fit"]
    if (profile["mode"] != "causal" or len(cases) != 24 or len({case["root_id"] for case in cases}) != 16
            or any(set(case["variants"]) != {"legacy"} for case in cases)):
        raise ValueError("exact held-in copy roster and original causal profile required")
    configured = dict(plan, fixture=False, profiles=[profile], upper_bound=dict(cases=len(cases)))
    values, refs = run_profiles(run.plan_ref, configured, dict(roster, cases=cases),
                                run.root/"evaluations"/"original_fit", EvaluationMeter(run))
    return dict(cases=refs, arms=[profile["id"]], raw_passes=len(values), artifacts=refs)


def language(cases):
    rows = [case for case in cases if case["suite"] == "language" and case["kind"] == "free"]
    long = [case for case in rows if case["role"] == "confirm"]
    short = [case for case in rows if case["role"] == "confirm_retention"]
    sort = [case for case in long if case["difficulty"] == "sort16"]
    code = [case for case in rows if case["score"]["code"] is not None]
    for actual, expected in ((len(long), 64), (len(short), 32), (len(sort), 32), (len(code), 32)):
        if actual != expected:
            raise ValueError("matched language tracking roster differs")
    return dict(long=[sum(case["score"]["complete"] for case in long), len(long)],
                short=[sum(case["score"]["complete"] for case in short), len(short)],
                sorting=[sum(case["score"]["complete"] for case in sort), len(sort)],
                code=[sum(case["score"]["code"]["passed"] is True for case in code), len(code)],
                eos=[sum(case["score"]["genuine_eos"] for case in rows), len(rows)])


def scores(cases):
    result, decisions = {}, {}
    for suite in SUITES:
        result[suite], decisions[suite] = {}, {}
        for role in ("copy", "solve", "fit", "fit_solve"):
            selected = [case for case in cases if (case["suite"], case["role"], case["kind"]) == (suite, role, "free")]
            if selected:
                result[suite][role], decisions[suite][role] = structured_summary(selected)
    corrected = [case for case in cases if case["kind"] == "gold_prefix" and case["suite"] == "language"]
    oracles = {}
    for suite in (*SUITES, "language"):
        subset = [case for case in cases if case["kind"] == "gold_prefix" and case["suite"] == suite]
        if subset:
            oracles[suite] = oracle_summary(subset)
    late = (sum(oracles["language"]["correct_by_slot"][4:]), sum(oracles["language"]["positions_by_slot"][4:])) if corrected else None
    return dict(structured=result, language=language(cases), oracle=oracles, late_slot_language=late), decisions


def contrast(observed, actual, reference, initial, roots, budget, seed, *, resamples=1000):
    intervals = {}
    for suite in SUITES:
        intervals[suite] = {}
        for role in ("copy", "solve"):
            metadata = {root: roots[root] for root in actual[suite][role]["admitted"]}
            intervals[suite][role] = {
                metric: paired(actual[suite][role][metric], initial[suite][role][metric],
                               metadata, resamples, seed, budget)
                for metric in ("admitted", "exact", "complete")
            }
    gain = sum(intervals[suite]["solve"]["admitted"]["difference"] for suite in SUITES)/len(SUITES)
    rates = {name: values[0]/values[1] - reference["language"][name][0]/reference["language"][name][1]
             for name, values in observed["language"].items()}
    copy_gate = all(observed["structured"][suite]["copy"]["root_counts"]["exact"] >= count
                    for suite, count in (("sudoku", 6), ("graph", 6), ("maze", 6), ("conceptarc", 3)))
    solve_gate = all(observed["structured"][suite]["solve"]["root_counts"]["admitted"] >= count
                     for suite, count in (("sudoku", 6), ("graph", 6), ("maze", 6), ("conceptarc", 3)))
    late = observed["late_slot_language"]
    prior_late = reference["late_slot_language"]
    if (late is None) != (prior_late is None):
        raise ValueError("native correct-prefix comparisons require matched decoding modes")
    late_change = None if late is None else late[0]/late[1]-prior_late[0]/prior_late[1]
    return dict(paired_roots=intervals, admission_macro_change=gain, copy_gate=copy_gate, admission_floor=solve_gate,
                admission_gate=solve_gate and gain >= .25, retention_changes=rates,
                late_native_language_change=late_change,
                retention_gate=min(rates.values()) >= -.050000001 and (late_change is None or late_change >= -.010000001))


def compare(run, plan, outputs, base_fit=None):
    budget = EvaluationMeter(run)
    prior = checked(plan["baseline"], budget)
    if prior["plan"] != plan["baseline_plan"]:
        raise ValueError("reused comparison scores need their exact assay plan")
    plan_cases = checked(plan["evaluation_roster"], budget)["cases"]
    previous = checked(plan["baseline_plan"], budget)
    if any(plan[key] != previous[key] for key in ("tokenizer", "max_context_tokens",
           "language_context_tokens", "sandbox", "inference_policy")):
        raise ValueError("control reuse requires an unchanged tokenizer, decoding and scoring contract")
    old = checked(previous["roster"], budget)["cases"]
    for original, current in zip(old, plan_cases[:len(old)], strict=True):
        legacy = {k: v for k, v in original["variants"].items() if k != "compact"}
        if current != dict(original, variants=legacy):
            raise ValueError("changed tracking case cannot reuse a frozen score")
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in plan_cases}
    groups = {}
    for ref in prior["cases"]:
        value = checked(ref, budget)["body"]
        if value["encoding"] in ("legacy", "tracking"):
            groups.setdefault(value["profile"], []).append(value)
    result, controls = {}, {}
    for name, cases in groups.items():
        controls[name] = scores(cases)
    for output in outputs:
        for ref in output["cases"]:
            case = checked(ref, budget)["body"]
            groups.setdefault(case["profile"], []).append(case)
    if base_fit is not None:
        name, = base_fit["arms"]
        fits = [checked(ref, budget)["body"] for ref in base_fit["cases"]]
        frozen_fit = {case["id"] for case in plan_cases if case["role"] == "fit"}
        if (name not in controls or len(fits) != 24 or {case["record_id"] for case in fits} != frozen_fit
                or any((case["profile"], case["role"], case["kind"], case["encoding"])
                       != (name, "fit", "free", "legacy") for case in fits)):
            raise ValueError("original Qwen held-in outcomes do not match the frozen prompts")
        groups[name].extend(fits)
    for name, rows in groups.items():
        result[name], outcomes = scores(rows)
        if name not in controls:
            anchor = "uniform_content_ce-"+name.rsplit("-", 1)[1]
            reference, initial = controls[anchor]
            result[name]["against_initial"] = contrast(result[name], outcomes, reference, initial,
                                                        roots, budget, plan["seed"])
    return dict(profiles=result, controls_reused=list(controls), optimizer_endpoint=plan["optimization"]["steps"],
                scope="Fixed legacy development tracking contract with separate held-in copies",
                base_qwen_reuse=plan["baseline"],
                base_qwen_heldin_passes=base_fit["raw_passes"] if base_fit is not None else 0)
