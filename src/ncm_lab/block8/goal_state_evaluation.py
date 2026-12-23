"""Compare dense exposure and verified state supervision on complete contracts."""

from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from .concentration_plan import owned
from .constraint_evaluation import LocalSearch, diagnostics
from .goal_state_data import ARMS
from .goal_state_plan import PASS_COUNTS
from .goal_state_statistics import goal_contrasts, goal_scores, paired_statistics
from .interface_evaluation import EvaluationMeter, contrast, scores
from .maze_orientation_data import ARMS as PREVIOUS_ARMS
from .maze_orientation_evaluation import assemble as prior_assemble
from .maze_orientation_evaluation import behavior_details, novel_scores
from .maze_orientation_plan import PASS_COUNTS as PREVIOUS_PASSES
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix, panel_details, solve_effect
from .structured_eval.runtime import checked, reference
from .structured_eval.serialization_execution import run_profiles


ORIGINAL = "original-causal"
MATH = {"add", "area", "divide", "linear", "multiply", "remainder", "subtract", "sum"}
REFERENCES = ("uniform_content_ce", "joint_ordinary", "joint_concentrated", "crossed")


def evaluation_inputs(plan, job, fitted, budget):
    assay = checked(plan["baseline_plan"], budget)
    base = assay["profiles"][:2]
    if [profile["mode"] for profile in base] != ["native", "causal"]:
        raise ValueError("the paired native and same-weight causal profiles are required")
    panel = checked(plan["goal_state"]["panel"], budget)["cases"]
    if job == "eval_original_goals":
        original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
        if original["id"] != ORIGINAL or original["mode"] != "causal":
            raise ValueError("the pinned base Qwen causal control is required")
        return [original], panel, ORIGINAL
    if job == "eval_crossed_goals":
        contract = plan["goal_state"]
        parent = checked(contract["parent"], budget)
        fitted = owned(contract["parent"], parent, "train_crossed", contract["publications"]["train_crossed"], budget)
        return adapted(base, "crossed", fitted), panel, "crossed_goals"
    arm = job.removeprefix("eval_")
    if arm not in ARMS or fitted["training_arm"] != arm or fitted["completed_steps"] != 1500:
        raise ValueError("the registered fixed goal-state endpoint is required")
    parent = checked(plan["goal_state"]["parent"], budget)
    legacy = checked(plan["evaluation_roster"], budget)["cases"]
    edits = checked(parent["orientation"]["panel"], budget)["cases"]
    return adapted(base, arm, fitted), [*legacy, *edits, *panel], arm


def evaluate(run, plan, job, fitted):
    budget = EvaluationMeter(run)
    profiles, cases, directory = evaluation_inputs(plan, job, fitted, budget)
    count = len(matrix(profiles, cases))
    if count != PASS_COUNTS[job]:
        raise ValueError("the full goal-state evaluation matrix differs from its reserved scope")
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=count))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases),
                                run.root / "evaluations" / directory, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in profiles], raw_passes=len(values), artifacts=refs)


def historical_context(plan, budget):
    contract = plan["goal_state"]
    parent_ref = contract["parent"]
    parent = checked(parent_ref, budget)
    audit = checked(contract["audit"], budget)
    if (audit["status"] != "passed" or audit["plan"] != parent_ref
            or any(plan[key] != parent[key] for key in (*CONTRACT, "evaluation_roster", "baseline_plan", "baseline"))):
        raise ValueError("reused profiles require identical checkpoints, data and inference contracts")
    folder = Path(parent_ref["manifest"]).parent
    fits = {arm: owned(parent_ref, parent, "train_" + arm,
                       reference(folder / f"results-train_{arm}.json", budget), budget) for arm in PREVIOUS_ARMS}
    measurements = {job: owned(parent_ref, parent, job, reference(folder / f"results-{job}.json", budget), budget)
                    for job in PREVIOUS_PASSES}
    context = prior_assemble(SimpleNamespace(plan_ref=parent_ref), parent, fits, measurements, budget)
    _, _, legacy, cases, intervention, tracking, additions, _, _ = context
    if sum(map(len, tracking.values())) + sum(map(len, additions.values())) != 6000:
        raise ValueError("the complete audited 6000-pass context must carry forward")
    return (parent, checked(audit["report"], budget), legacy, cases, intervention,
            defaultdict(list, tracking), defaultdict(list, additions))


def arithmetic(rows):
    chosen = [row for row in rows if row["suite"] == "language" and row["kind"] == "free"
              and row["difficulty"] in MATH]
    if len(chosen) != 11:
        raise ValueError("the frozen arithmetic retention slice requires eleven queries")
    return dict(correct=sum(row["score"]["complete"] for row in chosen), total=len(chosen),
                families={name: [sum(row["score"]["complete"] for row in chosen if row["difficulty"] == name),
                                 sum(row["difficulty"] == name for row in chosen)] for name in sorted(MATH)})


def wall_contrast(left, right, budget):
    result = {}
    for name, pivot in (("all", None), ("opening", 0), ("late", 4)):
        keys = [key for key, row in left["edit_pairs"].items() if pivot is None or row["pivot"] == pivot]
        metadata = {key: (left["edit_pairs"][key]["size"], left["edit_pairs"][key]["pivot"]) for key in keys}
        result[name] = {metric: paired_statistics({key: left["edit_pairs"][key][metric] for key in keys},
                                                {key: right["edit_pairs"][key][metric] for key in keys}, metadata, budget)
                        for metric in ("response", "through", "solved")}
    return result


def compare(run, plan, fits, measurements, probes):
    budget = EvaluationMeter(run)
    parent, registered, legacy, cases, intervention, tracking, old_mazes = historical_context(plan, budget)
    panel = checked(plan["goal_state"]["panel"], budget)
    legacy_ids = {case["id"] for case in legacy}
    maze_ids = {case["id"] for case in intervention["cases"]}
    goals = {case["id"]: case for case in panel["cases"]}
    if len(set(cases) | set(goals)) != 420:
        raise ValueError("legacy, edited and paired-goal questions must be disjoint")
    cases.update(goals)
    additions, fresh, calls = defaultdict(list), Counter(), Counter()
    for job, result in measurements.items():
        profiles, roster, _ = evaluation_inputs(plan, job, fits.get(job.removeprefix("eval_")), budget)
        values = collect(run.plan_ref, result["cases"], profiles, roster, budget)
        if len(values) != PASS_COUNTS[job] or result["raw_passes"] != len(values):
            raise ValueError("new outcome pass counts differ from the registered matrix")
        for body in values.values():
            name, key = body["profile"], body["record_id"]
            fresh[name] += 1
            calls[name] += body["work"]["backbone_calls"]
            destination = tracking if key in legacy_ids else old_mazes if key in maze_ids else additions
            destination[name].append(body)
    if sum(fresh.values()) != 3096:
        raise ValueError("all 3096 new passes must complete before comparison")
    legality = checked(parent["orientation"]["parent"], budget)
    alphabets = checked(legality["constraints"]["supports"], budget)["alphabets"]
    local, result, decisions, goal_results, wall_results = LocalSearch(), {}, {}, {}, {}
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in legacy}
    for name, rows in tracking.items():
        value, decisions[name] = scores(rows)
        if name in registered["profiles"]:
            old = registered["profiles"][name]
            if any(value[key] != old[key] for key in ("structured", "language", "oracle")):
                raise ValueError("reused legacy results changed their audited scores")
            value.update(old)
        else:
            value.update(panel_details(rows, legacy), diagnostics=diagnostics(rows, cases, alphabets, local),
                         behavior=behavior_details(rows, cases))
        all_rows = [*rows, *old_mazes.get(name, []), *additions.get(name, [])]
        fingerprint, = {row["weights_sha256"] for row in all_rows}
        value.update(arithmetic=arithmetic(rows), weights_sha256=fingerprint, new_passes=fresh[name],
                     reused_passes=len(all_rows) - fresh[name], realized_model_calls=calls[name])
        result[name] = value
        if additions.get(name):
            goal_results[name] = goal_scores(additions[name], panel, goals, plan["eos_ids"])
        if old_mazes.get(name):
            wall_results[name] = novel_scores(old_mazes[name], rows, intervention, cases)
    if len(goal_results) != 7 or result[ORIGINAL]["reused_passes"] != 276:
        raise ValueError("both arms, crossed and pinned Qwen must cover every new goal")
    retention = {}
    for arm in ARMS:
        for mode in ("native", "causal"):
            name = f"{arm}-{mode}"
            references = [*REFERENCES, *(["exposure"] if arm == "state_supervised" else [])]
            for control in references:
                older = f"{control}-{mode}"
                evidence = contrast(result[name], decisions[name], result[older], decisions[older], roots,
                                    budget, 20261224, resamples=5000)
                result[name]["against_" + control] = dict(evidence, **solve_effect(evidence["paired_roots"]))
            floor = 5 if mode == "native" else 7
            keep_math = result[name]["arithmetic"]["correct"] >= floor
            if arm == "state_supervised":
                keep_math &= result[name]["arithmetic"]["correct"] >= result[f"exposure-{mode}"]["arithmetic"]["correct"] - 1
            retention[name] = keep_math and all(result[name]["against_" + control]["retention_gate"] for control in references)
    decisions_out = decision_gates(result, goal_results, wall_results, retention, roots, budget)
    return dict(profiles=result, goal_pairs=goal_results, wall_pairs=wall_results, retention=retention,
                new_passes=3096, reused_passes=sum(row["reused_passes"] for row in result.values()),
                nominal_evaluation_call_reservations=177024, realized_model_calls=sum(calls.values()),
                legality_solver_nodes=local.nodes, probes={arm: value["report"] for arm, value in probes.items()},
                scope="One fitting seed, repeated legacy panels and new same-generator development pairs",
                **decisions_out)


def decision_gates(profiles, goals, walls, retention, roots, budget):
    guards, outcomes = {}, {}
    old = "crossed-native"
    for arm in ARMS:
        name = arm + "-native"
        row, details = profiles[name], profiles[name]["diagnostics"]
        guards[arm] = (row["structured"]["graph"]["solve"]["root_counts"]["complete"] >= 4
                       and sum(item["admitted"] for item in details["maze_development"].values()) == 8
                       and row["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3
                       and details["oracle"]["sudoku_solve"]["values_correct"] >= 232
                       and details["sudoku_free"]["solve"][0] >= 118
                       and all(retention[arm + "-" + mode] for mode in ("native", "causal")))
        controls = [old, *(["exposure-native"] if arm == "state_supervised" else [])]
        comparisons = {control: goal_contrasts(goals[name], goals[control], budget) for control in controls}
        wall_changes = {control: wall_contrast(walls[name], walls[control], budget) for control in controls}
        selected = [pair for pair in goals[name]["pairs"].values() if pair["split"] == "dev"]
        total = goals[name]["summary"]["dev"]
        primary = (total["j8"] >= 8 and total["admitted_queries"] >= 122
                   and sum(pair["j8"] and pair["detour"] for pair in selected) >= 3
                   and all(change["all"]["j8"]["net"] >= 6 for change in comparisons.values()))
        if arm == "state_supervised":
            primary &= all(comparisons["exposure-native"][pivot]["j8"]["net"] > 0 for pivot in ("opening", "late"))
        solve = (total["solved_queries"] >= 8 and total["solved"] >= 2
                 and any(pair["solved_queries"] and pair["distance"] >= 18 for pair in selected)
                 and any(pair["solved_queries"] and pair["detour"] for pair in selected)
                 and all(total["solved_queries"] - goals[control]["summary"]["dev"]["solved_queries"] >= 6
                         for control in controls))
        reference = "exposure-native" if arm == "state_supervised" else old
        progress = paired_statistics({key: value["p8"] for key, value in details["maze_development"].items()},
                                     {key: value["p8"] for key, value in profiles["joint_concentrated-native"]["diagnostics"]["maze_development"].items()},
                                     {key: roots[key]["difficulty"] for key in details["maze_development"]}, budget, maximum=8)
        edited = walls[name]
        transfer = (edited["totals"]["through"] >= 6 and edited["strata"]["4"]["through"] >= 2
                    and wall_changes[reference]["all"]["through"]["net"] >= 3)
        old_transfer = details["maze_p8"] >= 30 and progress["gains"] >= 4
        partial = (all(change["all"]["leading"]["difference"] >= 1 for change in comparisons.values())
                   and comparisons[reference]["all"]["through"]["net"] >= 6
                   and comparisons[reference]["late"]["through"]["net"] >= 2)
        outcomes[arm] = dict(guard=guards[arm], primary_joint_execution=guards[arm] and primary,
                             partial_progress=guards[arm] and partial, complete_goal_solving=guards[arm] and solve,
                             wall_transfer=guards[arm] and transfer, legacy_maze_transfer=guards[arm] and old_transfer,
                             h2=guards[arm] and solve and transfer and old_transfer,
                             four_suite_gain=guards[arm] and row["against_joint_concentrated"]["solve_gate"],
                             comparisons=comparisons, wall_comparisons=wall_changes, legacy_progress=progress)
    candidate = all(guards.values()) and outcomes["state_supervised"]["primary_joint_execution"]
    return dict(outcomes=outcomes, guards=guards, comparison_compromised=not guards["exposure"],
                joint_execution_candidate=candidate,
                recipe_component_candidate=candidate and outcomes["state_supervised"]["h2"])
