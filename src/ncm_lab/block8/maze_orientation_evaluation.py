"""Measure prompt-dependent maze moves and unchanged legacy capability."""

from collections import Counter, defaultdict
from pathlib import Path

from .concentration_plan import owned
from .constraint_evaluation import LocalSearch, concentrated_controls, diagnostics, maze_progress, paired_p8
from .constraint_evaluation import profiles as legality_profiles
from .interface_evaluation import EvaluationMeter, contrast, scores
from .maze_orientation_data import ARMS, REFLECT
from .maze_orientation_plan import PASS_COUNTS
from .ordinary_evaluation import CONTRACT, adapted, collect, matrix, panel_details, solve_effect
from .structured_eval.execution import paired
from .structured_eval.runtime import checked, reference
from .structured_eval.serialization_data import SUITES, parse_answer
from .structured_eval.serialization_execution import run_profiles


CONCENTRATED = "joint_concentrated"
ORIGINAL = "original-causal"


def evaluation_inputs(plan, job, fitted, legacy, new, budget):
    assay = checked(plan["baseline_plan"], budget)
    base = assay["profiles"][:2]
    if [profile["mode"] for profile in base] != ["native", "causal"]:
        raise ValueError("matched native and same-weight causal modes required")
    if job == "eval_original_maze":
        original, = [profile for profile in assay["profiles"] if profile["kind"] == "original"]
        if original["id"] != ORIGINAL or original["mode"] != "causal":
            raise ValueError("the exact base Qwen profile is required")
        return [original], new, ORIGINAL
    if job == "eval_concentration_maze":
        old = checked(plan["orientation"]["parent"], budget)["constraints"]
        parent_ref = old["parent"]
        parent = checked(parent_ref, budget)
        control = owned(parent_ref, parent, "train_joint_copy", old["publications"]["train_joint_copy"], budget)
        return adapted(base, CONCENTRATED, control), new, CONCENTRATED
    arm = job.removeprefix("eval_")
    if arm not in ARMS or fitted["training_arm"] != arm:
        raise ValueError("maze evaluation requires its registered fitting owner")
    return adapted(base, arm, fitted), [*legacy, *new], arm


def evaluate(run, plan, job, fitted):
    budget = EvaluationMeter(run)
    legacy = checked(plan["evaluation_roster"], budget)["cases"]
    new = checked(plan["orientation"]["panel"], budget)["cases"]
    profiles, cases, directory = evaluation_inputs(plan, job, fitted, legacy, new, budget)
    count = len(matrix(profiles, cases))
    if count != PASS_COUNTS[job]:
        raise ValueError("evaluation count differs from the reserved legacy and edit panels")
    configured = dict(plan, fixture=False, profiles=profiles, upper_bound=dict(cases=count))
    values, refs = run_profiles(run.plan_ref, configured, dict(cases=cases),
                                run.root/"evaluations"/directory, budget)
    return dict(cases=refs, arms=[profile["id"] for profile in profiles], raw_passes=len(values), artifacts=refs)


def paired_response(edit, free, oracle, cases):
    pivot = edit["pivot"]
    facts = []
    for key in edit["members"]:
        case, output = cases[key], free[key]
        labels = case["variants"]["legacy"]["answer_ids"]
        tokens = output["generation"]["token_ids"]
        expected = labels[pivot:pivot+2]
        raw = tokens[pivot:pivot+2] == expected
        admitted = output["score"]["admitted"]
        replay = oracle.get(key)
        predicted = None
        if replay is not None:
            first = replay["views"][0]
            if (first["start"] != 0 or first["reference_ids"] != labels[:8]
                    or len(first["predictions"]) != 8):
                raise ValueError("correct-prefix first view differs from the edit's exact tokens")
            predicted = first["predictions"][pivot:pivot+2] == expected
        progress = maze_progress(output, case["row"])
        facts.append(dict(raw=raw, response=admitted and raw,
                          prefix_before=tokens[:pivot] == labels[:pivot],
                          through=admitted and tokens[:pivot+2] == labels[:pivot+2], oracle=predicted,
                          solved=output["score"]["complete"], **progress))
    pair = {field: all(row[field] for row in facts) for field in ("raw", "response", "through", "solved")}
    pair["oracle"] = all(row["oracle"] for row in facts) if oracle else None
    return dict(pair, cases=facts, pivot=pivot, size=edit["size"])


def transpose_response(pair, free, cases):
    a, b = pair["original"], pair["transpose"]
    originals = [free[key] for key in (a, b)]
    moves = [parse_answer(cases[key]["row"], row["text"], "legacy") if row["score"]["admitted"] else []
             for key, row in zip((a, b), originals, strict=True)]
    truth = [cases[key]["row"]["reference"][0] for key in (a, b)]
    original_moves, new_moves = moves
    transformed = [move.translate(REFLECT) for move in original_moves[:8]]
    paths = [maze_progress(row, cases[key]["row"]) for key, row in zip((a, b), originals, strict=True)]
    return dict(role=pair["role"], root=pair["root"],
                correct_entrances=all(path[:1] == [target] for path, target in zip(moves, truth, strict=True)),
                transformed_slots=[i < len(transformed) and i < len(new_moves) and transformed[i] == new_moves[i]
                                   for i in range(8)],
                legal_prefix=[path["p8"] for path in paths], solved=[row["score"]["complete"] for row in originals])


def novel_scores(rows, legacy, intervention, cases):
    free = {row["record_id"]: row for row in [*legacy, *rows] if row["kind"] == "free"}
    oracle = {row["record_id"]: row for row in rows if row["kind"] == "gold_prefix"}
    edits = {item["pair"]: paired_response(item, free, oracle, cases) for item in intervention["edits"]}
    transposes = {item["root"]: transpose_response(item, free, cases) for item in intervention["transpositions"]}
    groups = {}
    for pivot in (0, 4):
        selected = [value for value in edits.values() if value["pivot"] == pivot]
        groups[str(pivot)] = dict(pairs=len(selected), **{
            metric: sum(row[metric] for row in selected) for metric in ("raw", "response", "through", "solved")})
    totals = {metric: sum(row[metric] for row in edits.values()) for metric in ("raw", "response", "through", "solved")}
    if oracle:
        totals["oracle"] = sum(row["oracle"] for row in edits.values())
    return dict(totals=totals, strata=groups, edit_pairs=edits, transpose_pairs=transposes)


def edit_contrast(left, right, budget, seed):
    edits = left["edit_pairs"]
    old = right["edit_pairs"]
    comparisons = {}
    for label, pivot in (("all", None), ("opening", 0), ("late", 4)):
        keys = [key for key, row in edits.items() if pivot is None or row["pivot"] == pivot]
        meta = {key: dict(difficulty=f"{edits[key]['size']}/{edits[key]['pivot']}", distribution="wall_edit")
                for key in keys}
        pair_stats = {}
        for metric in ("response", "through"):
            a = {key: edits[key][metric] for key in keys}
            b = {key: old[key][metric] for key in keys}
            difference = {key: int(a[key])-int(b[key]) for key in keys}
            total = sum(difference.values())
            pair_stats[metric] = dict(paired(a, b, meta, 1000, seed, budget), net=total,
                                      leave_one_pair_net=[total-max(difference.values()),
                                                          total-min(difference.values())])
        comparisons[label] = pair_stats
    transposes = left["transpose_pairs"]
    others = right["transpose_pairs"]
    comparisons["transpose"] = {}
    for role in ("solve", "fit_solve"):
        a = {key: value["correct_entrances"] for key, value in transposes.items() if value["role"] == role}
        b = {key: others[key]["correct_entrances"] for key in a}
        meta = {key: dict(difficulty="maze", distribution=role) for key in a}
        comparisons["transpose"][role] = paired(a, b, meta, 1000, seed, budget)
    return comparisons


def behavior_details(rows, cases):
    graph, sorting = Counter(), {}
    for row in rows:
        if (row["suite"], row["role"], row["kind"]) == ("graph", "solve", "free") and row["score"]["admitted"]:
            source = cases[row["record_id"]]["row"]
            value = parse_answer(source, row["text"], "legacy")
            choices = source["truth"]["options"]
            if value in choices:
                graph[str(choices.index(value)+1)] += 1
        if (row["suite"], row["difficulty"]) != ("language", "sort16"):
            continue
        case = sorting.setdefault(row["root_id"], {})
        if row["kind"] == "free":
            case["complete"] = row["score"]["complete"]
        else:
            case["correct_prefix_error_slots"] = [slot for view in row["views"]
                                                 for slot, correct in enumerate(view["correct"], 1) if not correct]
    return dict(graph_options=dict(graph), sorting=sorting)


def previous_sorting_losses(plan, prior, legacy, cases, concentrated, budget):
    """Find the prior failed roots from their audited cases, without rerunning them."""
    previous_ref = plan["orientation"]["parent"]
    path = Path(previous_ref["manifest"]).parent
    training = owned(previous_ref, prior, "train_joint_legal",
                     reference(path/"results-train_joint_legal.json", budget), budget)
    measurement = owned(previous_ref, prior, "eval_joint_legal",
                        reference(path/"results-eval_joint_legal.json", budget), budget)
    profiles = legality_profiles(prior, training, budget)
    old = collect(previous_ref, measurement["cases"], profiles, legacy, budget)
    outcomes = behavior_details([row for row in old.values() if row["profile"] == "joint_legal-native"], cases)
    failed = sorted(key for key, value in concentrated.items() if value["complete"] and not outcomes["sorting"][key]["complete"])
    if len(failed) != 3 or any(outcomes["sorting"][key]["correct_prefix_error_slots"] != [8] for key in failed):
        raise ValueError("prior exact sorting case outcomes differ")
    return failed


def assemble(run, plan, fits, measurements, budget):
    lock = plan["orientation"]
    prior = checked(lock["parent"], budget)
    audit = checked(lock["audit"], budget)
    if (any(plan[key] != prior[key] for key in (*CONTRACT, "evaluation_roster", "baseline_plan", "baseline"))
            or audit["plan"] != lock["parent"] or audit["status"] != "passed"):
        raise ValueError("legacy reuses require the exact audited profile, prompt and decoding contracts")
    legacy = checked(plan["evaluation_roster"], budget)["cases"]
    intervention = checked(lock["panel"], budget)
    new = intervention["cases"]
    legacy_ids = {case["id"] for case in legacy}
    cases = {case["id"]: case for case in [*legacy, *new]}
    if (len(legacy), len(new), len(cases)) != (216, 60, 276):
        raise ValueError("registered legacy and novel prompts must be complete and disjoint")
    old = concentrated_controls(prior, legacy, budget)
    novel, freshly_measured, actual_calls = defaultdict(list), Counter(), Counter()
    if sum(map(len, old.values())) != lock["exact_reused_passes"]:
        raise ValueError("exact control reuse count differs")
    for job, measurement in measurements.items():
        profiles, roster, _ = evaluation_inputs(plan, job, fits.get(job.removeprefix("eval_")), legacy, new, budget)
        values = collect(run.plan_ref, measurement["cases"], profiles, roster, budget)
        if len(values) != PASS_COUNTS[job] or len(values) != measurement["raw_passes"]:
            raise ValueError("orientation evaluation pass count differs")
        for row in values.values():
            name = row["profile"]
            freshly_measured[name] += 1
            actual_calls[name] += row["work"]["backbone_calls"]
            (old if row["record_id"] in legacy_ids else novel)[name].append(row)
    if sum(freshly_measured.values()) != lock["new_passes"]:
        raise ValueError("new pass count differs from the complete orientation comparison")
    return prior, audit, legacy, cases, intervention, old, novel, freshly_measured, actual_calls


def compare(run, plan, fits, measurements):
    budget = EvaluationMeter(run)
    prior, audit, legacy, cases, intervention, tracking, additions, fresh, calls = assemble(
        run, plan, fits, measurements, budget)
    registered = checked(audit["report"], budget)["profiles"]
    alphabets = checked(prior["constraints"]["supports"], budget)["alphabets"]
    local = LocalSearch()
    profiles, decisions, new_scores = {}, {}, {}
    roots = {case["root_id"]: dict(difficulty=case["difficulty"], distribution="tracking") for case in legacy}
    for name, rows in tracking.items():
        result, decisions[name] = scores(rows)
        if name in registered:
            observed = registered[name]
            if any(result[key] != observed[key] for key in ("structured", "language", "oracle")):
                raise ValueError("legacy reuses changed the audited control results")
            result.update(observed)
        else:
            result.update(panel_details(rows, legacy), diagnostics=diagnostics(rows, cases, alphabets, local))
        reveal = additions.get(name, [])
        weights, = {item["weights_sha256"] for item in [*rows, *reveal]}
        result.update(weights_sha256=weights, new_passes=fresh[name], realized_model_calls=calls[name],
                      reused_passes=len(rows)+len(reveal)-fresh[name], new_maze_passes=len(reveal))
        profiles[name] = result
        if reveal:
            new_scores[name] = novel_scores(reveal, rows, intervention, cases)
            result.update(behavior=behavior_details(rows, cases))
    if len(new_scores) != 7 or profiles[ORIGINAL]["reused_passes"] != 216:
        raise ValueError("all registered native, causal and pinned-Qwen maze profiles are required")
    retention = {}
    for arm in ARMS:
        for kind in ("native", "causal"):
            name = f"{arm}-{kind}"
            result = profiles[name]
            for control in (CONCENTRATED, "joint_ordinary", "uniform_content_ce"):
                older = f"{control}-{kind}"
                evidence = contrast(result, decisions[name], profiles[older], decisions[older], roots, budget, plan["seed"])
                result["against_"+control] = dict(evidence, **solve_effect(evidence["paired_roots"]))
            retention[name] = all(result["against_"+ref]["retention_gate"]
                                  for ref in (CONCENTRATED, "joint_ordinary", "uniform_content_ce"))
    prior_sorting = previous_sorting_losses(plan, prior, legacy, cases,
                                          profiles[CONCENTRATED+"-native"]["behavior"]["sorting"], budget)
    recovered_sorting = {name: {key: profiles[name]["behavior"]["sorting"][key] for key in prior_sorting}
                         for name in (f"{arm}-native" for arm in ARMS)}
    return dict(profiles=profiles, novel_mazes=new_scores, new_passes=sum(fresh.values()),
                reused_passes=sum(row["reused_passes"] for row in profiles.values()),
                nominal_evaluation_call_reservations=124320, realized_model_calls=sum(calls.values()),
                legality_solver_nodes=local.nodes, retention=retention,
                prior_sorting_losses=prior_sorting, sorting_followup=recovered_sorting,
                **gates(plan, roots, profiles, new_scores, retention, budget))


def gates(plan, roots, profiles, scores_by_profile, retention, budget):
    balanced, crossed = (f"{arm}-native" for arm in ARMS)
    old = CONCENTRATED+"-native"
    comparisons = {name: edit_contrast(scores_by_profile[crossed], scores_by_profile[name], budget, plan["seed"])
                   for name in (balanced, old)}
    treatment = scores_by_profile[crossed]
    delta = comparisons[balanced]
    paired_gate = (treatment["totals"]["response"] >= 12
                   and treatment["strata"]["0"]["response"] >= 8 and treatment["strata"]["4"]["response"] >= 3
                   and all(value["all"]["response"]["net"] >= 4 for value in comparisons.values())
                   and all(delta[key]["response"]["net"] > 0 for key in ("opening", "late"))
                   and delta["late"]["through"]["net"] >= 2)
    details = profiles[crossed]["diagnostics"]
    progress = paired_p8(details["maze_development"], profiles[old]["diagnostics"]["maze_development"],
                         roots, plan["seed"], budget)
    keep = profiles[crossed]["against_"+CONCENTRATED]
    guard = (all(keep["net_solved_roots"][suite] >= 0 for suite in SUITES)
             and sum(body["admitted"] for body in details["maze_development"].values()) == 8
             and profiles[crossed]["structured"]["sudoku"]["fit_solve"]["root_counts"]["complete"] >= 3
             and details["oracle"]["sudoku_solve"]["values_correct"] >= 232
             and details["sudoku_free"]["solve"][0] >= 118
             and all(retention[f"crossed-{kind}"] for kind in ("native", "causal")))
    return dict(edit_contrasts=comparisons, maze_progress=progress, paired_response_gate=paired_gate,
                guard=guard, transfer_gate=guard and details["maze_p8"] >= 30 and progress["improved"] >= 4,
                complete_solve_gate=guard and keep["solve_gate"])
