"""Software checks for the reversible public maze input."""

import copy
from collections import Counter
from types import SimpleNamespace

import pytest

from ncm_lab.block8.maze_orientation_data import maze_prompt
from ncm_lab.block8.spatial_input_serialization import HEADER, parse_table, public_maze, render_table


def room_maze(size):
    board = [["#"] * size for _ in range(size)]
    for r in range(1, size - 1, 2):
        board[r][1:-1] = ["."] * (size - 2)
    for r in range(2, size - 1, 2):
        board[r][size - 2 if r // 2 % 2 else 1] = "."
    return board, [1, 1], [size - 2, size - 2]


@pytest.mark.parametrize("size", [9, 13])
def test_public_room_table_round_trip(size):
    board, start, goal = room_maze(size)
    question = maze_prompt(board, start, goal)
    assert public_maze(question) == (board, start, goal)
    text = render_table(*public_maze(question))
    assert text.startswith(HEADER + "\n1,1 X E X X\n")
    assert len(text.split("\n")) == ((size - 1) // 2) ** 2 + 4
    assert not text.endswith("\n")
    assert parse_table(text) == (board, start, goal)
    assert render_table(*parse_table(text)) == text


def test_room_table_uses_public_question_only():
    board, start, goal = room_maze(9)
    public = maze_prompt(board, start, goal)
    first = dict(prompt=public, reference="E,E", truth=dict(distance=2), hidden_state=[1])
    second = copy.deepcopy(first)
    second.update(reference="W,N", truth=dict(distance=999), hidden_state=[100])
    assert render_table(*public_maze(first["prompt"])) == render_table(*public_maze(second["prompt"]))


@pytest.mark.parametrize("change", [
    lambda text: text + "\n",
    lambda text: text.replace("\n", "\r\n"),
    lambda text: text.replace("1,1 X E X X", "1,1 X X X X", 1),
    lambda text: text.replace("1,1 X E X X", "1,1 X E X W", 1),
    lambda text: text.replace("1,1 X E X X", "01,1 X E X X", 1),
    lambda text: text.replace("1,3 X E X W", "1,1 X E X W", 1),
    lambda text: text.replace("Start 1,1 X E X X", "Start 1,1 X X X X"),
])
def test_room_table_rejects_noncanonical_or_inconsistent_ports(change):
    text = render_table(*room_maze(9))
    with pytest.raises(ValueError):
        parse_table(change(text))


@pytest.mark.parametrize("bad_start", [[True, 1], [0, 1], [1, 2], [1], "1,1"])
def test_room_table_requires_public_room_endpoints(bad_start):
    board, _, goal = room_maze(9)
    with pytest.raises(ValueError):
        render_table(board, bad_start, goal)


def test_room_table_rejects_unsupported_cells_and_questions():
    board, start, goal = room_maze(9)
    board[0][1] = "."
    with pytest.raises(ValueError):
        render_table(board, start, goal)
    with pytest.raises(ValueError):
        public_maze("A reference says the best route is E,E.")


def test_spatial_projection_keeps_semantics_and_actual_input_ids():
    from ncm_lab.block8.spatial_input_evaluation import cohort

    base = dict(id="route", suite="maze", role="solve")
    table = dict(base, id="table:route", spatial_input=dict(representation="table", semantic_id="route"))
    rows = [dict(record_id=key, kind=kind) for key in ("route", "table:route") for kind in ("free", "gold_prefix")]
    context = SimpleNamespace(all_cases={"route": base, "table:route": table}, rows={"p-native": rows})
    chosen, cases = cohort(context, "p-native", ["route"], "table")
    assert len(chosen) == 2 and cases["route"]["id"] == "route"
    assert all(row["record_id"] == "route" and row["measurement_record_id"] == "table:route" for row in chosen)
    assert all(row["record_id"] in ("route", "table:route") for row in rows)
    del context.all_cases["table:route"]
    with pytest.raises(ValueError, match="missing"):
        cohort(context, "p-native", ["route"], "table")
    base["role"] = "copy"
    context.rows["p-native"] = rows[:2]
    assert len(cohort(context, "p-native", ["route"], "table")[0]) == 2
    with pytest.raises(ValueError, match="unique"):
        cohort(context, "p-native", ["route", "route"], "table")


def test_spatial_preparation_preserves_original_language_tracking_encoding():
    from ncm_lab.block8.spatial_input_plan import prompt_identity

    legacy = dict(variants=dict(legacy=dict(prompt_ids=[1, 2])))
    language = dict(variants=dict(tracking=dict(prompt_ids=[1, 2])))
    assert prompt_identity(legacy) == prompt_identity(language)
    with pytest.raises(ValueError, match="one registered"):
        prompt_identity(dict(variants=dict(legacy={}, tracking={})))


def test_spatial_scopes_group_model_writes_and_bound_control_traffic(tmp_path):
    from ncm_lab.block8 import panel_evaluation as panels
    from ncm_lab.block8.interface_plan import GIB, MIB
    from ncm_lab.block8.spatial_input_plan import MODEL_SCOPES, limits

    plan = dict(limits=limits(), write_scopes=MODEL_SCOPES,
                scope_write_limits=dict(candidate=176 * GIB, exposure_control=16 * GIB))
    first = panels.writers(tmp_path, "targets", plan, "a")
    second = panels.writers(tmp_path, "eval_candidate_added", plan, "b")
    assert first[1].path == second[1].path and first[1].settings["max_phase_bytes"] == 176 * GIB
    control = panels.writers(tmp_path, "eval_exposure_added", plan, "c")
    assert control[1].settings["max_phase_bytes"] == 16 * GIB
    panels.logical_write(control[1], MIB)
    with pytest.raises(Exception, match="write allowance"):
        panels.logical_write(control[1], 16 * GIB)
    legacy = panels.writers(tmp_path, "legacy", dict(limits=limits()), "d")
    assert legacy[1].settings["max_phase_bytes"] == 176 * GIB


def test_spatial_fit_and_evaluation_counters_are_distinct(monkeypatch):
    from ncm_lab.block8.commitment_study import Run
    from ncm_lab.block8.spatial_input_study import SpatialRun

    recorded = Counter()
    monkeypatch.setattr(Run, "reserve", lambda self, key, count: recorded.update({key: count}))
    monkeypatch.setattr(Run, "charge", lambda self, **work: None)
    fit = SpatialRun("/tmp", "train_exposure", {})
    fit.charge(source=100, answer=8, steps=1)
    fit.charge(source=108, answer=8, canvas=8, steps=1)
    fit.charge(steps=1)
    assert recorded["fit_native_calls"] == recorded["fit_anchor_calls"] == recorded["fit_backward_calls"] == 1
    assert recorded["fit_source_positions"] == 208 and recorded["fit_canvas_positions"] == 8
    evaluation = SpatialRun("/tmp", "eval_candidate_added", {})
    evaluation.charge(source=100, steps=8)
    assert recorded["evaluation_calls"] == recorded["candidate_evaluation_calls"] == 8
    assert recorded["evaluation_source_positions"] == recorded["candidate_evaluation_source_positions"] == 100


def test_spatial_start_uses_common_model_ledger(tmp_path):
    from ncm_lab.block8.spatial_input_plan import limits
    from ncm_lab.block8.spatial_input_study import SpatialRun
    from ncm_lab.block8.structured_eval.runtime import write

    plan = dict(identity="a" * 64, limits=limits(), reserve_free_bytes=1)
    path = tmp_path / "plan.json"
    write(path, plan)
    run = SpatialRun(tmp_path, "eval_original_added", plan)
    run.start()
    assert run.budget_scope == "original"
    assert run.meters[1].path.parent.name == "original"
    assert run.plan_ref["manifest"] == str(path)
    assert run.finish("failed", dict(error="software fixture"), path) == "failed"


def test_spatial_route_metrics_do_not_credit_missing_or_unadmitted_moves():
    from ncm_lab.block8.spatial_input_statistics import trajectory

    board, start, _ = room_maze(9)
    source = dict(suite="maze", reference="E,E,E,E,E,E", truth=dict(maze=board, start=start, goal=[1, 7], distance=6))
    case = dict(row=source, variants=dict(legacy=dict(answer_ids=[1, 2, 3, 4, 5, 6, 999])))
    body = dict(text=source["reference"], encoding="legacy", generation=dict(token_ids=[1, 2, 3, 4, 5, 6, 999]),
                score=dict(syntax=True, admitted=True, complete=True))
    exact = trajectory(body, case)
    assert exact["solved"] and exact["legal_opening"] and exact["correct_first"] and exact["exact"]["2"]
    invalid = trajectory(dict(body, score=dict(syntax=True, admitted=False, complete=False)), case)
    assert not invalid["solved"] and not invalid["legal_opening"] and not any(invalid["repeats"])
    assert invalid["raw"]["first_legal"]
    absent = trajectory(dict(body, text="", generation=dict(token_ids=[]),
                             score=dict(syntax=False, admitted=False, complete=False)), case)
    assert not absent["legal_opening"] and absent["divergence_kind"] is None


def test_spatial_trajectory_distinguishes_away_member_from_detour_family():
    from ncm_lab.block8.spatial_input_statistics import trajectory

    board, start, _ = room_maze(9)
    source = dict(suite="maze", reference="E,E,E,E,E,E,S,S,W,W,W,W,W,W,S,S,E,E,E,E,E,E,S,S",
                  lineage=dict(pivot=4, detour=True), truth=dict(maze=board, start=start, goal=[7, 7], distance=24))
    body = dict(text="", generation=dict(token_ids=[]), score=dict(syntax=False, admitted=False, complete=False))
    value = trajectory(body, dict(row=source, variants=dict(legacy=dict(answer_ids=list(range(25))))))
    assert value["gold_toward"] and not value["pivot_away"]


def test_spatial_coordination_gate_needs_common_correct_firsts():
    from ncm_lab.block8.spatial_input_statistics import coordination

    def row(exact):
        return dict(correct_first=True, exact={"2": exact})
    native = dict(individuals={str(i): row(False) for i in range(10)})
    causal = dict(individuals={str(i): row(True) for i in range(10)})
    assert coordination(native, causal)["material_gap"]
    for key in ("0", "1", "2"):
        causal["individuals"][key]["correct_first"] = False
    assert not coordination(native, causal)["material_gap"]


def test_spatial_interaction_resamples_the_complete_family_tuple():
    from ncm_lab.block8.spatial_input_statistics import interaction

    cells = {}
    for name, score in (("P/table", 1), ("P/raster", 0), ("E/table", 0), ("E/raster", 0)):
        pairs = {str(i): dict(size=9, distance=10, pivot=0, detour=True, j8=score, through=score,
                             solved=score, leading=score) for i in range(4)}
        cells[name] = dict(pairs=pairs)
    work = Counter()
    result = interaction(cells, SimpleNamespace(charge=lambda **kw: work.update(kw)))
    assert result["j8"]["net"] == 4 and result["j8"]["difference"] == 1
    assert work["bootstrap_draws"] == 80000


def test_spatial_training_trace_preserves_all_steps_and_exposure_numbers(tmp_path):
    import json
    from ncm_lab.block8.spatial_input_comparison import training_trace
    from ncm_lab.block8.structured_eval.runtime import reference

    path = tmp_path / "metrics.jsonl"
    rows = []
    for step in range(1, 1501):
        diagnostics = [] if step > 800 else [dict(pair="root", id=member, start=0,
                   first_eight_exact=step > 400, through_pivot=True, leading=8) for member in ("a", "b")]
        rows.append(dict(step=step, goal_state_diagnostics=diagnostics))
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = training_trace([reference(path)], None)
    assert result["paired_starts"] == result["roots"]["root"]["exposures"] == 800
    assert result["roots"]["root"]["j8"] == 400
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[1:]))
    with pytest.raises(ValueError, match="1500 unique"):
        training_trace([reference(path)], None)


def test_spatial_cli_planning_does_no_model_work(tmp_path, capsys):
    from ncm_lab.block8.spatial_input_study import main

    assert main(["--output", str(tmp_path / "uncreated")]) == 0
    assert '"model_work": false' in capsys.readouterr().out
    assert not (tmp_path / "uncreated").exists()


def test_spatial_normal_loader_admits_actual_counts_and_large_sidecars(tmp_path, monkeypatch):
    from ncm_lab.block8 import spatial_input_study as study
    from ncm_lab.block8.interface_plan import GIB, MIB, fitting_numerics
    from ncm_lab.block8.spatial_input_plan import MODEL_SCOPES, limits
    from ncm_lab.block8.structured_eval.runtime import canonical, write

    large = write(tmp_path / "corpus.json", dict(records=[{}] * 1687, payload="x" * (9 * MIB)))
    small = write(tmp_path / "small.json", {})
    draws = write(tmp_path / "draws.json", [[]] * 1500)
    decision = tmp_path / "decision.md"
    decision.write_text("# Software fixture\n")
    from ncm_lab.block8.structured_eval.runtime import reference

    state = dict(panel=small, states=large, selection=small, probes=small, relation_coefficients=dict(exposure=0.0))
    spatial = {key: small for key in ("overlay", "core", "added", "switches", "fit_pairs", "parent", "audit")}
    spatial.update(expected_new_passes=4214, exact_core_reuses=1680)
    plan = dict(schema=study.SCHEMA, origin="real_model", limits=limits(), fitting_numerics=fitting_numerics(),
                optimization=dict(steps=1500), inventory=dict(joint_parameters=1), selected_recovery_bytes=10,
                initial_executor={}, corpus=large, draws=draws, decision=reference(decision),
                evaluation_roster=small, checkpoint=small, baseline=small, goal_state=state, spatial_input=spatial,
                write_scopes=MODEL_SCOPES, scope_write_limits=dict(candidate=176 * GIB, exposure_control=16 * GIB,
                                                                 original=16 * GIB, comparison=128 * MIB))
    plan["identity"] = canonical(plan)
    write(tmp_path / "plan.json", plan)
    monkeypatch.setattr(study, "verified_executor", lambda *_: None)
    assert study.load_plan(tmp_path)[1] == plan
    bad = tmp_path / "oversized.json"
    with bad.open("wb") as stream:
        stream.truncate(16 * MIB + 1)
    plan["goal_state"]["states"] = dict(large, manifest=str(bad), sha256="0" * 64)
    plan["identity"] = canonical({key: value for key, value in plan.items() if key != "identity"})
    write(tmp_path / "plan.json", plan, immutable=False)
    with pytest.raises(ValueError, match="sixteen-MiB"):
        study.load_plan(tmp_path)


def test_spatial_comparison_composes_all_goal_fit_switch_and_representation_panels(tmp_path, monkeypatch):
    """Synthetic exact answers exercise aggregation and cannot establish model quality."""
    from ncm_lab.block8 import spatial_input_comparison as comparison
    from ncm_lab.block8.goal_state_data import kruskal, paired_routes
    from ncm_lab.block8.structured_eval.runtime import write

    work = Counter()
    budget = SimpleNamespace(charge=lambda **kw: work.update(kw))
    examples = {}
    for size in (9, 13):
        for candidate in range(16):
            board = kruskal(size, candidate, budget)
            for r in range(1, size - 1, 2):
                for c in range(1, size - 1, 2):
                    for distance, pivot, detour, value in paired_routes(board, (r, c), budget):
                        examples.setdefault((size, pivot), (board, distance, detour, value))
                    if (size, 0) in examples and (size, 4) in examples:
                        break
                if (size, 0) in examples and (size, 4) in examples:
                    break
            if (size, 0) in examples and (size, 4) in examples:
                break
    cases, goals, ordinary, all_pairs = {}, [], [], []
    for index in range(104):
        size, pivot = (9, 13)[index % 2], (0, 4)[index // 2 % 2]
        board, distance, detour, value = examples[size, pivot]
        r, c, a, b, ga, gb = value
        root = "family-" + str(index)
        members = []
        for member, path, goal in ((0, a, ga), (1, b, gb)):
            key = root + "-" + str(member)
            members.append(key)
            row = dict(suite="maze", reference=",".join(path), lineage=dict(pivot=pivot),
                       truth=dict(maze=board, start=[r, c], goal=list(goal), distance=distance))
            labels = [dict(N=10, E=20, S=30, W=40)[move] for move in path] + [999]
            cases[key] = dict(id=key, root_id=root, suite="maze", role="solve", row=row,
                              variants=dict(legacy=dict(prompt_ids=[index + 1], answer_ids=labels)))
        pair = dict(root=root, members=members, size=size, pivot=pivot, distance=distance, detour=detour,
                    split="dev" if index < 64 else "train", focal=64 <= index < 72)
        all_pairs.append(pair)
        (goals if index < 72 else ordinary).extend(cases[key] for key in members)
    switches = []
    for pair in all_pairs[:39]:
        original = cases[pair["members"][0]]
        edited = dict(original, id="switch-" + original["id"])
        cases[edited["id"]] = edited
        switches.append(dict(source_family=pair["root"], source_id=original["id"], size=pair["size"], raster=edited))
    tables = [dict(case, id="table:" + key, spatial_input=dict(representation="table", semantic_id=key))
              for key, case in list(cases.items())]
    cases.update({case["id"]: case for case in tables})
    rows = {}
    for profile in ("spatial_input-native", "spatial_input-causal", "exposure-native", "exposure-causal", "original-causal"):
        values = []
        for key, case in cases.items():
            labels = case["variants"]["legacy"]["answer_ids"]
            body = dict(record_id=key, text=case["row"]["reference"], kind="free", encoding="legacy",
                        generation=dict(token_ids=labels), score=dict(syntax=True, admitted=True, complete=True))
            values.append(body)
            if profile.endswith("-native"):
                values.append(dict(body, kind="gold_prefix", views=[dict(start=start, reference_ids=labels[start:start + 8],
                     predictions=(labels[start:start + 8] + [1] * 8)[:8], valid_positions=len(labels[start:start + 8]),
                     correct=[True] * len(labels[start:start + 8])) for start in range(0, len(labels), 8)]))
        rows[profile] = values
    edits = [dict(pair=pair["root"], members=pair["members"], pivot=pair["pivot"], size=pair["size"])
             for pair in all_pairs[:24]]
    context = SimpleNamespace(panel=dict(cases=goals, pairs=all_pairs[:72]), legacy=[], all_cases=cases,
                              rows=rows, edits=dict(cases=goals[:48], edits=edits, transpositions=[]),
                              fresh_passes=4214, realized_model_calls=0)
    fit_ref = write(tmp_path / "fits.json", dict(cases=ordinary, pairs=all_pairs[72:]))
    switch_ref = write(tmp_path / "switches.json", dict(records=switches))
    metric_ref = write(tmp_path / "metrics.json", dict(fixture=True))
    plan = dict(eos_ids=[999], spatial_input=dict(fit_pairs=fit_ref, switches=switch_ref, exposure_metrics=metric_ref))
    profiles, roots = {}, {str(i): dict(difficulty="fixture") for i in range(8)}
    for endpoint in ("P", "E", "Qwen"):
        for rep in ("raster", "table"):
            for mode in (("causal",) if endpoint == "Qwen" else ("native", "causal")):
                profiles[f"{endpoint}/{rep}/{mode}"] = dict(
                    structured=dict(graph=dict(solve=dict(root_counts=dict(complete=0))),
                                    sudoku=dict(fit_solve=dict(root_counts=dict(complete=0))),
                                    conceptarc=dict(solve=dict(root_counts=dict(admitted=0)))),
                    diagnostics=dict(maze_development={key: dict(p8=0, admitted=True) for key in roots},
                                     maze_p8=0, oracle=dict(sudoku_solve=dict(values_correct=0)), sudoku_free=dict(solve=[0, 328])),
                    against_joint_concentrated=dict(solve_gate=False))
    profiles["joint_concentrated-native"] = profiles["P/raster/native"]
    retention = {key: False for key in profiles}
    monkeypatch.setattr(comparison, "assemble", lambda *_: context)
    monkeypatch.setattr(comparison, "legacy_profiles", lambda *_: (profiles, retention, roots))
    monkeypatch.setattr(comparison, "training_trace", lambda *_: dict(fixture=True))
    result = comparison.comparison(SimpleNamespace(root=tmp_path), plan, {}, {}, budget)
    assert result["new_passes"] == 4214 and result["base_qwen"]["fresh_passes"] == 422
    assert len(result["heldout_routes"]) == len(result["ordinary_fit"]) == 10
    assert result["heldout_routes"]["P/table/native"]["totals"]["j8"] == 64
    assert result["ordinary_fit"]["P/table/native"]["totals"]["j8"] == 32
    assert result["remote_switches"]["P/table/native"]["totals"]["opening"] == 39
    assert result["interaction"]["j8"]["net"] == 0
    assert result["interaction"]["remote_opening"]["selected_families"] == 39
    assert not result["maze_input_component"] and not result["scaling_authorized"]
    assert work["bootstrap_draws"] < 80000000
    assert result["correct_history"]["P/table/native"]["heldout"]["terminal_eos"] == [128, 128]
    assert not result["correct_history"]["P/table/causal"]["heldout"]["available"]


def test_spatial_long_legal_loops_keep_lossless_compact_diagnostics():
    import json
    from ncm_lab.block8.spatial_input_statistics import trajectory

    board, start, _ = room_maze(9)
    source = dict(suite="maze", reference="E,E,E,E,E,E", truth=dict(maze=board, start=start, goal=[1, 7], distance=6))
    case = dict(row=source, variants=dict(legacy=dict(answer_ids=[1, 2, 3, 4, 5, 6, 999])))
    body = dict(encoding="legacy", text=",".join(["E", "W"] * 48), generation=dict(token_ids=[1] * 96 + [999]),
                score=dict(syntax=True, admitted=True, complete=False))
    value = trajectory(body, case)
    assert value["first_wall"] is None and value["actions"] == 96
    flags = value["local_correctness"]
    assert len(flags["free_prefix"]) == len(flags["reference_locations"]) == 96
    assert set(flags["free_prefix"]) <= {"0", "1"}
    assert len(json.dumps(value, indent=2).encode()) < 4096


def test_spatial_correct_history_checks_later_slots_and_true_eos():
    from ncm_lab.block8.spatial_input_statistics import correct_history

    case = dict(variants=dict(legacy=dict(answer_ids=list(range(10)) + [999])))
    views = [dict(start=0, reference_ids=list(range(8)), predictions=list(range(8)), valid_positions=8, correct=[True] * 8),
             dict(start=8, reference_ids=[8, 9, 999], predictions=[8, 9, 777, 1, 1, 1, 1, 1],
                  valid_positions=3, correct=[True, True, False])]
    body = dict(record_id="query", kind="gold_prefix", views=views)
    result = correct_history([body], {"query": case}, [999])
    assert result["first_block_exact"] == 1 and result["later_blocks_exact"] == 0
    assert result["later_blocks"] == 1 and result["terminal_eos"] == [0, 1]
    assert result["by_block"]["2"]["correct"] == 2
    views[1]["correct"][2] = True
    with pytest.raises(ValueError, match="alignment changed"):
        correct_history([body], {"query": case}, [999])


def test_spatial_source_rebind_preserves_data_and_preparation_costs(tmp_path, monkeypatch):
    from ncm_lab.block8 import spatial_input_plan as plan_module
    from ncm_lab.block8.structured_eval.runtime import canonical, read, reference, write

    previous, output = tmp_path / "previous", tmp_path / "operational"
    previous.mkdir()
    output.mkdir()
    frozen = previous / "source"
    old_source = {key: "a" * 64 for key in plan_module.REBIND_SOURCE | {"block8/model.py"}}
    for key in old_source:
        path = frozen / "ncm_lab" / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# software fixture\n")
    (frozen / "LICENSE").write_text("GPL-3.0 software fixture\n")
    executor = write(previous / "executor.json", dict(source_root=str(frozen),
                      files={**{"ncm_lab/" + key: value for key, value in old_source.items()}, "LICENSE": "license-hash"}))
    before = dict(schema=plan_module.SCHEMA, initial_executor=executor, inputs_identity="original-admission",
                  corpus=dict(unchanged=True), optimization=dict(steps=1500))
    before["identity"] = canonical(before)
    old_ref = write(previous / "plan.json", before)
    used = {key: 1 for key in plan_module.CPU_CAPS}
    failed = write(previous / "failed.json", dict(status="failed", used=used))
    prepared = write(previous / "ledgers/prepare/attempt-02.json", dict(status="completed", prior_attempts=1,
                     identity="original-admission", used=used, prior_used=used, carry_receipts=[failed]))
    write(previous / "metadata-read-reservations.json", dict(caps={}, total=128, attempts={"old": 128}))
    current = dict(old_source, **{key: "b" * 64 for key in plan_module.REBIND_SOURCE})
    monkeypatch.setattr(plan_module, "source_identity", lambda: current)
    monkeypatch.setattr(plan_module.panels, "snapshot", lambda root: write(output / "executor.json", dict(fixture=True)))
    decision = output / "decision.md"
    decision.write_text("# Accepted software fixture\n")
    evidence = write(previous / "reason.json", dict(status="validated_repair_required", model_calls=0))
    ref = plan_module.rebind_prepared(old_ref, reference(decision), evidence, output)
    rebound = read(ref["manifest"])
    proof = plan_module.verify_rebind(rebound)
    assert rebound["corpus"] == before["corpus"] and rebound["optimization"] == before["optimization"]
    assert proof["completed_preparation"] == prepared
    assert proof["prior_preparation_used"] == {key: 2 for key in used}
    assert read(output / "metadata-read-reservations.json")["total"] == 128
    rebound["optimization"] = dict(steps=1501)
    with pytest.raises(ValueError, match="scientific contract"):
        plan_module.verify_rebind(rebound)
    current["block8/model.py"] = "c" * 64
    with pytest.raises(ValueError, match="source outside"):
        plan_module.rebind_prepared(old_ref, reference(decision), evidence, output)
    (previous / "attempts").mkdir()
    with pytest.raises(ValueError, match="unexecuted"):
        plan_module.rebind_prepared(old_ref, reference(decision), evidence, output)
