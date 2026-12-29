from types import SimpleNamespace

import pytest

from ncm_lab.block8 import interface_training, short_goal_evaluation, short_goal_study
from ncm_lab.block8.short_goal_plan import ARMS, JOBS, PASS_COUNTS, SCOPES, WRITES, limits
from ncm_lab.block8.short_goal_training import selected_recovery_bytes


def test_complete_job_order_and_finite_scopes_match_the_registered_experiment():
    assert len(JOBS) == 40 and len(set(JOBS)) == 40 and len(PASS_COUNTS) == 17
    assert sum(PASS_COUNTS.values()) == 16570
    first_fit = JOBS.index("train_direct")
    assert all(JOBS.index("retire_gate_" + arm) < first_fit for arm in ARMS)
    for before, after in (("direct", "short_goal"), ("short_goal", "causal")):
        assert JOBS.index("share_" + before) < JOBS.index("train_" + after)
    assert set(SCOPES) == set(JOBS) and sum(WRITES.values()) == 832 * 1024**3
    assert limits()["aggregate_calls"] == 1000000
    assert limits()["extra"]["total_model_loads"]["aggregate"] == 68
    assert limits()["extra"]["causal_updates"]["aggregate"] == 1536


def test_per_arm_selected_inventory_has_no_single_arm_fallback(monkeypatch):
    sizes = dict(direct=8148398400, short_goal=8148398400, causal=7549747200)
    plan = dict(short_goal={}, selected_recovery_bytes=8148398400, selected_recovery_bytes_by_arm=sizes)
    assert selected_recovery_bytes(plan, "causal") == 7549747200
    assert selected_recovery_bytes(dict(selected_recovery_bytes=7), "causal_copy") == 7
    for invalid in (dict(plan, selected_recovery_bytes_by_arm={"direct": 1}),
                    dict(plan, selected_recovery_bytes_by_arm=dict(sizes, causal=True))):
        with pytest.raises(ValueError, match="every registered"):
            interface_training.setup(None, invalid, "causal")
    with pytest.raises(ValueError, match="every registered"):
        interface_training.setup(None, plan, "unknown")


def test_recovery_metadata_binds_real_roles_and_their_actual_draws(monkeypatch):
    draws = dict(direct={"manifest": "far"}, short_goal={"manifest": "near"}, causal={"manifest": "near"})
    plan = dict(optimization={}, checkpoint={}, corpus={}, draws=draws["direct"],
        short_goal=dict(draws=draws), selected_recovery_bytes=8148398400, expected_initial_fingerprint="P")
    run = SimpleNamespace(plan=plan, plan_ref={"manifest": "plan"}, meter=SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(interface_training, "freeze_digest", lambda *_: "frozen")
    monkeypatch.setattr(interface_training, "layout_fingerprint", lambda *_: "layout")
    values = []
    for arm in ARMS:
        context = SimpleNamespace(arm=arm, optimizer=SimpleNamespace(parameters={"selected": None}),
                                  model=SimpleNamespace(answer_separation=None))
        values.append(interface_training.recovery_metadata(run, context, {}))
    assert [value["arm"] for value in values] == list(ARMS)
    assert [value["draws"] for value in values] == [draws[arm] for arm in ARMS]
    assert values[1] != values[2]


def test_underscore_role_and_original_controls_use_the_complete_new_matrix(monkeypatch):
    cases = [dict(id=str(index), root_id=str(index), variants=dict(legacy={})) for index in range(448)]
    native = dict(id="base-native", kind="adapted", mode="native")
    causal = dict(id="base-causal", kind="adapted", mode="causal")
    original = dict(id="original-causal", kind="original", mode="causal")
    values = dict(roster=dict(cases=cases), baseline=dict(profiles=[native, causal, original]))
    monkeypatch.setattr(short_goal_evaluation, "bounded_input", lambda ref, budget: values[ref])
    monkeypatch.setattr(short_goal_study, "publication", lambda root, job, plan, budget: dict(training_arm="short_goal"))
    seen = []

    def selected(plan, arm, fitted, budget):
        seen.append(arm)
        assert arm == "short_goal" and fitted["training_arm"] == arm
        return [native, causal]

    monkeypatch.setattr(short_goal_evaluation, "profiles", selected)
    plan = dict(baseline_plan="baseline", checkpoint={}, expected_initial_fingerprint="P",
                short_goal=dict(rosters=dict(operation="roster")))
    profiles, population = short_goal_evaluation.evaluation_inputs(None, plan, "eval_short_goal_operation", None)
    assert seen == ["short_goal"] and profiles == [native, causal] and population == cases
    control, _ = short_goal_evaluation.evaluation_inputs(None, plan, "eval_control_operation", None)
    qwen, _ = short_goal_evaluation.evaluation_inputs(None, plan, "eval_original_operation", None)
    assert [profile["id"] for profile in control] == ["spatial_input-native", "spatial_input-causal"]
    assert all(profile["fingerprint"] == "P" for profile in control) and qwen == [original]


def test_incomplete_endpoint_is_rejected_before_dependencies_are_read():
    with pytest.raises(ValueError, match="1280"):
        short_goal_evaluation.profiles({}, "direct", dict(training_arm="direct", completed_steps=1279,
                                                          selection="fixed endpoint"), None)


def test_resume_accepts_only_a_verified_contiguous_publication_prefix(monkeypatch):
    complete = set(JOBS[:4])
    monkeypatch.setattr(short_goal_study, "publication", lambda root, job, plan, budget: {} if job in complete else None)
    assert short_goal_study.remaining_jobs(None, {}, None) == JOBS[4:]
    complete.add(JOBS[6])
    with pytest.raises(ValueError, match="out-of-order"):
        short_goal_study.remaining_jobs(None, {}, None)


def test_plan_only_entry_point_performs_zero_model_work(tmp_path, monkeypatch, capsys):
    def reject(*_args, **_kwargs):
        pytest.fail("a planning-only entry point cannot perform model work")

    monkeypatch.setattr(short_goal_study, "work", reject)
    assert short_goal_study.main(["--output", str(tmp_path)]) == 0
    assert '"model_work": false' in capsys.readouterr().out


def test_closed_cache_allows_only_five_bound_old_and_three_retired_new_exports(monkeypatch):
    from ncm_lab.block8.short_goal_storage import closed_cache_exports

    plan = dict(short_goal=dict(closed_cache_exports=list(range(5))))
    complete = {}
    monkeypatch.setattr(short_goal_study, "publication", lambda root, name, plan, budget: complete.get(name))
    run = SimpleNamespace(root=None)
    for index, arm in enumerate(ARMS, 5):
        complete["train_" + arm] = dict(completed_steps=1280, training_arm=arm,
            selection="fixed endpoint", export=index)
    assert closed_cache_exports(run, plan, None) == list(range(5))
    for arm in ARMS:
        complete["retire_train_" + arm] = dict(status="completed")
    assert closed_cache_exports(run, plan, None) == list(range(8))
    complete["train_causal"]["training_arm"] = "short_goal"
    with pytest.raises(ValueError, match="closed fixed"):
        closed_cache_exports(run, plan, None)


def test_sharing_counter_covers_both_exports_and_a_preserved_failed_prefix():
    counters = limits()["extra"]
    entries_per_share = 2 * 329
    assert counters["export_shards"]["per_attempt"] == 1024
    assert counters["export_shards"]["aggregate"] == 3072
    assert 3 * entries_per_share + 512 <= counters["export_shards"]["aggregate"]
    for arm in ARMS:
        assert entries_per_share <= counters[arm + "_export_shards"]["per_attempt"]
        assert entries_per_share + 512 <= counters[arm + "_export_shards"]["aggregate"]


def test_complete_comparison_has_finite_report_bytes_and_carries_failed_usage(tmp_path, monkeypatch):
    from ncm_lab.block8 import short_goal_comparison
    from ncm_lab.block8.structured_eval.runtime import canonical, read, reference

    caps = short_goal_comparison.CAPS
    assert caps["retained_bytes"] == 1024**3
    assert caps["write_bytes"] == 2 * 1024**3
    assert caps["read_bytes"] == 16 * 1024**3
    assert caps["bootstrap_draws"] == 400000000
    # The original run stopped after retaining 133,130,132 bytes. A complete
    # multi-profile comparison and its preserved failure need explicit room.
    assert 2 * 133130132 < caps["retained_bytes"]
    run = SimpleNamespace(root=tmp_path, path=tmp_path, plan_ref={"manifest": "plan"})
    seen = []

    def compare(owner, plan, meter):
        assert owner is run
        seen.append(meter.budget.record["prior_used"])
        meter.budget.charge(retained_bytes=133130132)
        if len(seen) == 1:
            raise RuntimeError("interrupted report")
        return dict(report={"manifest": "report"})

    monkeypatch.setattr(short_goal_comparison, "comparison", compare)
    with pytest.raises(RuntimeError, match="interrupted report"):
        short_goal_comparison.compare(run, {})
    failed = reference(tmp_path / "ledgers/comparison/attempt-01.json")
    result = short_goal_comparison.compare(run, {})
    completed = read(tmp_path / "ledgers/comparison/attempt-02.json")
    policy = read(tmp_path / "ledgers/comparison/policy.json")
    assert result == dict(report={"manifest": "report"})
    assert completed["prior_attempts"] == 1 and completed["status"] == "completed"
    assert completed["prior_used"] == read(failed["manifest"])["used"] == seen[1]
    assert policy["limits"]["aggregate"] == {key: 2 * value for key, value in caps.items()}
    assert policy["limits"]["attempts"] == 2
    assert policy["identity"] == canonical(run.plan_ref)
    assert policy["limits"]["wall_seconds"] == 3600
    assert policy["limits"]["stall_seconds"] == 14400
    assert not (tmp_path / "ledgers/comparison/attempt-03.json").exists()


def test_normal_runtime_leases_and_one_interrupted_case_have_the_registered_complete_matrix(monkeypatch):
    from collections import Counter
    from ncm_lab.block8 import short_goal_qualification
    from ncm_lab.block8.prefix_preparation import reserve_census
    from ncm_lab.block8.short_goal_plan import PANELS

    rosters = {name: dict(cases=[dict(cap=32, variants=dict(legacy=dict(prompt_ids=[7] * 12)))
                               for _ in range(count // 3)]) for name, count in PANELS.items()}
    values = dict(rosters, census=dict(native_source=100, causal_source=90, labels=65468))
    monkeypatch.setattr(short_goal_qualification, "bounded_input", lambda ref, budget: values[ref])
    aggregate = Counter()
    for job in PASS_COUNTS:
        aggregate.update(reserve_census(rosters[job.rsplit("_", 1)[1]]["cases"],
                                       (1,) if job == "eval_original_operation" else (8, 8, 1)))
    plan = dict(limits=limits(), short_goal=dict(rosters={name: name for name in rosters},
                census="census", reservations=dict(aggregate)))
    result = short_goal_qualification.qualify(plan, None)
    assert result["status"] == "passed" and result["model_calls"] == 0
    assert result["clean_evaluation"]["passes"] == 16570
    assert result["interrupted_evaluation"]["passes"] == 16571
    assert result["native_training_calls"]["causal"] == 0
    plan["limits"]["per_attempt_calls"] = 1
    with pytest.raises(ValueError, match="primary counter"):
        short_goal_qualification.qualify(plan, None)
