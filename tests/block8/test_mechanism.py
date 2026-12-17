"""Bounded tiny native-model diagnostics; not research evidence."""

from dataclasses import asdict, replace
import hashlib
from pathlib import Path

import pytest

from test_panel_evaluation import panel_inputs as _panel_fixture
from ncm_lab.block8 import mechanism as diagnostic
from ncm_lab.block8 import panel_evaluation as panel
from ncm_lab.runtime.budget import BudgetStop
from ncm_lab.runtime.io import canonical_hash, digest, read, write_json

panel_inputs = _panel_fixture


@pytest.fixture
def mechanism_inputs(panel_inputs, tmp_path):
    f = panel_inputs
    panel.make_plan(f["panel"], f["models"], f["settings"], f["output"], f["policy"])
    source = read(f["output"] / "plan.json")
    records, cases = [], []
    dev = [p for p in f["fixture"]["parents"] if p.split == "dev"][:3]
    for case, parent, ref in zip(f["cases"], dev, f["refs"], strict=True):
        record = asdict(parent)
        record["provenance"] = ref["provenance"]
        assert canonical_hash(record) == case["record_sha256"]
        records.append(dict(parent=case["parent"], record=record))
        cases.append(dict(case, length_band="short"))
    pilot = dict(schema="block8_hierarchy_opd_plan_v1", parent_settings=source["inputs"]["settings"],
                 dataset=source["dataset"], teacher=None, dev_cases=cases)
    pilot["identity"] = canonical_hash(pilot)
    pilot_path = tmp_path / "pilot.json"
    write_json(pilot_path, pilot)
    cohort = tmp_path / "cohort.json"
    write_json(cohort, dict(records=records))
    policy = diagnostic.Policy(audit_parents=1, commit_examples=3, max_new_tokens=8, bootstrap_resamples=32)
    policy_path = tmp_path / "policy.json"
    write_json(policy_path, asdict(policy))
    return dict(evaluation=f["output"] / "plan.json", pilot=pilot_path, fixture_cohort=cohort,
                policy=policy, policy_path=policy_path, output=tmp_path / "mechanism", inputs=f)


def plan(f):
    return diagnostic.make_plan(f["evaluation"], f["pilot"], f["output"], f["policy"], f["fixture_cohort"])


def test_model_free_plan_and_strict_identity(mechanism_inputs, monkeypatch, capsys):
    f = mechanism_inputs

    def forbidden(*args, **kwargs):
        raise AssertionError("planning must not load models")

    monkeypatch.setattr(diagnostic, "frozen_model", forbidden)
    args = ["--evaluation-plan", str(f["evaluation"]), "--pilot-plan", str(f["pilot"]),
            "--fixture-cohort", str(f["fixture_cohort"]), "--fixture-policy", str(f["policy_path"]),
            "--output", str(f["output"])]
    assert diagnostic.main(args) == 0
    assert '"model_work_started": false' in capsys.readouterr().out
    assert not (f["output"] / "attempts").exists()
    assert diagnostic.main(["--output", str(f["output"])]) == 0
    assert diagnostic.main(["--output", str(f["output"]), "--worker", "teacher"]) == 2
    with pytest.raises(ValueError, match="changed"):
        diagnostic.make_plan(f["evaluation"], f["pilot"], f["output"], replace(f["policy"], seed=9), f["fixture_cohort"])
    value = read(f["output"] / "cohort.json")
    value["cases"][0]["record"]["answer_ids"][0] += 1
    write_json(f["output"] / "cohort.json", value)
    with pytest.raises(ValueError, match="changed"):
        diagnostic.load_plan(f["output"])


def test_tiny_all_stages_and_full_probability_geometry(mechanism_inputs):
    f = mechanism_inputs
    plan(f)
    for job in diagnostic.jobs():
        assert diagnostic.execute_job(f["output"], job) == 0, job
    _, sealed, policy = diagnostic.load_plan(f["output"])
    teacher = diagnostic.result(f["output"], "teacher", sealed)
    assert teacher["original_teacher_frozen"] and teacher["teacher_student_process_separation"]
    rows = [read(r["manifest"])["row"] for r in teacher["contexts"]]
    assert rows and all(r["alignment"].startswith("stateP-1+j") for r in rows)
    for row in rows:
        for model in diagnostic.MODELS:
            value = row["measurements"][model]
            assert value["slots"][0]["sample_count"] == 8
            assert value["slots"][0]["target_variation"] <= policy.first_slot_tolerance
            assert all(abs(s["residual"]) <= policy.decomposition_tolerance for s in value["slots"] if s["sample_count"])
            assert len(value["trajectories"]) == 10
            for trajectory in value["trajectories"]:
                assert len(trajectory["positions"]) == len(trajectory["tokens"])
                assert 2 not in trajectory["tokens"][:-1]
    audit = diagnostic.result(f["output"], "audit", sealed)
    assert audit["shared_conversation_resampling"] and audit["bootstrap_resamples"] == 32
    compared = diagnostic.result(f["output"], "compare", sealed)
    assert compared["cases"] == 3 and compared["resamples"] == 32
    assert compared["automatic_winner"] is None
    assert all(c["interval_level"] == 1 - 0.05 / 3 for c in compared["comparisons"].values())
    assert all(c["interval"][0] < 0 < c["interval"][1] and c["exact_mcnemar_p"] == 1
               for c in compared["comparisons"].values())  # Eight-token fixtures cannot form a32-token run.
    before = {p: digest(p) for p in (f["output"] / "cases").rglob("*.json")}
    for job in diagnostic.jobs():
        assert diagnostic.execute_job(f["output"], job) == 0
    assert all(digest(p) == sha for p, sha in before.items())
    assert panel.supervise(f["output"], loader=diagnostic.load_plan, jobs=("native-original20k",),
        worker_module=diagnostic.MODULE, executor_selector=diagnostic.selected_executor)["status"] == "completed"


def test_interrupted_tensor_is_preserved_and_retry_reuses_items(mechanism_inputs, monkeypatch):
    f = mechanism_inputs
    plan(f)
    original = diagnostic.save_item
    failures = []

    def interrupted(run, path, key, row):
        if not failures:
            failures.append(True)
            raise RuntimeError("injected stop after tensor but before JSON commit")
        return original(run, path, key, row)

    monkeypatch.setattr(diagnostic, "save_item", interrupted)
    assert diagnostic.execute_job(f["output"], "native-original20k") == 2
    monkeypatch.setattr(diagnostic, "save_item", original)
    assert diagnostic.execute_job(f["output"], "native-original20k") == 0
    assert list((f["output"] / "attempts/native-original20k").glob("*/orphans/*.pt.*"))
    _, sealed, _ = diagnostic.load_plan(f["output"])
    result = diagnostic.result(f["output"], "native-original20k", sealed)
    ref = result["contexts"][0]
    p = Path(ref["manifest"])
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    assert diagnostic.execute_job(f["output"], "native-original20k") == 0
    assert digest(p) == before
    tensor = read(p)["row"]["tensor_refs"]["native"]
    with Path(tensor["manifest"]).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        diagnostic.execute_job(f["output"], "native-original20k")


def test_startup_budget_failure_closes_and_records_attempt(mechanism_inputs, monkeypatch):
    f = mechanism_inputs
    plan(f)
    original = diagnostic.Run.save

    def stopped(run, path, value, replace=False):
        if Path(path).name == "resolved_config.json":
            raise BudgetStop("injected config-write limit")
        return original(run, path, value, replace)

    monkeypatch.setattr(diagnostic.Run, "save", stopped)
    assert diagnostic.execute_job(f["output"], "native-original20k") == 2
    assert diagnostic.execute_job(f["output"], "native-original20k") == 2
    with pytest.raises(BudgetStop, match="retry"):
        diagnostic.execute_job(f["output"], "native-original20k")
    for p in (f["output"] / "attempts/native-original20k").glob("*/receipt.json"):
        assert read(p)["status"] == "budget_stopped" and read(p)["receipt_reserved"]
    for p in (f["output"] / "ledgers").glob("*/*.json"):
        value = read(p)
        if "wall_attempts" in value:
            assert all(a["status"] == "closed" for a in value["wall_attempts"].values())


def test_production_defaults_and_execution_bounds():
    p = diagnostic.Policy()
    assert (p.audit_parents, p.commit_examples, p.samples, p.max_new_tokens) == (32, 64, 8, 256)
    assert len(diagnostic.jobs()) == 12
    for changes in (dict(samples=9), dict(max_new_tokens=257), dict(audit_parents=33), dict(max_attempts=3)):
        with pytest.raises(ValueError):
            diagnostic.Policy(**changes)
    assert diagnostic.truncate([4, 2, 3], [2]) == [4, 2]


def test_reviewed_executor_transition_preserves_plan(mechanism_inputs):
    f = mechanism_inputs
    path = plan(f)
    before = digest(path)
    revision = diagnostic.update_executor(f["output"], "Software-fixture operational review; no scientific change")
    _, sealed, _ = diagnostic.load_plan(f["output"])
    assert digest(path) == before
    assert diagnostic.selected_executor(f["output"], sealed)["sha256"] == sealed["initial_executor"]["sha256"]
    value = read(revision["manifest"])
    value["semantic_contract"] = "0" * 64
    write_json(revision["manifest"], value)
    from ncm_lab.runtime.io import atomic_json, reference
    atomic_json(f["output"] / "executor-current.json", reference(revision["manifest"]))
    with pytest.raises(ValueError, match="scientific contract"):
        diagnostic.selected_executor(f["output"], sealed)
