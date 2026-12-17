"""CPU software fixtures, not scientific evidence for model quality."""
from dataclasses import replace
import random

import pytest

from test_mechanism import mechanism_inputs as _mechanism_fixture, panel_inputs as _panel_fixture, plan as parent_plan
from ncm_lab.block8 import commitment_probe as probe
from ncm_lab.block8 import mechanism
from ncm_lab.block8 import panel_evaluation
from ncm_lab.block8.probe_quality import admitted_function, cipher_check, sandbox_identity, check_answer, CIPHER_TESTS
from ncm_lab.runtime.io import read, digest, write_json

panel_inputs = _panel_fixture
mechanism_inputs = _mechanism_fixture


@pytest.fixture
def probe_inputs(mechanism_inputs):
    f = mechanism_inputs
    parent_plan(f)
    for m in probe.MODELS:
        for w in (1, 8):
            assert mechanism.execute_job(f["output"], f"commit-{m}-{w}") == 0
    policy = probe.Policy(commit_examples=3, max_new_tokens=8, bootstrap_resamples=32)
    output = f["output"].parent / "probe"
    return f, output, policy


def test_model_free_sealed_probe_and_all_jobs_recovery(probe_inputs, monkeypatch):
    f, output, policy = probe_inputs
    with monkeypatch.context() as patch:
        patch.setattr(mechanism, "frozen_model", lambda *a: pytest.fail("planning loaded a model"))
        path = probe.make_plan(f["output"], output, policy)
    assert not (output / "attempts").exists()
    before = digest(path)
    assert panel_evaluation.supervise(output, loader=probe.load_plan, jobs=(probe.jobs()[0],),
        worker_module=probe.MODULE)["status"] == "completed"
    for job in probe.jobs():
        assert probe.execute_job(output, job) == 0, job
    _, plan, _ = probe.load_plan(output)
    value = probe.result(output, "compare", plan)
    assert value["cases"] == 3 and len(value["primary_contrasts"]) == 4
    assert all(c["interval_level"] == 0.9875 and c["interval"][0] < 0 < c["interval"][1]
               for c in value["primary_contrasts"].values())
    hashes = {p: digest(p) for p in (output / "cases").rglob("*.json")}
    for job in probe.jobs():
        assert probe.execute_job(output, job) == 0
    assert digest(path) == before and all(digest(p) == sha for p, sha in hashes.items())
    for m in probe.MODELS:
        assert set(value["summaries"][m]) == {"1", "2", "4", "8"}
        assert value["summaries"][m]["1"]["origin"] == "frozen prior control"
    with pytest.raises(ValueError, match="changed"):
        probe.make_plan(f["output"], output, replace(policy, seed=99))
    row = next((output / "cases").rglob("*.json"))
    v = read(row)
    v["row"]["token_ids"][0] += 1
    write_json(row, v)
    with pytest.raises(ValueError, match="changed"):
        probe.result(output, row.parent.name, plan)


def test_failed_attempt_preserves_case_and_same_source_resume(probe_inputs, monkeypatch):
    f, output, policy = probe_inputs
    probe.make_plan(f["output"], output, policy)
    original = mechanism.save_item
    interrupted = []

    def save_then_interrupt(run, path, key, row):
        original(run, path, key, row)
        if not interrupted:
            interrupted.append(path)
            raise RuntimeError("injected stop after durable case")

    monkeypatch.setattr(mechanism, "save_item", save_then_interrupt)
    job = probe.jobs()[0]
    assert probe.execute_job(output, job) == 2
    preserved = digest(interrupted[0])
    monkeypatch.setattr(mechanism, "save_item", original)
    assert probe.execute_job(output, job) == 0
    assert digest(interrupted[0]) == preserved
    receipts = [read(p) for p in (output / "attempts" / job).glob("*/receipt.json")]
    assert sorted(r["status"] for r in receipts) == ["completed", "failed"]
    assert all(r["receipt_reserved"] and not r["cleanup_errors"] for r in receipts)


def test_policy_caps_and_parent_control_tamper(probe_inputs):
    f, output, policy = probe_inputs
    for changes in [dict(commit_examples=65), dict(max_new_tokens=257), dict(max_attempts=3), dict(bootstrap_resamples=True)]:
        with pytest.raises(ValueError):
            probe.Policy(**{**policy.__dict__, **changes})
    probe.make_plan(f["output"], output, policy)
    source = f["output"] / "results-commit-original20k-8.json"
    v = read(source)
    v["result"]["commit_tokens"] = 4
    write_json(source, v)
    with pytest.raises(ValueError, match="control result changed"):
        probe.load_plan(output)


def brute(tokens):
    longest = 0
    for start in range(len(tokens)):
        for p in range(1, 9):
            for end in range(start + 2 * p, len(tokens) + 1):
                if all(tokens[i] == tokens[start + (i - start) % p] for i in range(start, end)):
                    longest = max(longest, end - start)
    return longest


def test_periodic_endpoint_matches_independent_brute_force():
    rng = random.Random(42)
    for tokens in [[], [1] * 32, [1, 2, 3] * 12, [0] + [1, 2] * 17 + [3]] + [rng.choices(range(3), k=18) for _ in range(20)]:
        assert probe.periodic_span(tokens) == brute(tokens)


def test_gold_checks_and_dangerous_code_admission():
    assert check_answer("7, 21", dict(kind="pair", expected=[7, 21]), {})["final_answer_agreement"]
    assert not check_answer("2^n = 128", dict(kind="pair", expected=[7, 21]), {})["final_answer_agreement"]
    assert check_answer("Total remaining: 6", dict(kind="scalar", expected=[6]), {})["final_answer_agreement"]
    for body in ["import os\n    return os.system('id')", "return message.__class__", "return open('/etc/passwd').read()"]:
        text = "```python\ndef caesar_cipher(message, offset, direction):\n    " + body + "\n```"
        assert admitted_function(text)[0] is None


def test_actual_namespace_cipher_tests_use_trusted_fixture_and_reject_wrong_algorithm():
    source = """```python
def caesar_cipher(message, offset, direction):
    result = ''
    for char in message:
        if 'a' <= char <= 'z':
            shift = offset if direction == 'right' else -offset
            result += chr((ord(char) - 97 + shift) % 26 + 97)
        else:
            result += char
    return result
```"""
    identity = sandbox_identity()
    result = cipher_check(source, identity)
    assert result["status"] == "passed" and result["tests"] == len(CIPHER_TESTS)
    wrong = source.replace("% 26 + 97", "% 25 + 97")
    assert cipher_check(wrong, identity)["status"] == "test_failed"
