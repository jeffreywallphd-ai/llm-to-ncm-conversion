"""Tiny bounded CPU software checks; fixtures cannot establish research quality."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys
import threading

import pytest
import torch

from ncm_lab.block8 import panel_evaluation as panel
from ncm_lab.block8.model import load_model
from ncm_lab.block8.panel_statistics import analyze, mcnemar, holm, wilson, MODELS
from ncm_lab.block8.pilot_data import number, python_blocks
from ncm_lab.block8.training import _save_candidate, EXPORT
from ncm_lab.runtime.budget import Budget, BudgetStop, Meter
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json


@pytest.fixture
def panel_inputs(block8_fixture, tmp_path):
    f = block8_fixture
    folder = tmp_path / "panel inputs"
    folder.mkdir()
    settings = f["settings"]
    write_json(folder / "settings.json", settings)
    parents = [p for p in f["parents"] if p.split == "dev"][:3]
    template = parents[0].provenance["template_sha256"]
    dataset = folder / "dataset.json"
    write_json(dataset, dict(schema="hierarchical_block8_parent_offset_data_v1", template_sha256=template,
                            architecture=settings["architecture"], model=settings["model"], policy=settings["data"]))
    export_run = SimpleNamespace(path=folder / "export attempt", id="fixture-export")
    export_run.path.mkdir()
    export_run.meter = Meter(Budget(phase_id="panel-fixture-export", max_steps=100,
        max_storage_bytes=100000000, max_phase_storage_bytes=200000000), export_run.path, folder / "export ledgers")
    export_run.meter.write_meter = panel.KernelWrites(dict(ledger=str(folder / "export-writes.json"),
        max_run_bytes=100000000, max_phase_bytes=200000000), export_run.id)
    model = load_model(settings)
    model.eval()
    exported = _save_candidate(model, settings, SimpleNamespace(sha256=digest(dataset),
        manifest=read(dataset)), export_run, EXPORT, 20000, 1.0, {})
    export_run.meter.close()
    models = folder / "models.json"
    write_json(models, dict(schema="block8_panel_models_v1", models={name: exported for name in MODELS}))
    cases, prompts, refs = [], [], []
    for i, (domain, parent, text) in enumerate(zip(("math", "code", "instruction"), parents,
                                                 ("42", "```python\npass\n```", "Complete item 42."), strict=True)):
        raw = asdict(parent)
        raw["provenance"].update(reference_text=text, prompt_text="Fixture prompt " + str(i))
        key = "fixture-case-" + str(i)
        cases.append(dict(case_id=key, parent=i, original_id=raw["original_id"], group_id=raw["group_id"],
            domain=domain, length_band="short", component_source="software_fixture",
            source_type=raw["source_type"], prompt_tokens=len(raw["prompt_ids"]), reference_tokens=len(raw["answer_ids"]),
            record_sha256=canonical_hash(raw), prompt_sha256=canonical_hash(raw["prompt_ids"]),
            model_template_sha256=template, scoring_scope=dict(math_scalar_reference_agreement=domain == "math",
                python_syntax=True if domain == "code" else None, independently_verified_math_gold=False, trusted_code_unit_tests=False,
                instruction_rubric=False)))
        prompts.append(dict(case_id=key, prompt_ids=raw["prompt_ids"]))
        refs.append(dict(case_id=key, answer_ids=raw["answer_ids"], prompt_text=raw["provenance"]["prompt_text"],
            reference_text=text, extracted_scalar_reference=number(text) if domain == "math" else None,
            reference_python_syntax=python_blocks(text) is not None,
            provenance=raw["provenance"], scoring_only=True, never_pass_to_generator_forward=True))
    artifacts = {}
    for name, value in (("cases", cases), ("prompts", prompts), ("references", refs),
                        ("inspection_ledger", [dict(case_id=c["case_id"], eligible=True) for c in cases])):
        path = folder / (name + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in value))
        artifacts[name] = dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))
    policy_path = folder / "selection_policy.json"
    write_json(policy_path, dict(schema="software_fixture_selection_only"))
    artifacts["selection_policy"] = dict(path=str(policy_path), bytes=policy_path.stat().st_size, sha256=digest(policy_path))
    manifest = folder / "panel.json"
    write_json(manifest, dict(schema="block8_expanded_development_panel_v1", cases=3,
        locked_test_used=False, model_outputs_consulted=False, references_are_independent_verified_gold=False,
        artifacts=artifacts, source_dataset=reference(dataset), counts=dict(domain=dict(math=1, code=1, instruction=1)),
        coverage=dict(math_scalar_reference_agreement_eligible=1, python_syntax_eligible=1)))
    policy = panel.PanelPolicy(cases_per_domain=1, max_new_tokens=16, bootstrap_resamples=32)
    write_json(folder / "fixture_policy.json", asdict(policy))
    return dict(folder=folder, panel=manifest, models=models, settings=folder / "settings.json", policy=policy,
                output=tmp_path / "evaluation", model=model, export=exported, cases=cases, refs=refs, fixture=f)


def plan_inputs(f):
    return panel.make_plan(f["panel"], f["models"], f["settings"], f["output"], f["policy"])


def reseal_artifact(f, name, values):
    manifest = read(f["panel"])
    path = Path(manifest["artifacts"][name]["path"])
    path.write_text("".join(json.dumps(row) + "\n" for row in values))
    manifest["artifacts"][name].update(bytes=path.stat().st_size, sha256=digest(path))
    write_json(f["panel"], manifest)


def test_cli_default_plan_never_loads_or_executes_models(panel_inputs, monkeypatch, capsys):
    import ncm_lab.block8.pilot as pilot
    import ncm_lab.block8.model as model_module
    f = panel_inputs

    def prohibited(*args, **kwargs):
        raise AssertionError("plan must not start model work")

    monkeypatch.setattr(pilot, "warm_model", prohibited)
    monkeypatch.setattr(model_module, "generate", prohibited)
    args = ["--panel", str(f["panel"]), "--models", str(f["models"]), "--settings", str(f["settings"]),
            "--output", str(f["output"]), "--fixture-policy", str(f["folder"] / "fixture_policy.json")]
    assert panel.main(args) == 0
    assert '"model_work_started": false' in capsys.readouterr().out
    assert not (f["output"] / "attempts").exists()
    assert panel.main(["--output", str(f["output"])]) == 0
    assert panel.main(["--output", str(f["output"]), "--worker", "original20k"]) == 2


def test_pending_export_and_tokenizer_mismatch_have_no_fallback(panel_inputs):
    f = panel_inputs
    models = read(f["models"])
    models["models"]["onpolicy500"] = None
    write_json(f["models"], models)
    with pytest.raises(ValueError, match="pending/fallback"):
        plan_inputs(f)
    assert not (f["output"] / "plan.json").exists()
    altered = read(f["export"]["manifest"])
    altered["tokenizer_files"]["unexpected.json"] = "a" * 64
    altered_path = Path(f["export"]["manifest"]).parent / "altered.json"
    write_json(altered_path, altered)
    models["models"]["onpolicy500"] = reference(altered_path)
    write_json(f["models"], models)
    with pytest.raises(ValueError, match="share tokenizer"):
        plan_inputs(f)


def test_panel_tamper_actual_lengths_eos_and_prompt_boundary(panel_inputs):
    f = panel_inputs
    manifest = read(f["panel"])
    prompts = Path(manifest["artifacts"]["prompts"]["path"])
    original = prompts.read_bytes()
    prompts.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="linked panel artifact"):
        plan_inputs(f)
    prompts.write_bytes(original)
    refs = deepcopy(f["refs"])
    refs[0]["answer_ids"][-1] = 7
    reseal_artifact(f, "references", refs)
    with pytest.raises(ValueError, match="lengths/EOS"):
        plan_inputs(f)
    reseal_artifact(f, "references", f["refs"])
    prompt_rows = [json.loads(line) for line in original.splitlines()]
    prompt_rows[0]["answer_ids"] = f["refs"][0]["answer_ids"]
    reseal_artifact(f, "prompts", prompt_rows)
    with pytest.raises(ValueError, match="prompt-only"):
        plan_inputs(f)


def test_actual_32_updates_slot_alignment_true_eos_and_frozen_inference(panel_inputs, monkeypatch):
    import ncm_lab.block8.pilot as pilot
    f = panel_inputs
    plan_inputs(f)
    model = f["model"]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    captured = []
    original_forward = model.forward

    def prompt_only(ids, mask, **kwargs):
        assert not kwargs
        captured.append((ids.shape[1], ids.detach().tolist()))
        return original_forward(ids, mask)

    monkeypatch.setattr(model, "forward", prompt_only)
    monkeypatch.setattr(pilot, "warm_model", lambda *a, **kw: (model, __import__("ncm_lab.inference.export", fromlist=["fixture_tokenizer"]).fixture_tokenizer()))

    def eos_second(module, args, output):
        logits = torch.full_like(output, -100)
        logits[..., 8] = 0
        logits[:, 1, 2] = 100
        return logits

    hook = model.backbone.lm_head.register_forward_hook(eos_second)
    try:
        assert panel.execute_job(f["output"], "original20k") == 0
    finally:
        hook.remove()
    saved = read(f["output"] / "results-original20k.json")["result"]
    rows = [read(ref["manifest"])["row"] for ref in saved["raw_cases"]]
    for row, case in zip(rows, f["cases"], strict=True):
        assert row["token_ids"] == [8, 2] and row["stop_reason"] == "eos"
        assert row["generation"]["backbone_calls"] == 3
        assert row["generation_physical_refinements"] == 32
        assert row["generation"]["attended_context_positions"] == 3 * case["prompt_tokens"] + 10
        assert row["reference_probes"]["mean_conversation_ce"] == pytest.approx(
            sum(v["mean_ce"] for v in row["reference_probes"]["views"]) / len(row["reference_probes"]["views"]))
        for view in row["reference_probes"]["views"]:
            assert len(view["backbone_answer_positions"]) == 36
            assert view["backbone_answer_positions"][-1] == 8
            assert view["valid_positions"] == len(view["reference_ids"]) == sum(view["valid_mask"])
            assert view["context_tokens"] == case["prompt_tokens"] + view["offset"]
    terminal = rows[1]["reference_probes"]["views"][-1]
    assert terminal["offset"] == 8 and terminal["reference_ids"] == [2]
    assert terminal["valid_mask"] == [True] + [False] * 7
    assert captured and all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())


def test_interruption_resumes_committed_cases_and_rejects_tampering(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)
    original = panel.PanelRun.save
    failed = []

    def interrupt(run, path, value, replace=False):
        if "cases" in Path(path).parts and Path(path).stem == f["cases"][1]["case_id"] and not failed:
            failed.append(True)
            raise RuntimeError("injected interruption before atomic case publication")
        return original(run, path, value, replace)

    monkeypatch.setattr(panel.PanelRun, "save", interrupt)
    assert panel.execute_job(f["output"], "original20k") == 2
    first = f["output"] / "cases" / "original20k" / (f["cases"][0]["case_id"] + ".json")
    identity = digest(first)
    monkeypatch.setattr(panel.PanelRun, "save", original)
    assert panel.execute_job(f["output"], "original20k") == 0
    assert digest(first) == identity
    assert len(list((f["output"] / "attempts" / "original20k").glob("*/receipt.json"))) == 2
    assert panel.execute_job(f["output"], "original20k") == 0
    record = read(first)
    record["row"]["text"] += "corrupt"
    write_json(first, record)
    with pytest.raises(ValueError, match="changed"):
        panel.execute_job(f["output"], "original20k")


def test_three_models_then_single_paired_analysis_and_snapshot_tamper(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)
    assert panel.execute_job(f["output"], "compare") == 2
    for model in MODELS:
        assert panel.execute_job(f["output"], model) == 0
    assert panel.execute_job(f["output"], "compare") == 0
    result = read(f["output"] / "results-compare.json")["result"]
    assert result["conversations"] == 3 and result["shared_resamples"]
    assert result["resamples"] == 32 and result["automatic_winner"] is None
    assert result["summaries"]["original20k"]["math"]["reference_agreement"]["n"] == 1
    assert result["summaries"]["original20k"]["code"]["python_syntax"]["n"] == 1
    original_results = {name: digest(f["output"] / f"results-{name}.json") for name in (*MODELS, "compare")}
    assert panel.supervise(f["output"])["status"] == "completed"
    assert all(digest(f["output"] / f"results-{name}.json") == sha for name, sha in original_results.items())
    _, plan, _ = panel.load_plan(f["output"])
    executor = read(panel.checked(plan["initial_executor"]))
    source = Path(executor["source_root"]) / "ncm_lab/block8/panel_statistics.py"
    source.write_text(source.read_text() + "\n# corrupt snapshot\n")
    monkeypatch.setattr(panel.subprocess, "Popen", lambda *a, **kw: pytest.fail("tampered executor must not launch"))
    with pytest.raises(ValueError, match="executor changed"):
        panel.supervise(f["output"])


def test_finite_failed_run_work_and_write_caps_survive_retries(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)
    original = panel.phase_budget
    monkeypatch.setattr(panel, "phase_budget", lambda plan, model=False: replace(original(plan, model), max_steps=1))
    assert panel.execute_job(f["output"], "original20k") == 2
    assert panel.execute_job(f["output"], "original20k") == 2
    with pytest.raises(BudgetStop, match="retry"):
        panel.execute_job(f["output"], "original20k")
    receipts = [read(p) for p in (f["output"] / "attempts" / "original20k").glob("*/receipt.json")]
    assert all(r["status"] == "budget_stopped" and r["charged_work"][0]["steps"] == 1 for r in receipts)
    writer = panel.KernelWrites(dict(ledger=str(f["folder"] / "tiny-writes.json"), max_run_bytes=10, max_phase_bytes=15), "one")
    panel.logical_write(writer, 8)
    with pytest.raises(BudgetStop):
        panel.logical_write(writer, 3)
    other = panel.KernelWrites(writer.settings, "two")
    with pytest.raises(BudgetStop):
        panel.logical_write(other, 8)


def test_inactivity_guard_stops_only_its_owned_fixture_process(panel_inputs, monkeypatch):
    f = panel_inputs
    f["policy"] = replace(f["policy"], max_stall_seconds=1)
    plan_inputs(f)
    popen = subprocess.Popen
    children = []

    def stalled_fixture(*args, **kwargs):
        # Trusted fixed software-test process; no model-generated program is executed.
        child = popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(panel.subprocess, "Popen", stalled_fixture)
    with pytest.raises(BudgetStop, match="inactivity"):
        panel.supervise(f["output"])
    assert len(children) == 1 and children[0].poll() is not None
    assert read(f["output"] / "status.json")["status"] == "budget_stopped"


def test_kernel_lock_waits_without_removing_lock_file(tmp_path):
    acquired = threading.Event()
    path = tmp_path / "writer.lock"

    def waiter():
        with panel.kernel_lock(path):
            acquired.set()

    with panel.kernel_lock(path):
        thread = threading.Thread(target=waiter)
        thread.start()
        assert not acquired.wait(0.05)
        assert path.exists()
    thread.join(timeout=2)
    assert acquired.is_set() and path.exists()


def test_storage_and_model_aggregate_caps_reject_before_publication(panel_inputs):
    f = panel_inputs
    plan_inputs(f)
    _, plan, _ = panel.load_plan(f["output"])
    plan = deepcopy(plan)
    plan["limits"]["per_attempt_storage"] = 200000
    run = panel.PanelRun(f["output"], "original20k", plan)
    run.start()
    destination = f["output"] / "cases" / "original20k" / "too-big.json"
    try:
        with pytest.raises(BudgetStop, match="storage"):
            run.save(destination, dict(text="x" * 200000))
        assert not destination.exists()
    finally:
        for meter in run.meters:
            meter.close()
    budget = replace(panel.phase_budget(plan, True), max_steps=1, max_phase_steps=1)
    first = panel.KernelMeter(budget, f["folder"] / "first", f["folder"] / "bounded phase")
    first.charge(steps=1)
    first.close()
    second = panel.KernelMeter(budget, f["folder"] / "second", f["folder"] / "bounded phase")
    try:
        with pytest.raises(BudgetStop, match="steps"):
            second.charge(steps=1)
    finally:
        second.close()


def test_startup_config_budget_failure_closes_meters_and_preserves_reservations(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)
    original_writers, original_save = panel.writers, panel.PanelRun.save

    def receipt_only_model_writer(root, name, plan, attempt):
        result = original_writers(root, name, plan, attempt)
        settings = dict(result[1].settings, max_run_bytes=panel.RECEIPT_BYTES)
        result[1] = panel.KernelWrites(settings, attempt)
        return result

    def reserve_fixture_work_before_startup_config(run, path, value, replace=False):
        if Path(path).name == "resolved_config.json":
            # Fault injection reserves finite fixture work, then the genuine nested write admission fails.
            run.charge(steps=1, source=3, answer=1, canvas=8)
        return original_save(run, path, value, replace)

    monkeypatch.setattr(panel, "writers", receipt_only_model_writer)
    monkeypatch.setattr(panel.PanelRun, "save", reserve_fixture_work_before_startup_config)
    assert panel.execute_job(f["output"], "original20k") == 2
    assert panel.execute_job(f["output"], "original20k") == 2
    attempts = list((f["output"] / "attempts" / "original20k").iterdir())
    assert len(attempts) == 2
    for attempt in attempts:
        receipt_path = attempt / "receipt.json"
        receipt = read(receipt_path)
        assert receipt_path.stat().st_size <= panel.RECEIPT_BYTES
        assert receipt["status"] == "budget_stopped" and receipt["receipt_reserved"]
        assert receipt["charged_work"][0] == dict(steps=1, source_tokens=3, answer_positions=1, canvas_positions=8)
        assert not receipt["cleanup_errors"]
        assert not (attempt / "resolved_config.json").exists()
    for folder in ("all", "original20k"):
        work = read(next((f["output"] / "ledgers" / folder).glob("*.json")))
        assert work["charges"]["steps"] == 2
        assert len(work["wall_attempts"]) == 2
        assert all(row["status"] == "closed" for row in work["wall_attempts"].values())
    global_writes = read(f["output"] / "ledgers" / "all-writes.json")
    model_writes = read(f["output"] / "ledgers" / "original20k-writes.json")
    assert global_writes["written_bytes"] == model_writes["written_bytes"] == 2 * panel.RECEIPT_BYTES
    assert len(global_writes["reservations"]) == 2
    assert all(row["bytes"] > 0 for row in global_writes["reservations"].values())
    with pytest.raises(BudgetStop, match="retry"):
        panel.execute_job(f["output"], "original20k")
    assert len(list((f["output"] / "attempts" / "original20k").iterdir())) == 2


def test_failed_initial_receipt_reservation_never_bypasses_cap(panel_inputs, monkeypatch, capsys):
    f = panel_inputs
    plan_inputs(f)
    original = panel.writers

    def insufficient_model_admission(root, name, plan, attempt):
        result = original(root, name, plan, attempt)
        result[1] = panel.KernelWrites(dict(result[1].settings, max_run_bytes=panel.RECEIPT_BYTES - 1), attempt)
        return result

    monkeypatch.setattr(panel, "writers", insufficient_model_admission)
    assert panel.execute_job(f["output"], "original20k") == 2
    attempt = next((f["output"] / "attempts" / "original20k").iterdir())
    assert not (attempt / "receipt.json").exists()
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["event"] == "terminal_receipt_unavailable" and report["receipt_reserved"] is False
    assert "caps were not bypassed" in report["reason"]
    assert read(f["output"] / "ledgers" / "all-writes.json")["written_bytes"] == panel.RECEIPT_BYTES
    for folder in ("all", "original20k"):
        work = read(next((f["output"] / "ledgers" / folder).glob("*.json")))
        assert all(row["status"] == "closed" for row in work["wall_attempts"].values())
    assert len(list((f["output"] / "attempts" / "original20k").iterdir())) == 1


def test_partial_meter_acquisition_is_closed_without_an_uncharged_receipt(panel_inputs, monkeypatch, capsys):
    f = panel_inputs
    plan_inputs(f)
    original = panel.KernelMeter

    def fail_second_meter(budget, path, ledgers):
        if Path(ledgers).name == "original20k":
            raise OSError("injected second meter acquisition failure")
        return original(budget, path, ledgers)

    monkeypatch.setattr(panel, "KernelMeter", fail_second_meter)
    assert panel.execute_job(f["output"], "original20k") == 2
    work = read(next((f["output"] / "ledgers" / "all").glob("*.json")))
    assert all(row["status"] == "closed" for row in work["wall_attempts"].values())
    assert not list((f["output"] / "attempts" / "original20k").glob("*/receipt.json"))
    assert "terminal_receipt_unavailable" in capsys.readouterr().out


def test_cleanup_error_does_not_skip_other_meters_or_reserved_receipt(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)
    original = panel.KernelMeter.close
    closed = []

    def close_with_error(meter):
        original(meter)
        closed.append(meter)
        if len(closed) == 1:
            raise OSError("injected cleanup error after ledger settlement")

    def fail_config(*args, **kwargs):
        raise BudgetStop("injected startup config budget failure")

    monkeypatch.setattr(panel.KernelMeter, "close", close_with_error)
    monkeypatch.setattr(panel.PanelRun, "save", fail_config)
    assert panel.execute_job(f["output"], "original20k") == 2
    assert len(closed) == 2 and all(m.closed for m in closed)
    receipt = read(next((f["output"] / "attempts" / "original20k").glob("*/receipt.json")))
    assert receipt["status"] == "failed" and receipt["receipt_reserved"]
    assert receipt["cleanup_errors"][0]["meter"] == 0
    assert "injected cleanup error" in receipt["cleanup_errors"][0]["error"]


def test_oversized_startup_error_uses_bounded_reserved_summary(panel_inputs, monkeypatch):
    f = panel_inputs
    plan_inputs(f)

    def fail_config(*args, **kwargs):
        raise BudgetStop("oversized fixture error " + "\u2603" * 100000)

    monkeypatch.setattr(panel.PanelRun, "save", fail_config)
    assert panel.execute_job(f["output"], "original20k") == 2
    receipt_path = next((f["output"] / "attempts" / "original20k").glob("*/receipt.json"))
    receipt = read(receipt_path)
    assert receipt["receipt_reserved"] and receipt["receipt_compacted"]
    assert receipt["status"] == "budget_stopped" and receipt_path.stat().st_size <= panel.RECEIPT_BYTES
    assert read(f["output"] / "ledgers" / "all-writes.json")["written_bytes"] == panel.RECEIPT_BYTES


def test_paired_statistics_hand_tables_shared_draws_and_zero_event_bounds():
    assert mcnemar(3, 0) == 0.25 and mcnemar(0, 0) == 1
    assert holm(dict(a=0.01, b=0.03)) == dict(a=0.02, b=0.03)
    assert wilson(0, 8)[1] > 0.3
    cases = [dict(case_id=str(i), group_id=str(i), domain=("math", "code", "instruction")[i // 2], length_band="short") for i in range(6)]
    flags = dict(original20k=[0, 0, 1, 1, 0, 0], offline500=[1, 1, 1, 0, 1, 0], onpolicy500=[1] * 6)
    outputs = {}
    for model in MODELS:
        outputs[model] = {str(i): dict(longest_identical_run=32 if flag else 0, stop_reason="eos", text="x",
            token_ids=[1] * (32 if flag else 1), adjacent_duplicate_pairs=31 if flag else 0, dominant_token_fraction=1.0,
            reference_agreement=bool(i % 2) if cases[i]["domain"] == "math" else None,
            python_syntax=True if cases[i]["domain"] == "code" else None,
            reference_probes=dict(mean_conversation_ce=float(i) + (0.1 if model == "offline500" else 0))) for i, flag in enumerate(flags[model])}
    result = analyze(cases, outputs, 64)
    offline = result["paired_contrasts"]["offline500-minus-original20k"]
    assert offline["run32"]["table"] == dict(both_runs=1, new_runs=3, removed_runs=1, neither_run=1)
    assert offline["run32"]["difference"] == pytest.approx(2 / 6)
    assert offline["run32"]["nominal_exact_mcnemar_p"] == 0.625
    assert offline["run32"]["stratum_tables"]["math/short"] == dict(n=2, both_runs=0, new_runs=2, removed_runs=0, neither_run=0)
    assert sum(t["n"] for t in offline["run32"]["stratum_tables"].values()) == 6
    onpolicy = result["paired_contrasts"]["onpolicy500-minus-original20k"]["run32"]
    assert onpolicy["holm_p_two_primary_contrasts"] == 0.25
    assert offline["reference_ce"]["interval"] == pytest.approx([0.1, 0.1])
    for metric in ("eos", "capped", "empty", "reference_agreement", "python_syntax"):
        assert offline[metric]["interval"][0] < 0 < offline[metric]["interval"][1]
    assert offline["reference_agreement"]["n"] == offline["python_syntax"]["n"] == 2
    assert analyze(cases, outputs, 64) == result
    identical = {model: outputs["original20k"] for model in MODELS}
    bound = analyze(cases, identical, 64)["paired_contrasts"]["offline500-minus-original20k"]["run32"]
    assert bound["interval"][0] < 0 < bound["interval"][1]
    with pytest.raises(ValueError, match="finite"):
        analyze(cases, outputs, 10001)
