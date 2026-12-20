"""Small deterministic copy-schedule tests with no model or download."""

from collections import Counter
import random
from types import SimpleNamespace

import pytest

from ncm_lab.block8 import interface_evaluation, interface_training
from ncm_lab.block8.config import Training
from ncm_lab.block8.interface_data import SUITES, all_views, copy_schedule, measure_schedule, rehearsal_schedule
from ncm_lab.block8.structured_eval.runtime import reference, write
from ncm_lab.runtime.io import canonical_hash


def test_schedule_contains_every_aligned_structured_view():
    rows = [dict(id=suite, family=suite, prompt_ids=[1, 3], answer_ids=[5]*8+[2]) for suite in SUITES]
    baseline = all_views(rows)
    result = copy_schedule(rows, 16, random.Random(7))
    assert len(result) == 16
    assert {(draw["id"], draw["start"], draw["length"]) for draw in result} == {
        (draw["id"], draw["start"], draw["length"]) for draw in baseline
    }
    assert Counter(draw["id"] for draw in result) == dict.fromkeys(SUITES, 4)
    audit = measure_schedule(rows, [result[:8], result[8:]], [2])
    assert audit["views"] == {"copy": 16}
    assert audit["eos_by_slot"] == {"1": 8}
    assert audit["supervised_positions"] == {"copy": 72}


def test_rehearsal_requires_exact_source_and_excludes_heldout_roots():
    rows = [dict(id=str(i), group_id=f"g{i}", prompt_ids=[1, 4], answer_ids=[9, 2], split=split)
            for i, split in enumerate(("shared", "shared", "long_train", "long_train"))]
    draws = [[dict(id=row["id"], start=0, length=2, record_sha256=canonical_hash(row), pool=pool)
              for row, pool in zip(rows, ("short", "short", "long", "long"), strict=True)]]
    records, selected = rehearsal_schedule(dict(records=rows), draws, {"g0", "g2"}, 2, random.Random(7))
    assert {record["group_id"] for record in records} == {"g1", "g3"}
    assert {draw["pool"] for draw in selected} == {"short", "long"}
    draws[0][1]["record_sha256"] = "changed"
    with pytest.raises(ValueError, match="reference draw changed"):
        rehearsal_schedule(dict(records=rows), draws, {"g0", "g2"}, 2, random.Random(7))


def test_original_qwen_gets_the_unmeasured_heldin_prompts(tmp_path, monkeypatch):
    profile = dict(id="original-causal", kind="original", mode="causal")
    parent = write(tmp_path/"assay.json", {"profiles": [profile]})
    fits = [dict(id=f"query-{i}", root_id=f"root-{i%16}", role="fit",
                 variants={"legacy": {"prompt_ids": [i]}}) for i in range(24)]
    roster = write(tmp_path/"roster.json", {"cases": [{"id": "reused", "role": "solve"}, *fits]})

    def evaluate(_reference, configured, population, _output, _meter):
        assert configured["profiles"] == [profile]
        assert configured["upper_bound"]["cases"] == 24
        assert population["cases"] == fits
        return fits, [row["id"] for row in fits]

    monkeypatch.setattr(interface_evaluation, "run_profiles", evaluate)
    run = SimpleNamespace(root=tmp_path, path=tmp_path, plan_ref=parent)
    result = interface_evaluation.evaluate_heldin_qwen(run, dict(baseline_plan=parent, evaluation_roster=roster))
    assert result["raw_passes"] == 24 and result["arms"] == ["original-causal"]


def test_fitting_retires_superseded_shards_in_its_owned_stage(tmp_path, monkeypatch):
    name = "train_causal_copy"
    path = tmp_path/"attempts"/name/"attempt"
    path.mkdir(parents=True)
    context = SimpleNamespace(
        arm="causal_copy", options=Training(steps=2, warmup_steps=1, checkpoint_interval=1),
        state=dict(step=0, views={"copy": 0}, supervised_positions=0, terminal_anchors=0),
        model=None, settings={}, corpus={"template_sha256": "fixture"},
    )
    plan = dict(draw_audit=dict(views={"copy": 2}, supervised_positions={"copy": 2}, eos_by_slot={}),
                identity="fixture", corpus={"sha256": "fixture"}, inventory={"weights_bytes": 1},
                checkpoint={}, codec={})
    run = SimpleNamespace(root=tmp_path, name=name, path=path, plan=plan, plan_ref={},
        meter=SimpleNamespace(check=lambda: None), reserve=lambda *_: None, charge_logical=lambda _: None,
        event=lambda *_args, **_fields: None,
        save=lambda target, value, replace=False: write(target, value, immutable=not replace))

    def update(_run, ctx, _batch, _targets):
        ctx.state["step"] += 1
        ctx.state["views"]["copy"] += 1
        ctx.state["supervised_positions"] += 1
        return {"step": ctx.state["step"]}

    def save(_run, ctx, _metadata):
        folder = path/"checkpoints"/f"version-{ctx.state['step']}"
        folder.mkdir(parents=True)
        (folder/"shard.pt").write_bytes(b"temporary proof")
        return write(folder/"manifest.json", {"files": {"shard.pt": {}}})

    monkeypatch.setattr(interface_training, "freeze_digest", lambda *_: "stable")
    monkeypatch.setattr(interface_training, "recovery_metadata", lambda *_: {})
    monkeypatch.setattr(interface_training, "update", update)
    monkeypatch.setattr(interface_training, "save_recovery", save)
    monkeypatch.setattr(interface_training, "format_step", lambda *_: "fixture step")
    monkeypatch.setattr(interface_training, "_save_candidate", lambda *_: {})
    monkeypatch.setattr(interface_training, "verify_export", lambda *_: {})
    monkeypatch.setattr(interface_training, "model_fingerprint", lambda *_: "fixture")
    result = interface_training.fit(run, context, [None, None], None, None)
    old = path/"checkpoints"/"version-1"
    latest = path/"checkpoints"/"version-2"
    assert not (old/"shard.pt").exists() and (old/"retired.json").is_file()
    assert (latest/"shard.pt").read_bytes() == b"temporary proof"
    assert result["recovery"] == reference(latest/"manifest.json")
