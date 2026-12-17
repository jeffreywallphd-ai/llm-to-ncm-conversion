"""Software-only paired coverage, isolation, fixed selection and exact recovery."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from test_long_gate import (
    inputs as _long_inputs,
    transfer_inputs as _transfer_inputs,
    curriculum_inputs as _curriculum_inputs,
    opd_plan as _opd_plan,
)
from ncm_lab.block8 import coverage_study as study
from ncm_lab.block8 import coverage_training as fitting
from ncm_lab.block8 import coverage_evaluation as evaluation
from ncm_lab.block8 import long8
from ncm_lab.block8.coverage_data import prepare_corpus, paired_draws, audit_draws, validate_corpus
from ncm_lab.inference.export import fixture_tokenizer
from ncm_lab.runtime.io import canonical_hash, digest, read, reference, write_json
from ncm_lab.training.checkpoints import CheckpointReader, INFERENCE

long_inputs = _long_inputs
transfer_inputs = _transfer_inputs
curriculum_inputs = _curriculum_inputs
opd_plan = _opd_plan


def tiny_policy(**changes):
    return study.Policy(**(dict(steps=3, train_per_family=1, dev_per_family=1, confirm_per_family=1,
        evaluation_interval=3, checkpoint_interval=1, generation_cap=8, bootstrap_resamples=32,
        shard_bytes=4096) | changes))


@pytest.fixture
def inputs(long_inputs, tmp_path):
    parent, _, f = long_inputs
    for job in long8.JOBS:
        assert long8.execute_job(parent, job) == 0
    write_json(parent/"status.json", dict(status="completed", scope="software_fixture"))
    output = tmp_path/"coverage"
    study.make_plan(parent, output, tiny_policy())
    return output, f


def run_before(root, name):
    for job in study.JOBS[:study.JOBS.index(name)]:
        assert study.execute_job(root, job) == 0


def variant(inputs, name, source=None):
    root, _ = inputs
    plan = study.load_plan(root)[1]
    output = root.parent/name
    study.make_plan(Path(plan["inputs"]["parent"]["manifest"]).parent, output, tiny_policy(), source)
    return output


def export_state(ref):
    reader = CheckpointReader(read(ref["manifest"])["weights"]["manifest"], expected_kind=INFERENCE)
    return reader.materialize(reader.field("model"))


def assert_tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_tree_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_tree_equal(x, y)
    else:
        assert a == b


def test_disjoint_matched_actual_blocks_and_tamper_guards(inputs):
    root, _ = inputs
    _, plan, policy = study.load_plan(root)
    data = read(plan["corpus"]["manifest"])
    p = study.parent_inputs(Path(plan["inputs"]["parent"]["manifest"]).parent)
    assert set(data["counts"]) == {"shared", "retention", "replay", "expanded", "dev", "confirm"}
    assert len({r["group_id"] for r in data["records"]}) == len(data["records"])
    for left, right in zip(plan["draws"]["replay"], plan["draws"]["expanded"], strict=True):
        assert left[:4] == right[:4]
        assert [d["length"] for d in left] == [d["length"] for d in right]
        assert all(d["length"] in (3, 8) for d in left[4:])
        assert left[4]["start"] == right[4]["start"] == 8  # genuine EOS, three actual labels
        assert all(d["start"] == 0 for d in left[5:]+right[5:])
    damaged = deepcopy(data)
    next(r for r in damaged["records"] if r["split"] == "confirm")["answer"] = "altered authored gold"
    with pytest.raises(ValueError, match="gold"):
        validate_corpus(damaged, p[4], p[5], p[6], policy, True)
    damaged = deepcopy(plan["draws"])
    damaged["expanded"][0][4]["length"] = 8
    with pytest.raises(ValueError, match="draw"):
        audit_draws(data, damaged, policy)
    with pytest.raises(ValueError, match="prior sealed"):
        study.execute_job(root, "confirm_replay")
    with pytest.raises(ValueError, match="both fixed"):
        evaluation.confirmation_guard(root, plan, policy)
    for values in (dict(steps=1001), dict(train_per_family=17), dict(seed=True), dict(generation_cap=127)):
        with pytest.raises(ValueError):
            replace(study.Policy(), **values)
    for field, value in (("reserve_free_bytes", 0), ("retention", {})):
        altered = deepcopy(plan)
        altered[field] = value
        resolved = dict(schema=study.SCHEMA+"_resolved", **{k:v for k,v in altered.items() if k not in ("schema","identity","resolved_config")})
        write_json(root/"resolved_config.json", resolved)
        altered["resolved_config"] = reference(root/"resolved_config.json")
        altered["identity"] = canonical_hash({k:v for k,v in altered.items() if k != "identity"})
        write_json(root/"plan.json", altered)
        with pytest.raises(ValueError, match="reserve/retention"):
            study.load_plan(root)
    write_json(root/"resolved_config.json", dict(
        schema=study.SCHEMA+"_resolved", **{k:v for k,v in plan.items() if k not in ("schema","identity","resolved_config")}))
    write_json(root/"plan.json", plan)


def test_full_size_sampler_visits_every_expanded_label_twice(inputs):
    root, _ = inputs
    parent = Path(study.load_plan(root)[1]["inputs"]["parent"]["manifest"]).parent
    p = study.parent_inputs(parent)
    # Fixture gold remains software only; the real offline-tokenizer audit checks
    # the 37--96-token production strata separately before any real launch.
    data = prepare_corpus(fixture_tokenizer(), 2, p[4], p[5], p[6], study.Policy(), True)
    audit = audit_draws(data, paired_draws(data, study.Policy()), study.Policy())
    assert audit["native_views"] == 8000 and audit["expanded_minimum_position_visits"] >= 2
    assert audit["expanded_unique_positions"] == 128*11


def test_complete_pipeline_fixed_endpoint_hierarchy_frozen_targets_and_confirmation(inputs, monkeypatch):
    root, f = inputs
    _, plan, policy = study.load_plan(root)
    run_before(root, "replay")
    labels = study.result(root, "targets", plan)
    assert labels["teacher_frozen"] and labels["codec_frozen"]
    frozen_hashes = {Path(r["manifest"]):digest(r["manifest"]) for r in (plan["inputs"]["settings"], plan["codec"])}
    original_loss = fitting.example_loss
    original_step = fitting.TiledAdamW.step
    seen, checked = [], []

    def loss(model, context, answer, fine, scales, options):
        assert not fine.requires_grad and fine.shape == (1, 8, f["settings"]["architecture"]["latent_width"])
        original_forward = model.forward

        def prompt_only(ids, mask, **kwargs):
            assert ids.tolist() == [context] and bool(mask.all()) and kwargs == dict(return_aux=True)
            return original_forward(ids, mask, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(model, "forward", prompt_only)
            with fitting.physical_updates(model) as updates:
                value = original_loss(model, context, answer, fine, scales, options)
        assert len(updates) == 32 and len(value[2]) == 16
        seen.append(len(answer))
        return value

    def step(optimizer, gradients):
        assert all(p.grad is not None and bool(p.grad.isfinite().all()) for group in optimizer.groups for p in [optimizer.parameters[n] for n in group["names"]])
        checked.append(True)
        return original_step(optimizer, gradients)

    monkeypatch.setattr(fitting, "example_loss", loss)
    monkeypatch.setattr(fitting.TiledAdamW, "step", step)
    for job in study.JOBS[study.JOBS.index("replay"):]:
        assert study.execute_job(root, job) == 0
    assert len(seen) == policy.steps*8*2 and len(checked) == policy.steps*2
    assert 8 in seen and 3 in seen
    for arm in study.ARMS:
        final = study.result(root, arm, plan)
        assert final["completed_steps"] == policy.steps
        meta = read(final["export"]["manifest"])["metadata"]
        assert meta["selection_loss"] is None and meta["selected_step"] == policy.steps
        assert final["supervised_positions"] == plan["draw_audit"]["supervised_positions"]
        assert final["terminal_anchors"] == plan["draw_audit"]["terminal_anchors"]
        assert read(root/f"recovery-{arm}.json")["retired_after_success"]
        endpoint = read(final["evaluations"][-1]["manifest"])
        assert set(endpoint["summaries"]["dev"]) == {"1","8"}
        assert all(read(r["manifest"])["row"]["physical_hierarchy_updates"] == 32*read(r["manifest"])["row"]["generation"]["blocks"] for r in endpoint["cases"])
    assert all(digest(path) == saved for path, saved in frozen_hashes.items())
    comparison = study.result(root, "compare", plan)
    assert comparison["automatic_winner"] is None and not comparison["primary_expanded_minus_replay_confirmation"]["training_seed_variance_measured"]
    # Completed re-execution is a read-only no-op, including all raw outcomes.
    before = {p:digest(p) for p in (root/"evaluations").rglob("*.json")}
    for job in study.JOBS:
        assert study.execute_job(root, job) == 0
    assert all(digest(p) == h for p,h in before.items())


def test_unsaved_update_replays_full_optimizer_rng_and_preserves_failure(inputs, monkeypatch):
    interrupted, _ = inputs
    run_before(interrupted, "replay")
    event = study.curriculum.Run.event

    def fail(self, name, **fields):
        event(self, name, **fields)
        if self.name == "replay" and name == "optimizer_step" and fields["step"] == 2:
            raise RuntimeError("injected lost unsaved coverage update")

    monkeypatch.setattr(study.curriculum.Run, "event", fail)
    assert study.execute_job(interrupted, "replay") == 2
    saved = read(interrupted/"recovery-replay.json")
    assert saved["step"] == 1
    failed = next((interrupted/"attempts/replay").glob("*/receipt.json"))
    monkeypatch.setattr(study.curriculum.Run, "event", event)
    snapshots = {}
    save = fitting.save_checkpoint

    def capture(path, payload, **kwargs):
        result = save(path, payload, **kwargs)
        reader = CheckpointReader(result["manifest"])
        state = reader.materialize(reader.field("training"))
        if state["step"] == 3:
            snapshots[str(path)] = {field:reader.materialize(reader.field(field)) for field in ("model","optimizer","rng","training")}
        return result

    monkeypatch.setattr(fitting, "save_checkpoint", capture)
    assert study.execute_job(interrupted, "replay") == 0
    clean = variant(inputs, "clean-coverage")
    run_before(clean, "expanded")  # includes the complete clean replay arm
    assert len(snapshots) == 2
    a,b = list(snapshots.values())
    for field in ("model","optimizer","rng"):
        assert_tree_equal(a[field], b[field])
    for field in ("step","scheduler","supervised_positions","terminal_anchors","short_positions","long_positions"):
        assert a["training"][field] == b["training"][field]
    assert read(failed)["status"] == "failed"
    assert list(Path(saved["checkpoint"]["manifest"]).parent.glob("shard-*.pt"))


def test_new_evaluation_labels_never_change_fitted_parameters(inputs):
    first, _ = inputs
    plan = study.load_plan(first)[1]
    altered = read(plan["corpus"]["manifest"])
    for row in altered["records"]:
        if row["split"] in ("dev","confirm"):
            row["prompt_ids"] = [1,5]
            row["answer_ids"] = [20,21,2]
    source = first.parent/"different-evaluation-tokens.json"
    write_json(source, altered)
    second = variant(inputs, "different-evaluation", source)
    for root in (first, second):
        run_before(root, "expanded")
    a = study.result(first, "replay", study.load_plan(first)[1])
    b = study.result(second, "replay", study.load_plan(second)[1])
    assert_tree_equal(export_state(a["export"]), export_state(b["export"]))


def test_paired_uncertainty_is_by_conversation_and_detects_roster_damage():
    rows = [dict(id=str(i), group_id="g"+str(i), family=str(i%8)) for i in range(128)]
    base = {r["id"]:dict(**r, complete_correct=False) for r in rows}
    better = {i:dict(r, complete_correct=int(i)<32) for i,r in base.items()}
    result = evaluation.paired_effect(better, base, rows, tiny_policy(), lambda **_:None)
    assert result["n"] == 128 and result["difference"] == .25 and result["interval"][0] > 0
    zero = evaluation.paired_effect(base, base, rows, tiny_policy(), lambda **_:None)
    assert zero["interval"][0] < 0 < zero["interval"][1]
    base["0"]["group_id"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        evaluation.paired_effect(better, base, rows, tiny_policy(), lambda **_:None)
