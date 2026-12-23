"""Deferred actual tiny-Qwen adapter gate; software evidence, not model quality."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Run explicitly when the active8B GPU workflow is idle")


def test_actual_qwen_verified_state_loss_preserves_forward_and_control_gradients(block8_fixture):
    from types import SimpleNamespace
    from collections import Counter
    import torch

    from ncm_lab.block8.config import Training
    from ncm_lab.block8.goal_state_loss import readout_basis
    from ncm_lab.block8.goal_state_targets import field
    from ncm_lab.block8.goal_state_training import state_criterion
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.block8.model import load_model
    from ncm_lab.block8.opd_training import physical_updates
    from ncm_lab.block8.training import example_loss

    settings = dict(block8_fixture["settings"], architecture=dict(block8_fixture["settings"]["architecture"], latent_width=384))
    model = load_model(settings)
    policy = Training()
    prompt, answer = [1, 4, 7], [8, 9, 2]
    fine = torch.zeros(1, 8, 384)
    scales = {str(level): [1.] * 384 for level in range(1, 32, 2)}
    draw = dict(id="fixture", record_sha256="fixture-row", start=0, length=3, pool="copy")
    target = dict(draw=draw, answer_ids=answer, eligible=1,
                  early=[dict(slot=0, fields=[field("alternatives", 1)])],
                  middle=[dict(slot=0, fields=[field("candidates", [True, True] + [False] * 7)])],
                  late=[dict(slot=1, fields=[field("digit", 1)])])
    context = SimpleNamespace(model=model, options=policy, relation_basis=readout_basis(),
        relation_targets={"fixture:fixture-row:0": target}, relation_coefficient=0., goal_diagnostics=[],
        records={"fixture": dict(id="fixture", family="sudoku", group_id="fixture-root")})
    run = SimpleNamespace(reserve=lambda key, count: None)
    inputs = []
    hook = model.register_forward_pre_hook(lambda module, args: inputs.append(args[0].tolist()))
    baseline, _, counts = example_loss(model, prompt, answer, fine, scales, policy)
    baseline.backward()
    expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    with state_criterion(run, context, draw, answer) as criterion, physical_updates(model) as observed:
        loss, components, actual_counts = example_loss(model, prompt, answer, fine, scales, policy, native_criterion=criterion)
    loss.backward()
    assert len(observed) == 32 and counts == actual_counts and len(counts) == 16
    assert torch.equal(loss, baseline) and components["state_loss"].isfinite()
    assert all(torch.equal(parameter.grad, expected[name]) for name, parameter in model.named_parameters())
    assert inputs == [[prompt], [prompt]]
    hook.remove()
    model.zero_grad(set_to_none=True)
    selected = select_parameters(model, "joint_copy")
    context.relation_coefficient = .05
    with state_criterion(run, context, draw, answer) as criterion:
        extra, _, _ = example_loss(model, prompt, answer, fine, scales, policy, native_criterion=criterion)
    extra.backward()
    assert Counter(name.startswith("backbone.") for name in selected) == {True: 72, False: 179}
    assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in selected.values())
    assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
    assert not fine.requires_grad and fine.grad is None and not context.relation_basis.requires_grad


def test_actual_qwen_export_original_native_and_causal_adapter_tensors(block8_fixture, tmp_path):
    import torch

    from ncm_lab.block8.curriculum_training import model_fingerprint
    from ncm_lab.block8.structured_eval.profiles import RealBackend
    from ncm_lab.block8.structured_eval.runtime import canonical, checked, reference, write
    from ncm_lab.block8.structured_eval.serialization_execution import gold_prefix
    from ncm_lab.block8.training import load_export
    from ncm_lab.block8.workflow import run_workflow
    from ncm_lab.runtime.io import read

    fixture = block8_fixture
    completed = run_workflow(fixture["settings"], execute=True, experiment_dir=tmp_path / "base",
                             data_manifest=fixture["data"], evaluation_manifest=fixture["evaluation"])
    assert completed["status"] == "completed"
    state = read(completed["experiment"])
    settings = checked(state["settings"])
    model, tokenizer, exported = load_export(completed["selected"]["manifest"], "cpu")
    fingerprint = model_fingerprint(model)
    del model
    plan = dict(fixture=True, max_context_tokens=64,
                tokenizer=dict(eos_ids=[2], template_sha256=canonical(tokenizer.chat_template),
                               vocab_sha256=canonical(tokenizer.get_vocab())))

    class Work:
        def __init__(self):
            self.used = {}

        def charge(self, **amounts):
            for key, amount in amounts.items():
                self.used[key] = self.used.get(key, 0)+amount
            assert self.used.get("model_calls", 0) <= 32

        def check(self):
            pass

        def durable(self):
            pass

    for kind, mode in (("adapted", "native"), ("adapted", "causal"), ("original", "causal")):
        profile = dict(id=kind+"-"+mode, kind=kind, mode=mode, settings=state["settings"],
                       export=completed["selected"], architecture=exported["metadata"]["architecture"],
                       model_spec=settings["model"])
        if kind == "adapted":
            profile["fingerprint"] = fingerprint
        work = Work()
        backend = RealBackend(profile, plan, work, tensor_fixture=True)
        inner = backend.model.backbone if hasattr(backend.model, "backbone") else backend.model

        def head(_module, _args, output):
            logits = torch.full_like(output, -100)
            logits[..., 8] = 10
            logits[:, 5 if mode == "native" else 0, 2] = 100
            return logits

        hook = inner.lm_head.register_forward_hook(head)
        try:
            generated = backend.generate([1, 4], 16)
            assert generated["token_ids"] == ([8]*5+[2] if mode == "native" else [2])
            assert generated["backbone_calls"] == 1 and generated["cache_used"] is False
            assert generated["hierarchy_updates"] == (32 if mode == "native" else 0)
            assert generated["actual_first_layer_query_positions"] > 0
            assert work.used["model_calls"] == (2 if mode == "native" else 16)
            assert all(p.grad is None and not p.requires_grad for p in backend.model.parameters())
            if mode == "native":
                prefixes = []
                trace = backend.model.register_forward_pre_hook(lambda _model, args: prefixes.append(args[0].tolist()[0]))
                try:
                    measured = gold_prefix(backend, dict(prompt_ids=[1, 4], answer_ids=[8]*8+[2]), 16, 64)
                finally:
                    trace.remove()
                assert prefixes == [[1, 4], [1, 4]+[8]*8]
                assert measured["work"]["backbone_calls"] == 2
                assert measured["work"]["hierarchy_updates"] == 64
                assert [view["valid_positions"] for view in measured["views"]] == [8, 1]
        finally:
            hook.remove()
            backend.close()
    with pytest.raises(ValueError, match="real plan"):
        RealBackend(profile, dict(plan, fixture=False), Work(), tensor_fixture=True)

    # The actual sharded loader, not a fake response provider, must refuse a
    # corrupted owned export before another model can be admitted.
    weights = checked(exported["weights"])
    first = next(iter(weights["files"]))
    shard = Path(exported["weights"]["manifest"]).parent / first
    shard.write_bytes(b"corrupt software tensor fixture")
    profile.update(kind="adapted", mode="native", fingerprint=fingerprint)
    with pytest.raises((ValueError, RuntimeError)):
        RealBackend(profile, plan, Work(), tensor_fixture=True)
    # Keep the fixture's source artifact clearly marked; this is not a real
    # checkpoint or a replacement for the actual8B integration observations.
    write(tmp_path / "tensor-fixture-scope.json", dict(fixture=True, source=reference(state["settings"]["manifest"])))


def test_matched_copy_paths_populate_only_registered_optimizer_states(block8_fixture):
    import torch

    from ncm_lab.block8.config import Training
    from ncm_lab.block8.interface_supervision import ARMS, causal_copy_loss, select_parameters
    from ncm_lab.block8.model import load_model
    from ncm_lab.block8.opd_training import physical_updates
    from ncm_lab.block8.training import example_loss
    from ncm_lab.training.optimizer import TiledAdamW

    model = load_model(block8_fixture["settings"])
    model.train()
    context, answer = [1, 4, 7], [8, 9, 2]
    matched_backbone = None
    for arm in ARMS:
        selected = select_parameters(model, arm)
        backbone = {name for name in selected if name.startswith("backbone.")}
        assert len(backbone) == 72
        if arm == "causal_copy":
            matched_backbone = backbone
            loss = causal_copy_loss(model, context, answer, 8)
            ids = torch.tensor([context + answer[:-1]])
            expected = model.backbone(ids, use_cache=False).logits[:, len(context)-1:]
            torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(expected[0], torch.tensor(answer)))
        else:
            assert backbone == matched_backbone and "gates" in selected
            width = model.architecture.latent_width
            targets = torch.zeros((1, 8, width))
            scales = {str(level): [1.0]*width for level in range(1, 32, 2)}
            with physical_updates(model) as observed:
                loss, _, valid = example_loss(model, context, answer, targets, scales, Training())
            assert len(observed) == 32 and len(valid) == 16
        loss.backward()
        assert all(parameter.grad is not None for parameter in selected.values())
        assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
        optimizer = TiledAdamW(selected.items(), lr=1e-3)
        optimizer.step()
        assert optimizer.state.keys() == selected.keys()
        assert all(state["exp_avg"].dtype == torch.float32 for state in optimizer.state.values())


def test_constraint_criteria_preserve_the_native_prompt_and_frozen_targets(block8_fixture):
    from functools import partial

    import torch

    from ncm_lab.block8.config import Training
    from ncm_lab.block8.constraint_loss import MODES, criterion
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.block8.model import load_model
    from ncm_lab.block8.opd_training import physical_updates
    from ncm_lab.block8.training import example_loss

    model = load_model(block8_fixture["settings"]).train()
    chosen = select_parameters(model, "joint_copy")
    context, answer = [1, 4, 7], [8, 9, 2]
    width = model.architecture.latent_width
    targets = torch.zeros((1, 8, width), requires_grad=True)
    scales = {str(level): [1.0]*width for level in range(1, 32, 2)}
    support = dict(slots=[0, 1], tuples=[[8, 9], [9, 8]], domains=[[8, 9], [8, 9]])
    captured = []
    probe = model.register_forward_pre_hook(lambda _model, args: captured.append(args[0].tolist()))
    try:
        objectives = []
        for mode in MODES:
            model.zero_grad(set_to_none=True)
            native = partial(criterion, support=support, family="maze", mode=mode)
            with physical_updates(model) as observed:
                loss, scores, valid = example_loss(model, context, answer, targets, scales, Training(),
                                                    native_criterion=native)
            loss.backward()
            objectives.append(loss.detach())
            assert len(observed) == 32 and len(valid) == 16
            assert scores["maze_reference_ce"] >= scores["maze_joint_nll"] >= scores["maze_projection_nll"]
            assert targets.grad is None
            assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in chosen.values())
            assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
        assert objectives[1] > objectives[0]
        assert captured == [[context], [context]]
    finally:
        probe.remove()


def test_teacher_alignment_checks_future_tokens_at_fixed_shape(block8_fixture):
    import torch

    from ncm_lab.block8.curriculum_training import audit_target_alignment
    from ncm_lab.codec.model import ContinuousCodec
    from ncm_lab.config.architecture import Architecture
    from ncm_lab.teacher.model import load_original, prediction_states

    settings = block8_fixture["settings"]
    teacher = load_original(settings["model"], frozen=True)
    codec = ContinuousCodec(teacher.config.hidden_size, Architecture(**settings["architecture"]))
    codec.requires_grad_(False).eval()
    prompt, answer = [1, 4, 7], [8, 8, 9, 8, 2]
    full_length = len(prompt) + len(answer) - 1

    class Work:
        def charge(self, *, source, answer, steps):
            assert 0 < source <= full_length and 0 < answer <= 5 and steps == 1

    def code():
        with torch.inference_mode():
            return codec.fine_codes(prediction_states(teacher, prompt, answer).float())

    def simulate_shape_rounding(_model, _args, kwargs, output):
        if kwargs["input_ids"].shape[1] < full_length:
            output.last_hidden_state = output.last_hidden_state + .5

    tap = teacher.model.register_forward_hook(simulate_shape_rounding, with_kwargs=True)
    try:
        measured = audit_target_alignment(Work(), teacher, codec, prompt, answer, code())
    finally:
        tap.remove()
    assert measured["cache_exact"]
    samples = measured["sample_positions"]
    assert [row["position"] for row in samples] == [2, 4, 6]
    assert [row["future_suffix_perturbed"] for row in samples] == [True, True, False]
    assert samples[1]["short_prefix_max_abs_error"] > .03

    def simulate_suffix_leak(_model, _args, kwargs, output):
        last = kwargs["input_ids"][:, -1:, None]
        output.last_hidden_state = output.last_hidden_state + last

    tap = teacher.model.register_forward_hook(simulate_suffix_leak, with_kwargs=True)
    try:
        with pytest.raises(ValueError, match="future tokens changed"):
            audit_target_alignment(Work(), teacher, codec, prompt, answer, code())
    finally:
        tap.remove()
