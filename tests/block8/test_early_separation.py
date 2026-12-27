"""Actual attention, hierarchy, gradients and semantic identity of the split pair."""

import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ncm_lab.config.architecture import Architecture, BLOCK8_RESOLUTIONS, tiny_architecture
from ncm_lab.embedded.early_separation import EarlySeparation, require_unintervened
from ncm_lab.embedded.geometry import attention_geometry, resize
from ncm_lab.embedded.model import EmbeddedGenerator, from_metadata


@pytest.fixture(autouse=True)
def preserve_rng():
    with torch.random.fork_rng(devices=[]):
        yield


def tiny(mode=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        backbone = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=36,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=256, tie_word_embeddings=False, attention_dropout=0.0,
        ))
        return EmbeddedGenerator(backbone, tiny_architecture(canvas=8, answer_separation=mode)).double()


def test_architecture_preserves_old_serialization_and_binds_new_semantics():
    parent = tiny_architecture(canvas=8)
    assert "answer_separation" not in parent.to_dict()
    assert Architecture(**parent.to_dict()) == parent
    for mode in ("tied_v1", "early_v1"):
        architecture = tiny_architecture(canvas=8, answer_separation=mode)
        assert Architecture(**architecture.to_dict()) == architecture
        assert architecture.to_dict()["answer_separation"] == mode
    for mode in ("unknown", True, {}, "early_v2"):
        with pytest.raises(ValueError):
            tiny_architecture(canvas=8, answer_separation=mode)
    with pytest.raises(ValueError):
        tiny_architecture(canvas=16, answer_separation="early_v1")
    model = tiny()
    state = torch.get_rng_state().clone()
    names = list(model.state_dict())
    model.enable_answer_separation("early_v1")
    assert torch.equal(torch.get_rng_state(), state) and list(model.state_dict()) == names
    with pytest.raises(ValueError):
        Architecture(canvas=8, resolutions=(4,) * 31 + (8,), answer_separation="tied_v1")


@pytest.mark.parametrize("source,destination,expected", [
    (4, 5, [[1, 0, 0, 0], [.5, .5, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    (5, 6, [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, .5, .5, 0, 0],
            [0, 0, 0, 1, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]),
    (6, 7, [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]),
    (7, 8, torch.eye(7, dtype=torch.float64).tolist() + [[0, 0, 0, 0, 0, 0, 1]]),
])
def test_actual_overlap_basis_and_adjoint(source, destination, expected):
    basis = torch.eye(source, dtype=torch.float64, requires_grad=True)[None]
    actual = resize(basis, destination, 8)
    matrix = torch.tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(actual[0], matrix, rtol=0, atol=0)
    readout = torch.arange(destination * source, dtype=torch.float64).reshape(destination, source) / 17
    gradient, = torch.autograd.grad((actual[0] * readout).sum(), basis)
    torch.testing.assert_close(gradient[0], matrix.T @ readout, rtol=0, atol=0)


def explicit_attention(hidden, weights, mask):
    q, k, v = [hidden @ weight for weight in weights]
    score = q @ k.transpose(-2, -1) / math.sqrt(hidden.shape[-1]) + mask[:, 0]
    valid = mask[:, 0].isfinite().any(-1, keepdim=True)
    score = torch.where(valid, score, 0)
    probability = torch.softmax(score, -1) * valid
    return probability @ v


def test_fp64_attention_null_and_nonsymmetric_shared_parent_gradients():
    torch.manual_seed(431)
    prompt = torch.tensor([[True, True, True], [True, False, True]])
    parent = torch.randn(2, 7, 4, dtype=torch.float64, requires_grad=True)
    weights = [torch.randn(4, 4, dtype=torch.float64, requires_grad=True) / 4 for _ in range(3)]
    original_mask, _ = attention_geometry(prompt, 4, 8, torch.float64)
    original = explicit_attention(parent, weights, original_mask)
    module = EarlySeparation("tied_v1").eval()
    duplicated = torch.cat((parent, parent[:, -1:]), dim=1)
    mask, positions = module.attention(prompt, 5, torch.float64, "tied_v1")
    assert torch.equal(positions[:, -2], positions[:, -1])
    actual = explicit_attention(duplicated, weights, mask)
    torch.testing.assert_close(actual[:, :-1], original, atol=1e-9, rtol=1e-8)
    left, right = torch.randn(2, 1, 4, dtype=torch.float64), torch.randn(2, 1, 4, dtype=torch.float64)
    head = torch.randn(2, 6, 4, dtype=torch.float64)
    old_loss = (original[:, :-1] * head).sum() + (original[:, -1:] * (left + right)).sum()
    new_loss = (actual[:, :-2] * head).sum() + (actual[:, -2:-1] * left).sum() + (actual[:, -1:] * right).sum()
    old_grad = torch.autograd.grad(old_loss, (parent, *weights), retain_graph=True)
    new_grad = torch.autograd.grad(new_loss, (parent, *weights))
    for old, new in zip(old_grad, new_grad, strict=True):
        torch.testing.assert_close(new, old, atol=1e-9, rtol=1e-8)
    wrong = mask.clone()
    wrong[:, :, prompt.shape[1]:, -2:] = 0
    assert not torch.allclose(explicit_attention(duplicated, weights, wrong)[:, :-1], original)


@pytest.mark.parametrize("mode", ["tied_v1", "early_v1"])
def test_actual_36_layer_geometry_and_all_compact_updates(mode):
    parent, model = tiny().eval(), tiny(mode).eval()
    assert parent.state_dict().keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, parent.state_dict()[name], rtol=0, atol=0)
    assert sum(p.numel() for p in parent.parameters()) == sum(p.numel() for p in model.parameters())
    masks, updates, pair = [], [], []
    hooks = [layer.register_forward_pre_hook(
        lambda module, args, kwargs: masks.append((args[0].shape, kwargs["attention_mask"].clone(),
                                                  kwargs["position_ids"].clone())), with_kwargs=True)
             for layer in model.backbone.model.layers]
    model.diagnostic_observer = lambda level, slots, *args: updates.append((level, slots, args[0].shape, args[1].shape))
    ids = torch.tensor([[1, 5, 7, 9], [1, 0, 0, 9]])
    valid = ids.ne(0)
    with torch.no_grad(), model.answer_separation.observation(pair.append):
        output = model(ids, valid, return_aux=True)
        old = parent(ids, valid, return_aux=True)
    for hook in hooks:
        hook.remove()
    rows = [4]*8 + [5]*4 + [6]*4 + [7]*4 + [8]*16
    assert [v[0][1] - 4 for v in masks] == rows
    assert sum(row["answer_positions"] for row in output.trace) == 232
    assert sum(row["answer_positions"] for row in old.trace) == 217
    assert [s for _, s, _, _ in updates] == list(BLOCK8_RESOLUTIONS)
    assert sum(s for _, s, _, _ in updates) == 184
    assert [code.shape[1] for code in output.cumulative_codes] == list(BLOCK8_RESOLUTIONS[1::2])
    assert len(output.trace) == 36 and len(output.cumulative_codes) == 16
    for index, (_, mask, positions) in enumerate(masks):
        assert mask.shape == (2, 1, 4 + rows[index], 4 + rows[index])
        assert bool(mask[:, :, :4, 4:].isneginf().all())
        assert bool(mask[1, :, 4:, 1:3].isneginf().all())
        if 8 <= index <= 22:
            assert torch.equal(positions[:, -2], valid.sum(1) + 6)
            assert torch.equal(positions[:, -1], valid.sum(1) + (7 if mode == "early_v1" else 6))
            torch.testing.assert_close(mask[:, :, 4:, -2:],
                                       torch.full_like(mask[:, :, 4:, -2:], -math.log(2)), rtol=0, atol=0)
        if index >= 23:
            assert torch.equal(positions[:, -8:], valid.sum(1)[:, None] + torch.arange(8))
    assert len(pair) == 1
    if mode == "tied_v1":
        assert torch.equal(pair[0]["before"][:, 0], pair[0]["before"][:, 1])
        torch.testing.assert_close(output.answer_states, old.answer_states, atol=1e-9, rtol=1e-8)
        for new, reference in zip(output.cumulative_codes, old.cumulative_codes, strict=True):
            torch.testing.assert_close(new, reference, atol=1e-9, rtol=1e-8)
    else:
        assert float((pair[0]["before"][:, 0] - pair[0]["before"][:, 1]).abs().max()) > 1e-12


@pytest.mark.parametrize("mode", ["tied_v1", "early_v1"])
def test_actual_full_backbone_and_32_update_gradients(mode):
    model = tiny(mode).train()
    output = model(torch.tensor([[1, 5, 7, 9]]), torch.ones(1, 4, dtype=torch.bool), return_aux=True)
    loss = model.backbone.lm_head(output.answer_states).square().mean()
    loss = loss + sum(code.square().mean() for code in output.cumulative_codes)
    loss.backward()
    assert len(output.cumulative_codes) == 16
    assert all(parameter.grad is not None and bool(parameter.grad.isfinite().all())
               for parameter in model.parameters())
    assert all(any(parameter.grad.abs().sum() > 0 for parameter in layer.parameters())
               for layer in model.backbone.model.layers)


def test_independent_fp64_complete_tied_null_with_compact_losses_and_parameter_gradients():
    from types import MethodType
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    reference, tied = tiny(), tiny("tied_v1")

    def fp64_norm(module, states):
        # Qwen's deployed RMS implementation explicitly accumulates in FP32.
        # The independent algebraic fixture keeps this operation in FP64.
        return module.weight * states * torch.rsqrt(states.square().mean(-1, keepdim=True) + module.variance_epsilon)

    for model in (reference, tied):
        for module in model.backbone.modules():
            if isinstance(module, Qwen3RMSNorm):
                module.forward = MethodType(fp64_norm, module)
    fixtures = [(torch.tensor([[1]]), torch.ones(1, 1, dtype=torch.bool)),
                (torch.tensor([[1, 5, 7, 9], [1, 7, 0, 0]]), torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool))]
    for ids, mask in fixtures:
        readout = torch.randn(ids.shape[0], 8, 32, dtype=torch.float64)
        for model in (reference, tied):
            model.train().zero_grad(set_to_none=True)
            output = model(ids, mask, return_aux=True)
            loss = (model.backbone.lm_head(output.answer_states) * readout).sum()
            loss = loss + sum(code.square().mean() for code in output.cumulative_codes)
            loss.backward()
        parameters = dict(reference.named_parameters())
        for name, parameter in tied.named_parameters():
            assert parameter.grad is not None and parameters[name].grad is not None
            torch.testing.assert_close(parameter.grad, parameters[name].grad, atol=1e-9, rtol=1e-8)


def test_real_geometry_witness_and_exception_cleanup(monkeypatch):
    from collections import Counter

    from ncm_lab.block8.separation_geometry import observed

    used = Counter()
    run = SimpleNamespace(reserve=lambda key, count: used.update({key: count}))
    ids = torch.tensor([[1, 5, 7, 9], [1, 7, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    for mode in (None, "tied_v1", "early_v1"):
        model = tiny(mode).eval()
        with torch.no_grad(), observed(model, run) as packets:
            model(ids, mask, return_aux=True)
        assert len(packets) == 1 and len(packets[0]["updates"]) == 32 and len(packets[0]["layers"]) == 36
        assert packets[0]["answer_row_layers"] == (217 if mode is None else 232)
        assert packets[0]["compact_cells"] == 184
        assert model.geometry_observer is None
    original = model.backbone.model.rotary_emb.forward

    def stale_rotary(*args, **kwargs):
        cosine, sine = original(*args, **kwargs)
        return torch.zeros_like(cosine), torch.zeros_like(sine)

    monkeypatch.setattr(model.backbone.model.rotary_emb, "forward", stale_rotary)
    with torch.no_grad(), pytest.raises(ValueError, match="rotary"):
        with observed(model, run):
            model(ids, mask, return_aux=True)
    assert model.geometry_observer is None and not model._forward_hooks and not model._forward_pre_hooks


def test_diagnostic_parity_cleanup_and_metadata_rejection(tmp_path):
    from ncm_lab.block8.interface_training import restore, save_recovery
    from ncm_lab.block8.training import EXPORT, _save_candidate
    from ncm_lab.inference.export import export_generator

    model = tiny("tied_v1").eval()
    ids, mask = torch.tensor([[1, 5, 7, 9]]), torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        intact = model(ids, mask).answer_states
        for condition in ("sham", "exchange"):
            observed = []
            with model.answer_separation.diagnostic(condition, observed.append):
                actual = model(ids, mask).answer_states
                torch.testing.assert_close(actual, intact, atol=0, rtol=0)
                with pytest.raises(ValueError):
                    require_unintervened(model)
                with pytest.raises(ValueError):
                    export_generator(model, {}, tmp_path/"blocked", None, 1024, {})
            assert len(observed) == 1
            assert torch.equal(observed[0]["before"], observed[0]["after"])
        with pytest.raises(RuntimeError):
            with model.answer_separation.diagnostic("folded"):
                raise RuntimeError("interrupted probe")
        require_unintervened(model)
        with model.answer_separation.diagnostic("folded"):
            folded = model(ids, mask)
            assert sum(t["answer_positions"] for t in folded.trace) == 217
    assert not model.answer_separation.diagnostic_active
    with pytest.raises(ValueError):
        with model.answer_separation.diagnostic():
            pass
    wrong = dict(answer_separation=EarlySeparation("early_v1").specification())
    context = SimpleNamespace(model=model)
    with pytest.raises(ValueError):
        restore(None, context, wrong, None)
    with pytest.raises(ValueError):
        save_recovery(None, context, wrong)
    with pytest.raises(ValueError):
        _save_candidate(model, dict(architecture=tiny_architecture(8).to_dict()), None,
                        SimpleNamespace(path=tmp_path), EXPORT, 1, 0, {})
    metadata = dict(architecture=model.architecture.to_dict(), dtype="float64",
                    backbone_config=model.backbone.config.to_dict())
    recreated = from_metadata(metadata, "cpu")
    recreated.load_state_dict(model.state_dict(), strict=True)
    recreated.eval()
    with torch.no_grad():
        torch.testing.assert_close(recreated(ids, mask).answer_states, intact, rtol=0, atol=0)
        with pytest.raises(ValueError):
            model.forward_cached_context(ids, mask, object())
    assert not (tmp_path/"blocked").exists()


@pytest.mark.parametrize("mode", ["tied_v1", "early_v1"])
def test_all_label_lengths_targets_and_selected_gradient_participation(mode):
    from ncm_lab.block8.config import Training
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.block8.training import example_loss
    from ncm_lab.training.losses import chunked_ce

    model = tiny(mode).train()
    selected = select_parameters(model, "joint_copy")
    assert len(selected) == 251
    targets = torch.zeros(1, 8, 8, dtype=torch.float64, requires_grad=True)
    scales = {str(level): [1.] * 8 for level in range(1, 32, 2)}
    prompts = []
    hook = model.register_forward_pre_hook(lambda _model, args: prompts.append(args[0].tolist()))
    try:
        for length in range(1, 9):
            answer = [8] * (length - 1) + [2]

            def criterion(head, hidden, labels, valid):
                assert labels.tolist() == [answer + [-100] * (8 - length)]
                assert valid.tolist() == [[True] * length + [False] * (8 - length)]
                value = chunked_ce(head, hidden, labels, valid, 8)
                return value, value.new_zeros(()), {}

            value, _, counts = example_loss(model, [1, 5, 7], answer, targets, scales, Training(), native_criterion=criterion)
            assert len(counts) == 16 and all(count > 0 for count in counts)
            value.backward()
            assert targets.grad is None
            assert all(parameter.grad is not None and bool(parameter.grad.isfinite().all()) for parameter in selected.values())
            assert all(parameter.grad is None for parameter in model.parameters() if not parameter.requires_grad)
            model.zero_grad(set_to_none=True)
    finally:
        hook.remove()
    assert prompts == [[[1, 5, 7]]] * 8


@pytest.mark.parametrize("mode", ["tied_v1", "early_v1"])
def test_selected_sharded_resume_and_corruption(tmp_path, mode):
    import random

    from ncm_lab.block8.interface_recovery import restore_selected, select_payload
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.training.checkpoints import CheckpointReader, recovery_payload, restore_rng, save_checkpoint
    from ncm_lab.training.optimizer import TiledAdamW

    def optimizer(model):
        return TiledAdamW(select_parameters(model, "joint_copy").items(), lr=2e-6, new_lr=2e-5, tile_elements=128)

    def step(model, selected):
        selected.zero_grad()
        output = model(torch.tensor([[1, 5, 7]]), torch.ones(1, 3, dtype=torch.bool), return_aux=True)
        value = model.backbone.lm_head(output.answer_states).square().mean() + sum(code.square().mean() for code in output.cumulative_codes)
        value.backward()
        selected.step(selected.check_gradients())
        selected.zero_grad()
        return float(value.detach())

    model = tiny(mode).to(dtype=torch.bfloat16).train()
    selected = optimizer(model)
    sampler = random.Random(17)
    step(model, selected)
    metadata = dict(answer_separation=model.answer_separation.specification())
    payload = recovery_payload(model, selected, "fixture", metadata, dict(step=1), sampler)
    payload = select_payload(payload, model, selected, {})
    saved = save_checkpoint(tmp_path / "recovery", payload, shard_bytes=16384)
    reader = CheckpointReader(saved["manifest"], identity="fixture")
    other = tiny(mode).to(dtype=torch.bfloat16).train()
    restored = optimizer(other)
    restore_selected(reader, other, restored)
    reader.load_optimizer(restored)
    rng = reader.materialize(reader.field("rng"))
    restore_rng(rng, sampler)
    expected = step(model, selected)
    restore_rng(rng, sampler)
    assert step(other, restored) == expected
    assert len(selected.state) == 251 and len(selected.groups) == 2
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters(), strict=True))
    for name in selected.state:
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(selected.state[name][key], restored.state[name][key])
    shard = next((tmp_path / "recovery").rglob("*.pt"))
    with shard.open("r+b") as stream:
        stream.seek(40)
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        CheckpointReader(saved["manifest"], identity="fixture")


@pytest.mark.parametrize("mode", ["tied_v1", "early_v1"])
def test_normal_export_load_backend_and_legacy_rejection(block8_fixture, tmp_path, mode):
    from collections import Counter
    from copy import deepcopy

    from ncm_lab.block8.curriculum_training import model_fingerprint
    from ncm_lab.block8.model import load_model
    from ncm_lab.block8.runtime import Attempt
    from ncm_lab.block8.structured_eval.profiles import POLICY, RealBackend
    from ncm_lab.block8.structured_eval.runtime import write
    from ncm_lab.block8.training import EXPORT, _save_candidate, load_export
    from ncm_lab.inference.export import fixture_tokenizer
    from ncm_lab.runtime.io import canonical_hash, implementation_hash

    settings = deepcopy(block8_fixture["settings"])
    model = load_model(settings)
    model.enable_answer_separation(mode)
    model.to(dtype=torch.bfloat16).eval()
    settings.update(architecture=model.architecture.to_dict(), dtype="bfloat16", implementation_sha256=implementation_hash())
    settings["budget"].update(max_storage_bytes=512 * 1024**2, max_phase_storage_bytes=1024**3)
    settings["identity"] = canonical_hash({key: value for key, value in settings.items() if key != "identity"})
    tokenizer = fixture_tokenizer()
    data = SimpleNamespace(sha256="fixture", manifest=dict(template_sha256=canonical_hash(tokenizer.chat_template)))
    run = Attempt(tmp_path / "experiment", "generator", settings)
    try:
        exported = _save_candidate(model, settings, data, run, EXPORT, 1, None, dict(fixture=True))
        restored, _, manifest = load_export(exported["manifest"], "cpu")
        assert manifest["metadata"]["architecture"]["answer_separation"] == mode
        assert restored.answer_separation.specification() == model.answer_separation.specification()
        assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters(), strict=True))
        ids = torch.tensor([[1, 4, 7]])
        with torch.inference_mode():
            assert torch.equal(model(ids, torch.ones_like(ids)).answer_states, restored(ids, torch.ones_like(ids)).answer_states)
        used = Counter()
        budget = SimpleNamespace(charge=lambda **work: used.update(work), check=lambda: None, durable=lambda: None,
                                 run=SimpleNamespace(reserve=lambda key, count: used.update({key: count})))
        profile = dict(id="separation-native", mode="native", kind="adapted", export=exported,
                       settings=write(tmp_path / "settings.json", settings),
                       answer_separation=model.answer_separation.specification(), inference_extension="fixture",
                       architecture=model.architecture.to_dict(), fingerprint=model_fingerprint(model))
        plan = dict(fixture=True, tokenizer=dict(eos_ids=[2], template_sha256=canonical_hash(tokenizer.chat_template),
                    vocab_sha256=canonical_hash(tokenizer.get_vocab())), max_context_tokens=96, inference_policy=POLICY)
        backend = RealBackend(profile, plan, budget, tensor_fixture=True)
        try:
            generated = backend.generate([1, 4, 7], 8)
            assert generated["backbone_calls"] == 1 and generated["hierarchy_updates"] == 32
            assert generated["answer_separation_work"]["answer_row_layers"] == 232
            backend.profile = dict(profile, id="separation-causal", mode="causal")
            backend.generate([1, 4, 7], 8)
            assert used["separation_canvases"] == 1
        finally:
            backend.close()
        old_profile = {key: value for key, value in profile.items() if key != "answer_separation"}
        with pytest.raises(ValueError, match="versioned inference"):
            RealBackend(old_profile, plan, budget, tensor_fixture=True)
    finally:
        run.meter.close()


def test_workflow_order_caps_and_resumption(monkeypatch):
    from ncm_lab.block8 import separation_study
    from ncm_lab.block8.separation_plan import JOBS, PASS_COUNTS, WRITES, limits

    assert sum(PASS_COUNTS.values()) == 7164
    assert JOBS.index("retire_gate_early") < JOBS.index("train_tied")
    assert JOBS.index("share_tied") < JOBS.index("train_early")
    assert sum(WRITES.values()) == limits()["aggregate_writes"]
    assert limits()["extra"]["total_model_loads"]["aggregate"] == 40
    assert limits()["extra"]["separation_canvases"]["aggregate"] == 130256
    for completed in (0, 1, 8, len(JOBS)):
        monkeypatch.setattr(separation_study, "publication", lambda _root, job, _plan, _budget: {} if job in JOBS[:completed] else None)
        assert separation_study.remaining_jobs(None, None, None) == JOBS[completed:]
    monkeypatch.setattr(separation_study, "publication", lambda _root, job, _plan, _budget: {} if job == JOBS[1] else None)
    with pytest.raises(ValueError, match="out-of-order"):
        separation_study.remaining_jobs(None, None, None)


def test_streamed_gradient_qualification_and_geometry_cleanup():
    from ncm_lab.block8.separation_calibration import geometry, gradient_summary, gradient_sums

    model = tiny(None)
    original = model.architecture
    with pytest.raises(RuntimeError):
        with geometry(model, "early_v1"):
            assert model.architecture.answer_separation == "early_v1"
            raise RuntimeError("interrupted")
    assert model.architecture == original and model.answer_separation is None
    selected = {"backbone.x": torch.nn.Parameter(torch.zeros(5)), "queries": torch.nn.Parameter(torch.zeros(4))}
    previous = {}
    for index, (name, parameter) in enumerate(selected.items()):
        parameter.grad = torch.arange(parameter.numel()).float() + index + 1
        previous[name] = parameter.grad.clone()
    sums = gradient_sums(previous, selected, lambda: None, tile_elements=2)
    summary = gradient_summary([sums, sums])
    assert all(value["passed"] and value["cosine"] == 1 and value["norm_ratio"] == 1 for value in summary.values())
    selected["queries"].grad.mul_(-1)
    assert not gradient_summary([gradient_sums(previous, selected, lambda: None)])["hierarchy"]["passed"]


def test_closed_sharing_preserves_payloads_attributes_and_manifests(tmp_path):
    from collections import Counter
    from hashlib import sha256

    from ncm_lab.block8.separation_storage import share_closed
    from ncm_lab.block8.structured_eval.runtime import reference, write

    exports = []
    for directory in (tmp_path / "source", tmp_path / "candidate"):
        directory.mkdir()
        files = {}
        for name, payload in (("same.pt", b"same payload"), ("different.pt", directory.name.encode())):
            path = directory / name
            path.write_bytes(payload)
            files[name] = dict(bytes=len(payload), sha256=sha256(payload).hexdigest())
        weights = write(directory / "weights.json", dict(files=files))
        exports.append(write(directory / "export.json", dict(weights=weights)))
    used = Counter()
    path = tmp_path / "run"
    run = SimpleNamespace(root=tmp_path, path=path, meter=SimpleNamespace(check=lambda: None),
                          reserve=lambda key, count: used.update({key: count}),
                          save=lambda target, value: write(target, value))
    proof = share_closed(run, *exports, dict(fixture=True))
    assert len(proof["links"]) == 1 and proof["manifests_unchanged"]
    assert (tmp_path / "source/same.pt").stat().st_ino == (tmp_path / "candidate/same.pt").stat().st_ino
    assert (tmp_path / "source/different.pt").read_bytes() != (tmp_path / "candidate/different.pt").read_bytes()
    assert all(reference(ref["manifest"]) == ref for ref in exports)
    assert used["asset_read_bytes"] < 128 * 1024**3


@pytest.mark.parametrize("mode,arm", [("tied_v1", "tied"), ("early_v1", "early")])
def test_normal_training_entry_point_measures_all_work_and_recovers_labels(tmp_path, mode, arm):
    from collections import Counter
    from dataclasses import replace

    from ncm_lab.block8.config import Training
    from ncm_lab.block8.interface_supervision import select_parameters
    from ncm_lab.block8.interface_training import update
    from ncm_lab.block8.structured_eval.runtime import reference, write
    from ncm_lab.stage3.schedule import Schedule
    from ncm_lab.runtime.io import canonical_hash
    from ncm_lab.training.optimizer import TiledAdamW

    model = tiny(mode).float().train()
    model.architecture = replace(model.architecture, activation_checkpointing=True)
    active = select_parameters(model, "joint_copy")
    optimizer = TiledAdamW(active.items(), lr=2e-6, new_lr=2e-5, tile_elements=128)
    options = Training(steps=4, warmup_steps=1)
    schedule = Schedule(4, 1, .1)
    state = dict(step=0, supervised_positions=0, terminal_anchors=0, views=dict(copy=0, short=0, long=0))
    rows, targets, draws = {}, {}, []
    for length in range(1, 9):
        key = str(length)
        row = dict(id=key, family="fixture", split="train", prompt_ids=[1, 5, 7], answer_ids=[8] * (length - 1) + [2])
        tensor = tmp_path / (key + ".pt")
        torch.save(dict(fine=torch.zeros(length, 8)), tensor)
        targets[key] = write(tmp_path / (key + ".json"), dict(tensor=reference(tensor)))
        rows[key] = row
        draws.append(dict(id=key, start=0, length=length, pool="copy", record_sha256=canonical_hash(row)))
    context = SimpleNamespace(model=model, optimizer=optimizer, options=options, arm=arm, records=rows, constraints={},
                              settings=dict(device="cpu"), schedule=schedule, peaks=[2e-6, 2e-5], state=state)
    used = Counter()
    run = SimpleNamespace(plan=dict(early_separation={}, eos_ids=[2]),
                          meter=SimpleNamespace(check=lambda: None),
                          reserve=lambda key, count: used.update({key: count}),
                          charge=lambda **work: used.update(work))
    trace = dict(hierarchy_updates=[], view_losses=[])
    metric = update(run, context, draws, dict(targets=targets, scales={str(level): [1.] * 8 for level in range(1, 32, 2)}), trace=trace)
    assert metric["step"] == 1 and metric["supervised_positions"] == 36 and metric["terminal_anchors"] == 8
    assert trace["hierarchy_updates"] == [32] * 8
    assert metric["separation_training"]["original_layer_execution"] == dict(forward=[16] * 36, backward=[16] * 36)
    assert metric["separation_training"]["work"]["answer_row_layers"] == 232 * 8
    assert used["separation_canvases"] == 8 and used["separation_hierarchy_updates"] == 32 * 8
    assert len(metric["separation_training"]["views"]) == 8 and len(optimizer.state) == 251
    assert all(parameter.grad is None for parameter in model.parameters())
    if arm == "tied":
        from ncm_lab.block8.separation_calibration import tensor_difference, training_batch

        labels = dict(targets=targets, scales={str(level): [1.] * 8 for level in range(1, 32, 2)})
        original, execution = training_batch(run, model, draws, rows, labels, options, None)
        current, current_execution = training_batch(run, model, draws, rows, labels, options, "tied_v1")
        assert execution == current_execution == dict(forward=[16] * 36, backward=[16] * 36)
        assert all(len(row["_tensors"]["codes"]) == 16 for row in original + current)
        difference = tensor_difference(original[0]["_tensors"]["logits"], current[0]["_tensors"]["logits"], lambda: None)
        assert difference["relative_l2"] < 1e-5 and model.architecture.answer_separation == mode


def test_read_only_cache_admission_and_closed_allowlist(tmp_path, monkeypatch):
    from collections import Counter
    from hashlib import sha256

    from ncm_lab.block8 import separation_storage, separation_study
    from ncm_lab.block8.structured_eval.runtime import write

    payload = tmp_path / "payload.pt"
    payload.write_bytes(b"unchanged closed fixture")
    info = payload.stat()
    weights = write(tmp_path / "weights.json", dict(files={payload.name: dict(bytes=info.st_size, sha256=sha256(payload.read_bytes()).hexdigest())}))
    exported = write(tmp_path / "export.json", dict(weights=weights))
    used = Counter()
    run = SimpleNamespace(root=tmp_path, path=tmp_path / "attempt", meter=SimpleNamespace(check=lambda: None),
                          reserve=lambda key, count: used.update({key: count}),
                          save=lambda path, value: write(path, value))
    monkeypatch.setattr(separation_study, "publication", lambda *_args: None)
    observed = []

    def memory():
        return dict(MemFree=(45 if observed else 8) * 1024**3, MemAvailable=100 * 1024**3)

    monkeypatch.setattr(separation_storage, "host_memory", memory)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: ((45 if observed else 8) * 1024**3, 120 * 1024**3))
    monkeypatch.setattr(separation_storage.os, "posix_fadvise", lambda *args: observed.append(args))
    separation_storage.cold_load_admission(run, dict(early_separation=dict(closed_cache_exports=[exported])))
    assert len(observed) == 1 and used["cache_admission_calls"] == 1
    assert used["cache_advised_bytes"] == info.st_size
    assert separation_storage.identity(payload.stat()) == separation_storage.identity(info)
    assert payload.read_bytes() == b"unchanged closed fixture"


def test_new_whole_family_statistics_seed_and_fixed_signs():
    from collections import Counter

    from ncm_lab.block8.separation_statistics import SEED, continuous, event_contrast, sequence_contrast

    used = Counter()
    budget = SimpleNamespace(charge=lambda **work: used.update(work))
    metadata = dict(bank="move", edit="stable", pattern="independent", length=40)
    left = dict(pairs={"a": dict(metadata, complete=True), "b": dict(metadata, complete=False)})
    right = dict(pairs={"a": dict(metadata, complete=False), "b": dict(metadata, complete=False)})
    contrast = sequence_contrast(left, right, budget, bank="move", pattern="independent")
    assert contrast["seed"] == SEED and contrast["net"] == 1 and contrast["gains"] == 1 and contrast["losses"] == 0
    margin = continuous(dict(a=1., b=2.), dict(a=40, b=40), budget)
    assert margin["seed"] == SEED and margin["mean"] == 1.5 and margin["positive"] == 2
    own = {key: dict(root=key, length=40, labels=[1, 2], failed=False) for key in ("a", "b")}
    prior = {key: dict(value, failed=key == "a") for key, value in own.items()}
    effect = event_contrast(own, prior, budget)
    assert effect["avoided_failures"] == 1 and effect["gains"] == 1 and effect["losses"] == 0
    with pytest.raises(ValueError, match="fixed occasion"):
        event_contrast(own, {}, budget)
