"""Deferred actual tiny-Qwen adapter gate; software evidence, not model quality."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("NCM_STRUCTURED_TENSOR_TESTS") != "1",
                               reason="Run explicitly when the active8B GPU workflow is idle")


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
