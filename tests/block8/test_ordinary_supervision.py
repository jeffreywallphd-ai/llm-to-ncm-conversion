"""Exercise matched evaluation identities and owned recovery retirement."""

from types import SimpleNamespace

import pytest

from ncm_lab.block8.interface_retention import retire_checkpoint
from ncm_lab.block8.interface_evaluation import contrast
from ncm_lab.block8.ordinary_evaluation import collect, solve_effect
from ncm_lab.block8.ordinary_supervision import ordinary_row
from ncm_lab.block8.structured_eval.runtime import canonical, reference, write
from ncm_lab.runtime.io import digest
from ncm_lab.training.checkpoints import RECOVERY


def test_procedural_ordinary_labels_keep_the_copy_tokens():
    source = dict(id="row", root_id="root", suite="graph", split="train", reference="A", difficulty="depth1",
                  truth=dict(edges=[["S", "A"]], start="S", options=["A", "B"], target="A", distance=1),
                  prompt="Given these directed edges, find the reachable vertex. Return only its label.\nS A")
    base = dict(source_id="row", group_id="root", family="graph", answer_ids=[4, 2], cap=64)
    tokenizer = SimpleNamespace(prompt=lambda text: [3, 5], answer=lambda text: [4, 2], eos_ids=[2])
    budget = SimpleNamespace(charge=lambda **amounts: None)
    result = ordinary_row(base, source, tokenizer, budget)
    assert result["answer_ids"] == base["answer_ids"] and result["prompt_ids"] == [3, 5]
    tokenizer.answer = lambda text: [5, 2]
    with pytest.raises(ValueError, match="exact supervised tokens"):
        ordinary_row(base, source, tokenizer, budget)


def test_reused_score_binds_prompt_checkpoint_and_encoding(tmp_path):
    profile = dict(id="original-causal", mode="causal", fingerprint="pinned")
    case = dict(id="query", root_id="root", suite="maze", role="solve", difficulty="long",
                variants={"legacy": dict(prompt_ids=[4, 7], answer_ids=[5, 2])})
    upstream = write(tmp_path/"upstream.json", {"immutable": True})
    key = canonical([case["id"], case["root_id"], "legacy", "free"])
    body = dict(profile=profile["id"], weights_sha256=profile["fingerprint"], record_id=case["id"],
                **{field: case[field] for field in ("root_id", "role", "difficulty", "suite")},
                encoding="legacy", kind="free")
    receipt = write(tmp_path/"case.json", dict(body=body, sha256=canonical(body),
                    contract=canonical([upstream, profile["id"], key, canonical(case)])))
    assert list(collect(upstream, [receipt], [profile], [case], None).values()) == [body]
    changed = dict(case, variants={"legacy": dict(prompt_ids=[4, 9], answer_ids=[5, 2])})
    with pytest.raises(ValueError, match="evaluation contract"):
        collect(upstream, [receipt], [profile], [changed], None)
    with pytest.raises(ValueError, match="endpoint fingerprint"):
        collect(upstream, [receipt], [dict(profile, fingerprint="changed")], [case], None)


def test_solve_gate_needs_multisuite_nongraph_gains():
    def counts(sudoku, graph, maze, arc):
        return {name: {"solve": {"complete": dict(gains=max(net, 0), losses=max(-net, 0),
                                                 difference=net/size)}}
                for name, net, size in zip(("sudoku", "graph", "maze", "conceptarc"),
                                           (sudoku, graph, maze, arc), (8, 8, 8, 4), strict=True)}

    assert solve_effect(counts(2, 0, 0, 1))["solve_gate"]
    assert not solve_effect(counts(0, 4, 0, 1))["solve_gate"]
    assert not solve_effect(counts(4, -1, 0, 1))["solve_gate"]


def test_admission_floor_is_separate_from_improvement():
    suite_sizes = dict(sudoku=8, graph=8, maze=8, conceptarc=4)
    structured, outcomes, roots = {}, {}, {}
    for suite, size in suite_sizes.items():
        structured[suite], outcomes[suite] = {}, {}
        for role in ("solve", "copy"):
            passed = {suite+role+str(i): True for i in range(size)}
            roots.update((root, dict(distribution="test", difficulty="fixed")) for root in passed)
            structured[suite][role] = dict(root_counts=dict(exact=size, admitted=size))
            outcomes[suite][role] = dict(admitted=passed, exact=passed, complete=passed)
    row = dict(structured=structured, language={"long": [64, 64]}, late_slot_language=None)
    value = contrast(row, outcomes, row, outcomes, roots, SimpleNamespace(charge=lambda **amounts: None), 17)
    assert value["admission_floor"] and not value["admission_gate"]


def test_retirement_keeps_manifest_and_refuses_corrupt_shards(tmp_path):
    stage = "train_causal_copy"
    attempt = tmp_path/"attempts"/stage/"owner"
    version = attempt/"checkpoints"/("version-"+"0"*32)
    version.mkdir(parents=True)
    shard = version/"shard-000000.pt"
    shard.write_bytes(b"file")
    checkpoint = write(version/"manifest.json", dict(schema=RECOVERY, files={shard.name: dict(
        bytes=4, sha256=digest(shard))}))
    plan = write(tmp_path/"plan.json", {"run": True})
    result = write(tmp_path/f"results-{stage}.json", {"result": {"attempt": attempt.name, "recovery": checkpoint}})
    write(attempt/"receipt.json", dict(status="completed", plan=plan, result=result))
    calls = []
    witness = {"export": "verified"}
    shard.write_bytes(b"bad!")
    with pytest.raises(ValueError, match="intact verified shards"):
        retire_checkpoint(tmp_path, stage, checkpoint, witness, lambda: None, calls.append)
    assert shard.exists() and not (version/"retirement-verified.json").exists()
    shard.write_bytes(b"file")
    done = retire_checkpoint(tmp_path, stage, checkpoint, witness, lambda: None, calls.append)
    assert not shard.exists() and reference(version/"manifest.json") == checkpoint
    assert retire_checkpoint(tmp_path, stage, checkpoint, witness, lambda: None, calls.append) == done
    assert calls == [4, 4]
