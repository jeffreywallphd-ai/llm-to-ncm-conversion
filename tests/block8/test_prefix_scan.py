"""Portable algebra and routing regression checks for the optional prefix path."""

from collections import Counter
from hashlib import sha256

import pytest
import torch

from ncm_lab.block8.prefix_data import evaluation, generate, make_sequence, move_key, sort_key
from ncm_lab.block8.prefix_preparation import reserve_census
from ncm_lab.block8.prefix_scoring import score
from ncm_lab.block8.relation_comparison import legacy_control
from ncm_lab.block8.structured_eval.runtime import InferenceLease
from ncm_lab.embedded.prefix_scan import PrefixScan, affine_scan, specification


class Budget:
    def __init__(self):
        self.used = Counter()

    def charge(self, **work):
        self.used.update(work)

    def check(self):
        pass


class Tokenizer:
    """Authored software geometry, with no model-quality use."""
    eos_ids = [99]

    def prompt(self, text):
        length = 75 if text.startswith("Sort") else len(text.splitlines()[1].split()) + 35
        digest = list(sha256(text.encode()).digest())
        return [1000 + digest[index % 32] for index in range(length)]

    def answer(self, text):
        if text[0].isdigit():
            return [2 if letter == "," else 10 + int(letter) for letter in text] + [99]
        return [20 + "NESW".index(text[0]), *[40 + "NESW".index(letter) for letter in text.split(",")[1:]], 99]


def nonzero_module(route, hidden=32):
    module = PrefixScan(hidden, specification(route))
    with torch.no_grad():
        module.O.normal_(generator=torch.Generator().manual_seed(44))
    return module


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_parallel_composition_matches_sequential_values_and_jacobians(seed):
    generator = torch.Generator().manual_seed(seed)
    a = torch.rand(2, 8, 8, 128, generator=generator) * 0.8 + 0.1
    b = torch.randn(2, 8, 8, 128, generator=generator)
    order = torch.arange(8)
    earlier = (order[None] < order[:, None])[None, :, :, None]
    a, b = torch.where(earlier, a, 1).requires_grad_(), torch.where(earlier, b, 0).requires_grad_()
    actual = affine_scan(a, b)
    aa, bb = a.detach().double().requires_grad_(), b.detach().double().requires_grad_()
    reference = torch.zeros(2, 8, 128, dtype=torch.float64)
    for index in range(8):
        reference = aa[:, :, index] * reference + bb[:, :, index]
    assert torch.allclose(actual.double(), reference, atol=6e-7, rtol=1e-6)
    probe = torch.randn(2, 8, 128, generator=generator)
    ga, gb = torch.autograd.grad((actual * probe).sum(), (a, b))
    ra, rb = torch.autograd.grad((reference * probe.double()).sum(), (aa, bb))
    assert torch.allclose(ga.double(), ra, atol=1e-6, rtol=2e-6)
    assert torch.allclose(gb.double(), rb, atol=1e-6, rtol=2e-6)


def test_exact_private_initialization_inventory_and_fp32_preservation():
    torch.manual_seed(73)
    before = torch.random.get_rng_state().clone()
    local = PrefixScan(4096, specification("local"))
    prefix = PrefixScan(4096, specification("prefix"))
    assert torch.equal(before, torch.random.get_rng_state())
    assert len(list(local.parameters())) == 11
    assert sum(parameter.numel() for parameter in local.parameters()) == 2165760
    assert all(torch.equal(a, b) for a, b in zip(local.parameters(), prefix.parameters(), strict=True))
    local.to(dtype=torch.bfloat16)
    assert {parameter.dtype for parameter in local.parameters()} == {torch.float32}
    hidden = torch.randn(2, 8, 4096, dtype=torch.bfloat16)
    assert torch.equal(local(hidden), hidden)


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_zero_output_and_two_update_upstream_gradients(route):
    module = PrefixScan(32, specification(route))
    hidden = torch.randn(2, 8, 32, generator=torch.Generator().manual_seed(7), requires_grad=True)
    before = hidden.detach().clone()
    first = module(hidden)
    assert torch.equal(first, before)
    first.square().sum().backward()
    assert module.O.grad.count_nonzero()
    assert all(parameter.grad is not None for parameter in module.parameters())
    assert all(parameter.grad.count_nonzero() == 0 for name, parameter in module.named_parameters() if name != "O")
    with torch.no_grad():
        module.O.add_(module.O.grad, alpha=-0.01)
    module.zero_grad(set_to_none=True)
    module(hidden).square().sum().backward()
    assert all(parameter.grad.isfinite().all() and parameter.grad.count_nonzero() for parameter in module.parameters())


def test_training_gate_statistics_exclude_the_fixed_identity_maps():
    module = PrefixScan(32, specification("prefix"))
    stats = []
    with module.training_observation(stats.append):
        module(torch.zeros(2, 8, 32))
    assert len(stats) == 1 and stats[0]["gate_values"] == 2 * 28 * 128
    assert stats[0]["gate_high"] == stats[0]["gate_low"] == 0


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_receiver_dependency_and_all_eight_source_perturbations(route):
    module = nonzero_module(route)
    hidden = torch.randn(2, 8, 32, generator=torch.Generator().manual_seed(51), requires_grad=True)
    result = module(hidden)
    gradient, = torch.autograd.grad(result[:, 7].square().sum(), hidden)
    if route == "local":
        assert gradient[:, :7].count_nonzero() == 0
    else:
        assert all(gradient[:, index].count_nonzero() for index in range(8))
    for source in range(8):
        other = hidden.detach().clone()
        other[:, source] += 0.03
        changed = module(other).detach() != result.detach()
        assert not changed[:, :source].any()
        if route == "local":
            assert not changed[:, source + 1:].any()
        assert changed[:, source].any()


@pytest.mark.parametrize("route", ["local", "prefix"])
def test_scoped_sham_exchange_local_null_and_exception_cleanup(route):
    module = nonzero_module(route).eval()
    hidden = torch.randn(2, 8, 32, generator=torch.Generator().manual_seed(31))
    captured = []
    with torch.inference_mode():
        with module.diagnostic(observer=captured.append):
            intact = module(hidden)
        source = captured[0][:, 6].clone()
        with module.diagnostic(mode="sham", source=source):
            assert torch.equal(module(hidden), intact)
        with module.diagnostic(mode="sibling", source=source.flip(0)):
            changed = module(hidden)
        if route == "prefix":
            assert torch.equal(changed[:, :7], intact[:, :7])
            assert not torch.equal(changed[:, 7], intact[:, 7])
        else:
            assert torch.equal(changed[:, 7], intact[:, 7])
            assert not torch.equal(changed[:, 6], intact[:, 6])
        with module.diagnostic(mode="local"):
            local = module(hidden)
        if route == "local":
            assert torch.equal(local, intact)
        with pytest.raises(RuntimeError):
            with module.diagnostic():
                raise RuntimeError("injected")
        assert not module.diagnostic_active
        assert torch.equal(module(hidden), intact)
    with pytest.raises(ValueError):
        with module.diagnostic():
            pass


@pytest.mark.parametrize("shape", [(8, 32), (1, 7, 32), (1, 8, 31)])
def test_rejects_changed_physical_geometry(shape):
    with pytest.raises(ValueError):
        PrefixScan(32, specification("prefix"))(torch.zeros(shape))


def test_square_symmetry_reversal_and_sort_multiset_exclusions():
    walk = "NNEESWSE"
    assert move_key(walk) == move_key(walk.translate(str.maketrans("NESW", "ESWN")))
    assert move_key(walk) == move_key(walk[::-1].translate(str.maketrans("NESW", "SWNE")))
    assert sort_key([11, 28, 43]) == sort_key([43, 11, 28])
    assert sort_key([11, 28, 43]) != sort_key([11, 29, 43])


def test_complete_sequence_quotas_grouped_edits_exposed_aliases_and_true_eos():
    tokenizer, budget = Tokenizer(), Budget()
    rows, pairs, rejected = generate(tokenizer, budget, set(), set())
    assert len(rows) == 768 and len(pairs) == 128
    assert Counter(row["split"] for row in rows) == dict(train=512, dev=256)
    assert len({row["semantic_key"] for row in rows}) == 768
    by_id = {row["id"]: row for row in rows}
    assert Counter((pair["bank"], pair["edit"]) for pair in pairs) == {
        ("sort", "changed"): 32, ("sort", "stable"): 32, ("move", "changed"): 32, ("move", "stable"): 32}
    for pair in pairs:
        left, right = [by_id[key] for key in pair["members"]]
        assert left["group_id"] == right["group_id"] == pair["id"]
        assert left["answer_ids"][:6] == right["answer_ids"][:6]
        assert left["answer_ids"][6] != right["answer_ids"][6]
        assert (left["answer_ids"][7] == right["answer_ids"][7]) == (pair["edit"] == "stable")
        assert left["answer_ids"][8:] == right["answer_ids"][8:]
    roster = evaluation(rows, pairs)
    assert len(roster["cases"]) == 288 and len(roster["exposed_training_ids"]) == 32
    assert all(by_id[key]["split"] == "train" for key in roster["exposed_training_ids"])
    assert all(row["answer_ids"][-1] == 99 and 99 not in row["answer_ids"][:-1] for row in rows)
    assert budget.used["candidates"] <= 131072
    assert make_sequence("move_train", "40-doubled", 0) == make_sequence("move_train", "40-doubled", 0)
    assert rejected["edit_stratum"] > 0


@pytest.mark.parametrize("commit", [1, 8])
def test_full_cap_reservation_matches_runtime_even_for_short_replay(commit):
    cases = [dict(cap=64, variants=dict(legacy=dict(prompt_ids=[1] * 77, answer_ids=[4, 99])))]
    census = reserve_census(cases, [commit])
    budget = Budget()
    InferenceLease(budget, 77, 64, commit)
    assert budget.used == dict(model_calls=census["calls"], source_positions=census["source"],
                               answer_positions=census["answer"], canvas_positions=census["canvas"])
    assert census["calls"] == 64 // commit


@pytest.mark.parametrize("text,ids,eos,complete,admitted", [
    ("11,24", [11, 11, 2, 12, 14, 99], True, True, True),
    (" 11,24", [11, 11, 2, 12, 14, 99], True, False, False),
    ("24,11", [12, 14, 2, 11, 11, 99], True, False, True),
    ("11,24", [11, 11, 2, 12, 14], False, False, False),
    ("11,24", [11, 11, 2, 12, 14, 98], True, True, True),
])
def test_strict_sequence_score_keeps_syntax_content_and_eos_separate(text, ids, eos, complete, admitted):
    row = dict(family="sort16", answer="11,24", answer_ids=[11, 11, 2, 12, 14, 99])
    result = score(row, text, ids, eos, [99, 98])
    assert result["complete"] == complete and result["admitted"] == admitted


@pytest.mark.parametrize("representation,mode", [("raster", "native"), ("table", "native"), ("table", "causal")])
def test_predecessor_comparator_is_explicitly_representation_qualified(representation, mode):
    assert legacy_control("spatial_input", representation, mode) == f"P/{representation}/{mode}"
    assert legacy_control("exposure", representation, mode) == "exposure-" + mode
