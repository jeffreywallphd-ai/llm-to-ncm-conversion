import pytest
import torch

from ncm_lab.block8.constraint_loss import constrained_ce, legal_nll
from ncm_lab.block8.constraint_data import maze_support, sudoku_support
from ncm_lab.block8.constraint_evaluation import maze_progress
from ncm_lab.training.losses import chunked_ce


class CountWork:
    nodes = 0

    def charge(self, *, solver_nodes):
        self.nodes += solver_nodes
        assert self.nodes < 1000


def test_local_supports_use_only_previous_values_and_block_compatible_tuples():
    budget = CountWork()
    assert maze_support(["##", ".."], (1, 0), [], 3, budget) == ("EWE",)
    assert maze_support(["##", ".."], (1, 0), ["E"], 2, budget) == ("WE",)
    blank = [[0]*9 for _ in range(9)]
    legal = sudoku_support(blank, [(0, "1")], [1, 2], budget)
    assert len(legal) == 56
    assert all("1" not in pair and pair[0] != pair[1] for pair in legal)


def test_maze_progress_penalizes_revisits_and_failed_admission():
    row = dict(suite="maze", reference="E,E", truth=dict(maze=["...", "..."], start=[0, 0], goal=[0, 2]))
    result = maze_progress(dict(text="E,W,E,E", encoding="legacy", score=dict(admitted=True)), row)
    assert result["p8"] == 1 and result["wall_only_p8"] == 4
    assert result["first_revisit"] == 1 and result["goal"] and not result["optimal"]
    assert maze_progress(dict(score=dict(admitted=False)), row)["p8"] == 0


def test_tuple_mass_for_coupled_and_cartesian_domains():
    probabilities = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.6, 0.2, 0.1, 0.1]])
    log_probs = probabilities.log()
    slots = torch.tensor([0, 1])
    domains = (torch.tensor([1, 3]), torch.tensor([0, 2]))
    pairs = torch.tensor([[1, 0], [3, 2]])
    joint = legal_nll(log_probs, slots, pairs, domains, "joint_legal")
    projection = legal_nll(log_probs, slots, pairs, domains, "projection")
    assert torch.exp(-joint).item() == pytest.approx(0.16)
    assert torch.exp(-projection).item() == pytest.approx(0.42)

    rectangle = torch.cartesian_prod(*domains)
    assert torch.allclose(legal_nll(log_probs, slots, rectangle, domains, "joint_legal"), projection)


@pytest.mark.parametrize("mode", ["projection", "joint_legal"])
def test_joint_and_projection_use_true_slot_probabilities_and_share_ce(mode):
    torch.manual_seed(123)
    head = torch.nn.Linear(5, 8, bias=False)
    states = torch.randn(1, 8, 5, requires_grad=True)
    labels = torch.tensor([[4, 1, 6, 3, -100, -100, -100, -100]])
    valid = labels.ne(-100)
    support = {"slots": [1, 3], "tuples": [[1, 3], [6, 5]], "domains": [[1, 6], [3, 5]]}
    text, projection, joint, reference = constrained_ce(head, states, labels, valid, support)
    extra = joint if mode == "joint_legal" else projection
    logits = head(states[valid])
    log_probs = logits.log_softmax(dim=-1)
    denom = valid.sum()
    direct = (
        -torch.logsumexp(torch.stack([log_probs[1, 1]+log_probs[3, 3], log_probs[1, 6]+log_probs[3, 5]]), 0)
        if mode == "joint_legal"
        else -torch.logsumexp(log_probs[1, [1, 6]], 0)-torch.logsumexp(log_probs[3, [3, 5]], 0)
    ) / denom
    assert torch.allclose(text, chunked_ce(head, states, labels, valid))
    assert 0 <= projection <= joint <= reference
    assert torch.allclose(extra, direct)
    torch.testing.assert_close(torch.autograd.grad(extra, states)[0], torch.autograd.grad(direct, states)[0])
