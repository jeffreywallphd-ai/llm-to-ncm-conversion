from collections import Counter, defaultdict
import random
from types import SimpleNamespace

import numpy as np
import pytest

from ncm_lab.block8.goal_state_statistics import paired_statistics
from ncm_lab.block8.short_goal_bootstrap import FamilyBootstrap
from ncm_lab.block8.short_goal_graph import SEED
from ncm_lab.block8.structured_eval.execution import paired


class Budget:
    def __init__(self):
        self.used = Counter()

    def charge(self, **amounts):
        for key, value in amounts.items():
            assert key in ("bootstrap_draws", "scalar_reductions") and 0 <= value <= 1000000
            self.used[key] += value


def test_draw_major_stratified_indices_match_independent_python_and_are_shared():
    budget = Budget()
    bootstrap = FamilyBootstrap(budget)
    metadata = {str(index): (index % 2, index // 4) for index in range(8)}
    keys, matrix, identity = bootstrap.matrix(metadata)
    strata = defaultdict(list)
    for index, key in enumerate(keys):
        strata[metadata[key]].append(index)
    rng = random.Random(SEED)
    expected = [[rng.choice(group) for group in strata.values() for _ in group] for _ in range(5000)]
    assert np.array_equal(matrix, expected)
    _, repeated, ref = bootstrap.matrix(dict(reversed(list(metadata.items()))))
    assert repeated is matrix and ref == identity
    assert budget.used["bootstrap_draws"] == 40000


def test_zero_discordance_reports_both_intervals_and_uses_conservative_bound():
    bootstrap = FamilyBootstrap(Budget())
    values = {str(index): bool(index % 2) for index in range(8)}
    result = bootstrap.paired(values, values, dict.fromkeys(values, "all"))
    assert result["point_bootstrap_interval"] == [0., 0.]
    assert result["interval"] == result["conservative_zero_discordance_interval"]
    assert result["interval"][0] < 0 < result["interval"][1]
    assert result["exact_discordant_sign_probability"] == 1.


def test_conditional_events_keep_zero_opportunity_families_and_undefined_draws():
    bootstrap = FamilyBootstrap(Budget())
    result = bootstrap.ratio(dict(a=(1, 1), b=(0, 0)), dict(a=(0, 1), b=(0, 0)), dict(a="one", b="one"))
    assert result["families"] == 2 and result["left"] == [1, 1] and result["right"] == [0, 1]
    assert result["undefined_draws"] > 0 and result["interval"] is None and result["defined"] is False
    assert result["difference"] == 1. and result["family_weighted_difference"] == 1.
    empty = bootstrap.ratio(dict(a=(0, 0)), dict(a=(0, 0)), dict(a="all"))
    assert empty["undefined_draws"] == 5000 and empty["difference"] is None


def test_shared_legacy_entry_points_use_registered_seed_and_one_index_matrix():
    budget = Budget()
    bootstrap = FamilyBootstrap(budget)
    meter = SimpleNamespace(paired_statistics=bootstrap.paired, bootstrap_seed=SEED)
    left, right = dict(a=True, b=False), dict(a=False, b=False)
    metadata = dict(a=("small", "tracking"), b=("small", "tracking"))
    first = paired_statistics(left, right, metadata, meter)
    second = paired(left, right, {key: dict(difficulty=value[0], distribution=value[1])
                                 for key, value in metadata.items()}, 5000, 7, meter)
    assert first == second and first["seed"] == SEED
    assert budget.used["bootstrap_draws"] == 10000


def test_resampling_rejects_changed_support_seed_fractional_labels_and_empty_support_is_explicit():
    bootstrap = FamilyBootstrap(Budget())
    for left, right, metadata, options in (
        (dict(a=1), {}, dict(a="all"), {}),
        (dict(a=1), dict(a=0), dict(a="all"), dict(seed=1)),
        (dict(a=1), dict(a=0), dict(a="all"), dict(resamples=1000)),
        (dict(a=.5), dict(a=0), dict(a="all"), {}),
    ):
        with pytest.raises(ValueError):
            bootstrap.paired(left, right, metadata, **options)
    result = bootstrap.paired({}, {}, {})
    assert result["roots"] == 0 and result["difference"] is None and result["defined"] is False


def test_draw_cache_memory_cap_stops_before_allocating(monkeypatch):
    from ncm_lab.block8 import short_goal_bootstrap

    monkeypatch.setattr(short_goal_bootstrap, "CACHE_BYTES", 1)
    budget = Budget()
    with pytest.raises(short_goal_bootstrap.BudgetStop, match="cache"):
        FamilyBootstrap(budget).matrix(dict(a="all"))
    assert not budget.used
