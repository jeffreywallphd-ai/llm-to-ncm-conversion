"""Shared registered whole-family draw matrices and separately charged reductions."""

from collections import defaultdict
import math
import random

import numpy as np

from .short_goal_graph import SEED
from .structured_eval.runtime import BudgetStop, canonical


CACHE_BYTES = 256 * 1024**2


class FamilyBootstrap:
    def __init__(self, budget, *, seed=SEED):
        self.budget, self.seed, self.cache = budget, seed, {}
        self.draws = 5000

    def matrix(self, metadata):
        keys = sorted(metadata)
        if not keys:
            return keys, None, None
        if len(keys) > 4096:
            raise ValueError("whole-family resampling exceeds its finite support")
        identity = canonical([self.seed, [[key, metadata[key]] for key in keys]])
        if identity not in self.cache:
            if len(self.cache) >= 512:
                raise ValueError("the registered draw-matrix inventory is exhausted")
            if sum(value.nbytes for value in self.cache.values()) + self.draws * len(keys) * 4 > CACHE_BYTES:
                raise BudgetStop("the bounded whole-family draw cache is exhausted")
            self.budget.charge(bootstrap_draws=self.draws * len(keys))
            strata = defaultdict(list)
            for index, key in enumerate(keys):
                strata[canonical(metadata[key])].append(index)
            rng = random.Random(self.seed)
            values = [[rng.choice(group) for group in strata.values() for _ in group]
                      for _ in range(self.draws)]
            self.cache[identity] = np.asarray(values, dtype=np.int32)
        return keys, self.cache[identity], identity

    def paired(self, left, right, metadata, *, maximum=1, seed=None, resamples=5000):
        seed = self.seed if seed is None else seed
        if (seed != self.seed or resamples != self.draws or type(maximum) is not int or maximum < 1
                or set(left) != set(right) or set(left) != set(metadata)):
            raise ValueError("the complete registered paired support, seed and draw count are required")
        keys, matrix, identity = self.matrix(metadata)
        if not keys:
            return dict(roots=0, net=0, difference=None, gains=0, losses=0, ties=0,
                        interval=None, point_bootstrap_interval=None, defined=False,
                        seed=self.seed, resamples=self.draws, draw_matrix=identity)
        delta = np.asarray([int(left[key]) - int(right[key]) for key in keys], dtype=np.int64)
        if any(int(side[key]) != side[key] or not 0 <= int(side[key]) <= maximum
               for side in (left, right) for key in keys):
            raise ValueError("a paired value exceeds its declared family support")
        self.budget.charge(scalar_reductions=self.draws * len(keys))
        samples = np.sort(delta[matrix].sum(axis=1) / len(keys))
        point = [float(samples[124]), float(samples[4874])]
        gains, losses = int((delta > 0).sum()), int((delta < 0).sum())
        bound = 1 - .05**(1 / len(keys))
        conservative = [-maximum * bound, maximum * bound] if not gains + losses else None
        interval = point if conservative is None else conservative
        discordances = gains + losses
        probability = None
        if maximum == 1:
            probability = 1.
            if discordances:
                probability = min(1., 2 * sum(math.comb(discordances, index)
                    for index in range(max(gains, losses), discordances + 1)) / 2**discordances)
        net = int(delta.sum())
        return dict(roots=len(keys), net=net, difference=net / len(keys), gains=gains, losses=losses,
            ties=len(keys) - gains - losses, interval=interval, point_bootstrap_interval=point,
            conservative_zero_discordance_interval=conservative, interval_level=.95, defined=True,
            left=sum(int(left[key]) for key in keys), right=sum(int(right[key]) for key in keys),
            resamples=self.draws, seed=self.seed, draw_matrix=identity,
            zero_discordance_probability_upper_95=bound if not discordances else None,
            exact_discordant_sign_probability=probability,
            leave_one_root_net=[net - int(delta.max()), net - int(delta.min())],
            training_seed_variance_measured=False, nominal_multiple_comparisons_unadjusted=True)

    def ratio(self, left, right, metadata):
        """Compare event-weighted ratios while retaining every zero-opportunity family."""
        if set(left) != set(right) or set(left) != set(metadata):
            raise ValueError("conditional contrasts require the same complete whole-family support")
        keys, matrix, identity = self.matrix(metadata)
        if not keys:
            return dict(families=0, difference=None, interval=None, undefined_draws=self.draws,
                        defined=False, draw_matrix=identity, seed=self.seed, resamples=self.draws)
        values = np.asarray([[*left[key], *right[key]] for key in keys], dtype=np.int64)
        if (values.shape != (len(keys), 4) or (values < 0).any()
                or (values[:, 0] > values[:, 1]).any() or (values[:, 2] > values[:, 3]).any()):
            raise ValueError("conditional numerators must fit their actual supported denominators")
        self.budget.charge(scalar_reductions=4 * self.draws * len(keys))
        sums = values[matrix].sum(axis=1)
        valid = (sums[:, 1] > 0) & (sums[:, 3] > 0)
        samples = np.sort(sums[valid, 0] / sums[valid, 1] - sums[valid, 2] / sums[valid, 3])
        totals = values.sum(axis=0)
        defined = bool(totals[1] and totals[3] and valid.all())
        interval = ([float(samples[124]), float(samples[4874])] if defined else None)
        family_valid = (values[:, 1] > 0) & (values[:, 3] > 0)
        family_differences = (values[family_valid, 0] / values[family_valid, 1]
                              - values[family_valid, 2] / values[family_valid, 3])
        return dict(families=len(keys), left=[int(totals[0]), int(totals[1])],
            right=[int(totals[2]), int(totals[3])],
            difference=float(totals[0] / totals[1] - totals[2] / totals[3]) if totals[1] and totals[3] else None,
            family_weighted_difference=float(family_differences.mean()) if family_valid.any() else None,
            defined_family_weighted_support=int(family_valid.sum()),
            interval=interval, undefined_draws=int((~valid).sum()), defined=defined,
            draw_matrix=identity, seed=self.seed, resamples=self.draws,
            event_weighted=True, nominal_multiple_comparisons_unadjusted=True)

    def inventory(self):
        return dict(seed=self.seed, resamples=self.draws,
                    matrices=[dict(sha256=key, families=value.shape[1], draws=value.shape[0])
                              for key, value in sorted(self.cache.items())],
                    index_entries=sum(value.size for value in self.cache.values()))
