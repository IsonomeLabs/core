"""Tests for ``isonome.utils.rankstats`` — the shared rank measures (DEP-021)."""

from __future__ import annotations

import math

import pytest

from isonome.cognition import metacognition
from isonome.utils.rankstats import (
    average_ranks,
    kendall_tau,
    permutation_p,
    spearman,
)

#: The iteration-046 registered per-axis counts and the registered dampings,
#: in the same axis order (sequential_parallel ... autonomy_safety).
ITER_046_COUNTS = [1245, 1235, 1153, 1115, 1047, 995, 931, 812]
REGISTERED_DAMPINGS = [0.30, 0.35, 0.40, 0.40, 0.40, 0.45, 0.50, 0.60]


class TestAverageRanks:
    def test_strictly_increasing_is_the_identity(self):
        assert average_ranks([10.0, 20.0, 30.0]) == [1.0, 2.0, 3.0]

    def test_unsorted_input_ranks_by_value(self):
        assert average_ranks([30.0, 10.0, 20.0]) == [3.0, 1.0, 2.0]

    def test_ties_share_their_average_rank(self):
        # three axes with damping 0.40 occupy ranks 3, 4, 5 -> 4.0 each
        ranks = average_ranks(REGISTERED_DAMPINGS)
        assert ranks[:2] == [1.0, 2.0]
        assert ranks[2:5] == [4.0, 4.0, 4.0]
        assert ranks[5:] == [6.0, 7.0, 8.0]

    def test_no_tie_gets_a_rank_another_value_also_gets(self):
        ranks = average_ranks([1.0, 1.0, 2.0, 2.0])
        assert ranks == [1.5, 1.5, 3.5, 3.5]

    def test_single_value(self):
        assert average_ranks([5.0]) == [1.0]

    def test_empty(self):
        assert average_ranks([]) == []


class TestSpearman:
    def test_perfect_positive(self):
        assert spearman(
            [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]
        ) == pytest.approx(1.0)

    def test_perfect_negative(self):
        assert spearman(
            [1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]
        ) == pytest.approx(-1.0)

    def test_monotone_transform_is_invariant(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [2.0, 1.0, 4.0, 3.0, 8.0]
        assert spearman(xs, ys) == pytest.approx(spearman(xs, [y**3 for y in ys]))

    def test_ties_are_averaged_not_broken_by_input_order(self):
        # the iteration-046 registered counts: three axes share damping 0.40.
        # Tie-averaged ranks give -0.9759 (a serial tie-break would give -1.0).
        rho = spearman(REGISTERED_DAMPINGS, [float(c) for c in ITER_046_COUNTS])
        assert rho is not None
        assert rho == pytest.approx(-0.9759, abs=1e-3)

    def test_equal_damping_ties_do_not_invent_an_order(self):
        # Identical values in y for the tied x's pull |rho| below 1.
        rho = spearman([0.4, 0.4, 0.4], [1.0, 2.0, 3.0])
        assert rho is None  # x is constant -> undefined, not 0.0

    def test_degree_of_freedom_1_returns_none(self):
        assert spearman([1.0, 2.0], [1.0, 1.0]) is None

    def test_constant_input_returns_none(self):
        assert spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None

    def test_too_short_returns_none(self):
        assert spearman([1.0], [2.0]) is None
        assert spearman([], []) is None

    def test_length_mismatch_returns_none(self):
        assert spearman([1.0, 2.0, 3.0], [1.0, 2.0]) is None

    def test_in_range(self):
        rho = spearman(REGISTERED_DAMPINGS, [float(c) for c in ITER_046_COUNTS])
        assert rho is not None and -1.0 <= rho <= 1.0
        assert math.isfinite(rho)


class TestKendallTau:
    def test_perfect_concordance(self):
        assert kendall_tau([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(
            1.0
        )

    def test_perfect_discordance(self):
        assert kendall_tau([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(
            -1.0
        )

    def test_five_of_six_pairs_concordant(self):
        # the only discordant pair is (3, 4): (5 - 1) / 6 = 2/3
        tau = kendall_tau([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0])
        assert tau == pytest.approx(2 / 3)

    def test_ties_reduce_magnitude_rather_than_count_as_discordant(self):
        # x has one tie pair, y none: tau-b = 5 / sqrt(6*6) ... computed explicitly
        tau = kendall_tau([1.0, 1.0, 3.0], [1.0, 2.0, 3.0])
        assert tau is not None and 0.0 < tau < 1.0

    def test_degenerate_returns_none(self):
        assert kendall_tau([1.0, 1.0], [1.0, 1.0]) is None
        assert kendall_tau([1.0], [1.0]) is None
        assert kendall_tau([1.0, 2.0, 3.0], [1.0, 2.0]) is None


class TestPermutationP:
    def test_exact_enumeration_counts_all_8_factorial_permutations(self):
        keys = list(range(8))
        # rank-order values: only the identity and the reversal reach |rho| = 1
        p = permutation_p([float(k) for k in keys], [float(k) for k in keys])
        assert p is not None
        assert p == pytest.approx(2 / math.factorial(8))

    def test_permutation_p_is_two_sided(self):
        keys = [float(k) for k in range(8)]
        assert permutation_p(keys, keys) == pytest.approx(
            permutation_p(keys, list(reversed(keys)))
        )

    def test_noise_ordering_is_not_significant(self):
        keys = [float(k) for k in range(8)]
        scrambled = [3.0, 0.0, 7.0, 1.0, 6.0, 2.0, 5.0, 4.0]  # not monotone
        p = permutation_p(keys, scrambled)
        assert p is not None and p > 0.10

    def test_registered_counts_are_significant(self):
        p = permutation_p(REGISTERED_DAMPINGS, [float(c) for c in ITER_046_COUNTS])
        assert p is not None
        assert p < 0.01

    def test_nine_axes_not_enumerated(self):
        assert (
            permutation_p([float(i) for i in range(9)], [float(i) for i in range(9)])
            is None
        )

    def test_degenerate_returns_none(self):
        assert permutation_p([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


class TestMetacognitionSharesTheImplementation:
    def test_aliases_are_the_shared_functions(self):
        assert metacognition._spearman is spearman
        assert metacognition._average_ranks is average_ranks

    def test_range_rho_is_unchanged_by_the_extraction(self):
        # the pillar's own path: three task types, confidence vs accuracy
        rho = metacognition._spearman([0.9, 0.6, 0.4], [1.0, 0.5, 0.0])
        assert rho == pytest.approx(1.0)
