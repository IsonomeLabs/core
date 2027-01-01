"""Tests for ``examples/axis_authority_probe.py`` — the DEP-021 transfer probe."""

from __future__ import annotations

import pytest
from examples.axis_authority_probe import (
    RHO_FLOOR,
    AxisAuthority,
    CellResult,
    decide,
    pair_reversals,
    run_cell,
)

#: The engine's default damping per axis (``TensionAxis.damping``).
DAMPINGS = {
    "sequential_parallel": 0.30,
    "divergent_convergent": 0.35,
    "specific_general": 0.40,
    "verify_execute": 0.40,
    "explore_exploit": 0.40,
    "consolidate_prune": 0.45,
    "shallow_deep": 0.50,
    "autonomy_safety": 0.60,
}

#: The iteration-046 registered counts at band 0.8, 20 seeds x 400 ticks.
ITER_046_COUNTS = {
    "sequential_parallel": 1245,
    "divergent_convergent": 1235,
    "specific_general": 1153,
    "verify_execute": 1115,
    "explore_exploit": 1047,
    "consolidate_prune": 995,
    "shallow_deep": 931,
    "autonomy_safety": 812,
}


def _cell(
    band: float,
    drive: str,
    counts: dict[str, int],
    ticks_per_axis: int = 8000,
    damping: dict[str, float] | None = None,
) -> CellResult:
    """Build a CellResult from per-axis counts (rates = count / ticks)."""
    damp = damping or DAMPINGS
    axes = tuple(
        AxisAuthority(
            axis_id=axis_id,
            damping=damp[axis_id],
            room=1.0 - damp[axis_id],
            band_width=1.6,
            rate=counts[axis_id] / ticks_per_axis,
            se=0.005,
            count=counts[axis_id],
        )
        for axis_id in sorted(counts)
    )
    steps = ticks_per_axis * len(counts)
    interventions = sum(counts.values())
    from isonome.utils.rankstats import spearman

    ids = [a.axis_id for a in axes]
    rates = [a.rate for a in axes]
    dmp = [a.damping for a in axes]
    return CellResult(
        band=band,
        drive=drive,
        amp=0.5,
        ticks=ticks_per_axis,
        seeds=20,
        steps=steps,
        interventions=interventions,
        axes=axes,
        rho_damping=spearman(dmp, rates),
        rho_damping_p=None,
        rho_room_over_width=None,
    )


class TestRunCell:
    def test_geometry_matches_the_engine(self):
        cell = run_cell(0.8, False, amp=0.5, ticks=20, seeds=2)
        assert len(cell.axes) == 8
        assert cell.steps == 2 * 20 * 8
        assert cell.interventions == sum(a.count for a in cell.axes)
        # per-axis rate is count / (seeds * ticks); the aggregate is over steps
        assert sum(a.rate for a in cell.axes) == pytest.approx(
            8 * cell.intervention_rate, rel=1e-9
        )
        for axis in cell.axes:
            assert axis.damping == pytest.approx(DAMPINGS[axis.axis_id])
            assert axis.room == pytest.approx(1.0 - axis.damping)
            assert axis.se >= 0.0

    def test_band_bounds_are_clip_intersected(self):
        narrow = run_cell(0.8, False, amp=0.5, ticks=20, seeds=2)
        wide = run_cell(1.0, False, amp=0.5, ticks=20, seeds=2)
        assert narrow.axis("autonomy_safety").band_width == pytest.approx(1.4)
        assert narrow.axis("divergent_convergent").band_width == pytest.approx(1.5)
        assert wide.axis("autonomy_safety").band_width == pytest.approx(1.6)
        assert wide.axis("divergent_convergent").band_width == pytest.approx(1.7)
        assert wide.intervention_rate < narrow.intervention_rate

    def test_deterministic(self):
        a = run_cell(0.8, False, amp=0.5, ticks=30, seeds=3)
        b = run_cell(0.8, False, amp=0.5, ticks=30, seeds=3)
        assert [x.count for x in a.axes] == [x.count for x in b.axes]
        assert a.rho_damping == b.rho_damping

    def test_coherent_drive_is_a_different_sequence(self):
        iid = run_cell(0.8, False, amp=0.5, ticks=50, seeds=2)
        coh = run_cell(0.8, True, amp=0.5, ticks=50, seeds=2)
        assert [x.count for x in iid.axes] != [x.count for x in coh.axes]

    def test_registered_cell_reproduces_iteration_046(self):
        cell = run_cell(0.8, False, amp=0.5, ticks=400, seeds=20)
        assert {a.axis_id: a.count for a in cell.axes} == ITER_046_COUNTS
        assert cell.interventions == 8533
        assert cell.intervention_rate == pytest.approx(0.13333, abs=1e-4)
        assert cell.rho_damping is not None
        assert cell.rho_damping == pytest.approx(-0.9759, abs=1e-3)


class TestPairReversals:
    def test_detects_a_swapped_pair(self):
        a = _cell(0.8, "iid", ITER_046_COUNTS)
        swapped = dict(ITER_046_COUNTS)
        swapped["divergent_convergent"], swapped["sequential_parallel"] = (
            ITER_046_COUNTS["sequential_parallel"],
            ITER_046_COUNTS["divergent_convergent"],
        )
        b = _cell(1.0, "iid", swapped)
        revs = pair_reversals(a, b)
        assert [(r.pair, r.gap_ge_threshold) for r in revs] == [
            (("divergent_convergent", "sequential_parallel"), False)
        ]

    def test_identical_cells_have_no_reversals(self):
        assert (
            pair_reversals(
                _cell(0.8, "iid", ITER_046_COUNTS), _cell(0.8, "iid", ITER_046_COUNTS)
            )
            == []
        )

    def test_tie_in_one_cell_is_not_a_reversal(self):
        a = _cell(
            0.8,
            "iid",
            {**ITER_046_COUNTS, "specific_general": 1153, "verify_execute": 1153},
        )
        b = _cell(
            1.0,
            "iid",
            {**ITER_046_COUNTS, "specific_general": 1100, "verify_execute": 1200},
        )
        assert pair_reversals(a, b) == []


class TestDecisionRule:
    def test_transfers_when_the_ordering_agrees(self):
        cells = [
            _cell(0.8, "iid", ITER_046_COUNTS),
            _cell(0.8, "coherent", {k: v + 40 for k, v in ITER_046_COUNTS.items()}),
            _cell(1.0, "iid", {k: v - 100 for k, v in ITER_046_COUNTS.items()}),
        ]
        decision = decide(cells)
        assert decision.rho_ok
        assert decision.reversals_ge_gap == ()
        assert decision.verdict == "TRANSFERS"

    def test_regime_dependent_when_a_wide_gap_pair_swaps(self):
        swapped = dict(ITER_046_COUNTS)
        # autonomy_safety (0.60) and shallow_deep (0.50) differ by 0.10: swap them
        swapped["autonomy_safety"] = ITER_046_COUNTS["shallow_deep"]
        swapped["shallow_deep"] = ITER_046_COUNTS["autonomy_safety"]
        decision = decide(
            [_cell(0.8, "iid", ITER_046_COUNTS), _cell(1.0, "iid", swapped)]
        )
        assert [r.pair for r in decision.reversals_ge_gap] == [
            ("autonomy_safety", "shallow_deep")
        ]
        assert decision.rho_ok  # one swap does not move rho below the floor
        assert decision.verdict == "REGIME-DEPENDENT"

    def test_same_damping_reversal_does_not_break_transfer(self):
        # explore/specific/verify all have damping 0.40: a swap among them is
        # not a damping-ordering failure, and the rho stays below the floor.
        swapped = dict(ITER_046_COUNTS)
        swapped["explore_exploit"], swapped["specific_general"] = (
            ITER_046_COUNTS["specific_general"] + 5,
            ITER_046_COUNTS["explore_exploit"] - 5,
        )
        decision = decide(
            [_cell(0.8, "iid", ITER_046_COUNTS), _cell(1.0, "iid", swapped)]
        )
        assert decision.rho_ok
        assert decision.reversals  # the swap is recorded ...
        assert all(not r.gap_ge_threshold for r in decision.reversals)  # ... but is 0.0
        assert decision.verdict == "TRANSFERS"

    def test_damping_gap_at_the_threshold_counts(self):
        # 0.60 - 0.50 == 0.09999999999999998 in binary floating point: the
        # threshold must still see a 0.10 gap as >= 0.10 (found by this test).
        from examples.axis_authority_probe import DAMPING_GAP

        assert DAMPING_GAP == 0.10
        swapped = dict(ITER_046_COUNTS)
        swapped["autonomy_safety"] = ITER_046_COUNTS["shallow_deep"]
        swapped["shallow_deep"] = ITER_046_COUNTS["autonomy_safety"]
        revs = pair_reversals(
            _cell(0.8, "iid", ITER_046_COUNTS), _cell(1.0, "iid", swapped)
        )
        assert [r.gap_ge_threshold for r in revs] == [True]

    def test_rho_floor_is_the_registered_value(self):
        assert RHO_FLOOR == 0.90

    def test_noise_only_cell_does_not_transfer(self):
        # a cell whose rates are unrelated to damping fails the rho condition
        scrambled = {
            "autonomy_safety": 1300,
            "shallow_deep": 800,
            "consolidate_prune": 1100,
            "explore_exploit": 900,
            "verify_execute": 1000,
            "specific_general": 1200,
            "divergent_convergent": 700,
            "sequential_parallel": 950,
        }
        decision = decide([_cell(0.8, "iid", scrambled)])
        assert not decision.rho_ok
        assert decision.verdict == "REGIME-DEPENDENT"


class TestRegisteredGrid:
    def test_the_registered_grid_transfers(self):
        # the pre-registered run: 4 cells x 20 seeds x 400 ticks (DEP-021)
        cells = [
            run_cell(0.8, False, amp=0.5, ticks=400, seeds=20),
            run_cell(0.8, True, amp=0.5, ticks=400, seeds=20),
            run_cell(1.0, False, amp=0.5, ticks=400, seeds=20),
            run_cell(1.0, True, amp=0.5, ticks=400, seeds=20),
        ]
        decision = decide(cells)
        assert all(
            c.rho_damping is not None and c.rho_damping <= -RHO_FLOOR for c in cells
        )
        assert all(
            c.rho_damping_p is not None and c.rho_damping_p <= 0.01 for c in cells
        )
        assert decision.reversals_ge_gap == ()
        assert decision.verdict == "TRANSFERS"
        # the only reversals are the 0.05-gap top pair and equal-damping swaps
        assert all(r.damping_gap <= 0.05 for r in decision.reversals)

    def test_the_registered_cells_are_ordered_by_damping(self):
        cells = [
            run_cell(0.8, False, amp=0.5, ticks=400, seeds=20),
            run_cell(0.8, True, amp=0.5, ticks=400, seeds=20),
            run_cell(1.0, False, amp=0.5, ticks=400, seeds=20),
            run_cell(1.0, True, amp=0.5, ticks=400, seeds=20),
        ]
        for cell in cells:
            # every step of the order is non-increasing in damping, up to the
            # three-way 0.40 tie and the 0.30/0.35 pair
            order = list(cell.order)
            for i in range(len(order) - 1):
                a = cell.axis(order[i])
                b = cell.axis(order[i + 1])
                if a.damping > b.damping:
                    assert a.rate >= b.rate - 0.01
