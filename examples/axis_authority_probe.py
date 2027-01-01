"""Probe: does the damping ordering of per-axis authority transfer out of regime? (DEP-021)

Iteration-046 measured the band filter's per-axis intervention rate at one
registered point — band 0.8, §2 i.i.d. noise, ``signal ~ U(-0.5, 0.5)`` — and
found that the eight axes are hit at 10.15%–15.56%, ordered by ``axis.damping``
(Spearman rho = -0.905).  Eight points in one regime can be ordered by almost
anything, so DEP-021 asks the exit question:

    does the damping ordering predict per-axis authority *out of regime*
    (a different band width, different drive statistics)?

Pre-registered question (declared before the run):

    In every (band, drive) cell of the grid below, is the per-axis intervention
    rate ordered by ``axis.damping`` the same way it is in the registered cell?

Decision rule (pre-registered):

    For each cell, rho = Spearman(damping, per-axis intervention rate),
    two-sided permutation p (exact over the 8! rate permutations, 8 axes).

    TRANSFERS  iff  |rho| >= 0.90 with rho < 0 in every cell
                    AND no pair of axes whose dampings differ by >= 0.10
                    reverses order in any cell.
    Otherwise  =>  the ordering is regime-dependent; per-axis authority has to
                   be measured in the regime it is used in.

Grid (4 cells, 20 seeds x 400 ticks each — the registered seed/ticks budget):

    band 0.8, i.i.d. ±0.5      (the iteration-046 cell, re-measured here)
    band 0.8, coherent ±0.5    (shared shock per tick)
    band 1.0, i.i.d. ±0.5      (wider band: the clip no longer binds at 0.8)
    band 1.0, coherent ±0.5

Also measured per cell (secondary, not part of the decision rule): the
candidate predictors "room" (1 - damping, identical ranking to damping),
"room / band width" (the step reach relative to the band), the per-axis SE
across seeds, and the pairwise order agreement between cells (Spearman and
Kendall tau on the rate vectors, plus the list of discordant pairs).

Usage:
    python examples/axis_authority_probe.py --ticks 400 --seeds 20
    python examples/axis_authority_probe.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, stdev

from isonome.equilibrium import EquilibriumEngine, Feedback, TensionSafetyFilter
from isonome.types import Pillar
from isonome.utils.rankstats import kendall_tau, permutation_p, spearman

#: §2 noise regime: uniform(-amp, amp) per axis per tick.
REGISTERED_AMP = 0.5
REGISTERED_TICKS = 400
REGISTERED_SEEDS = 20
REGISTERED_BAND = 0.8

#: |rho| floor for "the ordering transfers".
RHO_FLOOR = 0.90

#: Damping gap above which a pair reversal counts against transfer.
DAMPING_GAP = 0.10


def _ids(engine: EquilibriumEngine) -> list[str]:
    return sorted(engine._axes)


@dataclass(frozen=True)
class AxisAuthority:
    """One axis's measured authority in one cell."""

    axis_id: str
    damping: float
    room: float
    band_width: float
    rate: float
    se: float
    count: int


@dataclass(frozen=True)
class CellResult:
    """One (band, drive) cell: per-axis rates and the rank correlations."""

    band: float
    drive: str
    amp: float
    ticks: int
    seeds: int
    steps: int
    interventions: int
    axes: tuple[AxisAuthority, ...]
    rho_damping: float | None
    rho_damping_p: float | None
    rho_room_over_width: float | None

    @property
    def intervention_rate(self) -> float:
        return self.interventions / self.steps if self.steps else 0.0

    def axis(self, axis_id: str) -> AxisAuthority:
        for axis in self.axes:
            if axis.axis_id == axis_id:
                return axis
        raise KeyError(axis_id)

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(
            a.axis_id for a in sorted(self.axes, key=lambda a: (-a.rate, a.axis_id))
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "band": self.band,
            "drive": self.drive,
            "amp": self.amp,
            "ticks": self.ticks,
            "seeds": self.seeds,
            "steps": self.steps,
            "interventions": self.interventions,
            "intervention_rate": self.intervention_rate,
            "rho_damping": self.rho_damping,
            "rho_damping_p": self.rho_damping_p,
            "rho_room_over_width": self.rho_room_over_width,
            "order": list(self.order),
            "axes": {
                a.axis_id: {
                    "rate": a.rate,
                    "se": a.se,
                    "count": a.count,
                    "damping": a.damping,
                    "room": a.room,
                    "band_width": a.band_width,
                }
                for a in self.axes
            },
        }


@dataclass(frozen=True)
class Reversal:
    """A pair of axes ordered differently in two cells."""

    pair: tuple[str, str]
    damping_gap: float
    gap_ge_threshold: bool
    rates_a: tuple[float, float]
    rates_b: tuple[float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "pair": list(self.pair),
            "damping_gap": self.damping_gap,
            "gap_ge_threshold": self.gap_ge_threshold,
            "rates_a": list(self.rates_a),
            "rates_b": list(self.rates_b),
        }


@dataclass(frozen=True)
class AcrossCells:
    """Pairwise agreement between two cells' per-axis rate vectors."""

    cells: tuple[str, str]
    spearman_rates: float | None
    kendall_rates: float | None
    reversals: tuple[tuple[str, str], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cells": list(self.cells),
            "spearman_rates": self.spearman_rates,
            "kendall_rates": self.kendall_rates,
            "reversals": [list(r) for r in self.reversals],
        }


@dataclass(frozen=True)
class Decision:
    """The pre-registered decision over all cells."""

    rho_ok: bool
    reversals: tuple[Reversal, ...]
    reversals_ge_gap: tuple[Reversal, ...]
    across_cells: tuple[AcrossCells, ...]

    @property
    def verdict(self) -> str:
        return (
            "TRANSFERS"
            if self.rho_ok and not self.reversals_ge_gap
            else "REGIME-DEPENDENT"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "rho_ok": self.rho_ok,
            "rho_floor": RHO_FLOOR,
            "damping_gap": DAMPING_GAP,
            "verdict": self.verdict,
            "reversals": [r.to_dict() for r in self.reversals],
            "reversals_ge_gap": [r.to_dict() for r in self.reversals_ge_gap],
            "across_cells": [a.to_dict() for a in self.across_cells],
        }


def _run_seed(
    seed: int,
    ticks: int,
    amp: float,
    coherent: bool,
    band: float,
) -> tuple[dict[str, int], int, int]:
    """One seed, one arm: per-axis intervention counts, steps, interventions."""
    engine = EquilibriumEngine(enable_event_log=True, event_log_max_events=50_000)
    engine.attach_safety_filter(TensionSafetyFilter(band=band, mode="project"))
    rng = random.Random(seed)
    ids = _ids(engine)
    for _ in range(ticks):
        shared = rng.uniform(-amp, amp)
        signals = {a: (shared if coherent else rng.uniform(-amp, amp)) for a in ids}
        engine.apply_feedback_batch(
            [
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=a,
                    signal=signals[a],
                    confidence=1.0,
                    reason="axis authority probe",
                )
                for a in ids
            ]
        )
    return (
        dict(engine.filter_interventions_by_axis),
        engine.filter_steps,
        engine.filter_interventions,
    )


def run_cell(
    band: float,
    coherent: bool,
    *,
    amp: float,
    ticks: int,
    seeds: int,
) -> CellResult:
    """Run one (band, drive) cell and return per-axis rates with SEs."""
    per_seed: dict[str, list[float]] = {}
    totals: dict[str, int] = {}
    steps = interventions = 0
    for seed in range(seeds):
        by_axis, seed_steps, seed_interventions = _run_seed(
            seed, ticks, amp, coherent, band
        )
        steps += seed_steps
        interventions += seed_interventions
        for axis_id, count in by_axis.items():
            per_seed.setdefault(axis_id, []).append(count / ticks)
            totals[axis_id] = totals.get(axis_id, 0) + count

    engine = EquilibriumEngine()
    safety_filter = TensionSafetyFilter(band=band, mode="project")
    ids = _ids(engine)

    axes: list[AxisAuthority] = []
    for axis_id in ids:
        samples = per_seed.get(axis_id, [])
        samples = samples + [0.0] * (seeds - len(samples))
        axis = engine._axes[axis_id]
        lo, hi = safety_filter.band_bounds(axis)
        axes.append(
            AxisAuthority(
                axis_id=axis_id,
                damping=axis.damping,
                room=1.0 - axis.damping,
                band_width=hi - lo,
                rate=mean(samples),
                se=stdev(samples) / math.sqrt(seeds) if seeds > 1 else 0.0,
                count=totals.get(axis_id, 0),
            )
        )

    rates = [a.rate for a in axes]
    dampings = [a.damping for a in axes]
    ratio = [a.room / a.band_width for a in axes]
    return CellResult(
        band=band,
        drive="coherent" if coherent else "iid",
        amp=amp,
        ticks=ticks,
        seeds=seeds,
        steps=steps,
        interventions=interventions,
        axes=tuple(axes),
        rho_damping=spearman(dampings, rates),
        rho_damping_p=permutation_p(dampings, rates),
        rho_room_over_width=spearman(ratio, rates),
    )


def pair_reversals(cell_a: CellResult, cell_b: CellResult) -> list[Reversal]:
    """Pairs of axes ordered differently in two cells, with their damping gap."""
    by_id_a = {a.axis_id: a for a in cell_a.axes}
    by_id_b = {a.axis_id: a for a in cell_b.axes}
    ids = sorted(by_id_a)
    out: list[Reversal] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            ra, rb = by_id_a[a].rate, by_id_a[b].rate
            ha, hb = by_id_b[a].rate, by_id_b[b].rate
            sign_a = (ra > rb) - (ra < rb)
            sign_b = (ha > hb) - (ha < hb)
            gap = abs(by_id_a[a].damping - by_id_a[b].damping)
            if sign_a != 0 and sign_b != 0 and sign_a != sign_b:
                out.append(
                    Reversal(
                        pair=(a, b),
                        damping_gap=gap,
                        # 1e-9: damping values are decimal steps (0.60 - 0.50
                        # is 0.09999999999999998), a bare >= would miss the cut
                        gap_ge_threshold=gap >= DAMPING_GAP - 1e-9,
                        rates_a=(ra, rb),
                        rates_b=(ha, hb),
                    )
                )
    return out


def decide(cells: Sequence[CellResult]) -> Decision:
    """Apply the pre-registered decision rule to the measured cells."""
    rho_ok = all(
        c.rho_damping is not None and c.rho_damping <= -RHO_FLOOR for c in cells
    )
    reversals: list[Reversal] = []
    across: list[AcrossCells] = []
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            revs = pair_reversals(cells[i], cells[j])
            reversals.extend(revs)
            ids = sorted(a.axis_id for a in cells[i].axes)
            ra = [cells[i].axis(a).rate for a in ids]
            rb = [cells[j].axis(a).rate for a in ids]
            across.append(
                AcrossCells(
                    cells=(
                        f"{cells[i].band}/{cells[i].drive}",
                        f"{cells[j].band}/{cells[j].drive}",
                    ),
                    spearman_rates=spearman(ra, rb),
                    kendall_rates=kendall_tau(ra, rb),
                    reversals=tuple(r.pair for r in revs),
                )
            )
    big = tuple(r for r in reversals if r.gap_ge_threshold)
    return Decision(
        rho_ok=rho_ok,
        reversals=tuple(reversals),
        reversals_ge_gap=big,
        across_cells=tuple(across),
    )


def _fmt(rho: float | None) -> str:
    return f"{rho:+.3f}" if rho is not None else "   n/a"


def _fmt_p(p: float | None) -> str:
    return f"{p:.4f}" if p is not None else "  n/a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=REGISTERED_TICKS)
    parser.add_argument("--seeds", type=int, default=REGISTERED_SEEDS)
    parser.add_argument("--json", action="store_true", help="print raw JSON only")
    args = parser.parse_args()

    grid = [
        (REGISTERED_BAND, False),
        (REGISTERED_BAND, True),
        (1.0, False),
        (1.0, True),
    ]
    cells = [
        run_cell(band, coherent, amp=REGISTERED_AMP, ticks=args.ticks, seeds=args.seeds)
        for band, coherent in grid
    ]
    decision = decide(cells)

    if args.json:
        print(
            json.dumps(
                {
                    "cells": [c.to_dict() for c in cells],
                    "decision": decision.to_dict(),
                },
                indent=2,
            )
        )
        return

    print(
        "== does the damping ordering of per-axis authority transfer out of regime? =="
    )
    print(
        f"band filter, project mode, amp={REGISTERED_AMP}, ticks={args.ticks}, "
        f"seeds={args.seeds}; rho floor {RHO_FLOOR}, damping gap {DAMPING_GAP}"
    )
    for cell in cells:
        print(
            f"\n[band {cell.band} / {cell.drive}] aggregate rate "
            f"{cell.intervention_rate:.4%}"
        )
        print(
            f"  rho(damping, rate) = {_fmt(cell.rho_damping)}  "
            f"perm p = {_fmt_p(cell.rho_damping_p)}  "
            f"rho(room/band_width, rate) = {_fmt(cell.rho_room_over_width)}"
        )
        for axis_id in cell.order:
            g = cell.axis(axis_id)
            print(
                f"  {axis_id:22s} damping {g.damping:.2f}  room {g.room:.2f}  "
                f"band {g.band_width:.2f}  rate {g.rate:.4%}  se {g.se:.4%}"
            )

    print("\n[pairwise agreement between cells]")
    for row in decision.across_cells:
        print(
            f"  {row.cells[0]:18s} vs {row.cells[1]:18s} "
            f"spearman {_fmt(row.spearman_rates)}  kendall {_fmt(row.kendall_rates)}  "
            f"reversals {list(row.reversals)}"
        )
    print("\n[pre-registered decision]")
    print(f"  rho <= -{RHO_FLOOR} in every cell: {decision.rho_ok}")
    print(
        f"  reversals: {len(decision.reversals)} "
        f"({len(decision.reversals_ge_gap)} with damping gap >= {DAMPING_GAP})"
    )
    for r in decision.reversals:
        print(
            f"    {r.pair[0]} vs {r.pair[1]}: damping gap {r.damping_gap:.2f} "
            f"({r.rates_a} -> {r.rates_b})"
        )
    print(f"  verdict: {decision.verdict}")
    print(
        "  exit answer: "
        + (
            "the damping ordering transfers across band and drive; a damping-keyed "
            "predictor is rank-justified out of regime (level still needs the band and drive)."
            if decision.verdict == "TRANSFERS"
            else "the damping ordering does NOT transfer across band and drive; per-axis "
            "authority must be measured in the regime it is used in."
        )
    )


if __name__ == "__main__":
    main()
