"""Slow-mode axis selection — framework-side derivation of fleet axis weights.

DEP-013 (see research/multi-agent-equilibrium.md §Design sketch, "share a
subset of axes ranked by relaxation time x perturbation frequency; never
fleet-mean all 8").  ``FleetTensionView.weighted_deviation`` is only a
slow-mode number if the caller supplies ``axis_weights``; before this module
the only implementation of that selection rule lived in the dashboard
(``dashboard/server.py::extract_fleet_state``), so every other caller silently
degraded to a plain mean (``plain_mean_equivalent=True``).

The rule (dashboard's reference implementation, corrected — see below):

1. Per axis, the *mean reversal rate* over the contributing agents:
   ``mean_i velocity_tracker_i.get_reversal_rate(axis)``.  An agent with no
   velocity tracker contributes 0.0, and a tracker with fewer than three
   position samples also reads 0.0 for every axis.
2. ``median_rate`` is the standard median of the rates: the middle value for
   an odd axis count, the mean of the two middle values for an even one.
3. ``selected = [a for a in axes if rate[a] <= median_rate]`` — the slow half.
4. ``weight[a] = 1 / (1 + rate[a])`` for selected axes, 0.0 otherwise,
   normalised so the selected weights sum to 1.0.

**Correction to the dashboard's original rule (iteration-047).**  The
dashboard's ``extract_fleet_state`` took the *upper* median
(``sorted(rates)[n // 2]``) and selected ``rate <= median``.  On an even axis
count that is the ``(n/2 + 1)``-th smallest rate, so it selects ``n/2 + 1``
axes on distinct rates (5 of 8, not 4) and — worse — collapses to *all* axes on
a clean ``n/2`` / ``n/2`` split: with four slow axes at 0.0 and four fast axes
at 1.0 the sorted list is ``[0,0,0,0,1,1,1,1]``, index 4 is ``1.0``, and every
axis passes ``rate <= 1.0``.  Measured in ``examples/slow_mode_probe.py``
(control regime, alternating vs constant-bias axes): the old rule selected
8/8 axes on all 5 seeds — the one case where a slow-mode subset exists at all.
The standard median fixes it (the same control selects exactly the 4 slow
axes, 5/5 seeds).  The dashboard now calls this helper instead of
re-implementing the cut, so the two surfaces cannot disagree again.

Two consequences a consumer must not misread, both reported rather than
hidden:

- **An unfed fleet is a plain mean.**  Fresh agents have reversal rate 0.0 on
  every axis, so every axis ties at the median, is selected, and gets weight
  ``1/n``.  ``SlowModeSelection.uniform_weights`` is True in that case and the
  view flags ``plain_mean_equivalent``; a derived weighting is not, by itself,
  evidence that a slow-mode subset exists.
- **A tie at the cut is not a subset.**  If rates tie at the boundary rate the
  selected set contains more than half the axes (worst case all of them), so a
  caller reading "selected" as "the slow half" must look at
  ``ties_at_boundary`` / ``n_selected`` / ``clean_split``.

Pure read: this module reads engines and their velocity trackers and writes
nothing.  No controller is touched and ``coupling_w`` stays 0.0 — a derived
weighting is an *observation* selection, not a fleet controller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from isonome.types import TensionID

__all__ = ["SlowModeSelection", "slow_mode_weights"]


@dataclass(frozen=True)
class SlowModeSelection:
    """Result of :func:`slow_mode_weights`: rates, the cut, and the weights.

    Attributes:
        rates: mean reversal rate per axis over the contributing agents.
        counts: how many agents contributed a rate to each axis (the
            denominator of ``rates``; a single-agent rate is noisier than a
            five-agent one).
        median_rate: the cut used for selection (standard median: middle value
            for an odd axis count, mean of the two middle values for an even
            one — not the upper median of the pre-iter-047 dashboard rule).
        selected: axes with ``rate <= median_rate``, in sorted axis order.
        weights: normalised slow-mode weight per axis (0.0 for unselected).
        n_agents: agents that contributed (exposed an engine and a snapshot).
        skipped_agents: agents skipped because they exposed no engine.
    """

    rates: Mapping[TensionID, float] = field(default_factory=dict)
    counts: Mapping[TensionID, int] = field(default_factory=dict)
    median_rate: float = 0.0
    selected: tuple[TensionID, ...] = ()
    weights: Mapping[TensionID, float] = field(default_factory=dict)
    n_agents: int = 0
    skipped_agents: int = 0

    @property
    def axis_ids(self) -> tuple[TensionID, ...]:
        return tuple(self.rates)

    @property
    def n_axes(self) -> int:
        return len(self.rates)

    @property
    def n_selected(self) -> int:
        return len(self.selected)

    @property
    def fast_axes(self) -> tuple[TensionID, ...]:
        """Axes excluded from the aggregate (weight 0.0)."""
        chosen = set(self.selected)
        return tuple(a for a in self.rates if a not in chosen)

    @property
    def boundary_rate(self) -> float:
        """The highest selected rate — the value the cut actually fell on."""
        if not self.selected:
            return 0.0
        return max(self.rates[a] for a in self.selected)

    @property
    def ties_at_boundary(self) -> int:
        """How many axes share the boundary rate (1 == the cut is unambiguous)."""
        if not self.selected:
            return 0
        boundary = self.boundary_rate
        return sum(1 for r in self.rates.values() if r == boundary)

    @property
    def rate_spread(self) -> float:
        """max rate - min rate across axes (0.0 for an empty or flat fleet)."""
        if not self.rates:
            return 0.0
        return max(self.rates.values()) - min(self.rates.values())

    @property
    def clean_split(self) -> bool:
        """True when the cut is unambiguous and the slow half is half.

        ``n_selected == ceil(n_axes / 2)`` and exactly one axis holds the
        boundary rate: no tie widened the selection, so "selected" really is
        "the slow half".  False for a fully tied (uniform) fleet and for any
        cut that swallowed a tie.
        """
        return self.ties_at_boundary == 1 and self.n_selected == (self.n_axes + 1) // 2

    @property
    def uniform_weights(self) -> bool:
        """True when the weighting is numerically a plain mean over all axes.

        Every axis selected and every weight equal.  This is the honest state
        of a fleet whose trackers have no history yet (all rates 0.0) and of a
        fleet whose rates are exactly equal.
        """
        if not self.rates or len(self.selected) != self.n_axes:
            return False
        values = [self.weights.get(a, 0.0) for a in self.rates]
        return (max(values) - min(values)) <= 1e-12

    def as_weights(self) -> dict[TensionID, float]:
        """Plain dict of the derived weights (what ``axis_weights`` expects)."""
        return dict(self.weights)

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable view for dashboards and audits."""
        return {
            "rule": "median_reversal_rate_split",
            "n_agents": self.n_agents,
            "skipped_agents": self.skipped_agents,
            "n_axes": self.n_axes,
            "n_selected": self.n_selected,
            "median_rate": self.median_rate,
            "boundary_rate": self.boundary_rate,
            "ties_at_boundary": self.ties_at_boundary,
            "clean_split": self.clean_split,
            "rate_spread": self.rate_spread,
            "uniform_weights": self.uniform_weights,
            "selected": list(self.selected),
            "fast_axes": list(self.fast_axes),
            "rates": {a: float(r) for a, r in self.rates.items()},
            "counts": {a: int(c) for a, c in self.counts.items()},
            "weights": {a: float(w) for a, w in self.weights.items()},
        }


def slow_mode_weights(
    agents: Sequence[Any],
    *,
    axis_ids: Sequence[TensionID] | None = None,
) -> SlowModeSelection:
    """Derive slow-mode axis weights from a fleet of agents (DEP-013).

    Args:
        agents: objects exposing ``engine`` (an ``EquilibriumEngine``).  An
            agent without an engine — or without ``engine.snapshot``, the same
            skip rule ``FleetTensionView.from_agents`` uses — is skipped and
            counted in ``skipped_agents`` rather than raising.
        axis_ids: optional restriction of the axis set.  Only ids that at
            least one contributing engine actually has are kept, so a
            restriction can never *introduce* an axis with an artificial rate
            of 0.0 that would win the selection by default.

    Returns:
        A frozen ``SlowModeSelection``.
    """
    agent_list = list(agents)
    rate_sum: dict[TensionID, float] = {}
    counts: dict[TensionID, int] = {}
    contributing = 0
    skipped = 0

    for agent in agent_list:
        engine = getattr(agent, "engine", None)
        if engine is None or not hasattr(engine, "snapshot"):
            skipped += 1
            continue
        contributing += 1
        tracker = getattr(engine, "velocity_tracker", None)
        engine_axes = engine.axes
        if callable(engine_axes):  # tolerate a method-shaped engine
            engine_axes = engine_axes()
        for axis in engine_axes:
            axis_id = axis.id
            rate = (
                float(tracker.get_reversal_rate(axis_id))
                if tracker is not None
                else 0.0
            )
            rate_sum[axis_id] = rate_sum.get(axis_id, 0.0) + rate
            counts[axis_id] = counts.get(axis_id, 0) + 1

    ids = sorted(rate_sum)
    if axis_ids is not None:
        allowed = set(axis_ids)
        ids = [a for a in ids if a in allowed]

    rates = {a: rate_sum[a] / counts[a] for a in ids}
    sorted_rates = sorted(rates.values())
    n_axes = len(sorted_rates)
    if n_axes == 0:
        median_rate = 0.0
    elif n_axes % 2 == 1:
        median_rate = sorted_rates[n_axes // 2]
    else:
        median_rate = 0.5 * (sorted_rates[n_axes // 2 - 1] + sorted_rates[n_axes // 2])
    selected = tuple(a for a in ids if rates[a] <= median_rate)

    raw = {a: (1.0 / (1.0 + rates[a])) if a in set(selected) else 0.0 for a in ids}
    total = sum(raw.values())
    weights = {a: (raw[a] / total) if total > 0.0 else 0.0 for a in ids}

    return SlowModeSelection(
        rates=rates,
        counts={a: counts[a] for a in ids},
        median_rate=median_rate,
        selected=selected,
        weights=weights,
        n_agents=contributing,
        skipped_agents=skipped,
    )
