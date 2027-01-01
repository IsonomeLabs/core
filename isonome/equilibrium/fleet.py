"""Fleet-level tension view — read-only aggregation over N ``TensionSnapshot``s.

DEP-011, phase 1 (see research/multi-agent-equilibrium.md §Proposed design
sketch).  Every ``IsonomeAgent`` owns a private ``EquilibriumEngine``; nothing
in the framework aggregates tension state across agents, so "my axis is off"
and "the shared resource is exhausted" are indistinguishable.  This module is
the observation surface only: it reads snapshots, computes aggregates, and
writes to NOTHING.

Three things the literature says must not be conflated are kept apart:

- **medium**  — the shared saturable medium.  Per axis, ``medium_saturation``
  is a normalised load Ω_a = mean_i |position_i - default_i| / envelope.
  Ω_a ≥ 1.0 means the fleet's *aggregate occupancy* of that axis exceeds the
  viability envelope (the "common stomach" is full).  Unsigned: it measures
  load, not direction.
- **coupled** — ``fleet_deviation`` is the signed per-axis mean of
  (position - default).  The *aggregate scalar* over axes is
  ``weighted_deviation()``, weighted by ``axis_weights`` so a fast/oscillating
  axis cannot dominate a fleet verdict.  When no weights are supplied the
  weights are uniform and ``plain_mean_equivalent`` is reported True — a
  caller must not read that number as a slow-mode aggregate.
- **offsets** — per-agent ``default_position`` is carried, never averaged.
  ``offsets()`` returns the per-agent set points; the fleet mean of them is
  reported alongside for contrast only.  Coupling must not overwrite a
  per-agent set point (Yoon 2015: coupling stabilises, it cannot homogenise).

``coupling_w`` defaults to 0.0 so that nothing in this module changes the
single-agent behaviour of ``EquilibriumEngine``.  ``coupled_drive()`` is a pure
computation of the proposed drive term (own_dev + w * fleet_dev) for
experiments; it is never applied by the framework.

Fleet verdicts must be relative, not absolute: in a measured 3-agent fleet the
plain mean RMS stress crossed the single-agent stuck threshold with only one
biased member (dashboard role-B finding, 2026-12-31).  This view therefore
reports mean-vs-worst gaps, worst-agent attribution and per-axis spread
instead of a single absolute threshold.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeAlias

from isonome.equilibrium.descriptor import AgentDescriptor, DescriptorSnapshot
from isonome.equilibrium.slow_mode import SlowModeSelection, slow_mode_weights
from isonome.types import TensionAxis, TensionID, TensionSnapshot

__all__ = [
    "FLEET_HIDDEN_GAP",
    "FleetTensionView",
]

#: Anything the aggregate can be built over: a full ``TensionSnapshot`` or a
#: snapshot-shaped ``DescriptorSnapshot`` projected from an ``AgentDescriptor``
#: (DEP-017 phase 1).  Every aggregate goes through this one code path.
FleetMember: TypeAlias = TensionSnapshot | DescriptorSnapshot

#: mean-vs-worst deviation gap that counts as a hidden outlier (same rule the
#: dashboard fleet panel uses; a plain mean is a rank-1 projector).
FLEET_HIDDEN_GAP = 0.10

#: How an axis entry is keyed when a snapshot carries no agent_id.
_ANON_PREFIX = "unidentified"


def _label(snapshot: FleetMember, index: int) -> str:
    """Stable per-snapshot label: agent_id if present, else an explicit hole."""
    if snapshot.agent_id is None or str(snapshot.agent_id) == "":
        return f"{_ANON_PREFIX}-{index}"
    return str(snapshot.agent_id)


def _axis_map(snapshot: FleetMember) -> dict[TensionID, TensionAxis]:
    return {axis.id: axis for axis in snapshot.axes}


def _agent_tick(agent: Any) -> int | None:
    """The agent's tick counter as a legal ``tick`` label, else ``None``.

    Accepts only a non-negative ``int`` (``bool`` rejected).  An agent that
    exposes no ``tick_count`` — or a never-ticked one reading 0 — is still a
    legal 0; a missing/foreign value is left as "unknown" rather than coerced.
    """
    tick = getattr(agent, "tick_count", None)
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        return None
    return tick


def _snapshot_tick(snapshot: FleetMember) -> int | None:
    """The agent tick a member snapshot was taken at, or ``None`` if unknown."""
    tick = getattr(snapshot, "tick", None)
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        return None
    return tick


@dataclass(frozen=True)
class FleetTensionView:
    """Read-only aggregate over a set of tension snapshots.

    Args:
        snapshots: one ``TensionSnapshot`` per fleet member.  Snapshots are
            frozen pydantic models and are never mutated.
        coupling_w: weight of the fleet deviation term.  Must be >= 0.
            Default 0.0 == single-agent behaviour, bit-identical.
        envelope: viability bound for the shared medium (Ω_sys).  Ω_a is
            ``mean|dev| / envelope``; must be > 0.
        axis_weights: relative weight per axis for ``weighted_deviation()``.
            Axes omitted from the mapping get weight 0; a weight of 0 excludes
            an axis from the aggregate entirely (that is how a slow-mode
            subset is expressed).  ``None`` means uniform over every axis and
            is flagged ``plain_mean_equivalent``.
        stale_dropped: number of snapshots already dropped by ``aged()``.
        skipped_agents: agents passed to ``from_agents()`` that exposed no
            engine and therefore contributed no snapshot.
        weights_source: where ``axis_weights`` came from — ``None`` (inferred:
            ``uniform_default`` when no map was given, ``caller`` otherwise),
            ``"derived_slow_mode"`` when ``from_agents(derive_weights=True)``
            computed it, or an explicit label.  Reported in ``summary()``.
        slow_mode: the ``SlowModeSelection`` that produced ``axis_weights``
            when the weights were derived (DEP-013); ``None`` otherwise.  The
            view never changes a derived selection — it reports the cut and
            the ties so a reader can see when "the slow half" is really a
            uniform or tie-inflated set.

    Logical time (DEP-026): ``cut()`` labels which ticks the members were read
    at (``min_tick`` / ``max_tick`` / ``skew`` / ``mixed`` / ``complete``) and
    is reported under ``summary()["cut"]``.  The tick is the *agent* tick
    counter, never the engine's event ordinal (DEP-025).  Nothing in the
    aggregate arithmetic reads it — a reading with no tick is reported as an
    incomplete cut, not silently treated as tick 0.
    """

    snapshots: tuple[FleetMember, ...] = ()
    coupling_w: float = 0.0
    envelope: float = 1.0
    axis_weights: Mapping[TensionID, float] | None = None
    stale_dropped: int = 0
    skipped_agents: int = 0
    weights_source: str | None = None
    slow_mode: SlowModeSelection | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.coupling_w) or self.coupling_w < 0.0:
            raise ValueError("coupling_w must be a finite value >= 0.0")
        if not math.isfinite(self.envelope) or self.envelope <= 0.0:
            raise ValueError("envelope must be a finite value > 0.0")
        if self.axis_weights is not None:
            for axis_id, weight in self.axis_weights.items():
                if not math.isfinite(weight) or weight < 0.0:
                    raise ValueError(
                        f"axis weight for {axis_id!r} must be finite and >= 0.0"
                    )

    # ── construction ────────────────────────────────────────────────

    @classmethod
    def from_agents(
        cls,
        agents: Sequence[Any],
        *,
        coupling_w: float = 0.0,
        envelope: float = 1.0,
        axis_weights: Mapping[TensionID, float] | None = None,
        derive_weights: bool = False,
        trigger: str | None = "fleet_view",
    ) -> FleetTensionView:
        """Build a view by reading ``agent.engine.snapshot()`` off each agent.

        Pure read: ``EquilibriumEngine.snapshot`` constructs a frozen
        ``TensionSnapshot`` from the current axis states and touches no
        controller.  Agents that expose no ``engine`` are skipped rather than
        raising, and counted in ``reciprocal()["skipped_agents"]``.

        With ``derive_weights=True`` (DEP-013) the slow-mode axis weights are
        computed from the agents' own velocity trackers by
        ``isonome.equilibrium.slow_mode.slow_mode_weights`` instead of being
        supplied by the caller — the derivation the dashboard fleet panel
        used to own.  ``axis_weights`` and ``derive_weights=True`` are
        mutually exclusive (a caller decision and a derivation cannot both be
        the weight source); the selection is kept on the view as
        ``slow_mode`` and reported under ``weights_source ==
        "derived_slow_mode"``.
        """
        if derive_weights and axis_weights is not None:
            raise ValueError(
                "pass either axis_weights or derive_weights=True, not both"
            )
        selection: SlowModeSelection | None = None
        if derive_weights:
            selection = slow_mode_weights(agents)
            axis_weights = selection.as_weights()
        snapshots: list[TensionSnapshot] = []
        for agent in agents:
            engine = getattr(agent, "engine", None)
            if engine is None or not hasattr(engine, "snapshot"):
                continue
            identity = getattr(agent, "identity", None)
            agent_id = getattr(identity, "id", None) if identity is not None else None
            snap = engine.snapshot(
                agent_id=str(agent_id) if agent_id is not None else None,
                trigger=trigger,
            )
            # DEP-026: label the capture with the agent's tick, not the
            # engine's event ordinal.  The engine cannot do this itself
            # (DEP-025), and a snapshot that already carries a tick keeps it.
            if getattr(snap, "tick", None) is None:
                tick = _agent_tick(agent)
                if tick is not None and hasattr(snap, "model_copy"):
                    snap = snap.model_copy(update={"tick": tick})
            snapshots.append(snap)
        view = cls(
            snapshots=tuple(snapshots),
            coupling_w=coupling_w,
            envelope=envelope,
            axis_weights=axis_weights,
            skipped_agents=len(agents) - len(snapshots),
            weights_source="derived_slow_mode" if selection is not None else None,
            slow_mode=selection,
        )
        return view

    @classmethod
    def from_descriptors(
        cls,
        descriptors: Sequence[AgentDescriptor],
        *,
        coupling_w: float = 0.0,
        envelope: float = 1.0,
        axis_weights: Mapping[TensionID, float] | None = None,
    ) -> FleetTensionView:
        """Build a view from bounded ``AgentDescriptor``s (DEP-017 phase 1).

        Each descriptor is projected onto a snapshot-shaped read view
        (``AgentDescriptor.to_snapshot``) and then goes through the identical
        per-axis code path as the snapshot construction, so the two routes
        cannot drift apart; the equivalence is pinned in
        ``tests/test_agent_descriptor.py``.

        ``slow_weights`` carried by a descriptor (DEP-013) are *not* applied
        as ``axis_weights``: the caller's weighting is the only weight source,
        so the snapshot and descriptor paths cannot silently disagree on which
        axes are selected.
        """
        return cls(
            snapshots=tuple(d.to_snapshot() for d in descriptors),
            coupling_w=coupling_w,
            envelope=envelope,
            axis_weights=axis_weights,
        )

    # ── membership / staleness ──────────────────────────────────────

    @property
    def n_snapshots(self) -> int:
        return len(self.snapshots)

    def labels(self) -> list[str]:
        """Per-snapshot agent labels in snapshot order."""
        return [_label(s, i) for i, s in enumerate(self.snapshots)]

    def aged(
        self,
        max_age_s: float,
        now: datetime | None = None,
    ) -> FleetTensionView:
        """Return a copy with snapshots older than ``max_age_s`` dropped.

        Gossip rule: any fleet signal must carry age, and stale peers are
        dropped rather than averaged in.  A snapshot exactly at the bound is
        kept; a snapshot with a timestamp in the future is kept (clock skew is
        not evidence of staleness).  ``stale_dropped`` accumulates.
        """
        if max_age_s < 0.0:
            raise ValueError("max_age_s must be >= 0.0")
        naive = any(s.timestamp.tzinfo is None for s in self.snapshots)
        if now is None:
            reference = datetime.now() if naive else datetime.now(tz=UTC)
        else:
            reference = now.replace(tzinfo=None) if naive else now
        kept: list[FleetMember] = []
        dropped = self.stale_dropped
        for snap in self.snapshots:
            ts = snap.timestamp.replace(tzinfo=None) if naive else snap.timestamp
            age = (reference - ts).total_seconds()
            if age > max_age_s:
                dropped += 1
            else:
                kept.append(snap)
        return FleetTensionView(
            snapshots=tuple(kept),
            coupling_w=self.coupling_w,
            envelope=self.envelope,
            axis_weights=self.axis_weights,
            stale_dropped=dropped,
            skipped_agents=self.skipped_agents,
            weights_source=self.weights_source,
            slow_mode=self.slow_mode,
        )

    # ── reciprocal (who answered) ───────────────────────────────────

    def reciprocal(self) -> dict[str, Any]:
        """Identity health of the aggregate: who contributed, who is missing.

        ``reciprocal`` = distinct identified agents / snapshots.  A duplicate
        agent_id silently double-counts one agent and biases every mean toward
        it, so the count is reported next to the numbers.
        """
        labels = self.labels()
        identified = [l for l in labels if not l.startswith(_ANON_PREFIX)]
        distinct = sorted(set(identified))
        n = len(labels)
        counts: dict[str, int] = {}
        for label in identified:
            counts[label] = counts.get(label, 0) + 1
        duplicates = sorted(k for k, v in counts.items() if v > 1)
        unidentified = n - len(identified)
        skipped = int(getattr(self, "skipped_agents", 0))
        return {
            "n_snapshots": n,
            "n_agents": len(distinct),
            "agents": distinct,
            "reciprocal": (len(distinct) / n) if n else 0.0,
            "duplicate_agent_ids": duplicates,
            "agent_ids_unique": bool(n) and unidentified == 0 and not duplicates,
            "unidentified_snapshots": unidentified,
            "skipped_agents": skipped,
            "stale_dropped": self.stale_dropped,
        }

    # ── logical time (DEP-026) ──────────────────────────────────────

    def cut(self) -> dict[str, Any]:
        """Logical-time label of this reading: which ticks the members were read at.

        There is no snapshot algorithm here and there does not need to be: a
        shared-nothing fleet has no inter-agent channels, so any set of
        per-agent reads is consistent for free.  What IS lost is simultaneity —
        the members were read at different ticks — and it is lost silently
        unless the cut is labelled.  This is that label:

        - ``min_tick`` / ``max_tick`` — the span of member tick counters.
        - ``skew`` — ``max_tick - min_tick`` (ticks, never seconds: a
          timestamp here is read time, so a timestamp skew is ~µs whatever the
          logical skew is).
        - ``mixed`` — ``skew > 0``: the aggregate mixes ticks and must not be
          acted on as if it were simultaneous.
        - ``complete`` — every member carries a tick.  A member with no tick
          (engine-built snapshot, legacy payload) cannot be placed in the cut,
          so the cut is reported as incomplete rather than silently treating
          the unknown as 0.
        - ``members`` — per-label tick (``None`` when unknown).

        Read-only: nothing in the aggregate arithmetic reads this.
        """
        labels = self.labels()
        members: dict[str, int | None] = {
            label: _snapshot_tick(snap) for label, snap in zip(labels, self.snapshots)
        }
        known = [t for t in members.values() if t is not None]
        missing = [label for label, t in members.items() if t is None]
        lo: int | None
        hi: int | None
        skew: int | None
        if known:
            lo, hi = min(known), max(known)
            skew = hi - lo
        else:
            lo = hi = skew = None
        mixed = bool(skew is not None and skew > 0)
        return {
            "unit": "agent_tick",
            "min_tick": lo,
            "max_tick": hi,
            "skew": skew,
            "mixed": mixed,
            "complete": bool(members) and not missing,
            "members": members,
            "missing_tick": missing,
            "note": (
                "tick is the agent tick counter (NOT the engine event ordinal); "
                "a mixed cut mixes ticks and must not be acted on as simultaneous"
            ),
        }

    # ── axes / weights ──────────────────────────────────────────────

    def axes(self) -> list[TensionID]:
        """Sorted union of every axis id seen in any snapshot."""
        seen: set[TensionID] = set()
        for snap in self.snapshots:
            seen.update(a.id for a in snap.axes)
        return sorted(seen)

    def weight_table(self) -> dict[TensionID, dict[str, Any]]:
        """Per-axis weight, its source, and whether it is actually selected."""
        ids = self.axes()
        if self.axis_weights is None:
            raw = {a: 1.0 for a in ids}
            source = "uniform_default"
        else:
            raw = {a: float(self.axis_weights.get(a, 0.0)) for a in ids}
            source = self.weights_source or "caller"
        # Unknown axis ids in the caller's map are reported, not silently kept.
        unknown = sorted(
            a for a in (self.axis_weights or {}) if a not in set(ids)
        )
        total = sum(raw.values())
        out: dict[TensionID, dict[str, Any]] = {}
        for a in ids:
            out[a] = {
                "raw_weight": raw[a],
                "weight": (raw[a] / total) if total > 0 else 0.0,
                "selected": raw[a] > 0.0,
                "source": source,
            }
        result: dict[str, Any] = {
            "axes": out,
            "unknown_weight_axes": unknown,
            "total_raw_weight": total,
        }
        return result

    # ── the three separated quantities ──────────────────────────────

    def per_axis(self) -> dict[TensionID, dict[str, Any]]:
        """Per-axis aggregate.  All three quantities stay separated."""
        ids = self.axes()
        labels = self.labels()
        weights = self.weight_table()["axes"]
        out: dict[TensionID, dict[str, Any]] = {}
        for axis_id in ids:
            positions: list[float] = []
            defaults: list[float] = []
            signed: list[float] = []
            devs: list[float] = []
            contributors: list[str] = []
            for index, snap in enumerate(self.snapshots):
                axis = _axis_map(snap).get(axis_id)
                if axis is None:
                    continue
                pos = float(axis.position)
                default = float(axis.default_position)
                positions.append(pos)
                defaults.append(default)
                signed.append(pos - default)
                devs.append(abs(pos - default))
                contributors.append(labels[index])
            n = len(devs)
            if n == 0:
                out[axis_id] = {
                    "n_contributors": 0,
                    "mean_position": 0.0,
                    "min_position": 0.0,
                    "max_position": 0.0,
                    "spread": 0.0,
                    "mean_deviation": 0.0,
                    "worst_deviation": 0.0,
                    "worst_agent": None,
                    "hidden_gap": 0.0,
                    "mean_hides_worst": False,
                    "fleet_deviation": 0.0,
                    "medium_saturation": 0.0,
                    "saturation_exceeded": False,
                    "offsets": {},
                    "weight": weights[axis_id]["weight"],
                    "selected": weights[axis_id]["selected"],
                }
                continue
            worst_index = max(range(n), key=lambda i: devs[i])
            mean_dev = sum(devs) / n
            worst_dev = devs[worst_index]
            gap = worst_dev - mean_dev
            mean_hides = bool(
                (worst_dev >= self.envelope and mean_dev < self.envelope)
                or gap >= FLEET_HIDDEN_GAP
            )
            saturation = mean_dev / self.envelope
            out[axis_id] = {
                "n_contributors": n,
                "mean_position": sum(positions) / n,
                "min_position": min(positions),
                "max_position": max(positions),
                "spread": max(positions) - min(positions),
                "mean_deviation": mean_dev,
                "worst_deviation": worst_dev,
                "worst_agent": contributors[worst_index],
                "hidden_gap": gap,
                "mean_hides_worst": mean_hides,
                "fleet_deviation": sum(signed) / n,
                "medium_saturation": saturation,
                "saturation_exceeded": saturation >= 1.0,
                "offsets": {
                    contributors[i]: float(defaults[i]) for i in range(n)
                },
                "mean_default_position": sum(defaults) / n,
                "weight": weights[axis_id]["weight"],
                "selected": weights[axis_id]["selected"],
            }
        return out

    def fleet_deviation(self) -> dict[TensionID, float]:
        """Signed per-axis mean of (position - default) across snapshots."""
        return {
            axis_id: state["fleet_deviation"]
            for axis_id, state in self.per_axis().items()
        }

    def medium_saturation(self) -> dict[TensionID, float]:
        """Normalised per-axis load Ω_a = mean|dev| / envelope (unsigned)."""
        return {
            axis_id: state["medium_saturation"]
            for axis_id, state in self.per_axis().items()
        }

    def offsets(self) -> dict[TensionID, dict[str, float]]:
        """Per-agent set points, carried by agent — never averaged."""
        return {
            axis_id: dict(state["offsets"])
            for axis_id, state in self.per_axis().items()
        }

    def weighted_deviation(self) -> float:
        """Scalar |fleet deviation| weighted over the selected axis subset.

        Sum_a w_a * |fleet_deviation_a| / Sum_a w_a.  When no weights were
        supplied the weights are uniform and the result is a plain mean over
        all axes — flagged as such in ``summary()``.
        """
        table = self.weight_table()["axes"]
        per_axis = self.per_axis()
        total = sum(table[a]["weight"] for a in per_axis)
        if total <= 0.0:
            return 0.0
        return sum(
            table[a]["weight"] * abs(per_axis[a]["fleet_deviation"]) for a in per_axis
        ) / total

    # ── coupled drive (computed, never applied) ─────────────────────

    def coupled_drive(self, agent: str) -> dict[TensionID, float] | None:
        """Proposed drive term ``own_dev_a + w * fleet_dev_a`` for one agent.

        Pure computation for phase-3 experiments.  At ``coupling_w == 0.0``
        this is exactly the agent's own signed deviation, i.e. single-agent
        behaviour.  Nothing in the framework applies this value.
        """
        labels = self.labels()
        if agent not in labels:
            return None
        index = labels.index(agent)
        snap = self.snapshots[index]
        own = {a.id: float(a.position - a.default_position) for a in snap.axes}
        fleet = self.fleet_deviation()
        return {
            axis_id: own.get(axis_id, 0.0) + self.coupling_w * fleet.get(axis_id, 0.0)
            for axis_id in self.axes()
        }

    # ── serializable view ───────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Full JSON-serialisable view for dashboards and audits."""
        per_axis = self.per_axis()
        weights = self.weight_table()
        axes = self.axes()
        selected = [a for a in axes if per_axis[a]["selected"]]
        hidden = [a for a in axes if per_axis[a]["mean_hides_worst"]]
        exceeded = [a for a in axes if per_axis[a]["saturation_exceeded"]]

        # Fleet-level stress uses RMS over axes per agent, then reports the
        # mean AND the worst — never the mean alone.
        stresses: dict[str, float] = {}
        labels = self.labels()
        for index, snap in enumerate(self.snapshots):
            devs = [
                abs(float(a.position) - float(a.default_position)) for a in snap.axes
            ]
            stresses[labels[index]] = (
                math.sqrt(sum(d * d for d in devs) / len(devs)) if devs else 0.0
            )
        worst_agent = max(stresses, key=lambda k: stresses[k]) if stresses else None
        mean_stress = (sum(stresses.values()) / len(stresses)) if stresses else 0.0

        weights_source = (
            "uniform_default"
            if self.axis_weights is None
            else (self.weights_source or "caller")
        )
        # Numerically uniform == a plain mean over every axis, whatever the
        # source.  A caller-supplied map is still reported as False (a caller
        # map is a decision, not a default), which keeps `weights_source ==
        # "caller"` meaning "the caller chose these weights".
        table = weights["axes"]
        eff = [table[a]["weight"] for a in axes]
        uniform_effective = bool(eff) and (
            len(selected) == len(axes) and (max(eff) - min(eff)) <= 1e-12
        )
        return {
            "mode": "observation_only",
            "behaviour_changes": False,
            "coupling_w": float(self.coupling_w),
            "envelope": float(self.envelope),
            "note": (
                "read-only fleet tension view (DEP-011 phase 1): no controller "
                "is written; plain mean reported for contrast only"
            ),
            "n_snapshots": self.n_snapshots,
            "axes": axes,
            "selected_axes": selected,
            "weights_source": weights_source,
            "plain_mean_equivalent": (
                uniform_effective and weights_source != "caller"
            ),
            "slow_mode": (
                self.slow_mode.summary() if self.slow_mode is not None else None
            ),
            "unknown_weight_axes": weights["unknown_weight_axes"],
            "total_raw_weight": weights["total_raw_weight"],
            "weighted_deviation": self.weighted_deviation(),
            "reciprocal": self.reciprocal(),
            "cut": self.cut(),
            "per_axis": per_axis,
            "stress": {
                "mean_stress": mean_stress,
                "worst_agent": worst_agent,
                "worst_stress": stresses.get(worst_agent, 0.0) if worst_agent else 0.0,
                "hidden_gap": (
                    stresses[worst_agent] - mean_stress if worst_agent else 0.0
                ),
                "mean_hides_worst": bool(
                    worst_agent is not None
                    and (stresses[worst_agent] - mean_stress) >= FLEET_HIDDEN_GAP
                ),
                "per_agent": stresses,
            },
            "diagnostics": {
                "hidden_outlier_axes": hidden,
                "saturation_exceeded_axes": exceeded,
                "missing_axis_contributors": {
                    a: self.n_snapshots - per_axis[a]["n_contributors"]
                    for a in axes
                    if per_axis[a]["n_contributors"] != self.n_snapshots
                },
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return self.summary()
