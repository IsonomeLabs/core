"""The Equilibrium Engine — the heart of isonome.

Continuously balances competing agent tensions (explore/exploit,
speed/thoroughness, etc.) using information-theoretic feedback loops.

Architecture:
    Feedback signals from each pillar → PID-like adjustment →
    damped tension position updates → behavior modulation.

The engine operates as a homeostatic regulator: each tension axis
has a default position (set point), and feedback nudges the current
position. Damping prevents oscillation; learning_rate allows the
set point itself to adapt over time based on outcome signals.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Sequence

from isonome.types import (
    AgentState as AgentState,
    EquilibriumError as EquilibriumError,
    Feedback,
    Pillar,
    TensionAxis,
    TensionID,
    TensionOscillationError as TensionOscillationError,
    TensionSnapshot,
    now as now,
)
from isonome.equilibrium.velocity import TensionVelocityTracker
from isonome.equilibrium.cooldown import FeedbackCooldownManager
from isonome.equilibrium.event_log import (
    TensionEventLog as TensionEventLog,
    TensionEvent as TensionEvent,
    TensionEventType as TensionEventType,
)
from isonome.equilibrium.convergence import (
    ConvergenceDetector as ConvergenceDetector,
    ConvergenceStatus as ConvergenceStatus,
    ConvergenceRecord as ConvergenceRecord,
)
from isonome.equilibrium.restoring import MomentumRestoringForce
from isonome.equilibrium.descriptor import (
    DESCRIPTOR_MAX_BYTES as DESCRIPTOR_MAX_BYTES,
    AgentDescriptor as AgentDescriptor,
    DescriptorSnapshot as DescriptorSnapshot,
)
from isonome.equilibrium.fleet import (
    FLEET_HIDDEN_GAP as FLEET_HIDDEN_GAP,
    FleetTensionView as FleetTensionView,
)
from isonome.equilibrium.envelope import (
    DEFAULT_DEADBAND as DEFAULT_DEADBAND,
    EnvelopeAudit as EnvelopeAudit,
    EnvelopeSample as EnvelopeSample,
)
from isonome.equilibrium.safety_filter import (
    DEFAULT_BAND as DEFAULT_BAND,
    FilterResult as FilterResult,
    TensionSafetyFilter as TensionSafetyFilter,
)
from isonome.equilibrium.slow_mode import (
    SlowModeSelection as SlowModeSelection,
    slow_mode_weights as slow_mode_weights,
)


class PillarEquilibriumView:
    """Structured read-only view of equilibrium state for a single pillar.

    Provides a pillar with direct, organized access to its own tension axes,
    drift metrics, and cross-pillar influence — without needing external
    set_tension_profile() calls.

    This is the pull-side complement to the push-side Feedback mechanism:
    pillars push Feedback to the engine (changing state), and pull
    PillarEquilibriumView from the engine (reading state to modulate behavior).

    Architecture:

     ┌──────────────────┐
     │  EquilibriumEngine │
     │                    │
     │  view_for(pillar) │──→ PillarEquilibriumView
     │                    │     own_axes: {id: pos, ...}
     │                    │     other_axes: {id: pos, ...}
     │                    │     stress_level: float
     │                    │     drift: {id: float, ...}
     │                    │     oscillating: [id, ...]
     └──────────────────┘

    Mathematical foundation:

    Each pillar owns a subset of the 8 tension axes. The view decomposes:

    - **Own axes**: those belonging to this pillar — directly modulate behavior
    - **Cross-pillar influence**: axes from other pillars — indirectly affect
      decision-making (e.g., Cognition reads Praxis autonomy_safety to adjust
      plan risk tolerance)
    - **Stress level**: `σ = √(1/N × Σᵢ (pᵢ - dᵢ)²)` — RMS drift from
      homeostasis across ALL axes. High σ means the agent is in an unfamiliar
      or challenging situation.
    - **Axis drift**: per-axis `|pᵢ - dᵢ|` — how far each axis has moved
      from its learned set point.
    - **Oscillation warning**: axes with high recent variance — the system
      is receiving contradictory feedback and should exercise caution.

    Integration pattern:
    - BasePillar.bind_engine() stores a reference to the engine
    - BasePillar.process_queued() calls engine.view_for(self.pillar) at the
      start of each tick, storing the view as self._equilibrium_view
    - Pillar implementations read self._equilibrium_view instead of requiring
      external update_tension_profile() calls
    """

    __slots__ = (
    "_pillar",
    "_own_axes",
    "_cross_axes",
    "_all_positions",
    "_all_defaults",
    "_stress_level",
    "_drift",
    "_oscillating",
    "_oscillation_threshold",
    "_velocities",
    "_momentum_scores",
    "_oscillation_imminent",
    "_event_log",
    "_own_axis_ids",
    "_feedback_cooldown",
    "_health_scorer",
    "_engine_axes",
    "_engine_adaptive_damping",
    "_engine_velocity_tracker",
    "_engine_total_oscillation_events",
    "_convergence_status",
    )

    def __init__(
        self,
        pillar: Pillar,
        axes: dict[TensionID, TensionAxis],
        history: dict[TensionID, deque],
        oscillation_threshold: float,
        velocity_tracker: TensionVelocityTracker | None = None,
        event_log: TensionEventLog | None = None,
        feedback_cooldown: FeedbackCooldownManager | None = None,
        health_scorer: 'EquilibriumHealthScore | None' = None,
        _engine_axes: dict[TensionID, TensionAxis] | None = None,
        _engine_adaptive_damping: 'AdaptiveDampingController | None' = None,
        _engine_velocity_tracker: 'TensionVelocityTracker | None' = None,
        _engine_total_oscillation_events: int = 0,
        convergence_status: ConvergenceStatus | None = None,
        ):
        # Split axes into own and cross-pillar
        self._pillar = pillar
        self._own_axes: dict[TensionID, float] = {}
        self._cross_axes: dict[TensionID, float] = {}
        self._all_positions: dict[TensionID, float] = {}
        self._all_defaults: dict[TensionID, float] = {}
        self._drift: dict[TensionID, float] = {}
        self._oscillating: list[TensionID] = []
        self._oscillation_threshold = oscillation_threshold

        # Velocity data (empty dicts if no tracker)
        self._velocities: dict[TensionID, float] = {}
        self._momentum_scores: dict[TensionID, float] = {}
        self._oscillation_imminent: list[TensionID] = []

        # Event log for audit trail (None if disabled)
        self._event_log = event_log
        self._own_axis_ids: tuple[TensionID, ...] = ()

        # Feedback cooldown manager (None if disabled)
        self._feedback_cooldown = feedback_cooldown

        # Health scorer (None if disabled)
        self._health_scorer = health_scorer

        # Engine references for health score adapter interface
        self._engine_axes = _engine_axes if _engine_axes is not None else axes
        self._engine_adaptive_damping = _engine_adaptive_damping
        self._engine_velocity_tracker = _engine_velocity_tracker
        self._engine_total_oscillation_events = _engine_total_oscillation_events
        self._convergence_status = convergence_status

        for axis_id, axis in axes.items():
            pos = axis.position
            default = axis.default_position
            self._all_positions[axis_id] = pos
            self._all_defaults[axis_id] = default
            self._drift[axis_id] = abs(pos - default)

            if axis.pillar == pillar:
                self._own_axes[axis_id] = pos
            else:
                self._cross_axes[axis_id] = pos

            # Check oscillation
            hist = history.get(axis_id)
            if hist is not None and len(hist) >= 4:
                n = len(hist)
                mean = sum(hist) / n
                variance = sum((x - mean) ** 2 for x in hist) / n
                stddev = math.sqrt(variance)
                if stddev > oscillation_threshold:
                    self._oscillating.append(axis_id)

            # Populate velocity data if tracker available
            if velocity_tracker is not None:
                vel = velocity_tracker.get_velocity(axis_id)
                mom = velocity_tracker.get_momentum_score(axis_id)
                self._velocities[axis_id] = vel
                self._momentum_scores[axis_id] = mom
                if velocity_tracker.is_oscillation_imminent(axis_id):
                    self._oscillation_imminent.append(axis_id)

        # Populate own_axis_ids from the own_axes dict keys (for recent_events scoping)
        self._own_axis_ids = tuple(self._own_axes.keys())

        # Compute stress level (RMS drift from homeostasis)
        if self._drift:
            squared = sum(d ** 2 for d in self._drift.values())
            self._stress_level = math.sqrt(squared / len(self._drift))
        else:
            self._stress_level = 0.0

    # ── Properties ──────────────────────────────────────────────

    @property
    def pillar(self) -> Pillar:
        """Which pillar this view belongs to."""
        return self._pillar

    @property
    def own_axes(self) -> dict[TensionID, float]:
        """Positions of axes owned by this pillar: {axis_id: position}.

        These are the tensions the pillar directly controls and should
        use to modulate its own behavior.
        """
        return dict(self._own_axes)

    @property
    def cross_axes(self) -> dict[TensionID, float]:
        """Positions of axes from other pillars: {axis_id: position}.

        These indirectly affect the pillar's decision-making. For example,
        Cognition reads Praxis's autonomy_safety to adjust plan risk tolerance.
        """
        return dict(self._cross_axes)

    @property
    def all_positions(self) -> dict[TensionID, float]:
        """All axis positions regardless of pillar: {axis_id: position}."""
        return dict(self._all_positions)

    @property
    def all_defaults(self) -> dict[TensionID, float]:
        """All axis default positions: {axis_id: default_position}."""
        return dict(self._all_defaults)

    @property
    def stress_level(self) -> float:
        """RMS drift from homeostasis across all axes.

        σ = √(1/N × Σᵢ |pᵢ - dᵢ|²)

        Range: [0.0, ~1.0]. High values indicate the agent is far from
        its learned equilibrium — it may be in an unfamiliar situation
        or receiving contradictory feedback.
        """
        return self._stress_level

    @property
    def drift(self) -> dict[TensionID, float]:
        """Per-axis drift from homeostasis: {axis_id: |position - default|}."""
        return dict(self._drift)

    @property
    def oscillating(self) -> tuple[TensionID, ...]:
        """Axes currently oscillating beyond the threshold.

        An axis is oscillating if its recent position history has
        standard deviation > oscillation_threshold. This means
        the system is receiving contradictory feedback on this axis
        and should exercise caution in modulating behavior based on it.
        """
        return tuple(self._oscillating)

    @property
    def is_stressed(self) -> bool:
        """Whether the stress level exceeds the moderate threshold (0.3)."""
        return self._stress_level > 0.3

    @property
    def is_highly_stressed(self) -> bool:
        """Whether the stress level exceeds the critical threshold (0.5)."""
        return self._stress_level > 0.5

    @property
    def velocities(self) -> dict[TensionID, float]:
        """Per-axis velocity values: {axis_id: velocity}.

        Velocity is the rate of position change per tick. Positive values
        mean the axis is moving right on its pole spectrum, negative means
        moving left. Only populated when velocity tracking is enabled.
        """
        return dict(self._velocities)

    @property
    def momentum_scores(self) -> dict[TensionID, float]:
        """Per-axis momentum scores: {axis_id: momentum_score}.

        Positive = heading toward default (good), negative = drifting
        away (bad). Only populated when velocity tracking is enabled.
        """
        return dict(self._momentum_scores)

    @property
    def oscillation_imminent(self) -> tuple[TensionID, ...]:
        """Axes predicted to oscillate based on velocity reversal patterns.

        Unlike `oscillating` which reports post-hoc (stddev already high),
        this uses velocity reversal rates for early prediction. Only
        populated when velocity tracking is enabled.
        """
        return tuple(self._oscillation_imminent)

    @property
    def feedback_cooldown(self) -> FeedbackCooldownManager | None:
        """The feedback cooldown manager, or None if not enabled."""
        return self._feedback_cooldown

    @property
    def health_score(self) -> dict[str, Any] | None:
        """Equilibrium health score summary, or None if not enabled."""
        if self._health_scorer is None:
            return None
        return self._health_scorer.summary(self)

    @property
    def health_level(self) -> 'HealthLevel | None':
        """Equilibrium health level, or None if not enabled."""
        if self._health_scorer is None:
            return None
        return self._health_scorer.health_level(self)

    @property
    def convergence_status(self) -> ConvergenceStatus | None:
        """Current convergence status of the equilibrium engine.

        Returns:
            ConvergenceStatus indicating whether the system is converging
            toward homeostasis, diverging away, stable, or unknown.
            None if convergence detection is not enabled.
        """
        return self._convergence_status

    @property
    def event_log(self) -> TensionEventLog | None:
        """The tension event log, or None if event logging is disabled."""
        return self._event_log

    # ── Engine adapter interface for health scorer ─────────────

    @property
    def axes(self) -> tuple[TensionAxis, ...]:
        """All tension axes (engine adapter for health scorer)."""
        return tuple(self._engine_axes.values())

    def tension_distance(self) -> float:
        """RMS drift from homeostasis (engine adapter for health scorer)."""
        if not self._engine_axes:
            return 0.0
        squared = sum(
            a.distance_from_default() ** 2 for a in self._engine_axes.values()
        )
        return math.sqrt(squared / len(self._engine_axes))

    @property
    def adaptive_damping(self) -> 'AdaptiveDampingController | None':
        """Adaptive damping controller (engine adapter for health scorer)."""
        return self._engine_adaptive_damping

    @property
    def velocity_tracker(self) -> 'TensionVelocityTracker | None':
        """Velocity tracker (engine adapter for health scorer)."""
        return self._engine_velocity_tracker

    @property
    def total_oscillation_events(self) -> int:
        """Total oscillation events (engine adapter for health scorer)."""
        return self._engine_total_oscillation_events

    @property
    def cooldown_axes(self) -> tuple[TensionID, ...]:
        """Axes owned by this pillar that are currently under cooldown.

        An axis is under cooldown if this pillar has sent repeated
        feedback to it within the cooldown window (multiplier < 1.0).
        Only populated when feedback cooldown is enabled.
        """
        if self._feedback_cooldown is None:
            return ()
        cooled = []
        for axis_id in self._own_axes:
            multiplier = self._feedback_cooldown.get_multiplier_for(
                axis_id, self._pillar,
            )
            if multiplier < 1.0:
                cooled.append(axis_id)
        return tuple(cooled)

    # ── Convenience methods ───────────────────────────────────────

    def get(self, axis_id: TensionID, default: float = 0.0) -> float:
        """Get a specific axis position by ID, with default fallback."""
        return self._all_positions.get(axis_id, default)

    def get_drift(self, axis_id: TensionID) -> float:
        """Get drift for a specific axis, 0.0 if unknown."""
        return self._drift.get(axis_id, 0.0)

    def own_axis_ids(self) -> tuple[TensionID, ...]:
        """IDs of axes owned by this pillar."""
        return tuple(self._own_axes.keys())

    def cross_axis_ids(self) -> tuple[TensionID, ...]:
        """IDs of axes owned by other pillars."""
        return tuple(self._cross_axes.keys())

    def is_axis_oscillating(self, axis_id: TensionID) -> bool:
        """Check if a specific axis is oscillating."""
        return axis_id in self._oscillating

    def get_velocity(self, axis_id: TensionID) -> float:
        """Get the current velocity of a specific axis.

        Returns 0.0 if velocity tracking is disabled or axis unknown.
        """
        return self._velocities.get(axis_id, 0.0)

    def get_momentum_score(self, axis_id: TensionID) -> float:
        """Get the momentum score for a specific axis.

        Positive = heading toward default, negative = drifting away.
        Returns 0.0 if velocity tracking is disabled or axis unknown.
        """
        return self._momentum_scores.get(axis_id, 0.0)

    def is_axis_drifting(self, axis_id: TensionID) -> bool:
        """Check if a specific axis is drifting away from its default.

        Returns True if momentum_score < 0 (moving away from homeostasis).
        """
        return self._momentum_scores.get(axis_id, 0.0) < 0

    def recent_events(self, limit: int = 20) -> list[TensionEvent]:
        """Return recent events affecting this pillar's own axes.

        Args:
            limit: Maximum number of events to return.

        Returns:
            List of recent TensionEvent objects scoped to this pillar's
            own axes, in chronological order. Empty if event logging
            is disabled.
        """
        if self._event_log is None:
            return []
        all_events = self._event_log.events()
        # Filter to events affecting own axes (or engine-wide events)
        scoped = [
            e for e in all_events
            if e.axis_id in self._own_axis_ids or e.axis_id == ""
        ]
        return scoped[-limit:]

    def summary(self) -> dict[str, Any]:
        """Return a summary dict for reporting/logging."""
        result = {
            "pillar": self._pillar.value,
            "own_axes": self._own_axes,
            "cross_axes": self._cross_axes,
            "stress_level": round(self._stress_level, 4),
            "is_stressed": self.is_stressed,
            "is_highly_stressed": self.is_highly_stressed,
            "oscillating": list(self._oscillating),
            "max_drift_axis": max(self._drift, key=self._drift.get) if self._drift else None,
            "max_drift_value": round(max(self._drift.values()), 4) if self._drift else 0.0,
        }
        # Include convergence status when available
        result["convergence_status"] = (
            self._convergence_status.value if self._convergence_status is not None else None
        )
        if self._velocities:
            result["velocities"] = {
                k: round(v, 4) for k, v in self._velocities.items()
            }
            result["momentum_scores"] = {
                k: round(v, 4) for k, v in self._momentum_scores.items()
            }
            result["oscillation_imminent"] = list(self._oscillation_imminent)
        return result

    def __repr__(self) -> str:
        parts = [
            f"pillar={self._pillar.value}",
            f"own={len(self._own_axes)}",
            f"cross={len(self._cross_axes)}",
            f"stress={self._stress_level:.3f}",
            f"oscillating={len(self._oscillating)}",
        ]
        if self._oscillation_imminent:
            parts.append(f"vel_warn={len(self._oscillation_imminent)}")
        return f"PillarEquilibriumView({', '.join(parts)})"


class AdaptiveDampingController:
    """Automatically adjusts per-axis damping based on oscillation signals.

    Static damping creates a fundamental tension: low damping enables
    responsiveness but risks oscillation; high damping prevents oscillation
    but makes the system sluggish. This controller resolves that tension by
    dynamically adapting each axis's effective damping based on its recent
    behavior.

    Adaptation rules:
    - **Oscillation detected**: increase damping (make axis more rigid)
      to stabilize the feedback loop. Scales with oscillation severity.
    - **Oscillation imminent** (velocity-aware): when a TensionVelocityTracker
      is wired in, the controller can boost damping preemptively — before
      position stddev crosses the threshold — using velocity reversal rates
      as an early warning signal. This is a softer, preventive boost.
    - **Stability sustained**: gradually decrease damping (make axis more
      fluid) to restore responsiveness. Only after sustained stability
      (no oscillation for `stability_window` ticks).
    - **Bounds**: effective damping is always clamped to
      [damping_min, damping_max], preventing runaway rigidity or fluidity.

    Mathematical model:
    - On oscillation: d_eff = min(d_max, d_eff + boost_rate * severity)
    - On oscillation imminent (velocity): d_eff = min(d_max, d_eff + preemptive_boost_rate)
    - On stability: d_eff = max(d_min, d_eff - decay_rate)
    - Severity = oscillation_stddev / oscillation_threshold (capped at 2.0)
    - Base damping = axis.damping (the configured static value)

    Integration:
    - The controller is optional -- engines without it use static damping
    - When enabled, engine.apply_feedback() calls the controller after each
      feedback, and uses the controller's effective_damping() instead of
      the axis's static damping value
    - The controller's state is serialized alongside the engine for
      cross-session persistence
    - When both velocity tracking and adaptive damping are enabled, the
      engine wires the tracker to the controller for preemptive detection
    """

    __slots__ = (
        "_effective_damping",
        "_stability_counters",
        "_oscillation_severity",
        "_damping_min",
        "_damping_max",
        "_boost_rate",
        "_decay_rate",
        "_stability_window",
        "_oscillation_threshold",
        "_total_adaptations",
        "_velocity_tracker",
        "_preemptive_boost_rate",
        "_preemptive_oscillation_count",
        "_preemptive_threshold",
    )

    def __init__(
        self,
        *,
        damping_min: float = 0.1,
        damping_max: float = 0.95,
        boost_rate: float = 0.15,
        decay_rate: float = 0.02,
        stability_window: int = 6,
        oscillation_threshold: float = 0.6,
        velocity_tracker: TensionVelocityTracker | None = None,
        preemptive_boost_rate: float | None = None,
        preemptive_threshold: float = 0.4,
    ):
        """Initialize the adaptive damping controller.

        Args:
            damping_min: Minimum effective damping (prevent too-fluid axes).
            damping_max: Maximum effective damping (prevent too-rigid axes).
            boost_rate: How much to increase damping on oscillation.
            decay_rate: How much to decrease damping on sustained stability.
            stability_window: Ticks of stability before damping decays.
            oscillation_threshold: Stddev threshold matching the engine's.
            velocity_tracker: Optional TensionVelocityTracker for preemptive
                oscillation detection. When provided, the controller checks
                is_oscillation_imminent() after each feedback tick and boosts
                damping before position stddev confirms oscillation.
            preemptive_boost_rate: How much to increase damping when
                oscillation is imminent (velocity-based). Defaults to
                boost_rate / 2 (a gentler, preventive boost).
            preemptive_threshold: Reversal rate threshold for velocity-based
                oscillation prediction. Passed to
                TensionVelocityTracker.is_oscillation_imminent().
        """
        if not (0.0 <= damping_min <= 1.0):
            raise ValueError(f"damping_min must be in [0, 1], got {damping_min}")
        if not (0.0 <= damping_max <= 1.0):
            raise ValueError(f"damping_max must be in [0, 1], got {damping_max}")
        if damping_min >= damping_max:
            raise ValueError(
                f"damping_min ({damping_min}) must be < damping_max ({damping_max})"
            )
        if boost_rate <= 0:
            raise ValueError(f"boost_rate must be > 0, got {boost_rate}")
        if decay_rate <= 0:
            raise ValueError(f"decay_rate must be > 0, got {decay_rate}")
        if stability_window < 1:
            raise ValueError(f"stability_window must be >= 1, got {stability_window}")

        self._effective_damping: dict[TensionID, float] = {}
        self._stability_counters: dict[TensionID, int] = {}
        self._oscillation_severity: dict[TensionID, float] = {}
        self._damping_min = damping_min
        self._damping_max = damping_max
        self._boost_rate = boost_rate
        self._decay_rate = decay_rate
        self._stability_window = stability_window
        self._oscillation_threshold = oscillation_threshold
        self._total_adaptations: int = 0
        self._velocity_tracker: TensionVelocityTracker | None = velocity_tracker
        self._preemptive_boost_rate: float = (
            preemptive_boost_rate if preemptive_boost_rate is not None
            else boost_rate / 2.0
        )
        self._preemptive_oscillation_count: int = 0
        self._preemptive_threshold = preemptive_threshold

    # -- Public API --

    def register_axis(self, axis_id: TensionID, base_damping: float) -> None:
        """Register an axis with its static base damping.

        The effective damping starts at the base value. Call this
        for every axis before the first feedback tick.

        Args:
            axis_id: The tension axis identifier.
            base_damping: The axis's configured static damping.
        """
        self._effective_damping[axis_id] = float(base_damping)
        self._stability_counters[axis_id] = 0
        self._oscillation_severity[axis_id] = 0.0

    def unregister_axis(self, axis_id: TensionID) -> None:
        """Remove an axis from adaptive damping tracking."""
        self._effective_damping.pop(axis_id, None)
        self._stability_counters.pop(axis_id, None)
        self._oscillation_severity.pop(axis_id, None)

    def effective_damping(self, axis_id: TensionID) -> float:
        """Get the current effective damping for an axis.

        Returns the base (static) damping if the axis is not registered,
        so unregistered axes fall back gracefully.

        Args:
            axis_id: The tension axis identifier.

        Returns:
            The effective damping value in [damping_min, damping_max].
        """
        return self._effective_damping.get(axis_id, 0.3)

    def on_feedback(
        self,
        axis_id: TensionID,
        position_history: deque[float],
        base_damping: float,
    ) -> float:
        """Adapt damping for an axis after a feedback tick.

        Called by the engine after each apply_feedback(). Analyzes the
        axis's recent position history for oscillation and adjusts the
        effective damping accordingly. When a velocity tracker is bound,
        also checks for imminent oscillation (velocity-based) and applies
        a preemptive boost before position stddev confirms it.

        Priority order:
        1. Position-based oscillation (severity > 1.0): strongest boost
        2. Velocity-based imminent oscillation: gentler preemptive boost
        3. Stability: decay toward base damping

        Args:
            axis_id: The tension axis identifier.
            position_history: Recent position values for this axis.
            base_damping: The axis's static damping (fallback / anchor).

        Returns:
            The updated effective damping for this axis.
        """
        current = self._effective_damping.get(axis_id, base_damping)

        # Auto-register unregistered axis on first contact
        if axis_id not in self._effective_damping:
            self._effective_damping[axis_id] = base_damping
            self._stability_counters[axis_id] = 0
            self._oscillation_severity[axis_id] = 0.0

        # Compute oscillation severity from recent history
        severity = self._compute_severity(position_history)
        self._oscillation_severity[axis_id] = severity

        # Check velocity-based oscillation prediction
        is_preemptive = False
        if (
            severity <= 1.0
            and self._velocity_tracker is not None
            and axis_id in self._velocity_tracker._velocity
        ):
            is_preemptive = self._velocity_tracker.is_oscillation_imminent(
                axis_id, threshold=self._preemptive_threshold
            )

        if severity > 1.0:
            # Position-based oscillation detected -- boost damping
            boost = self._boost_rate * min(severity, 2.0)
            new_damping = min(self._damping_max, current + boost)
            self._effective_damping[axis_id] = new_damping
            self._stability_counters[axis_id] = 0
            self._total_adaptations += 1
        elif is_preemptive:
            # Velocity-based oscillation imminent -- preemptive boost
            new_damping = min(self._damping_max, current + self._preemptive_boost_rate)
            self._effective_damping[axis_id] = new_damping
            self._stability_counters[axis_id] = 0
            self._preemptive_oscillation_count += 1
            self._total_adaptations += 1
        else:
            # Stable -- accumulate stability counter
            counter = self._stability_counters.get(axis_id, 0) + 1
            self._stability_counters[axis_id] = counter

            if counter >= self._stability_window:
                # Sustained stability -- decay damping toward base
                new_damping = max(
                    self._damping_min,
                    current - self._decay_rate,
                )
                # Anchor: never decay below base_damping while above it
                if new_damping > base_damping:
                    new_damping = max(base_damping, new_damping - self._decay_rate)
                else:
                    # Already at or below base -- clamp to base (floor)
                    new_damping = base_damping
                self._effective_damping[axis_id] = new_damping
                self._total_adaptations += 1

        return self._effective_damping[axis_id]

    def reset(self) -> None:
        """Reset all effective damping to base values.

        Call this when the engine resets, to clear learned adaptations.
        Axes must be re-registered via register_axis() after reset.
        The velocity_tracker binding is preserved across resets.
        """
        self._effective_damping.clear()
        self._stability_counters.clear()
        self._oscillation_severity.clear()
        self._total_adaptations = 0
        self._preemptive_oscillation_count = 0

    # -- Properties --

    @property
    def total_adaptations(self) -> int:
        """Total number of damping adjustments made."""
        return self._total_adaptations

    @property
    def damping_min(self) -> float:
        return self._damping_min

    @property
    def damping_max(self) -> float:
        return self._damping_max

    @property
    def boost_rate(self) -> float:
        return self._boost_rate

    @property
    def decay_rate(self) -> float:
        return self._decay_rate

    @property
    def stability_window(self) -> int:
        return self._stability_window

    @property
    def velocity_tracker(self) -> TensionVelocityTracker | None:
        """The velocity tracker bound to this controller, or None."""
        return self._velocity_tracker

    @velocity_tracker.setter
    def velocity_tracker(self, tracker: TensionVelocityTracker | None) -> None:
        """Bind or unbind a velocity tracker for preemptive detection."""
        self._velocity_tracker = tracker

    @property
    def preemptive_boost_rate(self) -> float:
        """The boost rate used when velocity-based oscillation is imminent."""
        return self._preemptive_boost_rate

    @property
    def preemptive_oscillation_count(self) -> int:
        """Total number of preemptive (velocity-based) oscillation boosts."""
        return self._preemptive_oscillation_count

    def get_stability_counter(self, axis_id: TensionID) -> int:
        """How many consecutive stable ticks an axis has had."""
        return self._stability_counters.get(axis_id, 0)

    def get_oscillation_severity(self, axis_id: TensionID) -> float:
        """Latest oscillation severity for an axis (0.0 = stable)."""
        return self._oscillation_severity.get(axis_id, 0.0)

    def all_effective_dampings(self) -> dict[TensionID, float]:
        """Snapshot of all current effective damping values."""
        return dict(self._effective_damping)

    # -- Serialization --

    def to_dict(self) -> dict[str, Any]:
        """Serialize the controller state for cross-session persistence."""
        return {
            "effective_damping": dict(self._effective_damping),
            "stability_counters": dict(self._stability_counters),
            "oscillation_severity": dict(self._oscillation_severity),
            "damping_min": self._damping_min,
            "damping_max": self._damping_max,
            "boost_rate": self._boost_rate,
            "decay_rate": self._decay_rate,
            "stability_window": self._stability_window,
            "oscillation_threshold": self._oscillation_threshold,
            "total_adaptations": self._total_adaptations,
            "preemptive_oscillation_count": self._preemptive_oscillation_count,
            "preemptive_boost_rate": self._preemptive_boost_rate,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdaptiveDampingController:
        """Deserialize controller state from a dict produced by to_dict()."""
        controller = cls(
            damping_min=data.get("damping_min", 0.1),
            damping_max=data.get("damping_max", 0.95),
            boost_rate=data.get("boost_rate", 0.15),
            decay_rate=data.get("decay_rate", 0.02),
            stability_window=data.get("stability_window", 6),
            oscillation_threshold=data.get("oscillation_threshold", 0.6),
            preemptive_boost_rate=data.get("preemptive_boost_rate"),
        )
        controller._effective_damping = data.get("effective_damping", {})
        controller._stability_counters = {
            k: int(v) for k, v in data.get("stability_counters", {}).items()
        }
        controller._oscillation_severity = data.get("oscillation_severity", {})
        controller._total_adaptations = int(data.get("total_adaptations", 0))
        controller._preemptive_oscillation_count = int(
            data.get("preemptive_oscillation_count", 0)
        )
        return controller

    # -- Internal --

    def _compute_severity(self, history: deque[float]) -> float:
        """Compute oscillation severity from position history.

        Returns:
            Severity ratio = stddev / oscillation_threshold.
            Values > 1.0 indicate oscillation. 0.0 = no variance.
        """
        if len(history) < 4:
            return 0.0
        n = len(history)
        mean = sum(history) / n
        variance = sum((x - mean) ** 2 for x in history) / n
        stddev = math.sqrt(variance)
        if self._oscillation_threshold <= 0:
            return 0.0
        return stddev / self._oscillation_threshold

    def __repr__(self) -> str:
        n_axes = len(self._effective_damping)
        return (
            f"AdaptiveDampingController("
            f"axes={n_axes}, "
            f"adaptations={self._total_adaptations}, "
            f"preemptive={self._preemptive_oscillation_count}, "
            f"range=[{self._damping_min:.2f}, {self._damping_max:.2f}])"
        )


class EquilibriumEngine:
    """Manages the dynamic balance of all tension axes for an agent.

    The engine receives Feedback signals from pillars, applies
    damped adjustments to tension positions, and provides the
    resulting TensionSnapshot for behavior modulation.

    Key design decisions:
    - Feedback is applied per-axis with per-axis damping
    - Default positions (set points) adapt slowly via outcome signals
    - Oscillation detection prevents runaway feedback loops
    - All operations produce immutable snapshots for audit trails
    - Optional adaptive damping controller adjusts damping dynamically
      based on oscillation signals (see AdaptiveDampingController)
    """

    # Default tension axes that every agent starts with
    DEFAULT_AXES: tuple[TensionAxis, ...] = (
        # --- Cognition tensions ---
        TensionAxis(
            id="explore_exploit",
            pillar=Pillar.COGNITION,
            pole_left="explore",
            pole_right="exploit",
            default_position=0.15,  # Slight exploit bias — safer default
            damping=0.4,
            learning_rate=0.05,
        ),
        TensionAxis(
            id="shallow_deep",
            pillar=Pillar.COGNITION,
            pole_left="shallow",
            pole_right="deep",
            default_position=-0.2,  # Slight shallow bias — start fast
            damping=0.5,
            learning_rate=0.08,
        ),
        TensionAxis(
            id="divergent_convergent",
            pillar=Pillar.COGNITION,
            pole_left="divergent",
            pole_right="convergent",
            default_position=0.3,  # Bias toward convergence
            damping=0.35,
            learning_rate=0.06,
        ),
        # --- Praxis tensions ---
        TensionAxis(
            id="autonomy_safety",
            pillar=Pillar.PRAXIS,
            pole_left="safe",
            pole_right="autonomous",
            default_position=-0.4,  # Safe by default
            damping=0.6,  # Harder to move — safety is sticky
            learning_rate=0.03,  # Slow to adapt — safety priors matter
        ),
        TensionAxis(
            id="sequential_parallel",
            pillar=Pillar.PRAXIS,
            pole_left="sequential",
            pole_right="parallel",
            default_position=0.1,
            damping=0.3,
            learning_rate=0.07,
        ),
        TensionAxis(
            id="verify_execute",
            pillar=Pillar.PRAXIS,
            pole_left="verify_heavy",
            pole_right="execute_fast",
            default_position=0.0,  # Perfect balance
            damping=0.4,
            learning_rate=0.06,
        ),
        # --- Mneme tensions ---
        TensionAxis(
            id="consolidate_prune",
            pillar=Pillar.MNEME,
            pole_left="consolidate",
            pole_right="prune",
            default_position=-0.1,  # Slight consolidate bias
            damping=0.45,
            learning_rate=0.05,
        ),
        TensionAxis(
            id="specific_general",
            pillar=Pillar.MNEME,
            pole_left="specific",
            pole_right="general",
            default_position=0.0,
            damping=0.4,
            learning_rate=0.06,
        ),
    )

    def __init__(
        self,
        axes: Sequence[TensionAxis] | None = None,
        *,
        oscillation_threshold: float = 0.6,
        oscillation_window: int = 8,
        adaptive_damping: AdaptiveDampingController | None = None,
        enable_adaptive_damping: bool = False,
        velocity_tracker: TensionVelocityTracker | None = None,
        enable_velocity_tracking: bool = False,
        event_log: TensionEventLog | None = None,
        enable_event_log: bool = False,
        event_log_max_events: int = 1000,
        feedback_cooldown: FeedbackCooldownManager | None = None,
        enable_feedback_cooldown: bool = False,
        health_scorer: 'EquilibriumHealthScore | None' = None,
        enable_health_score: bool = False,
        convergence_detector: ConvergenceDetector | None = None,
        enable_convergence_detection: bool = False,
        momentum_restoring_force: MomentumRestoringForce | None = None,
        enable_momentum_restoring_force: bool = False,
        safety_filter: TensionSafetyFilter | None = None,
        enable_safety_filter: bool = False,
        ):
        """Initialize the equilibrium engine.
        
            Args:
            axes: Custom tension axes. Defaults to DEFAULT_AXES if None.
            oscillation_threshold: Max stddev before oscillation is declared.
            oscillation_window: Number of recent positions to track per axis.
            adaptive_damping: An existing AdaptiveDampingController to bind.
                If None and enable_adaptive_damping is True, a default
                controller is created automatically.
            enable_adaptive_damping: If True and adaptive_damping is None,
                create a default AdaptiveDampingController with the engine's
                oscillation_threshold. If False (default), the engine uses
                static per-axis damping from TensionAxis.damping.
            velocity_tracker: An existing TensionVelocityTracker to bind.
                If None and enable_velocity_tracking is True, a default
                tracker is created automatically.
            enable_velocity_tracking: If True and velocity_tracker is None,
                create a default TensionVelocityTracker. If False (default),
                velocity tracking is disabled for backward compatibility.
            feedback_cooldown: An existing FeedbackCooldownManager to bind.
                If None and enable_feedback_cooldown is True, a default
                manager is created automatically.
            enable_feedback_cooldown: If True and feedback_cooldown is None,
                create a default FeedbackCooldownManager. If False (default),
                feedback cooldown is disabled for backward compatibility.
            convergence_detector: An existing ConvergenceDetector to bind.
                If None and enable_convergence_detection is True, a default
                detector is created automatically.
            enable_convergence_detection: If True and convergence_detector
            is None, create a default ConvergenceDetector. If False
            (default), convergence detection is disabled.
            momentum_restoring_force: An existing MomentumRestoringForce
            to bind. If None and enable_momentum_restoring_force is True,
            a default controller is created automatically.
            enable_momentum_restoring_force: If True and
            momentum_restoring_force is None, create a default
            MomentumRestoringForce. Requires velocity tracking.
            If False (default), the restoring force is disabled.
            safety_filter: A ``TensionSafetyFilter`` to attach (DEP-020).
            If None and enable_safety_filter is True, a default filter
            (band 0.8, project) is created.
            enable_safety_filter: If True and safety_filter is None, create
            a default ``TensionSafetyFilter``.  If False (default), no filter
            is attached and the control path is unchanged.
            """
        axes = tuple(axes) if axes is not None else self.DEFAULT_AXES
        # Initialize each axis with its position set to its default_position,
        # ensuring the agent starts at homeostasis.
        # DEP-019: record the damping each axis was configured with so that an
        # overwritten static ``damping`` field is detectable.  Pre-existing
        # payloads without the field adopt their stored damping as the base
        # (legacy ambiguity: a polluted snapshot is indistinguishable).
        axes = tuple(
            a.model_copy(
                update={
                    "position": a.default_position,
                    "configured_damping": (
                        a.damping if a.configured_damping is None else a.configured_damping
                    ),
                }
            )
            for a in axes
        )
        self._axes: dict[TensionID, TensionAxis] = {a.id: a for a in axes}
        self._history: dict[TensionID, deque[float]] = {
            a.id: deque(maxlen=oscillation_window) for a in axes
        }
        self._oscillation_threshold = oscillation_threshold
        self._oscillation_window = oscillation_window
        self._feedback_count: int = 0
        self._oscillation_events: int = 0
        self._tick: int = 0
        self._envelope_audit: EnvelopeAudit | None = None

        # -- Band safety filter (DEP-020, default off) --
        if safety_filter is not None:
            self._safety_filter: TensionSafetyFilter | None = safety_filter
        elif enable_safety_filter:
            self._safety_filter = TensionSafetyFilter()
        else:
            self._safety_filter = None
        # counters for the attached filter (steps seen, steps changed, the
        # project/reject split, and per-axis attribution of interventions)
        self._filter_steps: int = 0
        self._filter_interventions: int = 0
        self._filter_projected: int = 0
        self._filter_rejected: int = 0
        self._filter_interventions_by_axis: dict[TensionID, int] = {}

        # -- Adaptive damping integration --
        if adaptive_damping is not None:
            self._adaptive_damping = adaptive_damping
        elif enable_adaptive_damping:
            self._adaptive_damping = AdaptiveDampingController(
                oscillation_threshold=oscillation_threshold,
            )
        else:
            self._adaptive_damping = None

        # Register all axes with the adaptive damping controller
        if self._adaptive_damping is not None:
            for axis in self._axes.values():
                self._adaptive_damping.register_axis(axis.id, axis.damping)

        # -- Velocity tracking integration --
        if velocity_tracker is not None:
            self._velocity_tracker = velocity_tracker
        elif enable_velocity_tracking:
            self._velocity_tracker = TensionVelocityTracker()
        else:
            self._velocity_tracker = None

        # Register all axes with the velocity tracker
        if self._velocity_tracker is not None:
            for axis in self._axes.values():
                self._velocity_tracker.register_axis(axis.id)

        # Wire velocity tracker to adaptive damping controller
        # when both are enabled
        if (
            self._adaptive_damping is not None
            and self._velocity_tracker is not None
            and self._adaptive_damping.velocity_tracker is None
        ):
            self._adaptive_damping.velocity_tracker = self._velocity_tracker

        # -- Event log integration --
        if event_log is not None:
            self._event_log = event_log
        elif enable_event_log:
            self._event_log = TensionEventLog(max_events=event_log_max_events)
        else:
            self._event_log = None
        # DEP-025: events carry who recorded them.  The agent binds its id and
        # its tick count here; a bare engine leaves both None.
        self._event_agent_id: str | None = None
        self._event_agent_tick: int | None = None

        # -- Feedback cooldown integration --
        if feedback_cooldown is not None:
            self._feedback_cooldown = feedback_cooldown
        elif enable_feedback_cooldown:
            self._feedback_cooldown = FeedbackCooldownManager()
        else:
            self._feedback_cooldown = None

        # -- Health scoring integration --
        if health_scorer is not None:
            self._health_scorer = health_scorer
        elif enable_health_score:
            from isonome.equilibrium.health import EquilibriumHealthScore
            self._health_scorer = EquilibriumHealthScore()
        else:
            self._health_scorer = None

        # -- Convergence detection integration --
        if convergence_detector is not None:
            self._convergence_detector = convergence_detector
        elif enable_convergence_detection:
            self._convergence_detector = ConvergenceDetector()
        else:
            self._convergence_detector = None

        # Track previous convergence status for shift detection
        self._prev_convergence_status: ConvergenceStatus | None = None

        # -- Momentum-modulated restoring force integration --
        if momentum_restoring_force is not None:
            self._momentum_restoring_force = momentum_restoring_force
        elif enable_momentum_restoring_force:
            if not enable_velocity_tracking and velocity_tracker is None:
                raise ValueError(
                    "Momentum-modulated restoring force requires velocity "
                    "tracking. Enable with enable_velocity_tracking=True "
                    "or provide a velocity_tracker."
                )
            self._momentum_restoring_force = MomentumRestoringForce()
        else:
            self._momentum_restoring_force = None

        # ── Public API ───────────────────────────────────────────────

    @property
    def axes(self) -> tuple[TensionAxis, ...]:
        """Current state of all tension axes (immutable)."""
        return tuple(self._axes.values())

    @property
    def total_feedback_received(self) -> int:
        return self._feedback_count

    @property
    def total_oscillation_events(self) -> int:
        return self._oscillation_events

    @property
    def event_log(self) -> TensionEventLog | None:
        """The tension event log, or None if not enabled."""
        return self._event_log

    # ── Event identity (DEP-025) ─────────────────────────────────

    def set_event_attribution(
        self,
        *,
        agent_id: str | None = None,
        agent_tick: int | None = None,
    ) -> None:
        """Bind who records into this engine's log, and at which agent tick.

        Every event recorded after this call carries ``agent_id`` and
        ``agent_tick`` on the event (``IsonomeAgent`` calls this in
        ``__init__`` and at the top of each ``tick()``).  ``None`` means
        "unknown" and is written as ``None`` — the engine never guesses an
        identity, and a bare engine leaves both unset.

        This is the *event's* attribution, not the engine's own identity: the
        engine's event ordinal (``_tick``) is still per engine and still
        collides across agents.
        """
        self._event_agent_id = agent_id
        self._event_agent_tick = agent_tick

    @property
    def event_attribution(self) -> dict[str, Any]:
        """The attribution stamped on the next recorded event."""
        return {
            "agent_id": self._event_agent_id,
            "agent_tick": self._event_agent_tick,
        }

    @property
    def event_ordinal(self) -> int:
        """How many events this engine has recorded (``_tick``).

        An *event* counter, not a step counter: it advances once per recorded
        event and only while a log is attached.
        """
        return self._tick

    def _record_event(
        self,
        *,
        event_type: TensionEventType,
        axis_id: TensionID,
        source_pillar: Pillar,
        position_before: float,
        position_after: float,
        delta: float,
        confidence: float,
    ) -> None:
        """Advance the event ordinal and record one event (DEP-025).

        The single place an event is written: it stamps the engine's ordinal
        (``tick``), the bound attribution (``agent_id`` / ``agent_tick``) and
        lets the log issue ``event_id``.  A no-op without a log, so it is
        behaviour-identical to the guarded ``_tick += 1; record(...)`` blocks
        it replaces.
        """
        if self._event_log is None:
            return
        self._tick += 1
        self._event_log.record(
            event_type=event_type,
            axis_id=axis_id,
            source_pillar=source_pillar,
            position_before=position_before,
            position_after=position_after,
            delta=delta,
            confidence=confidence,
            tick=self._tick,
            agent_id=self._event_agent_id,
            agent_tick=self._event_agent_tick,
        )

    @property
    def feedback_cooldown(self) -> FeedbackCooldownManager | None:
        """The feedback cooldown manager, or None if not enabled."""
        return self._feedback_cooldown

    @property
    def health_scorer(self) -> 'EquilibriumHealthScore | None':
        """The equilibrium health scorer, or None if not enabled."""
        return self._health_scorer

    @property
    def convergence_detector(self) -> ConvergenceDetector | None:
        """The convergence detector, or None if not enabled."""
        return self._convergence_detector

    @property
    def momentum_restoring_force(self) -> MomentumRestoringForce | None:
        """The momentum-modulated restoring force, or None if not enabled."""
        return self._momentum_restoring_force

    @property
    def convergence_status(self) -> ConvergenceStatus | None:
        """Current convergence status, or None if detection not enabled.

        Returns the latest ConvergenceStatus computed from recent
        feedback history. None if convergence detection is disabled.
        """
        if self._convergence_detector is None:
            return None
        return self._convergence_detector.current_status

    def compute_convergence(self) -> ConvergenceRecord | None:
        """Compute a fresh convergence analysis.

        Forces a new computation of the convergence status based on
        current axis positions and defaults. Returns a detailed
        ConvergenceRecord, or None if detection is not enabled.

        This method performs the full computation; for the cached
        status, use the convergence_status property instead.
        """
        if self._convergence_detector is None:
            return None
        return self._convergence_detector.compute(
            {aid: ax.position for aid, ax in self._axes.items()},
            {aid: ax.default_position for aid, ax in self._axes.items()},
        )

    def compute_health(self) -> dict[str, Any] | None:
        """Compute a health score summary for this engine.

        Returns None if health scoring is not enabled.
        Otherwise returns a dict with 'overall', 'level',
        'components', and 'per_axis' keys.
        """
        if self._health_scorer is None:
            return None
        return self._health_scorer.summary(self)


    def snapshot(self, agent_id=None, trigger=None, tick=None) -> TensionSnapshot:
        """Capture the current tension state.

        ``tick`` is the *agent* tick counter at capture time (DEP-026); the
        engine's own ``_tick`` is the event ordinal and is deliberately not
        used as a default here (DEP-025).  ``None`` leaves the snapshot's
        ``tick`` unset rather than guessing.
        """
        return TensionSnapshot(
            axes=frozenset(self._axes.values()),
            agent_id=agent_id,
            trigger=trigger,
            tick=tick,
        )

    def _step_gain(self, axis: TensionAxis) -> float:
        """Damping gain the next feedback step on ``axis`` will use.

        The adaptive controller's effective damping when one is bound, else the
        axis's own static damping.  ``_step_axis`` and ``_prospective_target``
        both read this one method so the step and its prospective audit can
        never drift apart.
        """
        if self._adaptive_damping is None:
            return axis.damping
        return self._adaptive_damping.effective_damping(axis.id)

    def _prospective_target(self, axis: TensionAxis, delta: float) -> tuple[float, bool]:
        """Return ``(unclipped target, clip binds)`` for one feedback step.

        The target is ``position + (1 - gain) * delta`` — exactly the
        arithmetic ``TensionAxis.adjust`` performs before it clamps to
        ``axis.clip``.  ``binds`` is True when the clamp would change it
        (DEP-019: this is the "prospective clip" the envelope audit counts and
        what the engine logs as a CLIPPED event).
        """
        candidate = axis.position + delta * (1.0 - self._step_gain(axis))
        lo, hi = axis.clip
        return candidate, (candidate < lo or candidate > hi)

    def _step_axis(self, axis: TensionAxis, delta: float) -> TensionAxis:
        """Apply one feedback step at the effective damping, keeping static damping.

        ``TensionAxis.adjust`` reads ``self.damping`` for its step gain, so the
        adaptive controller's effective damping has to ride along on a scratch
        copy for the step. The returned axis carries the axis's *configured*
        damping: overwriting the stored static field with the effective value
        is what created the DEP-018 latch (the controller's decay branch anchors
        on the configured base, so once the field held the boosted value the
        decay branch compared ``current - decay`` against ``current`` and could
        never move, and the polluted value was persisted by ``to_dict``).

        This is the single choke point for a feedback step, so it is also where
        an attached ``EnvelopeAudit`` counts a step and whether ``axis.clip``
        bound its target.  The audit only increments counters; the returned
        axis is identical with or without one attached.
        """
        gain = self._step_gain(axis)
        stepped = axis.model_copy(update={"damping": gain}).adjust(delta)
        if self._envelope_audit is not None:
            lo, hi = axis.clip
            candidate = axis.position + delta * (1.0 - gain)
            self._envelope_audit.note_step(binds=(candidate < lo or candidate > hi))
        return stepped.model_copy(update={"damping": axis.damping})

    def _apply_safety_filter(
        self, feedbacks: Sequence[Feedback]
    ) -> tuple[list[Feedback], FilterResult | None]:
        """Run the attached band filter over ``feedbacks`` (DEP-020).

        Returns ``(feedbacks_to_apply, result)``.  With no filter attached the
        input is returned unchanged and ``result`` is None.  Counters on the
        engine are advanced (``filter_steps`` / ``filter_interventions``) and
        the project/reject split (``filter_projected`` / ``filter_rejected``,
        which sum to ``filter_interventions``) plus a per-axis attribution
        (``filter_interventions_by_axis``, keys in first-hit order) are kept
        from ``FilterResult.intervention_counts``; every intervened step is
        recorded as a FILTERED event when an event log is attached:
        ``delta`` is the keep fraction applied (0.0 for a rejected/zeroed
        step), ``position_before`` the axis position and ``position_after``
        the target the filter produced (before the clip).
        """
        if self._safety_filter is None:
            return list(feedbacks), None
        result = self._safety_filter.filter(self, feedbacks)
        self._filter_steps += result.steps
        self._filter_interventions += result.interventions
        self._filter_projected += result.projected
        self._filter_rejected += result.rejected
        for axis_id, count in result.intervention_counts:
            self._filter_interventions_by_axis[axis_id] = (
                self._filter_interventions_by_axis.get(axis_id, 0) + count
            )
        if result.interventions and self._event_log is not None:
            for fb, scale in zip(feedbacks, result.scales):
                if scale == 1.0:
                    continue
                axis = self._axes.get(fb.tension_axis_id)
                if axis is None:
                    continue
                room = max(0.0, 1.0 - self._step_gain(axis))
                self._record_event(
                    event_type=TensionEventType.FILTERED,
                    axis_id=fb.tension_axis_id,
                    source_pillar=fb.source,
                    position_before=axis.position,
                    position_after=axis.position
                    + fb.signal * fb.confidence * scale * room,
                    delta=scale,
                    confidence=fb.confidence,
                )
        return list(result.feedbacks), result

    def apply_feedback(self, feedback: Feedback) -> TensionAxis:
        """Process a single feedback signal and return the updated axis.

        This is THE central method of the equilibrium engine. Every
        pillar feeds back through this method, and the resulting
        tension shifts modulate future behavior.

        Args:
            feedback: Structured feedback from a pillar.

        Returns:
            The updated TensionAxis after applying the feedback.

        Raises:
            KeyError: If the feedback references an unknown axis.
            TensionOscillationError: If oscillation is detected.
        """
        axis = self._axes.get(feedback.tension_axis_id)
        if axis is None:
            raise KeyError(
                f"Unknown tension axis '{feedback.tension_axis_id}'. "
                f"Known axes: {list(self._axes)}"
            )

        # DEP-020: band safety filter (default off).  Runs before everything
        # else so a projected step is what cooldown, the audit and the event
        # log all see; a rejected step is dropped entirely (the axis does not
        # move and nothing is counted as a feedback).
        if self._safety_filter is not None:
            filtered, _ = self._apply_safety_filter((feedback,))
            if not filtered:
                return axis
            feedback = filtered[0]

        # Weight the signal by confidence — low-confidence feedback
        # moves the needle less
        effective_delta = feedback.signal * feedback.confidence

        # Apply feedback cooldown damping if enabled
        if self._feedback_cooldown is not None:
            cooldown_mult = self._feedback_cooldown.check_and_apply(
                feedback.tension_axis_id, feedback.source, self._feedback_count
            )
            effective_delta *= cooldown_mult
            # Record cooldown event in the tension event log if cooldown was applied
            if self._event_log is not None and cooldown_mult < 1.0:
                self._record_event(
                    event_type=TensionEventType.COOLDOWN_APPLIED,
                    axis_id=feedback.tension_axis_id,
                    source_pillar=feedback.source,
                    position_before=axis.position,
                    position_after=axis.position,  # Cooldown doesn't change position
                    delta=cooldown_mult,
                    confidence=feedback.confidence,
                )

        # Apply the adjustment at the effective damping (internal to
        # TensionAxis.adjust); the stored axis keeps its configured damping.
        new_axis = self._step_axis(axis, effective_delta)

        # DEP-019: log the clamp when it changed this step's target.  ``delta``
        # is the signed amount removed (clipped - unclipped); the log had no
        # way to distinguish "returned to default" from "held at the clip".
        if self._event_log is not None:
            candidate, binds = self._prospective_target(axis, effective_delta)
            if binds:
                self._record_event(
                    event_type=TensionEventType.CLIPPED,
                    axis_id=feedback.tension_axis_id,
                    source_pillar=feedback.source,
                    position_before=axis.position,
                    position_after=new_axis.position,
                    delta=new_axis.position - candidate,
                    confidence=feedback.confidence,
                )

        # Track history for oscillation detection
        self._history[feedback.tension_axis_id].append(new_axis.position)
        self._check_oscillation(feedback.tension_axis_id)

        # Store and count
        self._axes[feedback.tension_axis_id] = new_axis
        self._feedback_count += 1

        # Feed velocity tracker after position update
        if self._velocity_tracker is not None:
            self._velocity_tracker.on_position_update(
                feedback.tension_axis_id,
                new_axis.position,
                new_axis.default_position,
            )

        # Apply momentum-modulated restoring force nudge
        if self._momentum_restoring_force is not None:
            momentum_score = 0.0
            if self._velocity_tracker is not None:
                momentum_score = self._velocity_tracker.get_momentum_score(
                    feedback.tension_axis_id
                )
            restoring_delta = self._momentum_restoring_force.compute(
                feedback.tension_axis_id,
                new_axis.position,
                new_axis.default_position,
                momentum_score=momentum_score,
            )
            if restoring_delta != 0.0:
                new_position = max(-1.0, min(1.0, new_axis.position + restoring_delta))
                new_axis = new_axis.model_copy(update={"position": new_position})
                # Update stored axis with the restored position
                self._axes[feedback.tension_axis_id] = new_axis

        # Notify adaptive damping controller after feedback
        if self._adaptive_damping is not None:
            self._adaptive_damping.on_feedback(
                feedback.tension_axis_id,
                self._history[feedback.tension_axis_id],
                self._axes[feedback.tension_axis_id].damping,
            )

        # Auto-update convergence detector after position change
        if self._convergence_detector is not None:
            velocity = None
            if self._velocity_tracker is not None:
                velocity = self._velocity_tracker.get_velocity(feedback.tension_axis_id)
            self._convergence_detector.on_position_update(
                feedback.tension_axis_id,
                new_axis.position,
                new_axis.default_position,
                velocity=velocity,
            )

        # Record event in the tension event log
        if self._event_log is not None:
            self._record_event(
                event_type=TensionEventType.FEEDBACK_APPLIED,
                axis_id=feedback.tension_axis_id,
                source_pillar=feedback.source,
                position_before=axis.position,
                position_after=new_axis.position,
                delta=effective_delta,
                confidence=feedback.confidence,
            )

        return new_axis

    def apply_feedback_batch(self, feedbacks: Sequence[Feedback]) -> TensionSnapshot:
        """Apply multiple feedback signals atomically.

        All adjustments are computed before any axis is updated,
        preventing ordering artifacts.

        When adaptive damping is enabled, each axis uses its
        current effective damping rather than its static value.
        The controller is notified after all updates are applied.
        """
        # DEP-020: band safety filter (default off).  Applied to the whole
        # batch before phase 1 so the projected (or rejected) feedbacks are
        # what every phase below sees.  A rejected feedback simply disappears
        # from the batch: the axis does not move and nothing is counted.
        if self._safety_filter is not None:
            filtered_batch, _ = self._apply_safety_filter(feedbacks)
            feedbacks = filtered_batch

        # Phase 1: compute all new positions
        updates: dict[TensionID, TensionAxis] = {}
        step_damping: dict[TensionID, float] = {}
        clip_info: list[dict[str, Any] | None] = []
        for fb in feedbacks:
            axis = self._axes.get(fb.tension_axis_id)
            if axis is None:
                clip_info.append(None)
                continue
            effective_delta = fb.signal * fb.confidence
            # Apply feedback cooldown damping if enabled
            cooldown_mult = 1.0
            if self._feedback_cooldown is not None:
                cooldown_mult = self._feedback_cooldown.check_and_apply(
                    fb.tension_axis_id, fb.source, self._feedback_count
                )
                effective_delta *= cooldown_mult
                # Record cooldown event if cooldown was applied
                if self._event_log is not None and cooldown_mult < 1.0:
                    self._record_event(
                        event_type=TensionEventType.COOLDOWN_APPLIED,
                        axis_id=fb.tension_axis_id,
                        source_pillar=fb.source,
                        position_before=axis.position,
                        position_after=axis.position,
                        delta=cooldown_mult,
                        confidence=fb.confidence,
                    )
            # Step at the effective damping; the stored axis keeps its configured one
            if self._adaptive_damping is not None:
                step_damping[fb.tension_axis_id] = (
                    self._adaptive_damping.effective_damping(fb.tension_axis_id)
                )
            updates[fb.tension_axis_id] = self._step_axis(axis, effective_delta)
            # DEP-019: remember whether the clamp changed this step's target;
            # recorded in phase 5 next to the FEEDBACK_APPLIED event.
            candidate, binds = self._prospective_target(axis, effective_delta)
            if binds:
                clip_info.append(
                    {
                        "axis_id": fb.tension_axis_id,
                        "position_before": axis.position,
                        "position_after": updates[fb.tension_axis_id].position,
                        "removed": updates[fb.tension_axis_id].position - candidate,
                    }
                )
            else:
                clip_info.append(None)

        # Phase 2: apply all updates
        for axis_id, new_axis in updates.items():
            self._axes[axis_id] = new_axis
            self._history[axis_id].append(new_axis.position)
            self._feedback_count += 1
            self._check_oscillation(axis_id)

        # Phase 3: feed velocity tracker for each updated axis
        if self._velocity_tracker is not None:
            for axis_id, new_axis in updates.items():
                self._velocity_tracker.on_position_update(
                    axis_id,
                    new_axis.position,
                    new_axis.default_position,
                )

        # Phase 3.5: apply momentum-modulated restoring force nudge
        if self._momentum_restoring_force is not None:
            for axis_id, new_axis in updates.items():
                momentum_score = 0.0
                if self._velocity_tracker is not None:
                    momentum_score = self._velocity_tracker.get_momentum_score(
                        axis_id
                    )
                restoring_delta = self._momentum_restoring_force.compute(
                    axis_id,
                    new_axis.position,
                    new_axis.default_position,
                    momentum_score=momentum_score,
                )
                if restoring_delta != 0.0:
                    new_position = max(
                        -1.0, min(1.0, new_axis.position + restoring_delta)
                    )
                    updates[axis_id] = new_axis.model_copy(
                        update={"position": new_position}
                    )
            # Persist restored positions
            for axis_id, new_axis in updates.items():
                self._axes[axis_id] = new_axis

        # Phase 4: notify adaptive damping controller for each updated axis
        if self._adaptive_damping is not None:
            for axis_id in updates:
                self._adaptive_damping.on_feedback(
                    axis_id,
                    self._history[axis_id],
                    self._axes[axis_id].damping,
                )

        # Phase 5: record events in the tension event log
        if self._event_log is not None:
            for fb, clip in zip(feedbacks, clip_info):
                new_axis = updates.get(fb.tension_axis_id)
                if new_axis is None:
                    continue
                if clip is not None:
                    self._record_event(
                        event_type=TensionEventType.CLIPPED,
                        axis_id=clip["axis_id"],
                        source_pillar=fb.source,
                        position_before=clip["position_before"],
                        position_after=clip["position_after"],
                        delta=clip["removed"],
                        confidence=fb.confidence,
                    )
                old_axis = self._axes.get(fb.tension_axis_id)
                # We need position_before from before the update.
                # Since updates are already applied, we use the delta to reconstruct.
                pos_after = new_axis.position
                effective_delta = fb.signal * fb.confidence
                # Step gain actually used (effective damping, not the static one)
                used_damping = step_damping.get(
                    fb.tension_axis_id, new_axis.damping
                )
                pos_before = pos_after - effective_delta * (1 - used_damping)
                self._record_event(
                    event_type=TensionEventType.FEEDBACK_APPLIED,
                    axis_id=fb.tension_axis_id,
                    source_pillar=fb.source,
                    position_before=pos_before,
                    position_after=pos_after,
                    delta=effective_delta,
                    confidence=fb.confidence,
                )

        return self.snapshot()

    def adjust_default(self, axis_id: TensionID, outcome_signal: float) -> TensionAxis:
        """Slowly adapt the default position (set point) based on outcomes.

        Unlike apply_feedback which moves the current position, this
        moves the homeostasis target — the position the system returns
        to when not stimulated. This is how the agent *learns*.
        """
        axis = self._axes.get(axis_id)
        if axis is None:
            raise KeyError(f"Unknown tension axis '{axis_id}'")

        old_default = axis.default_position
        shift = outcome_signal * axis.learning_rate
        new_default = axis.default_position + shift
        new_default = max(-1.0, min(1.0, new_default))

        new_axis = axis.model_copy(update={"default_position": new_default})
        self._axes[axis_id] = new_axis

        # Record event in the tension event log
        if self._event_log is not None:
            self._record_event(
                event_type=TensionEventType.DEFAULT_ADJUSTED,
                axis_id=axis_id,
                source_pillar=axis.pillar,
                position_before=old_default,
                position_after=new_default,
                delta=shift,
                confidence=1.0,
            )

        return new_axis

    def get_behavior_profile(self) -> dict[TensionID, float]:
        """Extract current positions as a flat dict for behavior modulation.

        This is what pillar implementations consume to decide *how*
        to operate — e.g., a cognition module reads 'shallow_deep' to
        decide how many reasoning steps to take.
        """
        return {axis_id: axis.position for axis_id, axis in self._axes.items()}

    def reset(self, *, keep_defaults: bool = True) -> None:
        """Return all axes to their default positions (or absolute zero)."""
        for axis_id, axis in self._axes.items():
            target = axis.default_position if keep_defaults else 0.0
            self._axes[axis_id] = axis.model_copy(update={"position": target})
            self._history[axis_id].clear()
        # Reset adaptive damping if present
        if self._adaptive_damping is not None:
            self._adaptive_damping.reset()
            for axis in self._axes.values():
                self._adaptive_damping.register_axis(axis.id, axis.damping)
            # Re-wire velocity tracker if both are present
            if self._velocity_tracker is not None:
                self._adaptive_damping.velocity_tracker = self._velocity_tracker

        # Reset velocity tracker if present
        if self._velocity_tracker is not None:
            self._velocity_tracker.reset()
            for axis in self._axes.values():
                self._velocity_tracker.register_axis(axis.id)

        # Reset convergence detector if present
        if self._convergence_detector is not None:
            self._convergence_detector.reset()

        # Reset momentum-modulated restoring force if present
        if self._momentum_restoring_force is not None:
            self._momentum_restoring_force.reset()

        # Record reset event in the tension event log
        if self._event_log is not None:
            self._record_event(
                event_type=TensionEventType.RESET,
                axis_id="",
                source_pillar=Pillar.COGNITION,  # Engine-wide event
                position_before=0.0,
                position_after=0.0,
                delta=0.0,
                confidence=0.0,
            )

    def tension_distance(self) -> float:
        """Aggregate drift from homeostasis — how 'stressed' the agent is.

        Returns the RMS distance of all axes from their defaults.
        High values indicate the agent is far from its learned
        equilibrium and may be in an unfamiliar situation.
        """
        if not self._axes:
            return 0.0
        squared = sum(a.distance_from_default() ** 2 for a in self._axes.values())
        return math.sqrt(squared / len(self._axes))

    def get_axis(self, axis_id: TensionID) -> TensionAxis | None:
        """Look up a single axis by ID."""
        return self._axes.get(axis_id)

    @property
    def adaptive_damping(self) -> AdaptiveDampingController | None:
        """The adaptive damping controller, or None if not enabled."""
        return self._adaptive_damping

    @property
    def velocity_tracker(self) -> TensionVelocityTracker | None:
        """The velocity tracker, or None if not enabled."""
        return self._velocity_tracker

    @velocity_tracker.setter
    def velocity_tracker(self, tracker: TensionVelocityTracker | None) -> None:
        """Bind or unbind the velocity tracker, registering any missing axes.

        Public equivalent of passing ``velocity_tracker=`` to the constructor
        for an engine that already exists (iteration-047 — the fleet fixture
        and the DEP-013 probe needed this and used to poke the private field
        and register axes by hand).  Axes the tracker already tracks keep
        their history: ``TensionVelocityTracker.register_axis`` resets the
        axis window, so only untracked axes are registered here.
        """
        self._velocity_tracker = tracker
        if tracker is None:
            return
        tracked = tracker.all_velocities()
        for axis in self._axes.values():
            if axis.id not in tracked:
                tracker.register_axis(axis.id)

    @property
    def envelope_audit(self) -> EnvelopeAudit | None:
        """The attached ``EnvelopeAudit``, or None (DEP-019, read-only)."""
        return self._envelope_audit

    def attach_envelope_audit(
        self, audit: EnvelopeAudit | None = None
    ) -> EnvelopeAudit:
        """Attach a read-only ``EnvelopeAudit`` to this engine (DEP-019).

        From here on ``_step_axis`` counts every feedback step and whether
        ``axis.clip`` bound its target; ``audit.sample(engine)`` then reports
        per-tick envelope state (boundary occupancy, clip binds, deadband,
        damping range, static-damping drift, pinned axes).  The audit changes
        nothing in the control path: the positions, history, controller and
        log are byte-identical with or without it attached (the only
        difference is the CLIPPED events the log now records on its own).

        Args:
            audit: An existing audit to attach, or None to create one.

        Returns:
            The attached ``EnvelopeAudit``.
        """
        if audit is None:
            audit = EnvelopeAudit()
        self._envelope_audit = audit
        return audit

    def detach_envelope_audit(self) -> EnvelopeAudit | None:
        """Detach and return the current audit (None if there was none)."""
        audit = self._envelope_audit
        self._envelope_audit = None
        return audit

    @property
    def safety_filter(self) -> TensionSafetyFilter | None:
        """The attached band safety filter, or None (DEP-020, default off)."""
        return self._safety_filter

    @property
    def filter_steps(self) -> int:
        """Feedback steps the attached filter has considered (0 if none)."""
        return self._filter_steps

    @property
    def filter_interventions(self) -> int:
        """Feedback steps the attached filter changed or dropped (0 if none)."""
        return self._filter_interventions

    @property
    def filter_intervention_rate(self) -> float:
        """``filter_interventions / filter_steps`` (0.0 when no steps yet)."""
        if self._filter_steps == 0:
            return 0.0
        return self._filter_interventions / self._filter_steps

    @property
    def filter_projected(self) -> int:
        """Interventions taken in ``project`` mode (0 if none, DEP-020)."""
        return self._filter_projected

    @property
    def filter_rejected(self) -> int:
        """Interventions taken in ``reject`` mode (0 if none, DEP-020)."""
        return self._filter_rejected

    @property
    def filter_interventions_by_axis(self) -> dict[TensionID, int]:
        """Per-axis intervention counts, keys in first-hit order (a copy).

        The dict returned is a snapshot: mutating it does not change the
        engine.  Keys are the axes hit at least once; values sum to
        ``filter_interventions``.  ``filter_projected + filter_rejected``
        also equals ``filter_interventions``.
        """
        return dict(self._filter_interventions_by_axis)

    def attach_safety_filter(
        self, safety_filter: TensionSafetyFilter | None = None
    ) -> TensionSafetyFilter:
        """Attach a band safety filter to this engine (DEP-020).

        From here on every ``apply_feedback`` / ``apply_feedback_batch`` call
        runs the filter first: a step whose prospective target
        ``p + (1 - gain) * signal * confidence`` leaves ``|p - p*| <= band``
        is either projected onto the boundary (``mode="project"`` — the
        signal is scaled down, never up) or dropped (``mode="reject"``).
        Intervened steps are recorded as FILTERED events when an event log is
        attached and counted in ``filter_steps`` / ``filter_interventions``.

        Args:
            safety_filter: An existing filter to attach, or None for the
                default (band 0.8, project).

        Returns:
            The attached ``TensionSafetyFilter``.
        """
        if safety_filter is None:
            safety_filter = TensionSafetyFilter()
        self._safety_filter = safety_filter
        return safety_filter

    def detach_safety_filter(self) -> TensionSafetyFilter | None:
        """Detach and return the current filter (None if there was none).

        The counters are left as they are (they describe the history of the
        engine, not the attachment): ``filter_steps``,
        ``filter_interventions``, ``filter_projected``, ``filter_rejected``
        and ``filter_interventions_by_axis`` keep their values, stay readable
        through the properties, and are still written by ``to_dict()`` — so
        after a detach ``safety_filter is None`` with
        ``filter_interventions > 0`` is a real, meaningful state.
        """
        safety_filter = self._safety_filter
        self._safety_filter = None
        return safety_filter

    def view_for(self, pillar: Pillar) -> PillarEquilibriumView:
        """Create a structured read-only view for a specific pillar.

        This is the pull-side complement to push-side Feedback. Each pillar
        calls this at the start of its tick to get a current snapshot of:
        - Its own tension axes (directly modulate behavior)
        - Cross-pillar axes (indirect influence)
        - Aggregate stress level (how far from homeostasis)
        - Per-axis drift from set points
        - Oscillation warnings

        Args:
            pillar: Which pillar is requesting the view.

        Returns:
            A PillarEquilibriumView scoped to the requesting pillar.
        """
        return PillarEquilibriumView(
            pillar=pillar,
            axes=self._axes,
            history=self._history,
            oscillation_threshold=self._oscillation_threshold,
            velocity_tracker=self._velocity_tracker,
            event_log=self._event_log,
            feedback_cooldown=self._feedback_cooldown,
            health_scorer=self._health_scorer,
            _engine_axes=self._axes,
            _engine_adaptive_damping=self._adaptive_damping,
            _engine_velocity_tracker=self._velocity_tracker,
            _engine_total_oscillation_events=self._oscillation_events,
            convergence_status=self._convergence_detector.current_status
            if self._convergence_detector is not None else None,
        )

    # ── Internal ─────────────────────────────────────────────────

    def _check_oscillation(self, axis_id: TensionID) -> None:
        """Detect oscillatory behavior on a tension axis.

        Oscillation means the feedback loop is unstable — the axis is
        swinging back and forth too rapidly. This can happen when
        two pillars send contradictory feedback.
        """
        history = self._history[axis_id]
        if len(history) < self._oscillation_window:
            return

        # Compute standard deviation of recent positions.
        # High stddev in a short window = rapid movement = oscillation.
        n = len(history)
        mean = sum(history) / n
        variance = sum((x - mean) ** 2 for x in history) / n
        stddev = math.sqrt(variance)

        if stddev > self._oscillation_threshold:
            self._oscillation_events += 1

            # Record oscillation detection event in the tension event log
            if self._event_log is not None:
                axis = self._axes.get(axis_id)
                self._record_event(
                    event_type=TensionEventType.OSCILLATION_DETECTED,
                    axis_id=axis_id,
                    source_pillar=axis.pillar if axis else Pillar.COGNITION,
                    position_before=mean,
                    position_after=history[-1] if history else 0.0,
                    delta=stddev,
                    confidence=0.0,
                )
            # Don't raise — just increment the counter. The caller
            # can decide whether to escalate.

    # ── Serialization ───────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the equilibrium engine state for cross-session persistence.

        Saves all tension axes with current positions, oscillation history,
        feedback count, and configuration parameters. The agent can be
        resumed with identical equilibrium state — no learning lost.

        Returns:
            A JSON-serializable dict of all engine state.
        """
        return {
            "axes": [
                {
                    "id": a.id,
                    "pillar": a.pillar.value,
                    "pole_left": a.pole_left,
                    "pole_right": a.pole_right,
                    "position": a.position,
                    "default_position": a.default_position,
                    "damping": a.damping,
                    "configured_damping": a.configured_damping,
                    "learning_rate": a.learning_rate,
                }
                for a in self._axes.values()
            ],
            "history": {
                axis_id: list(hist)
                for axis_id, hist in self._history.items()
            },
            "oscillation_threshold": self._oscillation_threshold,
            "oscillation_window": self._oscillation_window,
            "feedback_count": self._feedback_count,
            "oscillation_events": self._oscillation_events,
            "adaptive_damping_state": (
                self._adaptive_damping.to_dict() if self._adaptive_damping is not None else None
            ),
            "velocity_tracker_state": (
                self._velocity_tracker.to_dict() if self._velocity_tracker is not None else None
            ),
            "event_log_state": (
                self._event_log.to_dict() if self._event_log is not None else None
            ),
            # DEP-025: the event ordinal and the attribution stamped on the
            # next event.  Without the ordinal a restored agent reused
            # ordinals 1..N against events already in the restored log.
            "event_ordinal": self._tick,
            "event_attribution": {
                "agent_id": self._event_agent_id,
                "agent_tick": self._event_agent_tick,
            },
            "feedback_cooldown_state": (
                self._feedback_cooldown.to_dict() if self._feedback_cooldown is not None else None
            ),
            "health_score_state": (
                self._health_scorer.to_dict() if self._health_scorer is not None else None
            ),
            "convergence_detector_state": (
                self._convergence_detector.to_dict() if self._convergence_detector is not None else None
            ),
            "momentum_restoring_force_state": (
                self._momentum_restoring_force.serialize() if self._momentum_restoring_force is not None else None
            ),
            "safety_filter_state": (
                self._safety_filter.to_dict() if self._safety_filter is not None else None
            ),
            "filter_steps": self._filter_steps,
            "filter_interventions": self._filter_interventions,
            "filter_projected": self._filter_projected,
            "filter_rejected": self._filter_rejected,
            "filter_interventions_by_axis": dict(self._filter_interventions_by_axis),
            }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EquilibriumEngine:
        """Deserialize equilibrium engine state.

        Reconstructs all tension axes with saved positions, restores
        oscillation history, and resets feedback counters from saved
        values.

        A payload written before iteration-046 has no ``filter_projected`` /
        ``filter_rejected`` / ``filter_interventions_by_axis``: those restore
        to 0 / 0 / {} while ``filter_steps`` and ``filter_interventions`` come
        back intact, so for a pre-046 payload the split does not sum to the
        total (it was never recorded).

        Args:
            data: A dict produced by to_dict().

        Returns:
            A reconstructed EquilibriumEngine with full tension state.
        """
        from isonome.types import Pillar, TensionAxis

        # Rebuild axes from saved data
        saved_axes = data.get("axes", [])
        axes = []
        for a_data in saved_axes:
            try:
                pillar = Pillar(a_data.get("pillar", "cognition"))
            except ValueError:
                pillar = Pillar.COGNITION
            axis = TensionAxis(
                id=a_data.get("id", "unknown"),
                pillar=pillar,
                pole_left=a_data.get("pole_left", "left"),
                pole_right=a_data.get("pole_right", "right"),
                position=a_data.get("position", 0.0),
                default_position=a_data.get("default_position", 0.0),
                damping=a_data.get("damping", 0.3),
                configured_damping=a_data.get("configured_damping"),
                learning_rate=a_data.get("learning_rate", 0.1),
            )
            axes.append(axis)

        engine = cls(
            axes=axes,
            oscillation_threshold=data.get("oscillation_threshold", 0.6),
            oscillation_window=data.get("oscillation_window", 8),
        )

        # Restore adaptive damping controller if present
        ad_state = data.get("adaptive_damping_state")
        if ad_state is not None:
            controller = AdaptiveDampingController.from_dict(ad_state)
            engine._adaptive_damping = controller
            # Re-register axes with the restored controller
            for axis in engine._axes.values():
                if axis.id not in controller._effective_damping:
                    controller.register_axis(axis.id, axis.damping)

        # Restore velocity tracker if present
        vt_state = data.get("velocity_tracker_state")
        if vt_state is not None:
            tracker = TensionVelocityTracker.from_dict(vt_state)
            engine._velocity_tracker = tracker
            # Re-register any axes not in the tracker
            for axis in engine._axes.values():
                if axis.id not in tracker._velocity:
                    tracker.register_axis(axis.id)

        # Wire velocity tracker to adaptive damping controller
        # when both are restored
        if engine._adaptive_damping is not None and engine._velocity_tracker is not None:
            engine._adaptive_damping.velocity_tracker = engine._velocity_tracker

        # Restore oscillation history
        saved_history = data.get("history", {})
        for axis_id, hist_list in saved_history.items():
            if axis_id in engine._history:
                engine._history[axis_id].clear()
                for val in hist_list:
                    engine._history[axis_id].append(float(val))

        # Restore counters
        # Restore positions (__init__ resets to default_position, so we override)
        saved_axes = data.get("axes", [])
        for a_data in saved_axes:
            aid = a_data.get("id", "")
            saved_pos = float(a_data.get("position", 0.0))
            if aid in engine._axes:
                engine._axes[aid] = engine._axes[aid].model_copy(
                    update={"position": saved_pos}
                )

        engine._feedback_count = int(data.get("feedback_count", 0))
        engine._oscillation_events = int(data.get("oscillation_events", 0))

        # Restore event log if present
        el_state = data.get("event_log_state")
        if el_state is not None:
            from isonome.equilibrium.event_log import TensionEventLog
            engine._event_log = TensionEventLog.from_dict(el_state)

        # DEP-025: restore the event ordinal and the event attribution.
        # A pre-DEP-025 payload has neither: the ordinal stays 0 and the
        # attribution stays unset (unknown), never guessed.
        engine._tick = int(data.get("event_ordinal", 0))
        attribution = data.get("event_attribution")
        if isinstance(attribution, dict):
            agent_tick = attribution.get("agent_tick")
            engine._event_agent_id = attribution.get("agent_id")
            engine._event_agent_tick = (
                int(agent_tick) if agent_tick is not None else None
            )

        # Restore feedback cooldown if present
        fc_state = data.get("feedback_cooldown_state")
        if fc_state is not None:
            engine._feedback_cooldown = FeedbackCooldownManager.from_dict(fc_state)

        # Restore health scorer if present
        hs_state = data.get("health_score_state")
        if hs_state is not None:
            from isonome.equilibrium.health import EquilibriumHealthScore
            engine._health_scorer = EquilibriumHealthScore.from_dict(hs_state)

        # Restore convergence detector if present
        cd_state = data.get("convergence_detector_state")
        if cd_state is not None:
            engine._convergence_detector = ConvergenceDetector.from_dict(cd_state)

        # Restore momentum restoring force if present
        mrf_state = data.get("momentum_restoring_force_state")
        if mrf_state is not None:
            engine._momentum_restoring_force = MomentumRestoringForce.from_serialized(mrf_state)

        # Restore band safety filter if present (DEP-020, default off)
        sf_state = data.get("safety_filter_state")
        if sf_state is not None:
            engine._safety_filter = TensionSafetyFilter.from_dict(sf_state)
        engine._filter_steps = int(data.get("filter_steps", 0))
        engine._filter_interventions = int(data.get("filter_interventions", 0))
        engine._filter_projected = int(data.get("filter_projected", 0))
        engine._filter_rejected = int(data.get("filter_rejected", 0))
        by_axis = data.get("filter_interventions_by_axis")
        if isinstance(by_axis, dict):
            try:
                engine._filter_interventions_by_axis = {
                    str(axis_id): int(count) for axis_id, count in by_axis.items()
                }
            except (TypeError, ValueError):
                engine._filter_interventions_by_axis = {}

        return engine
