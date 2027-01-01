"""Envelope audit — read-only observation of what bounds a tension axis.

DEP-019, phase 1 of research/safety-constrained-autonomy.md (design sketch:
"read-only envelope audit").  The tension event log cannot distinguish "the
axis returned to its default" from "the axis was held at the clip": the clamp
that truncates a feedback target to ``axis.clip`` used to leave no trace, and
nothing in the framework reported whether an axis is inside a declared band,
how often the clamp removes part of a step, or whether the stored static
``damping`` field still equals the value the axis was configured with.

This module adds the observation surface only.  It writes to NOTHING in the
control path:

- ``EnvelopeAudit.note_step`` is called from ``EquilibriumEngine._step_axis``
  (the single choke point both ``apply_feedback`` and ``apply_feedback_batch``
  route through) and only increments two counters.
- ``EnvelopeAudit.sample(engine)`` reads the engine's axes, effective
  dampings, oscillation window and configured dampings, and returns a frozen
  ``EnvelopeSample``.  No position, history, controller or log is touched.

The four claims the research separates, kept separate here:

- **boundedness** — the clamp holds ``|p| <= clip`` unconditionally, whether or
  not the dynamics would.  ``clip_bind_rate()`` / ``boundary_occupancy()``
  measure how much of that is the clamp's work rather than the dynamics'.
- **which bound** — ``bounded_by()`` is ``"CLAMP"`` if any step was bound or any
  sample held an axis on the wall, else ``"DYNAMICS"`` (no clamp observed in
  this run; not a proof the dynamics are bounded — a *safety* claim needs the
  certificate P4 of the research, not this audit).
- **the band** — ``deadband_open`` records ``stress > deadband`` (default 0.3,
  the engine's moderate-stress threshold); the audit does not enforce it.
- **the gain** — ``damping_min/max``, ``static_damping_changed`` and
  ``pinned_axes`` expose whether the adaptive controller is saturated
  (pinned at its ceiling while the axis is not oscillating — the DEP-018 latch
  signature, now also detectable without a snapshot of the base value because
  ``TensionAxis.configured_damping`` carries it).

A zero bind rate is a property of the *load*, not of the system: with
independent draws of N(0, 0.15) per axis the default 8-axis engine never
reaches the clamp at all, while a coherent +-0.5 load binds ~10% of steps
(examples/safety_envelope_probe.py, examples/envelope_audit_probe.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from isonome.types import TensionID

__all__ = [
    "DEFAULT_DEADBAND",
    "EnvelopeAudit",
    "EnvelopeSample",
]

#: The engine's moderate-stress threshold; ``is_stressed`` in
#: ``PillarEquilibriumView`` and the research's "deadband open" both use it.
DEFAULT_DEADBAND = 0.3

#: Float tolerance for "sitting on the bound".
_BOUNDARY_EPS = 1e-12


@dataclass(frozen=True)
class EnvelopeSample:
    """One snapshot of the envelope, taken after a tick.

    Attributes:
        tick: Audit tick (``sample()`` numbers them 1, 2, ... unless given).
        boundary_axes: Axes sitting on a ``clip`` bound at sample time.
        prospective_clip_binds: Steps since the previous sample whose
            unclipped target fell outside ``axis.clip`` (the clamp changed the
            step).  Counted at ``_step_axis``, so it includes paths that do
            not log an event.
        steps: Feedback steps since the previous sample (the denominator).
        stress: RMS drift from homeostasis across all axes
            (same formula and value as ``PillarEquilibriumView.stress_level``).
        deadband_open: ``stress > deadband``.
        damping_min: Min effective damping over all axes.
        damping_max: Max effective damping over all axes.
        static_damping_changed: Any axis whose stored ``damping`` differs from
            its ``configured_damping`` — the static field was overwritten.
        latched_axes: The axes behind ``static_damping_changed``.
        pinned_axes: Axes whose effective damping is at the adaptive
            controller's ceiling while their oscillation window looks quiet
            (``stddev <= oscillation_threshold``) — the "pinned at max with no
            oscillation to explain it" liveness flag.  Empty without a
            controller or without enough history (>= 4 samples).
    """

    tick: int
    boundary_axes: tuple[TensionID, ...]
    prospective_clip_binds: int
    steps: int
    stress: float
    deadband_open: bool
    damping_min: float
    damping_max: float
    static_damping_changed: bool
    latched_axes: tuple[TensionID, ...]
    pinned_axes: tuple[TensionID, ...]

    @property
    def clip_rate(self) -> float:
        """Fraction of this sample's steps the clamp truncated."""
        return self.prospective_clip_binds / self.steps if self.steps else 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view of the sample."""
        return {
            "tick": self.tick,
            "boundary_axes": list(self.boundary_axes),
            "prospective_clip_binds": self.prospective_clip_binds,
            "steps": self.steps,
            "clip_rate": self.clip_rate,
            "stress": self.stress,
            "deadband_open": self.deadband_open,
            "damping_min": self.damping_min,
            "damping_max": self.damping_max,
            "static_damping_changed": self.static_damping_changed,
            "latched_axes": list(self.latched_axes),
            "pinned_axes": list(self.pinned_axes),
        }


@dataclass
class EnvelopeAudit:
    """Read-only per-tick envelope observer plus its aggregate verdicts.

    Attach to an engine with ``engine.attach_envelope_audit(audit)`` (or build
    one with ``EnvelopeAudit.from_engine(...)``); call ``sample(engine)`` once
    per tick.  Counters are accumulated between samples.

    The object is deliberately not frozen: it holds the accumulated samples and
    the two step counters.  It never holds a reference that can mutate the
    engine.
    """

    deadband: float = DEFAULT_DEADBAND
    samples: list[EnvelopeSample] = field(default_factory=list)
    _steps: int = 0
    _binds: int = 0
    _tick: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadband) or self.deadband < 0.0:
            raise ValueError(f"deadband must be a finite value >= 0, got {self.deadband}")

    # ── Counters (called by the engine at the step choke point) ──────

    def note_step(self, *, binds: bool) -> None:
        """Count one feedback step; ``binds`` if ``axis.clip`` cut its target."""
        self._steps += 1
        if binds:
            self._binds += 1

    # ── Sampling ─────────────────────────────────────────────────────

    def sample(self, engine: Any, *, tick: int | None = None) -> EnvelopeSample:
        """Read the engine and append one ``EnvelopeSample`` (default: tick+1)."""
        if tick is None:
            self._tick += 1
            tick = self._tick
        else:
            self._tick = max(self._tick, tick)

        axes = tuple(engine.axes)
        controller = getattr(engine, "_adaptive_damping", None)
        threshold = getattr(engine, "_oscillation_threshold", 0.6)

        drift_sq = 0.0
        boundary: list[TensionID] = []
        latched: list[TensionID] = []
        pinned: list[TensionID] = []
        eff_dampings: list[float] = []

        for axis in axes:
            drift_sq += (axis.position - axis.default_position) ** 2
            lo, hi = axis.clip
            if (
                abs(axis.position - lo) <= _BOUNDARY_EPS
                or abs(axis.position - hi) <= _BOUNDARY_EPS
            ):
                boundary.append(axis.id)

            if axis.configured_damping is not None and (
                abs(axis.damping - axis.configured_damping) > _BOUNDARY_EPS
            ):
                latched.append(axis.id)

            if controller is not None:
                eff = controller.effective_damping(axis.id)
                eff_dampings.append(eff)
                if abs(eff - controller.damping_max) <= _BOUNDARY_EPS:
                    history = engine._history.get(axis.id)
                    if history is not None and len(history) >= 4:
                        n = len(history)
                        mean = sum(history) / n
                        var = sum((x - mean) ** 2 for x in history) / n
                        if math.sqrt(var) <= threshold:
                            pinned.append(axis.id)
            else:
                eff_dampings.append(axis.damping)

        stress = math.sqrt(drift_sq / len(axes)) if axes else 0.0

        sample = EnvelopeSample(
            tick=tick,
            boundary_axes=tuple(boundary),
            prospective_clip_binds=self._binds,
            steps=self._steps,
            stress=stress,
            deadband_open=stress > self.deadband,
            damping_min=min(eff_dampings) if eff_dampings else 0.0,
            damping_max=max(eff_dampings) if eff_dampings else 0.0,
            static_damping_changed=bool(latched),
            latched_axes=tuple(latched),
            pinned_axes=tuple(pinned),
        )
        self.samples.append(sample)
        self._steps = 0
        self._binds = 0
        return sample

    @classmethod
    def from_engine(
        cls,
        engine: Any,
        ticks: int,
        *,
        driver: Callable[[Any], None] | None = None,
        deadband: float = DEFAULT_DEADBAND,
    ) -> EnvelopeAudit:
        """Attach a fresh audit to ``engine``, run ``ticks`` ticks, return it.

        Args:
            engine: The ``EquilibriumEngine`` to observe.  The audit stays
                attached afterwards (call ``engine.detach_envelope_audit()``).
            ticks: Number of samples to take.
            driver: Called once per tick before the sample, with the engine —
                this is where feedback is applied.  ``None`` observes a static
                engine.
            deadband: Stress threshold for ``deadband_open``.
        """
        audit = cls(deadband=deadband)
        engine.attach_envelope_audit(audit)
        for _ in range(int(ticks)):
            if driver is not None:
                driver(engine)
            audit.sample(engine)
        return audit

    # ── Aggregates ───────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def boundary_occupancy(self) -> float:
        """Fraction of samples with at least one axis on a ``clip`` bound."""
        if not self.samples:
            return 0.0
        return sum(1 for s in self.samples if s.boundary_axes) / len(self.samples)

    def clip_bind_rate(self) -> float:
        """Prospective binds / steps over the whole run (0.0 with no steps)."""
        steps = sum(s.steps for s in self.samples)
        if not steps:
            return 0.0
        return sum(s.prospective_clip_binds for s in self.samples) / steps

    def bounded_by(self) -> Literal["DYNAMICS", "CLAMP"]:
        """``"CLAMP"`` if the clamp bound anything in this run, else ``"DYNAMICS"``.

        ``"DYNAMICS"`` only means "no clamp bind was observed on this run's
        load"; it is not a certificate that the dynamics are bounded.
        """
        if self.clip_bind_rate() > 0.0 or self.boundary_occupancy() > 0.0:
            return "CLAMP"
        return "DYNAMICS"

    def saturated_axes(self) -> dict[TensionID, int]:
        """Axes seen on a ``clip`` bound, with the number of samples on it."""
        counts: dict[TensionID, int] = {}
        for s in self.samples:
            for axis_id in s.boundary_axes:
                counts[axis_id] = counts.get(axis_id, 0) + 1
        return counts

    def deadband_open_rate(self) -> float:
        """Fraction of samples with ``stress > deadband``."""
        if not self.samples:
            return 0.0
        return sum(1 for s in self.samples if s.deadband_open) / len(self.samples)

    def pinned_axes(self) -> dict[TensionID, int]:
        """Axes flagged pinned at the damping ceiling, with sample counts."""
        counts: dict[TensionID, int] = {}
        for s in self.samples:
            for axis_id in s.pinned_axes:
                counts[axis_id] = counts.get(axis_id, 0) + 1
        return counts

    def latched_axes(self) -> dict[TensionID, int]:
        """Axes whose stored damping differs from ``configured_damping``."""
        counts: dict[TensionID, int] = {}
        for s in self.samples:
            for axis_id in s.latched_axes:
                counts[axis_id] = counts.get(axis_id, 0) + 1
        return counts

    def summary(self) -> dict[str, Any]:
        """Aggregate verdict of the whole run."""
        damping_min = min((s.damping_min for s in self.samples), default=0.0)
        damping_max = max((s.damping_max for s in self.samples), default=0.0)
        return {
            "ticks": len(self.samples),
            "steps": sum(s.steps for s in self.samples),
            "prospective_clip_binds": sum(s.prospective_clip_binds for s in self.samples),
            "clip_bind_rate": self.clip_bind_rate(),
            "boundary_occupancy": self.boundary_occupancy(),
            "saturated_axes": self.saturated_axes(),
            "deadband_open_rate": self.deadband_open_rate(),
            "max_stress": max((s.stress for s in self.samples), default=0.0),
            "damping_min": damping_min,
            "damping_max": damping_max,
            "static_damping_changed": any(s.static_damping_changed for s in self.samples),
            "latched_axes": self.latched_axes(),
            "pinned_axes": self.pinned_axes(),
            "bounded_by": self.bounded_by(),
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view: aggregate summary + per-tick samples."""
        return {
            **self.summary(),
            "deadband": self.deadband,
            "samples": [s.to_dict() for s in self.samples],
        }

    def __repr__(self) -> str:
        return (
            f"EnvelopeAudit(ticks={len(self.samples)}, "
            f"clip_rate={self.clip_bind_rate():.4f}, "
            f"boundary_occupancy={self.boundary_occupancy():.3f}, "
            f"bounded_by={self.bounded_by()!r})"
        )
