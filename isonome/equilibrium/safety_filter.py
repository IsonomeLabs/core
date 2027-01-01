"""Band safety filter — the first component with authority over a tension step.

DEP-020 / research/safety-constrained-autonomy.md §"Design sketch: band safety
filter" (phase 2 of 4).  Phase P1 (iter-044) added the read-only
``EnvelopeAudit``; this module adds the first thing that can *refuse* a step:

- a declared band ``|p - p*| <= band`` around the axis's ``default_position``
  (``band`` defaults to 0.8, strictly inside the clip bound 1.0);
- a filter that runs before the step and either **projects** the target onto
  the band boundary (scale the signal down so the target lands on the bound)
  or **rejects** the step outright (drop the feedback);
- ``FilterResult`` reports what it did per call: ``interventions``, the keep
  fraction per input (``scales``), ``intervention_rate``, and the axes hit.

Semantics, stated exactly (the research pre-registered these):

- the band is enforced on **steps**, not on states.  A step whose prospective
  target ``p + (1 - gain) * signal * confidence`` lies inside
  ``[p* - band, p* + band]`` is passed through untouched.
- **project** mode: a target outside the band is scaled down along the same
  direction so the projected target lands on the boundary.  The keep fraction
  is ``(boundary - p) / (target - p)`` and is strictly in ``[0, 1)``; the step
  is never amplified.
- **reject** mode: the feedback is dropped (keep fraction 0.0, not in
  ``feedbacks``).
- an axis that is **already** outside the band (only possible from a payload,
  a changed band or a hand-set position) is never moved further out: outward
  steps are projected to zero / rejected, inward steps are passed through even
  if their target is still outside the band, so recovery is always allowed.
  The filter does not claim the state is in band when it is not.
- a zero step (``delta == 0``) or a zero-gain step (``gain >= 1``) cannot
  cross a bound and is left untouched.
- the band bounds are intersected with ``axis.clip``, so a projected target is
  always achievable inside the hard envelope.  On the default axes the band is
  the binding bound on 6 of 8 axes; on ``divergent_convergent`` (hi 1.10) and
  ``autonomy_safety`` (lo -1.20) the clip is tighter, so there the declared
  band is the clip (0.7 / 0.6 wide on that side, not 0.8).

This is a filter, not a certificate (P4 of the research is the certificate:
exact k-step reachability for the unsaturated mode and a multiple-Lyapunov
condition for the relay-selected modes).  ``TensionSafetyFilter`` is default
off: an engine without an attached filter behaves byte-identically to before.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from isonome.types import Feedback, TensionID

if TYPE_CHECKING:  # pragma: no cover - typing only
    from isonome.equilibrium import EquilibriumEngine
    from isonome.types import TensionAxis

__all__ = [
    "DEFAULT_BAND",
    "FilterResult",
    "TensionSafetyFilter",
]

#: Registered band for the pre-registered experiment (research §5).
DEFAULT_BAND = 0.8

_MODES = ("project", "reject")


@dataclass(frozen=True)
class FilterResult:
    """What one call to ``TensionSafetyFilter.filter`` did.

    Attributes:
        feedbacks: The feedbacks to apply, in input order.  Same length as the
            input in ``project`` mode; shorter in ``reject`` mode (dropped
            feedbacks are absent).
        scales: The keep fraction for every *input* feedback, aligned with the
            input sequence (1.0 = untouched, 0.0 = projected to zero or
            rejected).  ``feedbacks`` is always the subsequence with
            ``scale > 0`` in ``project`` mode, or ``scale == 1.0`` in
            ``reject`` mode.
        steps: Number of input feedbacks considered (the denominator of
            ``intervention_rate``).
        interventions: Feedbacks whose keep fraction differs from 1.0.
        projected: Interventions taken in ``project`` mode.
        rejected: Interventions taken in ``reject`` mode.
        max_scale: Largest keep fraction among intervened steps (1.0 when
            nothing intervened).
        min_scale: Smallest keep fraction among intervened steps (1.0 when
            nothing intervened; 0.0 if any step was rejected or zeroed).
        intervened_axes: Axis ids hit by at least one intervention, in
            first-hit order.
        intervention_counts: ``(axis_id, count)`` for every axis that was
            intervened on, in the same first-hit order as ``intervened_axes``;
            the counts sum to ``interventions``.  A batch can intervene on the
            same axis more than once, so ``len(intervened_axes)`` is not the
            number of interventions.
    """

    feedbacks: tuple[Feedback, ...]
    scales: tuple[float, ...]
    steps: int
    interventions: int
    projected: int
    rejected: int
    max_scale: float
    min_scale: float
    intervened_axes: tuple[TensionID, ...]
    intervention_counts: tuple[tuple[TensionID, int], ...] = ()

    @property
    def counts_by_axis(self) -> dict[TensionID, int]:
        """``{axis_id: interventions}`` (same order as ``intervened_axes``)."""
        return dict(self.intervention_counts)

    @property
    def intervention_rate(self) -> float:
        """Fraction of steps the filter changed (0.0 when there were none)."""
        return self.interventions / self.steps if self.steps else 0.0

    @property
    def changed(self) -> bool:
        """True when the filter changed at least one step."""
        return self.interventions > 0

    def summary(self) -> dict[str, Any]:
        """JSON-serializable summary (counts, rate, scale range, axes)."""
        return {
            "steps": self.steps,
            "interventions": self.interventions,
            "projected": self.projected,
            "rejected": self.rejected,
            "intervention_rate": self.intervention_rate,
            "max_scale": self.max_scale,
            "min_scale": self.min_scale,
            "intervened_axes": list(self.intervened_axes),
            "intervention_counts": self.counts_by_axis,
        }


@dataclass(frozen=True)
class TensionSafetyFilter:
    """Project or reject feedback steps whose target leaves a declared band.

    Args:
        band: Half-width of the band around each axis's ``default_position``
            (``|p - p*| <= band``).  Must be in ``(0, 1]``; default 0.8, the
            pre-registered value.
        mode: ``"project"`` scales the signal so the target lands on the band
            boundary; ``"reject"`` drops the feedback.  Default ``"project"``.
    """

    band: float = DEFAULT_BAND
    mode: Literal["project", "reject"] = "project"

    def __post_init__(self) -> None:
        if isinstance(self.band, bool) or not isinstance(self.band, (int, float)):
            raise TypeError(f"band must be a number in (0, 1]; got {self.band!r}")
        if not 0.0 < float(self.band) <= 1.0:
            raise ValueError(f"band must be in (0, 1]; got {self.band!r}")
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}; got {self.mode!r}")
        object.__setattr__(self, "band", float(self.band))

    # -- geometry -----------------------------------------------------------

    def band_bounds(self, axis: TensionAxis) -> tuple[float, float]:
        """Return ``(low, high)`` of the band around ``axis.default_position``.

        Intersected with ``axis.clip`` so the band never declares a target the
        hard clip would truncate.  On the two default axes whose band bound
        falls outside the clip (``divergent_convergent`` high 1.10,
        ``autonomy_safety`` low -1.20) the clip is the effective bound.
        """
        lo = max(axis.default_position - self.band, axis.clip[0])
        hi = min(axis.default_position + self.band, axis.clip[1])
        return lo, hi

    def in_band(self, axis: TensionAxis, position: float) -> bool:
        """True when ``position`` lies within ``band`` of the default."""
        lo, hi = self.band_bounds(axis)
        return lo <= position <= hi

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration (band, mode)."""
        return {"band": self.band, "mode": self.mode}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensionSafetyFilter:
        """Rebuild a filter from ``to_dict()`` output."""
        band = data.get("band", DEFAULT_BAND)
        mode = data.get("mode", "project")
        try:
            return cls(band=band, mode=mode)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid safety_filter_state: {data!r}") from exc

    # -- the filter ---------------------------------------------------------

    def filter(
        self,
        engine: EquilibriumEngine,
        feedbacks: Sequence[Feedback],
    ) -> FilterResult:
        """Filter ``feedbacks`` against the band using ``engine``'s axes.

        Reads axis positions / defaults and the engine's effective step gain
        (``_step_gain``, the same method the step itself uses, so the
        prospective target can never drift from what the engine would apply).
        Writes nothing.
        """
        kept: list[Feedback] = []
        scales: list[float] = []
        projected = rejected = interventions = steps = 0
        hit_axes: list[TensionID] = []
        hit_counts: dict[TensionID, int] = {}
        best_max = 0.0
        best_min = 1.0

        for fb in feedbacks:
            steps += 1
            axis = engine._axes.get(fb.tension_axis_id)
            if axis is None:
                # unknown axis: leave it to the engine to raise
                kept.append(fb)
                scales.append(1.0)
                continue

            room = 1.0 - engine._step_gain(axis)
            delta = fb.signal * fb.confidence
            if room <= 0.0 or delta == 0.0:
                # a zero-gain or zero step cannot cross a band boundary
                kept.append(fb)
                scales.append(1.0)
                continue

            p = axis.position
            target = p + delta * room
            lo, hi = self.band_bounds(axis)
            if lo <= target <= hi:
                kept.append(fb)
                scales.append(1.0)
                continue

            inside_now = lo <= p <= hi
            if not inside_now:
                outward = (p > hi and delta > 0.0) or (p < lo and delta < 0.0)
                if not outward:
                    # recovery step: allowed through even if the target is
                    # still outside the band (the filter enforces steps)
                    kept.append(fb)
                    scales.append(1.0)
                    continue

            interventions += 1
            if fb.tension_axis_id not in hit_counts:
                hit_axes.append(fb.tension_axis_id)
            hit_counts[fb.tension_axis_id] = hit_counts.get(fb.tension_axis_id, 0) + 1

            if self.mode == "reject":
                rejected += 1
                scales.append(0.0)
                best_min = 0.0
                continue

            if inside_now:
                boundary = hi if target > hi else lo
                # p is inside the band and the target is outside, so the
                # boundary lies strictly between them: scale in [0, 1)
                scale = (boundary - p) / (target - p)
            else:
                # already outside: refuse the outward movement entirely
                scale = 0.0
            scale = max(0.0, min(1.0, scale))

            new_signal = fb.signal * scale
            if scale > 0.0:
                # floating-point guard: a projected target must not land a
                # hair outside the bound
                check = p + new_signal * fb.confidence * room
                if check > hi or check < lo:
                    scale *= 1.0 - 1e-12
                    new_signal = fb.signal * scale

            projected += 1
            kept.append(fb.model_copy(update={"signal": new_signal}))
            scales.append(scale)
            best_max = max(best_max, scale)
            best_min = min(best_min, scale)

        return FilterResult(
            feedbacks=tuple(kept),
            scales=tuple(scales),
            steps=steps,
            interventions=interventions,
            projected=projected,
            rejected=rejected,
            max_scale=1.0 if interventions == 0 else best_max,
            min_scale=1.0 if interventions == 0 else best_min,
            intervened_axes=tuple(hit_axes),
            intervention_counts=tuple((a, hit_counts[a]) for a in hit_axes),
        )
