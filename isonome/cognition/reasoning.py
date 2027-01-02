"""Recursive Reasoning Engine — the planning heart of the Cognition pillar.

A chain-of-thought reasoning system that recursively decomposes tasks
into sub-questions, evaluates evidence at each depth, and converges
on executable action plans. Governed by all three Cognition tensions.

Architecture:
    Task → decompose into sub-questions → for each, gather evidence →
    branch if explore mode → recurse to terminal depth → produce actions.

Core insight: Reasoning is modeled as a tree where each node represents
a hypothesis about what to do. The equilibrium engine modulates:
    - How deep to go (shallow_deep)
    - How many alternatives to consider (explore_exploit)
    - Whether to produce one plan or multiple options (divergent_convergent)

Mathematical foundation:
    - Confidence propagation: C(parent) = weighted avg of children's C
    - Branching factor B = ceil(3 × (1 - p_exploit))
    - Max depth D = 2 + ceil(6 × (1 - p_shallow))  [range: 2-8]
    - Plan convergence: when divergent, return top-K plans by confidence

Cross-pillar integration:
    - Uses AttentionEquilibriumSystem for context retrieval per reasoning step
    - Produces action dicts consumable by Praxis.import_from_cognition()
    - Reasoning traces can be stored in Mneme for pattern learning
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from types import MappingProxyType
from typing import Any
from uuid import UUID, uuid4


from isonome.types import TensionID


# ═══════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════


class NodeStatus(Enum):
    """Lifecycle of a reasoning node in the recursive decomposition."""

    PENDING = auto()       # Awaiting decomposition
    DECOMPOSING = auto()   # Currently being broken into sub-questions
    EVALUATING = auto()    # Gathering evidence for/against
    CONVERGED = auto()     # Reached terminal depth, actions produced
    PRUNED = auto()        # Branch was abandoned (low confidence / exploit mode)
    ERROR = auto()         # Decomposition failed


@dataclass(frozen=True, slots=True)
class EvidencePoint:
    """A single piece of evidence for or against a hypothesis.

    Evidence can come from the attention system (context chunks),
    prior reasoning steps, or external signals.

    Evidential decay: evidence weight naturally decreases over time,
    modeling the "freshness" of information. Use ``evidential_decay()``
    to compute the effective (time-decayed) weight, or call
    ``ReasoningNode.decay_weights()`` to apply decay in-place.
    """

    content: str = field(repr=False)
    supports: bool  # True = evidence FOR, False = AGAINST
    weight: float = 1.0  # Relevance weight [0, 1]
    source: str = "attention"  # Where this evidence came from
    id: UUID = field(default_factory=uuid4)
    created_at: float = field(default_factory=time.time)


def evidential_decay(
    weight: float,
    created_at: float,
    *,
    now: float | None = None,
    half_life: float = 3600.0,
    min_weight: float = 0.0,
) -> float:
    """Compute the time-decayed weight of an evidence point.

    Uses exponential decay: ``effective_weight = weight × 2^(-age / half_life)``

    This models the principle that evidence becomes less relevant as it
    ages — a feedback signal from 2 hours ago should influence current
    decisions less than one from 30 seconds ago.

    Args:
        weight: The original evidence weight [0, 1].
        created_at: Unix timestamp when the evidence was created.
        now: Current time (defaults to ``time.time()``). Pass explicitly
            for deterministic testing.
        half_life: Seconds for weight to halve. Default 3600 (1 hour).
            Set to ``float('inf')`` to disable decay entirely.
        min_weight: Floor for the decayed weight. Ensures very old
            evidence retains a minimum influence rather than vanishing.

    Returns:
        Decayed weight clamped to ``[min_weight, weight]``.
    """
    if half_life <= 0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    if min_weight < 0:
        raise ValueError(f"min_weight must be >= 0, got {min_weight}")
    if min_weight > weight:
        raise ValueError(
            f"min_weight ({min_weight}) cannot exceed weight ({weight})"
        )

    if now is None:
        now = time.time()

    age = now - created_at
    if age < 0:
        # Future timestamp — treat as zero age (no decay)
        return weight

    decayed = weight * (0.5 ** (age / half_life))
    return max(min_weight, decayed)


@dataclass
class ReasoningNode:
    """A single node in the reasoning tree.

    Each node represents a hypothesis about the task. Terminal nodes
    produce concrete action steps. Non-terminal nodes recursively
    decompose into sub-questions.
    """

    hypothesis: str
    depth: int
    id: UUID = field(default_factory=uuid4)
    status: NodeStatus = NodeStatus.PENDING
    evidence_for: list[EvidencePoint] = field(default_factory=list)
    evidence_against: list[EvidencePoint] = field(default_factory=list)
    children: list[ReasoningNode] = field(default_factory=list)
    confidence: float = 0.5  # Aggregate confidence [0, 1]
    terminal: bool = False
    action_steps: list[dict[str, Any]] = field(default_factory=list)
    parent_id: UUID | None = None
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None

    @property
    def total_evidence(self) -> int:
        return len(self.evidence_for) + len(self.evidence_against)

    @property
    def evidence_ratio(self) -> float:
        """Ratio of supporting to total evidence. >0.5 = net supportive."""
        total = self.total_evidence
        if total == 0:
            return 0.5
        weighted_for = sum(e.weight for e in self.evidence_for)
        weighted_against = sum(e.weight for e in self.evidence_against)
        total_weight = weighted_for + weighted_against
        if total_weight == 0:
            return 0.5
        return weighted_for / total_weight

    @property
    def child_count(self) -> int:
        return len(self.children)

    @property
    def max_child_depth(self) -> int:
        """Maximum depth of any descendant (for tree statistics)."""
        if not self.children:
            return self.depth
        return max(c.max_child_depth for c in self.children)

    def evidence_ratio_at(
        self,
        now: float | None = None,
        half_life: float = 3600.0,
        min_weight: float = 0.0,
    ) -> float:
        """Ratio of supporting to total evidence, with time decay.

        Like :pyattr:`evidence_ratio` but each evidence point's weight is
        first decayed via :pyfunc:`evidential_decay`.  Fresh evidence
        contributes fully; stale evidence contributes less.

        Args:
            now: Current time (defaults to ``time.time()``).
            half_life: Evidential half-life in seconds.
            min_weight: Floor for decayed weights.

        Returns:
            Decayed evidence ratio in [0, 1]. 0.5 = balanced.
        """
        if not self.evidence_for and not self.evidence_against:
            return 0.5
        weighted_for = sum(
            evidential_decay(e.weight, e.created_at, now=now,
                             half_life=half_life, min_weight=min_weight)
            for e in self.evidence_for
        )
        weighted_against = sum(
            evidential_decay(e.weight, e.created_at, now=now,
                             half_life=half_life, min_weight=min_weight)
            for e in self.evidence_against
        )
        total_weight = weighted_for + weighted_against
        if total_weight == 0:
            return 0.5
        return weighted_for / total_weight

    def decay_weights(
        self,
        now: float | None = None,
        half_life: float = 3600.0,
        min_weight: float = 0.0,
    ) -> None:
        """Apply evidential decay to all evidence in this node (in-place).

        Replaces each ``EvidencePoint.weight`` with its decayed value.
        Because ``EvidencePoint`` is frozen, this replaces the objects
        in ``evidence_for`` and ``evidence_against`` lists.

        This is a convenience method for batch decay. For single-point
        queries, use :pyfunc:`evidential_decay` directly.

        Args:
            now: Current time (defaults to ``time.time()``).
            half_life: Evidential half-life in seconds.
            min_weight: Floor for decayed weights.
        """
        self.evidence_for = [
            EvidencePoint(
                content=e.content,
                supports=e.supports,
                weight=evidential_decay(
                    e.weight, e.created_at, now=now,
                    half_life=half_life, min_weight=min_weight,
                ),
                source=e.source,
                id=e.id,
                created_at=e.created_at,
            )
            for e in self.evidence_for
        ]
        self.evidence_against = [
            EvidencePoint(
                content=e.content,
                supports=e.supports,
                weight=evidential_decay(
                    e.weight, e.created_at, now=now,
                    half_life=half_life, min_weight=min_weight,
                ),
                source=e.source,
                id=e.id,
                created_at=e.created_at,
            )
            for e in self.evidence_against
        ]


@dataclass
class ReasoningPlan:
    """The output of a reasoning session — a set of action plans.

    When divergent mode is active, multiple plan alternatives are
    returned. When convergent, only the single best plan.
    """

    root_hypothesis: str
    plans: list[list[dict[str, Any]]]  # Each inner list is one complete plan
    confidences: list[float]  # Confidence per plan
    total_nodes: int
    max_depth_reached: int
    branches_explored: int
    branches_pruned: int
    total_evidence_gathered: int
    duration_ms: float
    tension_profile: dict[TensionID, float]

    @property
    def best_plan(self) -> list[dict[str, Any]]:
        """The highest-confidence plan."""
        if not self.plans:
            return []
        best_idx = max(range(len(self.plans)), key=lambda i: self.confidences[i])
        return self.plans[best_idx]

    @property
    def best_confidence(self) -> float:
        if not self.confidences:
            return 0.0
        return max(self.confidences)

    def summary(self) -> str:
        return (
            f"ReasoningPlan: {len(self.plans)} plan(s), "
            f"best confidence={self.best_confidence:.2f}, "
            f"nodes={self.total_nodes}, depth={self.max_depth_reached}, "
            f"branches={self.branches_explored}, pruned={self.branches_pruned}, "
            f"{self.duration_ms:.1f}ms"
        )


@dataclass
class ReasoningStats:
    """Accumulated statistics across reasoning sessions."""

    sessions: int = 0
    total_nodes_created: int = 0
    total_actions_produced: int = 0
    total_branches_explored: int = 0
    total_branches_pruned: int = 0
    total_evidence_points: int = 0
    avg_plan_confidence: float = 0.0
    avg_depth_reached: float = 0.0
    avg_duration_ms: float = 0.0


# ═══════════════════════════════════════════════════════════════════
# Confidence Calibrator — metacognitive foundation
# ═══════════════════════════════════════════════════════════════════


@dataclass
class CalibrationBin:
    """A single bin in the reliability diagram for confidence calibration.

    Each bin covers a confidence interval and tracks how many predictions
    fell into it and how many were correct, enabling Expected Calibration
    Error (ECE) computation.
    """

    lower: float  # inclusive lower bound
    upper: float  # exclusive upper bound
    count: int = 0
    correct: int = 0

    @property
    def accuracy(self) -> float:
        """Observed accuracy within this bin."""
        return self.correct / self.count if self.count > 0 else 0.0

    @property
    def avg_confidence(self) -> float:
        """Midpoint confidence for this bin."""
        return (self.lower + self.upper) / 2.0

    @property
    def calibration_error(self) -> float:
        """Absolute difference between predicted confidence and observed accuracy."""
        return abs(self.accuracy - self.avg_confidence)

    @property
    def is_populated(self) -> bool:
        """True if this bin has enough samples to be statistically meaningful."""
        return self.count >= 3


class ConfidenceCalibrator:
    """Tracks confidence-outcome pairs to measure and improve calibration.

    This is the metacognitive foundation of the isonome framework —
    the mechanism by which the Cognition pillar learns whether it
    knows what it thinks it knows. Well-calibrated confidence is
    essential for:
      - Tension modulation (explore when uncertain, exploit when confident)
      - Safety gating in Praxis (actions blocked if confidence < threshold)
      - Attention allocation (where to spend cognitive budget)

    Mathematical foundation:
      Expected Calibration Error (ECE):
        ECE = Σᵢ (nᵢ/N) · |acc(Bᵢ) − conf(Bᵢ)|
      where bins Bᵢ partition [0, 1], nᵢ is count in bin i,
      acc(Bᵢ) is observed accuracy, conf(Bᵢ) is bin midpoint.

      Two stores, two consumers (DEP-060):
        - ``_bins``: lifetime histogram, never decayed. Feeds the
          reliability map (``reliability_diagram``, ``calibrate_confidence``),
          weight adaptation and the audit summary.
        - ``_predictions``: the last ``window_size`` outcomes. This is the
          authority channel: ``compute_ece(window=True)`` /
          ``compute_bias(window=True)`` / ``calibration_state(window=True)``
          score it, its size is ``n_eff``, and ``DelegationGate`` guards and
          decides on that one clock. A lifetime average is never read there.

      Maximum Calibration Error (MCE):
        MCE = maxᵢ |acc(Bᵢ) − conf(Bᵢ)|

      Adaptive weight adjustment:
        If overconfident (systematic bias toward high confidence):
          w_evidence ← w_evidence − Δ (evidence optimism is the culprit)
          w_child    ← w_child + Δ (child conf is more conservative)
        If underconfident:
          w_evidence ← w_evidence + Δ
          w_child    ← w_child − Δ
        Δ = 0.01 per adjustment, bounded to [0.2, 0.8]

      Calibrated confidence (isotonic correction):
        Given raw confidence c, find bins Bₐ, B_b where
        conf(Bₐ) ≤ c ≤ conf(B_b), then:
        c_calibrated = acc(Bₐ) + (c − conf(Bₐ)) · (acc(B_b) − acc(Bₐ))
                                                    / (conf(B_b) − conf(Bₐ))

    Usage:
      calibrator = ConfidenceCalibrator(num_bins=10, window_size=200)
      calibrator.record(predicted=0.85, actual_success=True)
      calibrator.record(predicted=0.72, actual_success=False)
      ece = calibrator.compute_ece()
      calibrator.adjust_weights()
      calibrated = calibrator.calibrate_confidence(raw)
    """

    # Default weights matching _evaluate_confidence defaults
    DEFAULT_EVIDENCE_WEIGHT = 0.7
    DEFAULT_CHILD_WEIGHT = 0.3

    def __init__(
        self,
        num_bins: int = 10,
        window_size: int = 200,
        drift_threshold: float = 0.05,
    ):
        """Initialize the calibrator.

        Args:
            num_bins: Number of equal-width bins for the reliability diagram.
            window_size: Maximum recent predictions to track (sliding window).
            drift_threshold: Minimum |bias| to trigger weight adjustment.
        """
        self._bins = [
            CalibrationBin(i / num_bins, (i + 1) / num_bins)
            for i in range(num_bins)
        ]
        self._predictions: deque[tuple[float, bool]] = deque(maxlen=window_size)
        self._drift_threshold = drift_threshold
        self._ece_history: list[float] = []

        # Adaptive weights (evolve with calibration data)
        self._evidence_weight: float = self.DEFAULT_EVIDENCE_WEIGHT
        self._child_weight: float = self.DEFAULT_CHILD_WEIGHT

        # Counters
        self._total_predictions: int = 0
        self._total_adjustments: int = 0

    # ── Recording ───────────────────────────────────────────────

    def record(self, predicted_confidence: float, actual_success: bool) -> None:
        """Record a confidence-outcome pair for calibration tracking.

        Args:
            predicted_confidence: The engine's predicted confidence [0, 1].
            actual_success: Whether the action actually succeeded.
        """
        # Clamp to valid range
        c = max(0.0, min(1.0, predicted_confidence))

        self._predictions.append((c, actual_success))
        self._total_predictions += 1

        # Assign to the correct bin
        assigned = False
        for b in self._bins:
            if b.lower <= c < b.upper:
                b.count += 1
                if actual_success:
                    b.correct += 1
                assigned = True
                break

        # Edge case: confidence == 1.0 goes in last bin
        if not assigned and c >= 1.0:
            self._bins[-1].count += 1
            if actual_success:
                self._bins[-1].correct += 1

    # ── Retention: the prediction window (DEP-060) ──────────────

    @property
    def n_eff(self) -> int:
        """Effective sample size of the retention-bearing statistics.

        The number of outcomes currently in the prediction window — the
        store ``compute_ece(window=True)`` / ``compute_bias(window=True)``
        read. A gate must not act on a statistic with ``n_eff < n_min``;
        ``total_predictions`` is a lifetime counter, not an evidence count
        for the windowed estimator.
        """
        return len(self._predictions)

    @property
    def window_size(self) -> int:
        """Maximum outcomes retained in the prediction window."""
        return self._predictions.maxlen or 0

    @property
    def drift_threshold(self) -> float:
        """|bias| above which the system is called over/under-confident."""
        return self._drift_threshold

    def _window_bins(self, window: int | bool | None) -> tuple[list[int], list[int]]:
        """Per-bin (count, correct) over the last ``window`` recorded outcomes.

        ``window=True`` reads the whole stored prediction window (``n_eff``
        outcomes); ``window=k`` the last ``k``; ``window=None`` is not a
        window and raises. Same bin edges and assignment rule as ``record()``
        (confidence 1.0 falls in the last bin), so for any stream shorter
        than one window these counts equal ``self._bins`` exactly.
        """
        pairs: list[tuple[float, bool]]
        if window is True:
            pairs = list(self._predictions)
        elif isinstance(window, int) and not isinstance(window, bool):
            if window <= 0:
                raise ValueError("window must be True or a positive int")
            pairs = list(self._predictions)[-window:]
        else:
            raise ValueError("window must be True or a positive int")

        num_bins = len(self._bins)
        counts = [0] * num_bins
        correct = [0] * num_bins
        for c, ok in pairs:
            idx = min(int(c * num_bins), num_bins - 1)
            counts[idx] += 1
            if ok:
                correct[idx] += 1
        return counts, correct

    # ── Metrics ─────────────────────────────────────────────────

    def compute_ece(self, window: int | bool | None = None) -> float:
        """Expected Calibration Error (ECE).

        ECE = Σᵢ (nᵢ/N) · |acc(Bᵢ) − conf(Bᵢ)|

        Lower is better. ECE = 0 means perfect calibration.
        ECE > 0.15 indicates significant miscalibration.

        Args:
            window: ``None`` (default) scores the lifetime histogram
                (``_bins``, never decayed); ``True`` scores the stored
                prediction window (``n_eff`` most recent outcomes);
                an int ``k`` scores the last ``k`` outcomes. Both paths use
                the same bin edges and midpoint convention, so they agree
                exactly for any stream shorter than one window.
        """
        if window is not None:
            counts, correct = self._window_bins(window)
            total = sum(counts)
            if total == 0:
                return 0.0
            ece = 0.0
            for i, n in enumerate(counts):
                if n > 0:
                    midpoint = self._bins[i].avg_confidence
                    ece += (n / total) * abs(correct[i] / n - midpoint)
            return ece

        total = sum(b.count for b in self._bins)
        if total == 0:
            return 0.0
        ece = 0.0
        for b in self._bins:
            if b.count > 0:
                ece += (b.count / total) * b.calibration_error
        return ece

    def compute_mce(self) -> float:
        """Maximum Calibration Error — worst-case miscalibration."""
        populated = [b for b in self._bins if b.count > 0]
        if not populated:
            return 0.0
        return max(b.calibration_error for b in populated)

    def compute_bias(self, window: int | bool | None = None) -> float:
        """Weighted bias: positive = overconfident, negative = underconfident.

        Args:
            window: ``None`` (default) the lifetime histogram; ``True`` the
                stored prediction window (``n_eff`` outcomes); int ``k`` the
                last ``k`` outcomes. Same convention on both paths.
        """
        if window is not None:
            counts, correct = self._window_bins(window)
            total = sum(counts)
            if total == 0:
                return 0.0
            bias = 0.0
            for i, n in enumerate(counts):
                if n > 0:
                    midpoint = self._bins[i].avg_confidence
                    bias += (n / total) * (midpoint - correct[i] / n)
            return bias

        total = sum(b.count for b in self._bins)
        if total == 0:
            return 0.0
        bias = 0.0
        for b in self._bins:
            if b.count > 0:
                bias += (b.count / total) * (b.avg_confidence - b.accuracy)
        return bias

    def calibration_state(self, window: int | bool | None = None) -> dict[str, Any]:
        """``(ece, bias, n_eff)`` read from **one** store — the gate's clock.

        The magnitude (ECE) and the direction (bias) must come from the same
        retention regime (rule R4); reading ECE from the window and the
        over-confidence flag from the lifetime histogram lets the two clocks
        disagree. ``window=True`` is the gate's state: the prediction window,
        ``n_eff == len(_predictions)``. ``window=None`` reports the lifetime
        histogram (``n_eff == total_predictions``) for audit only.
        """
        if window is None:
            return {
                "window": None,
                "n_eff": self._total_predictions,
                "ece": self.compute_ece(),
                "bias": self.compute_bias(),
                "overconfident": self.is_overconfident,
                "underconfident": self.is_underconfident,
            }
        bias = self.compute_bias(window=window)
        counts, _ = self._window_bins(window)
        return {
            "window": True if window is True else int(window),
            "n_eff": sum(counts),
            "ece": self.compute_ece(window=window),
            "bias": bias,
            "overconfident": bias > self._drift_threshold,
            "underconfident": bias < -self._drift_threshold,
        }

    @property
    def is_overconfident(self) -> bool:
        """System systematically overestimates confidence."""
        return self.compute_bias() > self._drift_threshold

    @property
    def is_underconfident(self) -> bool:
        """System systematically underestimates confidence."""
        return self.compute_bias() < -self._drift_threshold

    # ── Adaptive weight adjustment ──────────────────────────────

    def adjust_weights(self) -> bool:
        """Adjust evidence/child weights to improve calibration.

        Returns True if weights were changed.

        Strategy: When overconfident, the evidence weight (which
        dominates terminal node confidence) is likely too high —
        evidence is being interpreted too optimistically. Reduce it
        and increase child weight (which averages over more nodes
        and is thus more conservative). Opposite for underconfidence.
        """
        if self._total_predictions < 20:
            return False  # Minimum data threshold

        ece_before = self.compute_ece()

        if self.is_overconfident:
            self._evidence_weight = max(0.20, self._evidence_weight - 0.01)
            self._child_weight = 1.0 - self._evidence_weight  # Invariant: sum == 1.0
            self._total_adjustments += 1
        elif self.is_underconfident:
            self._evidence_weight = min(0.80, self._evidence_weight + 0.01)
            self._child_weight = 1.0 - self._evidence_weight  # Invariant: sum == 1.0
            self._total_adjustments += 1
        else:
            return False  # Well-calibrated, no adjustment needed

        self._ece_history.append(ece_before)
        return True

    # ── Calibrated confidence ───────────────────────────────────

    def calibrate_confidence(self, raw_confidence: float) -> float:
        """Apply isotonic-like correction to a raw confidence score.

        Maps raw confidence to observed accuracy through bin-based
        interpolation. When the system says "I'm 85% confident,"
        the calibrated value reflects what that actually means
        based on historical outcomes.

        Args:
            raw_confidence: Uncalibrated confidence [0, 1].

        Returns:
            Calibrated confidence [0, 1] — an estimate of actual
            probability of success.
        """
        c = max(0.0, min(1.0, raw_confidence))

        # Get populated bins with position and accuracy
        populated = [
            (b.avg_confidence, b.accuracy)
            for b in self._bins
            if b.is_populated
        ]

        if len(populated) < 2:
            return c  # Not enough data — return raw

        populated.sort()

        # Linear interpolation between bins
        for i in range(len(populated) - 1):
            conf_a, acc_a = populated[i]
            conf_b, acc_b = populated[i + 1]
            if conf_a <= c <= conf_b:
                span = conf_b - conf_a
                if span < 1e-10:
                    return (acc_a + acc_b) / 2.0
                t = (c - conf_a) / span
                return acc_a + t * (acc_b - acc_a)

        # Extrapolation at edges
        if c < populated[0][0]:
            return populated[0][1]  # Use nearest bin accuracy
        return populated[-1][1]

    # ── Properties ─────────────────────────────────────────────

    @property
    def evidence_weight(self) -> float:
        """Current evidence weight (modulates terminal node confidence)."""
        return self._evidence_weight

    @property
    def child_weight(self) -> float:
        """Current child propagation weight (modulates internal node confidence)."""
        return self._child_weight

    @property
    def total_predictions(self) -> int:
        return self._total_predictions

    @property
    def total_adjustments(self) -> int:
        return self._total_adjustments

    @property
    def ece_trend(self) -> tuple[float, ...]:
        """Historical ECE values for trend analysis."""
        return tuple(self._ece_history)

    @property
    def reliability_diagram(self) -> list[dict[str, Any]]:
        """Full reliability diagram data for visualization."""
        return [
            {
                "bin_lower": b.lower,
                "bin_upper": b.upper,
                "count": b.count,
                "accuracy": round(b.accuracy, 4) if b.count > 0 else None,
                "avg_confidence": round(b.avg_confidence, 4),
                "error": round(b.calibration_error, 4),
            }
            for b in self._bins
        ]

    def summary(self) -> dict[str, Any]:
        """Human-readable calibration summary.

        ``ece`` / ``bias`` / ``is_overconfident`` are the lifetime histogram
        (audit, reliability map); ``n_eff``, ``window_ece`` / ``window_bias``
        are the prediction window the delegation gate reads (DEP-060).
        """
        return {
            "total_predictions": self._total_predictions,
            "ece": round(self.compute_ece(), 4),
            "mce": round(self.compute_mce(), 4),
            "bias": round(self.compute_bias(), 4),
            "n_eff": self.n_eff,
            "window_size": self.window_size,
            "window_ece": round(self.compute_ece(window=True), 4),
            "window_bias": round(self.compute_bias(window=True), 4),
            "window_overconfident": self.compute_bias(window=True)
            > self._drift_threshold,
            "evidence_weight": round(self._evidence_weight, 4),
            "child_weight": round(self._child_weight, 4),
            "total_adjustments": self._total_adjustments,
            "is_overconfident": self.is_overconfident,
            "is_underconfident": self.is_underconfident,
            "bins_populated": sum(1 for b in self._bins if b.count > 0),
        }

    # ── Serialization ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the calibrator state for cross-session persistence.

        Saves the full reliability diagram (bins), prediction window,
        adaptive weights, drift threshold, ECE history, and counters.
        From this dict, a new ConfidenceCalibrator can be reconstructed
        with identical calibration state — no metacognitive learning lost.

        Returns:
            A JSON-serializable dict of all calibrator state.
        """
        return {
            "num_bins": len(self._bins),
            "window_size": self._predictions.maxlen,
            "drift_threshold": self._drift_threshold,
            "bins": [
                {
                    "lower": b.lower,
                    "upper": b.upper,
                    "count": b.count,
                    "correct": b.correct,
                }
                for b in self._bins
            ],
            "predictions": list(self._predictions),
            "evidence_weight": self._evidence_weight,
            "child_weight": self._child_weight,
            "ece_history": self._ece_history,
            "total_predictions": self._total_predictions,
            "total_adjustments": self._total_adjustments,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfidenceCalibrator:
        """Deserialize calibrator state, reconstructing all mutable state.

        Rebuilds bins with saved counts, prediction window from saved
        tuples, adaptive weights from saved values, and counters from
        saved totals. This is a faithful reconstruction — the calibrator
        resumes exactly where it left off.

        Args:
            data: A dict produced by to_dict().

        Returns:
            A reconstructed ConfidenceCalibrator with full calibration state.
        """
        calibrator = cls(
            num_bins=data.get("num_bins", 10),
            window_size=data.get("window_size", 200),
            drift_threshold=data.get("drift_threshold", 0.05),
        )

        # Restore bin counters
        saved_bins = data.get("bins", [])
        for i, b_data in enumerate(saved_bins):
            if i < len(calibrator._bins):
                calibrator._bins[i].count = b_data.get("count", 0)
                calibrator._bins[i].correct = b_data.get("correct", 0)

        # Restore prediction window
        calibrator._predictions.clear()
        for pred_tuple in data.get("predictions", []):
            if isinstance(pred_tuple, (list, tuple)) and len(pred_tuple) == 2:
                calibrator._predictions.append(
                    (float(pred_tuple[0]), bool(pred_tuple[1]))
                )

        # Restore adaptive weights
        calibrator._evidence_weight = float(data.get(
            "evidence_weight", calibrator.DEFAULT_EVIDENCE_WEIGHT
        ))
        calibrator._child_weight = float(data.get(
            "child_weight", calibrator.DEFAULT_CHILD_WEIGHT
        ))

        # Restore ECE history
        calibrator._ece_history = list(data.get("ece_history", []))

        # Restore counters (from saved values, not from collections)
        calibrator._total_predictions = int(data.get("total_predictions", 0))
        calibrator._total_adjustments = int(data.get("total_adjustments", 0))

        return calibrator


# ═══════════════════════════════════════════════════════════════════
# The Recursive Reasoning Engine
# ═══════════════════════════════════════════════════════════════════


class RecursiveReasoningEngine:
    """Recursively decomposes tasks into executable action plans.

    This is THE planning system within the Cognition pillar. It models
    reasoning as a tree-structured process where each node represents
    a hypothesis about what the agent should do, decomposing recursively
    until terminal depth where concrete actions are produced.

    Tension modulation:
    - shallow_deep < 0 (Shallow): max_depth = 2-3, fast planning
    - shallow_deep > 0 (Deep):    max_depth = 5-8, thorough analysis
    - explore_exploit < 0 (Explore): high branching factor (3-4 alternatives)
    - explore_exploit > 0 (Exploit): low branching (1-2, commit early)
    - divergent_convergent < 0 (Divergent): return multiple plan options
    - divergent_convergent > 0 (Convergent): return single best plan

    Mathematical foundation:
        Given tension positions p_s, p_e, p_d ∈ [-1, 1]:
        - Max depth D = 2 + ⌈6 × (1 + p_s)/2⌉       [range: 2-8]
        - Branching B = max(1, ⌈3 × (1 - p_e)⌉)     [range: 1-6]
        - Confidence(c) = evidence_ratio(c) × 0.7 + mean(children's C) × 0.3
        - Terminal when depth ≥ D or hypothesis is atomic

    Usage:
        engine = RecursiveReasoningEngine(attention_system)
        plan = engine.reason("analyze data and produce report")
        # plan.best_plan → list of action dicts ready for Praxis
    """

    # Default tension profile
    _DEFAULT_PROFILE: MappingProxyType = MappingProxyType({
        "shallow_deep": -0.2,
        "explore_exploit": 0.15,
        "divergent_convergent": 0.3,
    })

    # Decomposition granularity thresholds
    MIN_HYPOTHESIS_LENGTH_FOR_DECOMPOSITION = 20  # chars
    MAX_TERMINAL_ACTIONS = 8

    def __init__(
        self,
        attention_system: Any = None, # AttentionEquilibriumSystem for context
        *,
        decomposer_fn: Any = None, # Callable[[str, list[EvidencePoint]], list[str]]
        evidence_fn: Any = None, # Callable[[str, list[str]], list[EvidencePoint]]
        action_composer_fn: Any = None, # Callable[[str, list[EvidencePoint]], list[dict]]
        calibrator: ConfidenceCalibrator | None = None, # External calibrator (shared)
        evidential_half_life: float = float('inf'),
        evidential_min_weight: float = 0.0,
    ):
        """Initialize the reasoning engine.

        Args:
            attention_system: Optional AttentionEquilibriumSystem for context.
            decomposer_fn: Optional custom hypothesis decomposition function.
            evidence_fn: Optional custom evidence gathering function.
            action_composer_fn: Optional custom action composition function.
            calibrator: Optional shared ConfidenceCalibrator for metacognition.
            evidential_half_life: Seconds for evidence weight to halve via
                exponential decay. Default ``inf`` (no decay — backward
                compatible). Set to e.g. 3600.0 for 1-hour half-life.
            evidential_min_weight: Floor for decayed evidence weights.
                Default 0.0 (decayed evidence can vanish entirely).
        """
        if evidential_half_life <= 0:
            raise ValueError(
                f"evidential_half_life must be positive, got {evidential_half_life}"
            )
        if evidential_min_weight < 0:
            raise ValueError(
                f"evidential_min_weight must be >= 0, got {evidential_min_weight}"
            )

        self._attention = attention_system
        self._decomposer_fn = decomposer_fn
        self._evidence_fn = evidence_fn
        self._action_composer_fn = action_composer_fn

        # Calibrator: create default if none provided
        self._calibrator = calibrator if calibrator is not None else ConfidenceCalibrator()

        # Evidential decay parameters
        self._evidential_half_life = evidential_half_life
        self._evidential_min_weight = evidential_min_weight

        # Tension profile cache (set by pillar wrapper each tick)
        self._current_profile: dict[TensionID, float] = dict(self._DEFAULT_PROFILE)

        # Session tracking
        self._nodes: dict[UUID, ReasoningNode] = {}
        self._root_id: UUID | None = None
        self._branches_explored: int = 0
        self._branches_pruned: int = 0

        # Accumulated statistics
        self._stats = ReasoningStats()

    # ══════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════

    def reason(
        self,
        task: str,
        *,
        initial_context: list[str] | None = None,
    ) -> ReasoningPlan:
        """Execute the full recursive reasoning pipeline on a task.

        This is THE entry point. It:
        1. Creates a root ReasoningNode with the task as hypothesis
        2. Recursively decomposes into sub-questions
        3. Gathers evidence at each node
        4. Branches alternatives in explore mode
        5. At terminal depth, composes action steps
        6. Collapses the tree into a ReasoningPlan

        Args:
            task: The task description to reason about.
            initial_context: Optional initial context strings to seed evidence.

        Returns:
            A ReasoningPlan with one or more action plan alternatives.
        """
        t_start = time.time()
        self._nodes.clear()
        self._branches_explored = 0
        self._branches_pruned = 0

        # Compute modulation parameters from tensions
        max_depth = self._compute_max_depth()
        branching_factor = self._compute_branching_factor()
        is_divergent = self._is_divergent()

        # Seed initial evidence from context
        initial_evidence: list[EvidencePoint] = []
        if initial_context:
            for ctx in initial_context:
                initial_evidence.append(
                    EvidencePoint(content=ctx, supports=True, weight=0.5, source="context")
                )
        if self._attention is not None:
            try:
                top_chunks = self._attention.get_top_chunks(n=5)
                for chunk in top_chunks:
                    initial_evidence.append(
                        EvidencePoint(
                            content=chunk.content,
                            supports=True,
                            weight=chunk.attention_score() * 0.7,
                            source="attention",
                        )
                    )
            except Exception:
                pass

        # Phase 1: Build the reasoning tree
        root = ReasoningNode(
            hypothesis=task,
            depth=0,
            evidence_for=list(initial_evidence),
        )
        self._nodes[root.id] = root
        self._root_id = root.id

        self._decompose_recursive(root, max_depth, branching_factor)

        # Phase 2: Collapse tree into plan(s)
        plans, confidences = self._collapse_into_plans(root, is_divergent)

        t_end = time.time()
        duration_ms = (t_end - t_start) * 1000

        # Update stats
        self._stats.sessions += 1
        self._stats.total_nodes_created += len(self._nodes)
        total_actions = sum(len(p) for p in plans)
        self._stats.total_actions_produced += total_actions
        self._stats.total_branches_explored += self._branches_explored
        self._stats.total_branches_pruned += self._branches_pruned
        evidence_count = sum(
            n.total_evidence for n in self._nodes.values()
        )
        self._stats.total_evidence_points += evidence_count

        # Rolling averages
        if confidences:
            self._stats.avg_plan_confidence = (
                self._stats.avg_plan_confidence * (self._stats.sessions - 1)
                + self.best_confidence(confidences)
            ) / self._stats.sessions
        self._stats.avg_depth_reached = (
            self._stats.avg_depth_reached * (self._stats.sessions - 1)
            + self._max_depth_used()
        ) / self._stats.sessions
        self._stats.avg_duration_ms = (
            self._stats.avg_duration_ms * (self._stats.sessions - 1)
            + duration_ms
        ) / self._stats.sessions

        return ReasoningPlan(
            root_hypothesis=task,
            plans=plans,
            confidences=confidences,
            total_nodes=len(self._nodes),
            max_depth_reached=self._max_depth_used(),
            branches_explored=self._branches_explored,
            branches_pruned=self._branches_pruned,
            total_evidence_gathered=evidence_count,
            duration_ms=duration_ms,
            tension_profile=dict(self._current_profile),
        )

    def reason_single_action(self, task: str) -> dict[str, Any]:
        """Quick reasoning for simple tasks — returns a single action dict.

        For trivial tasks that don't need recursive decomposition.
        """
        plan = self.reason(task)
        best = plan.best_plan
        if best:
            return best[0]
        # Fallback: create a direct action from the task
        return {
            "description": task,
            "tool_name": "reason",
            "risk": "low",
            "params": {},
        }

    # ══════════════════════════════════════════════════════════════
    # Tension integration
    # ══════════════════════════════════════════════════════════════

    def set_tension_profile(self, profile: dict[TensionID, float]) -> None:
        """Update the tension profile (called each tick by pillar wrapper)."""
        self._current_profile = dict(profile)

    # ══════════════════════════════════════════════════════════════
    # Properties
    # ══════════════════════════════════════════════════════════════

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "sessions": self._stats.sessions,
            "total_nodes": self._stats.total_nodes_created,
            "total_actions": self._stats.total_actions_produced,
            "total_branches": self._stats.total_branches_explored,
            "branches_pruned": self._stats.total_branches_pruned,
            "total_evidence": self._stats.total_evidence_points,
            "avg_confidence": round(self._stats.avg_plan_confidence, 4),
            "avg_depth": round(self._stats.avg_depth_reached, 2),
            "avg_duration_ms": round(self._stats.avg_duration_ms, 1),
            "calibration": self._calibrator.summary(),
        }

    @property
    def calibrator(self) -> ConfidenceCalibrator:
        """The confidence calibrator for metacognitive feedback."""
        return self._calibrator

    @property
    def evidential_half_life(self) -> float:
        """Current evidential decay half-life in seconds (inf = no decay)."""
        return self._evidential_half_life

    @property
    def evidential_min_weight(self) -> float:
        """Floor for decayed evidence weights."""
        return self._evidential_min_weight

    def calibrate(self, predicted_confidence: float, actual_success: bool) -> dict[str, Any]:
        """Record an outcome and optionally adjust weights.

        This is the metacognitive learning step — call this after each
        action execution with the predicted confidence and actual outcome.
        The calibrator tracks calibration quality and adjusts the
        evidence/child weights to improve future confidence estimates.

        Args:
            predicted_confidence: The engine's predicted confidence [0, 1].
            actual_success: Whether the action actually succeeded.

        Returns:
            Summary dict with ECE, weights, and whether adjustment occurred.
        """
        self._calibrator.record(predicted_confidence, actual_success)
        adjusted = self._calibrator.adjust_weights()
        return {
            "ece": round(self._calibrator.compute_ece(), 4),
            "evidence_weight": round(self._calibrator.evidence_weight, 4),
            "child_weight": round(self._calibrator.child_weight, 4),
            "adjusted": adjusted,
            "is_overconfident": self._calibrator.is_overconfident,
            "is_underconfident": self._calibrator.is_underconfident,
        }

    def calibrated_confidence(self, raw_confidence: float) -> float:
        """Get the calibrated (outcome-adjusted) confidence.

        Maps the engine's raw confidence to observed accuracy,
        providing a truer estimate of actual success probability.

        Args:
            raw_confidence: Uncalibrated confidence from the engine.

        Returns:
            Calibrated confidence reflecting actual expected accuracy.
        """
        return self._calibrator.calibrate_confidence(raw_confidence)

    @property
    def current_nodes(self) -> tuple[ReasoningNode, ...]:
        """All nodes in the current reasoning tree (immutable view)."""
        return tuple(self._nodes.values())

    @property
    def root_node(self) -> ReasoningNode | None:
        """The root of the current reasoning tree, or None."""
        if self._root_id is None:
            return None
        return self._nodes.get(self._root_id)

    # ══════════════════════════════════════════════════════════════
    # Internal: recursive decomposition
    # ══════════════════════════════════════════════════════════════

    def _decompose_recursive(
        self,
        node: ReasoningNode,
        max_depth: int,
        branching: int,
    ) -> None:
        """Recursively decompose a reasoning node.

        The core algorithm:
        1. Check if terminal (at max depth or hypothesis is atomic)
        2. If terminal: compose action steps, mark converged
        3. Else: decompose into sub-questions (up to `branching` alternatives)
        4. For each sub-question, create a child node and recurse
        5. Propagate confidence from children to parent
        """
        # Terminal condition: max depth reached OR hypothesis is atomic
        if node.depth >= max_depth or self._is_atomic(node.hypothesis):
            node.terminal = True
            node.status = NodeStatus.CONVERGED
            node.action_steps = self._compose_actions(node)
            node.confidence = self._evaluate_confidence(node)
            node.completed_at = time.time()
            return

        # Decompose the hypothesis into sub-questions
        node.status = NodeStatus.DECOMPOSING
        sub_questions = self._decompose_hypothesis(node.hypothesis, branching)

        if not sub_questions:
            # Can't decompose further — treat as terminal
            node.terminal = True
            node.status = NodeStatus.CONVERGED
            node.action_steps = self._compose_actions(node)
            node.confidence = self._evaluate_confidence(node)
            node.completed_at = time.time()
            return

        # Create child nodes for each sub-question
        for sq in sub_questions[:branching]:
            child = ReasoningNode(
                hypothesis=sq,
                depth=node.depth + 1,
                parent_id=node.id,
            )
            self._nodes[child.id] = child
            node.children.append(child)

            if len(sub_questions) > 1:
                self._branches_explored += 1

            # Gather evidence for this sub-question
            evidence = self._gather_evidence(child.hypothesis, node)
            child.evidence_for = [e for e in evidence if e.supports]
            child.evidence_against = [e for e in evidence if not e.supports]

            # Recurse
            self._decompose_recursive(child, max_depth, min(branching, 3))

        # Prune low-confidence branches in exploit mode
        exploit = self._current_profile.get("explore_exploit", 0.15)
        if exploit > 0.2 and len(node.children) > 1:
            self._prune_low_confidence_children(node)

        # Propagate confidence from children to parent
        node.confidence = self._evaluate_confidence(node)
        node.status = NodeStatus.CONVERGED
        node.completed_at = time.time()

    def _is_atomic(self, hypothesis: str) -> bool:
        """Determine if a hypothesis is atomic (cannot be decomposed further).

        Atomic hypotheses are short, single-step instructions that
        map directly to executable actions.
        """
        # Very short hypotheses are atomic
        if len(hypothesis) < self.MIN_HYPOTHESIS_LENGTH_FOR_DECOMPOSITION:
            return True
        # Already looks like a single concrete action
        action_indicators = ["run ", "call ", "execute ", "fetch ", "read ", "write "]
        if any(hypothesis.lower().startswith(ai) for ai in action_indicators):
            return True
        return False

    def _decompose_hypothesis(self, hypothesis: str, branching: int) -> list[str]:
        """Break a hypothesis into sub-questions.

        Uses structural decomposition heuristics when no custom
        decomposer_fn is provided. The decomposition strategy varies
        with the task structure.

        Args:
            hypothesis: The hypothesis to decompose.
            branching: Target number of sub-questions.

        Returns:
            List of sub-question strings.
        """
        # Use custom decomposer if available
        if self._decomposer_fn is not None:
            try:
                return self._decomposer_fn(hypothesis, branching)
            except Exception:
                pass

        # ── Structural decomposition heuristics ──────────────────
        sub_questions: list[str] = []

        # Strategy 1: "and" conjunction splitting
        if " and " in hypothesis:
            parts = hypothesis.split(" and ")
            for part in parts:
                part = part.strip().rstrip(".,;")
                if len(part) > 5 and part not in sub_questions:
                    sub_questions.append(part)
            if len(sub_questions) >= 2:
                return sub_questions[:branching]

        # Strategy 2: Sequential step decomposition
        step_markers = [
            "first", "then", "next", "finally", "after",
            "before", "subsequently", "lastly",
        ]
        for marker in step_markers:
            idx = hypothesis.lower().find(marker)
            if idx > 5:  # Not at the very start
                before = hypothesis[:idx].strip().rstrip(".,;")
                after = hypothesis[idx:].strip()
                if len(before) > 10:
                    sub_questions.append(before)
                if len(after) > 10:
                    sub_questions.append(after)
                if len(sub_questions) >= 2:
                    return sub_questions[:branching]

        # Strategy 3: WH-question decomposition (what, how, why, where)
        wh_patterns = [
            ("what ", "What is "),
            ("how ", "How to "),
            ("why ", "Why "),
            ("which ", "Which "),
        ]
        if any(hypothesis.lower().startswith(w) for w, _ in wh_patterns):
            # Complex question → break into factual sub-questions
            return [
                f"Gather relevant information for: {hypothesis[:60]}",
                "Analyze and structure the information",
                f"Produce final output for: {hypothesis[:60]}",
            ][:branching]

        # Strategy 4: Generic multi-step breakdown
        return [
            f"Analyze requirements for: {hypothesis[:60]}",
            f"Plan the approach for: {hypothesis[:60]}",
            f"Execute the plan for: {hypothesis[:60]}",
        ][:branching]

    def _gather_evidence(
        self,
        hypothesis: str,
        parent: ReasoningNode,
    ) -> list[EvidencePoint]:
        """Gather evidence for a hypothesis.

        Evidence can come from:
        - Parent node's evidence (inheritance)
        - Attention system context
        - Custom evidence_fn
        """
        evidence: list[EvidencePoint] = []

        # Use custom evidence function if available
        if self._evidence_fn is not None:
            try:
                return self._evidence_fn(hypothesis, parent)
            except Exception:
                pass

        # Inherit relevant evidence from parent
        inherited = 0
        for ep in parent.evidence_for:
            if self._is_relevant(ep.content, hypothesis) and inherited < 3:
                evidence.append(EvidencePoint(
                    content=ep.content,
                    supports=True,
                    weight=ep.weight * 0.6,  # Discounted inheritance
                    source="inherited",
                ))
                inherited += 1

        # Pull from attention system
        if self._attention is not None:
            try:
                chunks = self._attention.get_top_chunks(n=3)
                for chunk in chunks[:2]:
                    evidence.append(EvidencePoint(
                        content=chunk.content,
                        supports=True,
                        weight=chunk.attention_score() * 0.5,
                        source="attention",
                    ))
            except Exception:
                pass

        # Ensure at least one evidence point
        if not evidence:
            evidence.append(EvidencePoint(
                content=f"Hypothesis: {hypothesis[:80]}",
                supports=True,
                weight=0.5,
                source="generated",
            ))

        return evidence

    def _compose_actions(self, node: ReasoningNode) -> list[dict[str, Any]]:
        """Compose concrete action steps for a terminal node.

        Converts the hypothesis and gathered evidence into actionable
        steps consumable by Praxis.import_from_cognition().

        Returns a list of action dicts with:
            {description, tool_name, risk, params, dependencies, tags}
        """
        # Use custom composer if available
        if self._action_composer_fn is not None:
            try:
                return self._action_composer_fn(node)
            except Exception:
                pass

        actions: list[dict[str, Any]] = []

        # Determine risk from confidence and hypothesis complexity
        risk = "low"
        if node.confidence < 0.2:
            risk = "high"
        elif node.confidence < 0.4:
            risk = "moderate"

        # Generate actions from the hypothesis structure
        hyp = node.hypothesis

        if " and " in hyp:
            # Multi-step: each conjunction is an action
            parts = hyp.split(" and ")
            for i, part in enumerate(parts):
                part = part.strip().rstrip(".,;")
                if len(part) > 5:
                    deps = [f"step_{i-1}"] if i > 0 else []
                    actions.append({
                        "description": part,
                        "tool_name": self._infer_tool(part),
                        "risk": risk,
                        "params": {},
                        "ref": f"step_{i}",
                        "dependencies": deps,
                        "tags": ["reasoning", f"depth_{node.depth}"],
                    })
        else:
            # Single action
            actions.append({
                "description": hyp,
                "tool_name": self._infer_tool(hyp),
                "risk": risk,
                "params": {},
                "ref": "step_0",
                "dependencies": [],
                "tags": ["reasoning", f"depth_{node.depth}"],
            })

        return actions[:self.MAX_TERMINAL_ACTIONS]

    def _infer_tool(self, description: str) -> str:
        """Heuristically infer the tool name from an action description."""
        desc_lower = description.lower()
        if "read" in desc_lower or "fetch" in desc_lower or "get " in desc_lower:
            return "fetch"
        elif "write" in desc_lower or "create" in desc_lower or "save" in desc_lower:
            return "write"
        elif "analyze" in desc_lower or "compute" in desc_lower or "calculate" in desc_lower:
            return "analyze"
        elif "search" in desc_lower or "find" in desc_lower or "lookup" in desc_lower:
            return "search"
        elif "deploy" in desc_lower or "run" in desc_lower or "execute" in desc_lower:
            return "execute"
        elif "test" in desc_lower or "verify" in desc_lower or "validate" in desc_lower:
            return "validate"
        elif "summarize" in desc_lower or "report" in desc_lower:
            return "report"
        return "execute"

    # ══════════════════════════════════════════════════════════════
    # Internal: tree collapsing
    # ══════════════════════════════════════════════════════════════

    def _collapse_into_plans(
        self,
        root: ReasoningNode,
        is_divergent: bool,
    ) -> tuple[list[list[dict[str, Any]]], list[float]]:
        """Collapse the reasoning tree into linear action plans.

        In convergent mode: return the single best path through the tree.
        In divergent mode: return multiple alternative paths.

        A "path" is a walk from root to terminal leaves, collecting
        all action steps along the way.
        """
        if root.terminal:
            # Root itself is the only node
            return ([root.action_steps], [root.confidence])

        # Collect all terminal-node paths
        all_paths = self._collect_terminal_paths(root)

        if not all_paths:
            return ([], [])

        if is_divergent:
            # Return all distinct paths, sorted by confidence
            all_paths.sort(key=lambda x: x[1], reverse=True)
            return (
                [p for p, _ in all_paths],
                [c for _, c in all_paths],
            )
        else:
            # Return only the best path
            best = max(all_paths, key=lambda x: x[1])
            return ([best[0]], [best[1]])

    def _collect_terminal_paths(
        self,
        node: ReasoningNode,
    ) -> list[tuple[list[dict[str, Any]], float]]:
        """Collect all paths from this node to terminal leaves.

        Returns list of (action_list, confidence) tuples.
        """
        paths: list[tuple[list[dict[str, Any]], float]] = []

        if node.terminal or not node.children:
            # Leaf node: return its own actions
            if node.action_steps:
                paths.append((list(node.action_steps), node.confidence))
            return paths

        # Internal node: combine with children's paths
        for child in node.children:
            if child.status == NodeStatus.PRUNED:
                continue
            child_paths = self._collect_terminal_paths(child)
            for child_actions, child_conf in child_paths:
                combined_actions = node.action_steps + child_actions
                # Confidence: weighted average (parent 0.3, child 0.7)
                combined_conf = node.confidence * 0.3 + child_conf * 0.7
                paths.append((combined_actions, combined_conf))

        return paths

    # ══════════════════════════════════════════════════════════════
    # Internal: tension modulation
    # ══════════════════════════════════════════════════════════════

    def _compute_max_depth(self) -> int:
        """Compute max reasoning depth from tensions and calibration quality.

        D = 2 + ceil(6 * (1 + p_shallow)/2 * calibration_amplifier)

        Calibration amplifier (metacognition-driven):
        - Well-calibrated: amplifier = 1.0 -> D in [2, 8] (nominal)
        - Poorly calibrated: amplifier > 1.0 -> deeper reasoning
        - Maximum: amplifier = 2.0 at p_shallow = +1 -> D = 14
        - Bounded: D in [2, 16] in edge case

        p_shallow = -1 -> D = 2  (shallow mode, regardless of calibration)
        p_shallow = +1 -> D = 8  (deep mode, well-calibrated)
        p_shallow = +1, amplifier=2.0 -> D = 2 + ceil(6*2) = 14
        """
        p_shallow = self._current_profile.get("shallow_deep", -0.2)
        amplifier = self._compute_calibration_amplifier()
        # Map [-1,1] -> [0,6] via (1 + p) / 2 * 6, then amplify
        depth_range = (1.0 + p_shallow) / 2.0 * 6.0 * amplifier
        return 2 + math.ceil(depth_range)

    def _compute_branching_factor(self) -> int:
        """Compute branching factor from explore_exploit tension and calibration.

        B = max(1, ceil(3 * (1 - p_exploit) * calibration_amplifier))

        Calibration amplifier increases branching when miscalibrated:
        - When poorly calibrated, the system explores more alternatives
          to gather more outcome data and improve calibration.
        - Well-calibrated: amplifier = 1.0 -> nominal branching
        - Maximum: amplifier = 2.0, p_exploit = -1 -> B = 12

        p_exploit = -1 (explore): B = 6 * amplifier
        p_exploit = +1 (exploit):  B = 1 * amplifier
        B in [1, 12] in practice
        """
        p_exploit = self._current_profile.get("explore_exploit", 0.15)
        amplifier = self._compute_calibration_amplifier()
        raw = 3.0 * (1.0 - p_exploit) * amplifier
        return max(1, math.ceil(raw))

    def _is_divergent(self) -> bool:
        """Check if divergent mode is active.

        Divergence is triggered by two conditions:
        1. divergent_convergent tension < 0 (explicit diverge)
        2. Calibration ECE > 0.15 — when the system is poorly calibrated,
           forcing divergent mode explores more alternatives until
           calibration recovers via the metacognitive feedback loop.
        """
        p_diverge = self._current_profile.get("divergent_convergent", 0.3)
        if p_diverge < 0.0:
            return True
        # Metacognitive override: poorly calibrated → diverge to explore
        if self._calibrator.total_predictions >= 10:
            if self._calibrator.compute_ece() > 0.15:
                return True
        return False

    def _compute_calibration_amplifier(self) -> float:
        """Compute the metacognitive reasoning-effort amplifier.

        When calibration quality is poor (high ECE, large bias), the
        reasoning engine invests MORE effort — going deeper, branching
        wider, considering more alternatives. When calibration is good,
        the engine can reason efficiently at nominal effort.

        Mathematical foundation:
            amplifier = 1 + kappa * ECE * (1 + |bias|)

            kappa = 2.0  (calibration sensitivity)
            Overconfidence bonus = 1.15  (systematic wrongness is worse)

        With no calibration data: amplifier = 1.0 (nominal effort)
        ECE = 0.0:   amplifier = 1.00  (perfect calibration)
        ECE = 0.10:  amplifier = 1.20  (mild miscalibration)
        ECE = 0.20:  amplifier = 1.40  (moderate miscalibration)
        ECE = 0.30:  amplifier = 1.60  (significant miscalibration)

        With overconfident bias: multiplies further by 1.15.
        Bounded to [1.0, 2.0].

        Returns:
            Amplifier factor in [1.0, 2.0].
        """
        if self._calibrator.total_predictions < 10:
            return 1.0  # Not enough data — nominal effort

        ece = self._calibrator.compute_ece()
        bias = abs(self._calibrator.compute_bias())

        kappa = 2.0  # Calibration sensitivity factor

        # Systematic overconfidence amplifies more than random error
        overconfidence_bonus = 1.15 if self._calibrator.is_overconfident else 1.0

        amplifier = 1.0 + kappa * ece * (1.0 + bias) * overconfidence_bonus
        return min(max(amplifier, 1.0), 2.0)

    # ══════════════════════════════════════════════════════════════
    # Internal: confidence & pruning
    # ══════════════════════════════════════════════════════════════

    def _evaluate_confidence(self, node: ReasoningNode) -> float:
        """Compute aggregate confidence for a reasoning node.

        C(node) = evidence_ratio × w_evidence + mean(children_confidences) × w_child

        When evidential decay is enabled (finite ``evidential_half_life``),
        the evidence_ratio is computed with time decay so that stale
        evidence contributes less to the confidence estimate.

        The weights (w_evidence, w_child) are dynamically adjusted by the
        ConfidenceCalibrator based on observed outcomes. Default: (0.7, 0.3).

        Terminal nodes rely purely on evidence; internal nodes
        propagate child confidence upward.
        """
        w_ev = self._calibrator.evidence_weight
        w_ch = self._calibrator.child_weight

        # Use decayed evidence ratio when half-life is finite
        if self._evidential_half_life < float('inf'):
            evidence_ratio = node.evidence_ratio_at(
                half_life=self._evidential_half_life,
                min_weight=self._evidential_min_weight,
            )
        else:
            evidence_ratio = node.evidence_ratio

        if not node.children:
            # Terminal: evidence-based, scaled by calibrated weights
            # Pure evidence_ratio ignores the calibrator entirely; this formula
            # ensures weight adjustments propagate to leaf confidence estimates.
            # The 0.5 baseline for child_weight represents "no child evidence" prior.
            return evidence_ratio * w_ev + 0.5 * w_ch

        # Internal: blend evidence with children's confidence
        child_confs = [
            c.confidence for c in node.children
            if c.status != NodeStatus.PRUNED
        ]
        if not child_confs:
            return evidence_ratio

        mean_child_conf = sum(child_confs) / len(child_confs)
        return evidence_ratio * w_ev + mean_child_conf * w_ch

    def _prune_low_confidence_children(self, node: ReasoningNode) -> None:
        """Remove children with confidence significantly below the best.

        In exploit mode, keep only the best branch and prune the rest.
        This prevents wasteful exploration of unpromising alternatives.
        """
        if not node.children:
            return

        best_conf = max(c.confidence for c in node.children)
        threshold = best_conf * 0.6  # Prune if < 60% of best

        for child in node.children:
            if child.confidence < threshold and child.status != NodeStatus.PRUNED:
                child.status = NodeStatus.PRUNED
                self._branches_pruned += 1

    # ══════════════════════════════════════════════════════════════
    # Internal: utilities
    # ══════════════════════════════════════════════════════════════

    def _is_relevant(self, content: str, hypothesis: str) -> bool:
        """Quick relevance check via token overlap."""
        hyp_tokens = set(hypothesis.lower().split())
        content_tokens = set(content.lower().split())
        if not hyp_tokens:
            return False
        overlap = len(hyp_tokens & content_tokens)
        return overlap >= 2 or (overlap >= 1 and len(hyp_tokens) <= 5)

    def _max_depth_used(self) -> int:
        """Maximum depth of any node in the current tree."""
        if not self._nodes:
            return 0
        return max(n.depth for n in self._nodes.values())

    # ── Serialization ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize the reasoning engine state for cross-session persistence.

        Saves the calibrator state, accumulated statistics, and tension
        profile. Callable/computable fields (attention_system, decomposer_fn,
        etc.) are not serialized — they must be re-provided on restoration.

        Returns:
            A JSON-serializable dict of all persistable engine state.
        """
        return {
            "calibrator": self._calibrator.to_dict(),
            "stats": {
                "sessions": self._stats.sessions,
                "total_nodes_created": self._stats.total_nodes_created,
                "total_actions_produced": self._stats.total_actions_produced,
                "total_branches_explored": self._stats.total_branches_explored,
                "total_branches_pruned": self._stats.total_branches_pruned,
                "total_evidence_points": self._stats.total_evidence_points,
                "avg_plan_confidence": self._stats.avg_plan_confidence,
                "avg_depth_reached": self._stats.avg_depth_reached,
                "avg_duration_ms": self._stats.avg_duration_ms,
            },
            "tension_profile": dict(self._current_profile),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecursiveReasoningEngine:
        """Deserialize reasoning engine state.

        Reconstructs the calibrator with full calibration history and
        restores accumulated statistics. Callable hooks (attention_system,
        decomposer_fn, etc.) must be re-bound after restoration.

        Args:
            data: A dict produced by to_dict().

        Returns:
            A reconstructed RecursiveReasoningEngine.
        """
        # Restore calibrator
        cal_data = data.get("calibrator", {})
        calibrator = ConfidenceCalibrator.from_dict(cal_data)

        engine = cls(calibrator=calibrator)

        # Restore stats
        stats_data = data.get("stats", {})
        engine._stats.sessions = int(stats_data.get("sessions", 0))
        engine._stats.total_nodes_created = int(stats_data.get("total_nodes_created", 0))
        engine._stats.total_actions_produced = int(stats_data.get("total_actions_produced", 0))
        engine._stats.total_branches_explored = int(stats_data.get("total_branches_explored", 0))
        engine._stats.total_branches_pruned = int(stats_data.get("total_branches_pruned", 0))
        engine._stats.total_evidence_points = int(stats_data.get("total_evidence_points", 0))
        engine._stats.avg_plan_confidence = float(stats_data.get("avg_plan_confidence", 0.0))
        engine._stats.avg_depth_reached = float(stats_data.get("avg_depth_reached", 0.0))
        engine._stats.avg_duration_ms = float(stats_data.get("avg_duration_ms", 0.0))

        # Restore tension profile
        profile_data = data.get("tension_profile", {})
        if profile_data:
            engine._current_profile = dict(profile_data)

        return engine

    @staticmethod
    def best_confidence(confidences: list[float]) -> float:
        if not confidences:
            return 0.0
        return max(confidences)
