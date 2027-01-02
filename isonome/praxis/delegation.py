"""CalibrationGatedDelegation — metacognitive delegation gate for Praxis.

When the confidence calibrator reports poor calibration (high ECE),
the system should not trust its own execution judgments for high-risk
actions. Instead, it delegates those actions to a subagent or external
executor, reducing the risk of poorly-calibrated autonomous execution.

This is a **calibration-only** decision mechanism (iter-010 pattern):
delegation is a qualitative behavior change, not a continuous tension
modulation. The gate is either open (execute directly) or closed
(delegate instead).

Mathematical foundation:
  ECE > θ_delegate → delegate actions at risk level ≥ R_threshold
  ECE ≤ θ_delegate → execute all actions normally (gate open)

Where:
  - θ_delegate: ECE threshold for activation (default: 0.15)
  - R_threshold: minimum risk level for delegation (default: HIGH)
  - Overconfidence bonus: overconfident agents delegate at lower
    risk thresholds (HIGH→MODERATE), because their confidence
    estimates are known to be inflated

Three operating modes:
  1. **WELL_CALIBRATED** (ECE ≤ 0.05): Gate open. No delegation.
     The system's confidence judgments are reliable.
  2. **MODERATE** (0.05 < ECE ≤ 0.15): Gate open. Some miscalibration
     but not severe enough to warrant delegation overhead.
  3. **POORLY_CALIBRATED** (ECE > 0.15):
     - Overconfident: Delegate MODERATE+ risk actions. The system
       over-estimates its own capability, so we don't trust its
       risk assessments for anything above LOW.
     - Underconfident/neutral: Delegate HIGH+ risk actions. The
       system may underestimate, but we still trust its risk
       classifications — just not its confidence in executing
       high-risk operations itself.

Delegation Outcome Tracking (iter-020):
  When a delegated action's outcome is observed, it is recorded via
  record_outcome(). This closes the metacognitive feedback loop:

  1. Delegated actions that SUCCEED indicate the system was too
     cautious — the calibrator records (predicted_confidence, True),
     which gradually lowers ECE and can shift delegation mode.
  2. Delegated actions that FAIL justify the delegation decision —
     the calibrator records (predicted_confidence, False), confirming
     the system's self-assessment of poor calibration.

  Dynamic threshold adaptation (revised after DEP-030):
  The adaptive knob is R_threshold (``overconfident_risk_threshold``), the
  decision knob on the delegating side — NOT θ_delegate.  θ_delegate is a
  *regime boundary*: lowering it moves a borderline MODERATE agent into
  OVERCONFIDENT, which delegates, so adapting it inverted the rule's
  stated intent.  The risk threshold compares as ``risk >= R_threshold``,
  so "tighten" means *raise* it:

    delegation_accuracy = successful_delegations / total_delegated_outcomes

    If delegation_accuracy > 0.8:  R_threshold *= (1 + α)  (tighten —
      delegating well but maybe too much; a higher cutoff means fewer
      actions are delegated)
    If delegation_accuracy < 0.5:  R_threshold *= (1 − α)  (loosen —
      system needs to delegate more; a lower cutoff delegates more)
    If 0.5 ≤ delegation_accuracy ≤ 0.8: no adaptation (sweet spot)
    α = 0.02 per outcome (slow, conservative adaptation)
    R_threshold ∈ [1.0, 4.0] (LOW .. CRITICAL): the floor is the lowest
      meaningful cutoff (TRIVIAL never delegates by rule) and the ceiling
      keeps CRITICAL actions delegating, so the gate narrows but never
      closes.  θ_delegate stays at its configured value; only the
      calibrator's ECE can move a gate between regimes.

Metacognitive augmentation (iter-035):
  ECE is one number computed over the confidence stream.  A gate that
  reads only ECE cannot see structural metacognitive failures that leave
  ECE looking acceptable:

    - epistemic_vigilance  (meta-AUC): confidence carries no information
      about correctness, so the ECE scalar is measuring noise.  A gate
      that "trusts" a low ECE here is being fooled.
    - knowledge_boundary (balanced accuracy of knowing what one knows):
      the agent cannot tell what it does not know, so its OWN risk
      assessment is unreliable.
    - chain_validation: the agent's chain self-check disagrees with
      outcomes, so a "verified" reasoning chain is not actually verified.

  When such a profile is attached and any of these three structural
  dimensions scores below ``metacognitive_threshold`` (default 50/100),
  the gate escalates:

    - if the ECE mode is delegating (OVERCONFIDENT / UNDERCONFIDENT),
      the risk threshold is lowered to min(existing, metacognitive);
    - if the ECE mode is not delegating (WELL_CALIBRATED / MODERATE),
      the effective mode becomes METACOGNITIVELY_BLIND and actions at
      risk ≥ metacognitive_risk_threshold (default MODERATE) delegate.
    - UNCALIBRATED (too few predictions) is never escalated: the gate
      has no evidence to act on, and absence of data is not a signal.

  The profile is advisory input, not a second gate: attaching nothing
  reproduces the iter-019 behaviour exactly.

Severity grading and the magnitude channel (iter-036):
  Membership alone cannot tell a dimension at 5/100 from one at 45/100.
  ``weak_metacognitive_scores()`` reports (dimension, score) pairs, and the
  gate grades them:

    - ``metacognitive_severity`` is "none", "weak", or "critical";
    - "critical" means the weakest structural dimension scores below
      ``metacognitive_threshold * metacognitive_critical_fraction``
      (default 0.5 → a score under 25/100);
    - a critical profile lowers the risk threshold the metacognitive
      channel uses by one notch (``effective_metacognitive_risk_threshold``,
      floored at LOW = 1), so a totally blind agent delegates LOW-risk
      actions as well.  Escalation-only: it can never raise the bar, and
      ``metacognitive_critical_fraction=0.0`` restores the iter-035
      membership-only behaviour.

  Each ``DelegationRecord`` now carries ``weak_dimension_scores`` and a
  ``timestamp`` (epoch seconds) so consumers can order decisions and weigh
  how weak the dimensions were at the time.

Cross-pillar integration:
  Cognition → Praxis: Calibrator ECE flows through the shared
    confidence_calibrator reference. When Praxis reads the calibrator
  during execute_batch(), it checks whether delegation is warranted.

  Praxis → Cognition: Delegation decisions feed back as calibration
    signals — record_outcome() feeds (predicted_confidence,
  actual_success) pairs directly to the calibrator, closing
  the metacognitive loop.

  Praxis → Mneme: Delegated action outcomes are stored with a
    "delegated" tag for future pattern matching and learning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any
from uuid import UUID

# Bounds of the adaptive overconfident risk threshold (DEP-030, iteration-053).
# ActionRisk: TRIVIAL=0, LOW=1, MODERATE=2, HIGH=3, CRITICAL=4.  The risk
# threshold compares as ``risk_value >= threshold``, so raising it delegates
# fewer actions and lowering it delegates more.
#   - floor 1.0 (LOW): the lowest meaningful cutoff — TRIVIAL never delegates
#     by rule, so below 1.0 the knob has no further effect;
#   - ceiling 4.0 (CRITICAL): a perfectly successful delegation stream narrows
#     the gate to CRITICAL-only, it never closes the gate completely (a closed
#     gate records no outcomes and could never reopen).
RISK_THRESHOLD_FLOOR = 1.0
RISK_THRESHOLD_CEILING = 4.0


class DelegationMode(Enum):
    """Delegation operating mode based on calibration quality."""

    WELL_CALIBRATED = auto()  # ECE ≤ 0.05 — no delegation
    MODERATE = auto()  # 0.05 < ECE ≤ 0.15 — no delegation
    OVERCONFIDENT = auto()  # ECE > 0.15, overconfident — delegate MODERATE+
    UNDERCONFIDENT = auto()  # ECE > 0.15, underconfident — delegate HIGH+
    UNCALIBRATED = auto()  # < 10 predictions — no delegation (insufficient data)
    METACOGNITIVELY_BLIND = auto()  # ECE acceptable, but a structural metacognitive
    # dimension is broken (vigilance/boundary/chain)
    # — delegate at metacognitive_risk_threshold


def _calibrator_n_eff(calibrator: Any) -> int:
    """Effective sample size of the calibrator's retention-bearing statistic.

    Reads the ``n_eff`` property when the calibrator has one (the prediction
    window, DEP-060). Older wrappers and test doubles only expose
    ``total_predictions``; the guard falls back to it so the gate still works
    against them.
    """
    value = getattr(calibrator, "n_eff", None)
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            pass
    return int(getattr(calibrator, "total_predictions", 0) or 0)


def _calibrator_ece(calibrator: Any, *, window: bool = True) -> float:
    """ECE of a calibrator, preferring the windowed estimator (DEP-060).

    ``compute_ece(window=True)`` is the authority channel; a double whose
    ``compute_ece`` takes no keyword is read all-time so the gate does not
    crash when it meets one.
    """
    compute = getattr(calibrator, "compute_ece", None)
    if not callable(compute):
        return 0.0
    if window:
        try:
            return float(compute(window=True))
        except TypeError:
            pass
    try:
        return float(compute())
    except Exception:  # pragma: no cover - defensive
        return 0.0


def _calibrator_bias(calibrator: Any, *, window: bool = True) -> float:
    """Bias of a calibrator, tolerating both attribute and method APIs.

    ``ConfidenceCalibrator`` exposes ``compute_bias()`` (iter-0xx) while test
    doubles and older wrappers expose a ``bias`` attribute.  Reading ``.bias``
    directly raised AttributeError mid-check for every real calibrator once it
    had enough predictions — a delegation gate that crashes when it first has
    data is worse than no gate at all.

    ``window=True`` (default) asks for the prediction window (DEP-060) so the
    direction is read from the same clock as the ECE.
    """
    value = getattr(calibrator, "bias", None)
    if value is not None:
        return float(value)
    compute = getattr(calibrator, "compute_bias", None)
    if callable(compute):
        if window:
            try:
                return float(compute(window=True))
            except TypeError:
                pass
        try:
            return float(compute())
        except Exception:  # pragma: no cover - defensive
            return 0.0
    return 0.0


def _calibrator_overconfident(calibrator: Any) -> bool:
    """Over-confident on the same clock the gate read its ECE from (R4).

    When the calibrator publishes its ``drift_threshold`` the decision is the
    windowed bias against that threshold; a double without one falls back to
    its own ``is_overconfident`` flag.
    """
    threshold = getattr(calibrator, "drift_threshold", None)
    if threshold is None:
        return bool(getattr(calibrator, "is_overconfident", False))
    return _calibrator_bias(calibrator, window=True) > float(threshold)


#: Structural metacognitive dimensions the delegation gate can act on.
#: ``calibration`` is deliberately excluded — it is the ECE channel the gate
#: already reads.  ``calibration_range`` (difficulty ranking) is excluded too:
#: a poor difficulty ranking does not make an individual risk judgment unsafe.
STRUCTURAL_DIMENSIONS: tuple[str, ...] = (
    "epistemic_vigilance",
    "knowledge_boundary",
    "chain_validation",
)


class DelegationDecision(Enum):
    """Result of a delegation gate check for a single action."""

    EXECUTE = auto()  # Execute directly — calibration is adequate
    DELEGATE = (
        auto()
    )  # Delegate to subagent — calibration too poor for autonomous execution
    SKIP = auto()  # Skip delegation check — action too low-risk to matter


@dataclass(frozen=True, slots=True)
class DelegationRecord:
    """Record of a delegation decision for audit/logging."""

    action_id: UUID
    action_description: str
    action_risk: int  # ActionRisk.value (0-4)
    mode: DelegationMode
    decision: DelegationDecision
    ece: float
    bias: float
    reason: str
    #: Structural metacognitive dimensions that were below threshold when
    #: the decision was made (empty when no profile was attached or none weak).
    weak_dimensions: tuple[str, ...] = ()
    #: True when the decision was escalated above what ECE alone would allow.
    escalated: bool = False
    #: Wall-clock time (epoch seconds) the decision was recorded.  ``0.0``
    #: means "unset" for payloads written before iteration-036.
    timestamp: float = 0.0
    #: The weak dimensions with their scores, weakest first — the magnitude
    #: channel that lets a consumer weigh a 5/100 against a 45/100.
    weak_dimension_scores: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class DelegationOutcome:
    """Record of a delegated action's outcome for feedback tracking.

    This is the return path of the delegation loop: when a delegated
    action completes (or fails), the outcome is recorded so the
    calibrator can learn from the delegation decision.

    The predicted_confidence field captures what the system's
    confidence WAS at delegation time — it's the self-assessment
    that the delegation gate used to decide. If the action succeeds
    despite low confidence, the system was underconfident. If it
    fails, the delegation was justified.
    """

    action_id: UUID
    action_description: str
    action_risk: int  # ActionRisk.value (0-4)
    predicted_confidence: float  # System's confidence at delegation time
    actual_success: bool  # Whether the delegated action succeeded
    delegated_mode: DelegationMode  # Mode that triggered delegation
    ece_at_delegation: float  # ECE when delegation was decided
    feedback_to_calibrator: bool = True  # Whether to feed back to calibrator


class DelegationGate:
    """Calibration-gated delegation controller.

    Determines whether actions should be executed directly or delegated
    to a subagent based on the confidence calibrator's ECE and bias.

    Usage:
        gate = DelegationGate(calibrator=my_calibrator)
        for action in pending_actions:
            decision = gate.check(action)
            if decision == DelegationDecision.DELEGATE:
                delegate_to_subagent(action)
            else:
                execute_directly(action)

    After delegated actions complete:
        gate.record_outcome(DelegationOutcome(
            action_id=action.id,
            action_description=action.description,
            action_risk=action.risk.value,
            predicted_confidence=0.6,
            actual_success=True,
            delegated_mode=DelegationMode.OVERCONFIDENT,
            ece_at_delegation=0.18,
        ))

    Attributes:
        ece_threshold: ECE above which delegation activates (default 0.15).
        min_predictions: Minimum predictions before delegation is considered.
        overconfident_risk_threshold: Risk level at which overconfident
            agents delegate (default MODERATE = 2).
        underconfident_risk_threshold: Risk level at which underconfident
            agents delegate (default HIGH = 3).
        adaptation_rate: How fast the overconfident risk threshold adapts
            (default 0.02).
        outcome_window: How many recent outcomes to track (default 50).
    """

    def __init__(
        self,
        *,
        calibrator: Any = None,
        ece_threshold: float = 0.15,
        min_predictions: int = 10,
        overconfident_risk_threshold: float = 2,  # ActionRisk.MODERATE.value
        underconfident_risk_threshold: int = 3,  # ActionRisk.HIGH.value
        adaptation_rate: float = 0.02,
        outcome_window: int = 50,
        metacognitive_profile: Any = None,
        metacognitive_threshold: float = 50.0,
        metacognitive_risk_threshold: int = 2,  # ActionRisk.MODERATE.value
        metacognitive_critical_fraction: float = 0.5,
    ):
        self._calibrator = calibrator
        self._ece_threshold = ece_threshold
        self._ece_threshold_initial = ece_threshold  # For reset
        self._min_predictions = min_predictions
        self._overconfident_risk_threshold = float(overconfident_risk_threshold)
        self._overconfident_risk_threshold_initial = float(
            overconfident_risk_threshold
        )  # For reset (DEP-030: this is the knob _adapt_threshold moves)
        self._underconfident_risk_threshold = underconfident_risk_threshold
        self._adaptation_rate = adaptation_rate
        self._outcome_window = outcome_window

        # Metacognitive augmentation (iter-035).  Duck-typed: anything with a
        # `.available` mapping of dimension -> score|None (MetacognitiveProfile)
        # is accepted, so praxis never imports cognition.
        self._metacognitive_profile = metacognitive_profile
        self._metacognitive_threshold = metacognitive_threshold
        self._metacognitive_risk_threshold = metacognitive_risk_threshold
        self._metacognitive_critical_fraction = metacognitive_critical_fraction
        self._total_metacognitive_escalations: int = 0

        # Statistics
        self._total_checks: int = 0
        self._total_delegated: int = 0
        self._total_executed: int = 0
        self._total_skipped: int = 0
        self._records: list[DelegationRecord] = []

        # Outcome tracking (iter-020)
        self._outcomes: list[DelegationOutcome] = []
        self._total_outcomes_recorded: int = 0
        self._total_successful_delegations: int = 0
        self._total_failed_delegations: int = 0
        self._total_calibrator_feedbacks: int = 0
        self._threshold_adaptations: int = 0

    # ── Configuration ──────────────────────────────────────────

    def set_calibrator(self, calibrator: Any) -> None:
        """Set or replace the confidence calibrator."""
        self._calibrator = calibrator

    def set_metacognitive_profile(self, profile: Any) -> None:
        """Attach or clear the five-dimensional metacognitive profile.

        Accepts a ``MetacognitiveProfile`` (or any duck-typed object exposing
        an ``available`` mapping of dimension -> score|None).  Pass ``None``
        to disable metacognitive escalation and restore pure-ECE gating.
        """
        self._metacognitive_profile = profile

    @property
    def metacognitive_profile(self) -> Any:
        return self._metacognitive_profile

    @property
    def metacognitive_threshold(self) -> float:
        return self._metacognitive_threshold

    @metacognitive_threshold.setter
    def metacognitive_threshold(self, value: float) -> None:
        self._metacognitive_threshold = max(0.0, min(100.0, value))

    @property
    def metacognitive_risk_threshold(self) -> int:
        return self._metacognitive_risk_threshold

    @metacognitive_risk_threshold.setter
    def metacognitive_risk_threshold(self, value: int) -> None:
        self._metacognitive_risk_threshold = max(1, min(4, value))

    @property
    def metacognitive_critical_fraction(self) -> float:
        """Fraction of ``metacognitive_threshold`` below which a dim is critical."""
        return self._metacognitive_critical_fraction

    @metacognitive_critical_fraction.setter
    def metacognitive_critical_fraction(self, value: float) -> None:
        self._metacognitive_critical_fraction = max(0.0, min(1.0, float(value)))

    def weak_metacognitive_scores(self) -> tuple[tuple[str, float], ...]:
        """Structural dimensions under threshold **with their scores**.

        Weakest first.  ``weak_metacognitive_dimensions()`` reports which
        dimensions are broken; this reports how badly (iter-036 magnitude
        channel).  Empty tuple when no profile is attached, nothing is
        measured, or all structural dimensions are healthy.
        """
        profile = self._metacognitive_profile
        if profile is None:
            return ()
        available = getattr(profile, "available", None)
        if not available:
            return ()
        weak = [
            (dim, float(available[dim]))
            for dim in STRUCTURAL_DIMENSIONS
            if dim in available and available[dim] < self._metacognitive_threshold
        ]
        weak.sort(key=lambda item: item[1])
        return tuple(weak)

    def weak_metacognitive_dimensions(self) -> tuple[str, ...]:
        """Structural dimensions scoring under threshold, weakest first.

        Returns an empty tuple when no profile is attached, when the profile
        has no measured structural dimensions, or when all are healthy.
        """
        return tuple(dim for dim, _ in self.weak_metacognitive_scores())

    @property
    def metacognitive_severity(self) -> str:
        """How bad the weakest structural dimension is: none / weak / critical.

        ``critical`` means the weakest dimension scores below
        ``metacognitive_threshold * metacognitive_critical_fraction``
        (default: half the threshold — e.g. vigilance < 25/100, meaning
        confidence ranks correct answers barely above chance).  A dimension
        that is *totally* broken is a different claim than one that is
        merely below par, and the gate acts differently on the two.
        """
        scores = self.weak_metacognitive_scores()
        if not scores:
            return "none"
        hairline = self._metacognitive_threshold * self._metacognitive_critical_fraction
        if self._metacognitive_critical_fraction > 0.0 and scores[0][1] < hairline:
            return "critical"
        return "weak"

    @property
    def effective_metacognitive_risk_threshold(self) -> int:
        """Risk threshold the metacognitive channel actually uses.

        ``metacognitive_risk_threshold`` normally.  When the weakest
        structural dimension is ``critical`` the threshold drops one notch
        (never below LOW = 1), so a totally blind agent delegates even
        LOW-risk actions.  Escalation-only: it can only lower the bar.
        """
        base = self._metacognitive_risk_threshold
        if self.metacognitive_severity == "critical":
            return max(1, base - 1)
        return base

    @property
    def ece_threshold(self) -> float:
        return self._ece_threshold

    @ece_threshold.setter
    def ece_threshold(self, value: float) -> None:
        self._ece_threshold = max(0.0, min(1.0, value))

    @property
    def overconfident_risk_threshold(self) -> float:
        """Risk cutoff (>= threshold delegates) for an overconfident agent.

        Read-only view of the decision knob that ``_adapt_threshold`` moves
        (DEP-030).  It is a real number: fractional values are meaningful —
        ``2.02`` is MODERATE-plus-2%-of-a-level and delegates anything at
        risk >= 2.02, i.e. HIGH and above, until the accuracy channel earns
        the threshold back down.
        """
        return self._overconfident_risk_threshold

    @property
    def min_predictions(self) -> int:
        return self._min_predictions

    @min_predictions.setter
    def min_predictions(self, value: int) -> None:
        self._min_predictions = max(1, value)

    @property
    def adaptation_rate(self) -> float:
        return self._adaptation_rate

    @property
    def outcome_window(self) -> int:
        return self._outcome_window

    # ── Core Logic ─────────────────────────────────────────────

    def compute_calibration_mode(self) -> DelegationMode:
        """ECE-only delegation mode (the iter-019 signal).

        This is the calibration channel on its own — it never escalates to
        METACOGNITIVELY_BLIND.  Use :meth:`compute_mode` for the effective
        mode that also consults the metacognitive profile.

        Reads one clock (DEP-060, rule R4): the prediction window. The guard
        is the window's ``n_eff``, the magnitude is ``compute_ece(window=True)``
        and the direction is ``compute_bias(window=True)``. A calibrator with
        a lifetime history and an empty window is UNCALIBRATED, not
        WELL_CALIBRATED.
        """
        if self._calibrator is None:
            return DelegationMode.UNCALIBRATED

        if _calibrator_n_eff(self._calibrator) < self._min_predictions:
            return DelegationMode.UNCALIBRATED

        ece = _calibrator_ece(self._calibrator)

        if ece <= 0.05:
            return DelegationMode.WELL_CALIBRATED
        elif ece <= self._ece_threshold:
            return DelegationMode.MODERATE
        else:
            # Poorly calibrated — determine direction (same window as the ECE)
            if _calibrator_overconfident(self._calibrator):
                return DelegationMode.OVERCONFIDENT
            else:
                return DelegationMode.UNDERCONFIDENT

    def compute_mode(self) -> DelegationMode:
        """Effective delegation mode: ECE mode plus metacognitive escalation.

        A calibration mode that would execute (WELL_CALIBRATED / MODERATE)
        becomes METACOGNITIVELY_BLIND when a structural metacognitive
        dimension (vigilance, boundary, chain validation) is below threshold:
        a low ECE computed from confidence that carries no information about
        correctness is not evidence of good calibration.

        Delegating modes (OVERCONFIDENT / UNDERCONFIDENT) keep their mode
        name; the metacognitive channel only widens their risk threshold.
        UNCALIBRATED is never escalated.

        Returns:
            DelegationMode indicating how delegation should behave.
        """
        mode = self.compute_calibration_mode()
        if (
            mode
            in (
                DelegationMode.WELL_CALIBRATED,
                DelegationMode.MODERATE,
            )
            and self.weak_metacognitive_dimensions()
        ):
            return DelegationMode.METACOGNITIVELY_BLIND
        return mode

    def check(
        self, action: Action, *, risk_value: int | None = None
    ) -> DelegationDecision:  # type: ignore[name-defined]
        """Check whether an action should be delegated.

        Decision logic (ECE channel):
          1. UNCALIBRATED / WELL_CALIBRATED / MODERATE → EXECUTE
          2. OVERCONFIDENT:
             - risk < overconfident_risk_threshold → EXECUTE
             - risk >= overconfident_risk_threshold → DELEGATE
          3. UNDERCONFIDENT:
             - risk < underconfident_risk_threshold → EXECUTE
             - risk >= underconfident_risk_threshold → DELEGATE

        Metacognitive channel (iter-035), when a profile is attached:
          4. METACOGNITIVELY_BLIND (weak structural dimension, ECE acceptable):
             - risk < metacognitive_risk_threshold → EXECUTE
             - risk >= metacognitive_risk_threshold → DELEGATE
          5. For modes 2/3 the threshold is min(mode threshold,
             metacognitive_risk_threshold) when a structural dimension is weak.
          6. Severity grading (iter-036): when the weakest structural
             dimension is "critical" (below metacognitive_threshold *
             metacognitive_critical_fraction), the metacognitive channel's
             risk threshold drops one notch, floored at LOW (1).

        TRIVIAL risk (0) is always EXECUTE — no point delegating
        a no-side-effect action.

        Args:
            action: The action to evaluate.
            risk_value: Override risk value (0-4). If None, uses action.risk.value.

        Returns:
            DelegationDecision indicating what to do with this action.
        """
        self._total_checks += 1
        calibration_mode = self.compute_calibration_mode()
        weak_scores = self.weak_metacognitive_scores()
        weak = tuple(dim for dim, _ in weak_scores)
        severity = self.metacognitive_severity
        risk_threshold = self.effective_metacognitive_risk_threshold
        mode = calibration_mode
        escalated = False

        if weak and calibration_mode in (
            DelegationMode.WELL_CALIBRATED,
            DelegationMode.MODERATE,
        ):
            mode = DelegationMode.METACOGNITIVELY_BLIND
            escalated = True

        if risk_value is None:
            risk_value = action.risk.value

        # TRIVIAL risk never delegates
        if risk_value == 0:
            decision = DelegationDecision.EXECUTE
            reason = "trivial risk — always execute directly"
        elif mode == DelegationMode.UNCALIBRATED:
            decision = DelegationDecision.EXECUTE
            reason = f"insufficient calibration data ({_calibrator_n_eff(self._calibrator) if self._calibrator else 0} < {self._min_predictions})"
        elif mode == DelegationMode.WELL_CALIBRATED:
            decision = DelegationDecision.EXECUTE
            reason = f"well-calibrated (ECE ≤ 0.05) — gate open"
        elif mode == DelegationMode.MODERATE:
            decision = DelegationDecision.EXECUTE
            reason = f"moderate miscalibration — gate open"
        elif mode == DelegationMode.METACOGNITIVELY_BLIND:
            weak_list = ", ".join(weak)
            if risk_value >= risk_threshold:
                decision = DelegationDecision.DELEGATE
                reason = (
                    f"metacognitively blind ({severity}: {weak_list} < {self._metacognitive_threshold:g})"
                    f" + risk_value={risk_value} ≥ {risk_threshold}"
                    f" — delegate despite {calibration_mode.name} ECE"
                )
            else:
                decision = DelegationDecision.EXECUTE
                reason = (
                    f"metacognitively blind ({severity}: {weak_list}) but risk_value={risk_value}"
                    f" < {risk_threshold} — execute"
                )
        elif mode == DelegationMode.OVERCONFIDENT:
            threshold = self._overconfident_risk_threshold
            if weak:
                threshold = min(threshold, risk_threshold)
                escalated = threshold < self._overconfident_risk_threshold
            if risk_value >= threshold:
                decision = DelegationDecision.DELEGATE
                reason = (
                    f"overconfident + risk_value={risk_value} ≥ {threshold} — delegate"
                )
                if weak:
                    reason += f" (metacognitive: {', '.join(weak)})"
            else:
                decision = DelegationDecision.EXECUTE
                reason = (
                    f"overconfident but risk_value={risk_value} < {threshold} — execute"
                )
        elif mode == DelegationMode.UNDERCONFIDENT:
            threshold = self._underconfident_risk_threshold
            if weak:
                threshold = min(threshold, risk_threshold)
                escalated = threshold < self._underconfident_risk_threshold
            if risk_value >= threshold:
                decision = DelegationDecision.DELEGATE
                reason = (
                    f"underconfident + risk_value={risk_value} ≥ {threshold} — delegate"
                )
                if weak:
                    reason += f" (metacognitive: {', '.join(weak)})"
            else:
                decision = DelegationDecision.EXECUTE
                reason = f"underconfident but risk_value={risk_value} < {threshold} — execute"
        else:
            decision = DelegationDecision.EXECUTE
            reason = "unknown mode — default to execute"

        # Update statistics
        if decision == DelegationDecision.DELEGATE:
            self._total_delegated += 1
            if escalated:
                self._total_metacognitive_escalations += 1
        elif decision == DelegationDecision.EXECUTE:
            self._total_executed += 1
        elif decision == DelegationDecision.SKIP:
            self._total_skipped += 1

        # Record for audit
        ece = 0.0
        bias = 0.0
        if (
            self._calibrator is not None
            and _calibrator_n_eff(self._calibrator) >= self._min_predictions
        ):
            ece = _calibrator_ece(self._calibrator)
            bias = _calibrator_bias(self._calibrator)

        action_id = action.id
        action_description = action.description

        record = DelegationRecord(
            action_id=action_id,
            action_description=action_description,
            action_risk=risk_value,
            mode=mode,
            decision=decision,
            ece=ece,
            bias=bias,
            reason=reason,
            weak_dimensions=weak,
            escalated=escalated and decision == DelegationDecision.DELEGATE,
            timestamp=time.time(),
            weak_dimension_scores=weak_scores,
        )
        self._records.append(record)

        return decision

    def check_batch(self, actions: list[Action]) -> dict[UUID, DelegationDecision]:  # type: ignore[name-defined]
        """Check delegation for a batch of actions.

        Returns:
            Dict mapping action UUID to DelegationDecision.
        """
        results = {}
        for action in actions:
            results[action.id] = self.check(action)
        return results

    # ── Outcome Tracking (iter-020) ────────────────────────────

    def record_outcome(self, outcome: DelegationOutcome) -> None:
        """Record the outcome of a delegated action and feed back to calibrator.

        This closes the metacognitive feedback loop: when a delegated
        action's outcome is observed, the gate:
          1. Records the outcome for audit/tracking
          2. Feeds (predicted_confidence, actual_success) to the calibrator
             if feedback_to_calibrator is True
          3. Adapts the overconfident risk threshold based on delegation accuracy

        Threshold adaptation logic (DEP-030 — the decision knob, not the regime
        boundary):
          - delegation_accuracy > 0.8: tighten the gate (raise the
            overconfident risk threshold by α), because the system is
            delegating well but perhaps too much
          - delegation_accuracy < 0.5: loosen the gate (lower the threshold
            by α), because the system needs to delegate more aggressively
          - 0.5 ≤ delegation_accuracy ≤ 0.8: no adaptation needed

        The adaptation rate α is conservative (default 0.02) to prevent
        oscillation in the threshold. Threshold bounds: [1.0, 4.0]
        (LOW .. CRITICAL).  ``ece_threshold`` is not adapted.

        Args:
            outcome: The DelegationOutcome to record.
        """
        self._outcomes.append(outcome)
        self._total_outcomes_recorded += 1

        if outcome.actual_success:
            self._total_successful_delegations += 1
        else:
            self._total_failed_delegations += 1

        # Feed to calibrator
        if outcome.feedback_to_calibrator and self._calibrator is not None:
            self._calibrator.record(
                outcome.predicted_confidence,
                outcome.actual_success,
            )
            self._total_calibrator_feedbacks += 1

        # Adapt the overconfident risk threshold based on delegation accuracy
        self._adapt_threshold()

    def _adapt_threshold(self) -> None:
        """Adapt the overconfident risk threshold from delegation accuracy.

        The knob is ``overconfident_risk_threshold`` — the risk level at or
        above which an OVERCONFIDENT agent delegates.  It is **not**
        ``ece_threshold``: that field is a *regime boundary* (ECE <= θ is
        MODERATE, which executes everything), so lowering it moved a
        borderline agent *into* the delegating regime and turned successful
        delegation into more delegation (DEP-030, measured: 3 successes).

        The decision compares ``risk_value >= threshold``, so tightening the
        gate means *raising* the threshold:

          - accuracy > 0.8: threshold *= (1 + α)  → fewer delegations
          - accuracy < 0.5: threshold *= (1 - α)  → more delegations
          - 0.5 <= accuracy <= 0.8: no adaptation (sweet spot)

        Bounds: [RISK_THRESHOLD_FLOOR, RISK_THRESHOLD_CEILING] = [1.0, 4.0]
        (LOW .. CRITICAL).  The floor is the lowest meaningful cutoff — TRIVIAL
        (0) never delegates by rule; the ceiling keeps CRITICAL actions
        delegating, so a perfect stream narrows the gate without closing it
        (a closed gate records no outcomes and could never reopen).
        ``ece_threshold`` is untouched: only the calibrator's ECE moves a
        gate between regimes.
        """
        recent = self._outcomes[-self._outcome_window :]
        if len(recent) < 3:
            return  # Not enough data for meaningful adaptation

        successful = sum(1 for o in recent if o.actual_success)
        accuracy = successful / len(recent)

        if accuracy > 0.8:
            # High accuracy: system is delegating well but possibly
            # too much. Raise the risk cutoff → fewer delegations.
            self._overconfident_risk_threshold = min(
                RISK_THRESHOLD_CEILING,
                self._overconfident_risk_threshold * (1.0 + self._adaptation_rate),
            )
            self._threshold_adaptations += 1
        elif accuracy < 0.5:
            # Low accuracy: system should delegate more. Lower the
            # risk cutoff → more delegations.
            self._overconfident_risk_threshold = max(
                RISK_THRESHOLD_FLOOR,
                self._overconfident_risk_threshold * (1.0 - self._adaptation_rate),
            )
            self._threshold_adaptations += 1
        # 0.5 ≤ accuracy ≤ 0.8: no adaptation (sweet spot)

    @property
    def delegation_accuracy(self) -> float:
        """Fraction of recent delegated outcomes that succeeded.

        Returns 0.0 if no outcomes have been recorded.
        Uses the rolling outcome window for computation.
        """
        recent = self._outcomes[-self._outcome_window :]
        if not recent:
            return 0.0
        successful = sum(1 for o in recent if o.actual_success)
        return successful / len(recent)

    @property
    def outcomes(self) -> tuple[DelegationOutcome, ...]:
        """Immutable view of all recorded delegation outcomes."""
        return tuple(self._outcomes)

    def reset_threshold(self) -> None:
        """Restore both adaptive thresholds to their initial values.

        Resets the ECE threshold **and** the overconfident risk threshold
        (the knob ``_adapt_threshold`` moves, DEP-030).  Useful for testing
        or when an adaptation has drifted significantly from the start.
        """
        self._ece_threshold = self._ece_threshold_initial
        self._overconfident_risk_threshold = self._overconfident_risk_threshold_initial

    # ── Statistics ─────────────────────────────────────────────

    @property
    def stats(self) -> dict[str, Any]:
        """Aggregate delegation statistics."""
        total = max(1, self._total_checks)
        mode = self.compute_mode()
        ece = 0.0
        bias = 0.0
        n_preds = 0
        if self._calibrator is not None:
            ece = _calibrator_ece(self._calibrator)
            bias = _calibrator_bias(self._calibrator)
            n_preds = self._calibrator.total_predictions
            n_eff = _calibrator_n_eff(self._calibrator)
        else:
            n_eff = 0

        return {
            "total_checks": self._total_checks,
            "total_delegated": self._total_delegated,
            "total_executed": self._total_executed,
            "total_skipped": self._total_skipped,
            "delegation_rate": self._total_delegated / total,
            "mode": mode.name,
            "calibration_mode": self.compute_calibration_mode().name,
            "ece": round(ece, 4),
            "bias": round(bias, 4),
            "calibrator_predictions": n_preds,
            "calibrator_n_eff": n_eff,
            "ece_threshold": self._ece_threshold,
            "ece_threshold_initial": self._ece_threshold_initial,
            "min_predictions": self._min_predictions,
            "overconfident_risk_threshold": self._overconfident_risk_threshold,
            "overconfident_risk_threshold_initial": (
                self._overconfident_risk_threshold_initial
            ),
            "underconfident_risk_threshold": self._underconfident_risk_threshold,
            # Metacognitive augmentation (iter-035, magnitudes iter-036)
            "metacognitive_attached": self._metacognitive_profile is not None,
            "weak_metacognitive_dimensions": list(self.weak_metacognitive_dimensions()),
            "weak_metacognitive_scores": [
                [dim, round(score, 2)] for dim, score in self.weak_metacognitive_scores()
            ],
            "metacognitive_severity": self.metacognitive_severity,
            "metacognitive_escalations": self._total_metacognitive_escalations,
            "metacognitive_threshold": self._metacognitive_threshold,
            "metacognitive_risk_threshold": self._metacognitive_risk_threshold,
            "metacognitive_risk_threshold_effective": (
                self.effective_metacognitive_risk_threshold
            ),
            "metacognitive_critical_fraction": self._metacognitive_critical_fraction,
            # Outcome tracking stats (iter-020)
            "total_outcomes_recorded": self._total_outcomes_recorded,
            "total_successful_delegations": self._total_successful_delegations,
            "total_failed_delegations": self._total_failed_delegations,
            "total_calibrator_feedbacks": self._total_calibrator_feedbacks,
            "delegation_accuracy": round(self.delegation_accuracy, 4),
            "threshold_adaptations": self._threshold_adaptations,
            "adaptation_rate": self._adaptation_rate,
            "outcome_window": self._outcome_window,
        }

    @property
    def records(self) -> tuple[DelegationRecord, ...]:
        """Immutable view of all delegation records."""
        return tuple(self._records)

    @property
    def delegation_rate(self) -> float:
        """Fraction of checked actions that were delegated."""
        total = max(1, self._total_checks)
        return self._total_delegated / total

    # ── Serialization ──────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize delegation gate state for cross-session persistence."""
        data = {
            "ece_threshold": self._ece_threshold,
            "ece_threshold_initial": self._ece_threshold_initial,
            "min_predictions": self._min_predictions,
            "overconfident_risk_threshold": self._overconfident_risk_threshold,
            "overconfident_risk_threshold_initial": (
                self._overconfident_risk_threshold_initial
            ),
            "underconfident_risk_threshold": self._underconfident_risk_threshold,
            "adaptation_rate": self._adaptation_rate,
            "outcome_window": self._outcome_window,
            "metacognitive_threshold": self._metacognitive_threshold,
            "metacognitive_risk_threshold": self._metacognitive_risk_threshold,
            "metacognitive_critical_fraction": self._metacognitive_critical_fraction,
            "total_checks": self._total_checks,
            "total_delegated": self._total_delegated,
            "total_executed": self._total_executed,
            "total_skipped": self._total_skipped,
            "total_outcomes_recorded": self._total_outcomes_recorded,
            "total_successful_delegations": self._total_successful_delegations,
            "total_failed_delegations": self._total_failed_delegations,
            "total_calibrator_feedbacks": self._total_calibrator_feedbacks,
            "threshold_adaptations": self._threshold_adaptations,
            "total_metacognitive_escalations": self._total_metacognitive_escalations,
            "records": [
                {
                    "action_id": str(r.action_id),
                    "action_description": r.action_description,
                    "action_risk": r.action_risk,
                    "mode": r.mode.name,
                    "decision": r.decision.name,
                    "ece": r.ece,
                    "bias": r.bias,
                    "reason": r.reason,
                    "weak_dimensions": list(r.weak_dimensions),
                    "escalated": r.escalated,
                    "timestamp": r.timestamp,
                    "weak_dimension_scores": [
                        [dim, score] for dim, score in r.weak_dimension_scores
                    ],
                }
                for r in self._records
            ],
            "outcomes": [
                {
                    "action_id": str(o.action_id),
                    "action_description": o.action_description,
                    "action_risk": o.action_risk,
                    "predicted_confidence": o.predicted_confidence,
                    "actual_success": o.actual_success,
                    "delegated_mode": o.delegated_mode.name,
                    "ece_at_delegation": o.ece_at_delegation,
                    "feedback_to_calibrator": o.feedback_to_calibrator,
                }
                for o in self._outcomes
            ],
        }
        return data

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, calibrator: Any = None
    ) -> DelegationGate:
        """Deserialize delegation gate from saved state.

        Args:
            data: Dict produced by to_dict().
            calibrator: Confidence calibrator to attach (cannot be serialized).

        Returns:
            Restored DelegationGate with saved configuration and stats.
        """
        gate = cls(
            calibrator=calibrator,
            ece_threshold=data.get("ece_threshold", 0.15),
            min_predictions=data.get("min_predictions", 10),
            overconfident_risk_threshold=data.get("overconfident_risk_threshold", 2),
            underconfident_risk_threshold=data.get("underconfident_risk_threshold", 3),
            adaptation_rate=data.get("adaptation_rate", 0.02),
            outcome_window=data.get("outcome_window", 50),
            metacognitive_threshold=float(data.get("metacognitive_threshold", 50.0)),
            metacognitive_risk_threshold=int(
                data.get("metacognitive_risk_threshold", 2)
            ),
            metacognitive_critical_fraction=float(
                data.get("metacognitive_critical_fraction", 0.5)
            ),
        )

        # Restore initial threshold (for reset)
        gate._ece_threshold_initial = data.get(
            "ece_threshold_initial", gate._ece_threshold
        )
        gate._overconfident_risk_threshold_initial = float(
            data.get(
                "overconfident_risk_threshold_initial",
                gate._overconfident_risk_threshold,
            )
        )

        # Restore cumulative stats
        gate._total_checks = int(data.get("total_checks", 0))
        gate._total_delegated = int(data.get("total_delegated", 0))
        gate._total_executed = int(data.get("total_executed", 0))
        gate._total_skipped = int(data.get("total_skipped", 0))
        gate._total_outcomes_recorded = int(data.get("total_outcomes_recorded", 0))
        gate._total_successful_delegations = int(
            data.get("total_successful_delegations", 0)
        )
        gate._total_failed_delegations = int(data.get("total_failed_delegations", 0))
        gate._total_calibrator_feedbacks = int(
            data.get("total_calibrator_feedbacks", 0)
        )
        gate._threshold_adaptations = int(data.get("threshold_adaptations", 0))
        gate._total_metacognitive_escalations = int(
            data.get("total_metacognitive_escalations", 0)
        )

        # Restore records
        for r_data in data.get("records", []):
            try:
                record = DelegationRecord(
                    action_id=UUID(r_data["action_id"]),
                    action_description=r_data.get("action_description", ""),
                    action_risk=int(r_data.get("action_risk", 0)),
                    mode=DelegationMode[r_data["mode"]],
                    decision=DelegationDecision[r_data["decision"]],
                    ece=float(r_data.get("ece", 0.0)),
                    bias=float(r_data.get("bias", 0.0)),
                    reason=r_data.get("reason", ""),
                    weak_dimensions=tuple(r_data.get("weak_dimensions", ())),
                    escalated=bool(r_data.get("escalated", False)),
                    timestamp=float(r_data.get("timestamp", 0.0) or 0.0),
                    weak_dimension_scores=tuple(
                        (str(dim), float(score))
                        for dim, score in (r_data.get("weak_dimension_scores") or ())
                    ),
                )
                gate._records.append(record)
            except (KeyError, ValueError):
                pass  # Skip malformed records

        # Restore outcomes
        for o_data in data.get("outcomes", []):
            try:
                outcome = DelegationOutcome(
                    action_id=UUID(o_data["action_id"]),
                    action_description=o_data.get("action_description", ""),
                    action_risk=int(o_data.get("action_risk", 0)),
                    predicted_confidence=float(o_data.get("predicted_confidence", 0.5)),
                    actual_success=bool(o_data.get("actual_success", False)),
                    delegated_mode=DelegationMode[o_data["delegated_mode"]],
                    ece_at_delegation=float(o_data.get("ece_at_delegation", 0.0)),
                    feedback_to_calibrator=bool(
                        o_data.get("feedback_to_calibrator", True)
                    ),
                )
                gate._outcomes.append(outcome)
            except (KeyError, ValueError):
                pass  # Skip malformed outcomes

        return gate

    def __repr__(self) -> str:
        mode = self.compute_mode()
        return (
            f"DelegationGate(mode={mode.name}, "
            f"delegated={self._total_delegated}/{self._total_checks}, "
            f"outcomes={self._total_outcomes_recorded}, "
            f"accuracy={self.delegation_accuracy:.2f}, "
            f"threshold={self._ece_threshold:.4f}, "
            f"risk_threshold={self._overconfident_risk_threshold:.4f})"
        )
