"""DEP-030 (iteration-053): ``DelegationGate._adapt_threshold`` moves the
decision knob, not the regime boundary.

Before the fix, a high-accuracy stream (delegation_accuracy > 0.8) multiplied
``ece_threshold`` by (1 - α).  ``ece_threshold`` is the MODERATE /
OVERCONFIDENT boundary, so lowering it moved a borderline agent *into* the
delegating regime: 3 successful delegated outcomes turned a MODERATE/EXECUTE
gate into OVERCONFIDENT/DELEGATE.  The fix adapts
``overconfident_risk_threshold`` instead — the risk cutoff compared as
``risk_value >= threshold`` — where raising the cutoff means fewer delegations.

These tests pin the exit question the blocker asked:

    does the 3-outcome flip disappear if the adapt rule acts on
    ``overconfident_risk_threshold`` instead of ``ece_threshold``, and does the
    direction of the move then match the docstring (delegate less when accuracy
    is high)?

plus the bounds, the guard, the reset, the serialization and the untouched
regime classification.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.praxis.delegation import (
    RISK_THRESHOLD_CEILING,
    RISK_THRESHOLD_FLOOR,
    DelegationDecision,
    DelegationGate,
    DelegationMode,
    DelegationOutcome,
)
from isonome.praxis.orchestrator import Action, ActionRisk


def _boundary_calibrator() -> ConfidenceCalibrator:
    """A calibrator whose ECE sits exactly on the default 0.15 boundary.

    40 x (0.9, True) + 10 x (0.9, False): the 0.8-0.9 bin has 80% accuracy
    against 0.9 stated confidence -> ECE 0.15, is_overconfident True ->
    ``compute_calibration_mode() == MODERATE``.
    """
    cal = ConfidenceCalibrator()
    for _ in range(40):
        cal.record(0.9, True)
    for _ in range(10):
        cal.record(0.9, False)
    return cal


def _action(risk: ActionRisk = ActionRisk.MODERATE) -> Action:
    return Action(description="risk action", tool_name="t", risk=risk)


def _outcome(
    gate: DelegationGate, *, actual_success: bool, feedback: bool = False
) -> DelegationOutcome:
    return DelegationOutcome(
        action_id=uuid4(),
        action_description="delegated action",
        action_risk=2,
        predicted_confidence=0.8,
        actual_success=actual_success,
        delegated_mode=gate.compute_mode(),
        ece_at_delegation=gate.ece_threshold,
        feedback_to_calibrator=feedback,
    )


def _overconfident_gate() -> DelegationGate:
    """ECE 0.15 with ece_threshold 0.10 -> OVERCONFIDENT."""
    return DelegationGate(calibrator=_boundary_calibrator(), ece_threshold=0.10)


class TestExitQuestionNoFlip:
    """The 3-outcome MODERATE -> OVERCONFIDENT -> DELEGATE flip is gone."""

    def test_three_successes_do_not_flip_a_borderline_gate(self):
        cal = _boundary_calibrator()
        gate = DelegationGate(calibrator=cal)
        assert gate.compute_mode() == DelegationMode.MODERATE
        assert gate.check(_action()) == DelegationDecision.EXECUTE

        for _ in range(3):
            gate.record_outcome(_outcome(gate, actual_success=True))

        assert gate.compute_calibration_mode() == DelegationMode.MODERATE
        assert gate.check(_action()) == DelegationDecision.EXECUTE
        assert gate.ece_threshold == pytest.approx(0.15)
        # ...while the decision knob moved (the 3rd outcome is the first to adapt)
        assert gate.overconfident_risk_threshold == pytest.approx(2.0 * 1.02)

    def test_fifty_successes_never_move_a_moderate_gate(self):
        cal = _boundary_calibrator()
        gate = DelegationGate(calibrator=cal)
        for _ in range(50):
            gate.record_outcome(_outcome(gate, actual_success=True))
        assert gate.compute_mode() == DelegationMode.MODERATE
        assert gate.check(_action()) == DelegationDecision.EXECUTE
        assert gate.ece_threshold == pytest.approx(0.15)
        # the cutoff reaches the CRITICAL ceiling after 36 adaptations (+2 guard)
        assert gate.overconfident_risk_threshold == pytest.approx(
            RISK_THRESHOLD_CEILING
        )

    def test_regime_classification_is_still_an_ece_function(self):
        """No adaptation path writes ece_threshold; the calibrator's own ECE
        still decides the regime (the bands are unchanged)."""
        cal = _boundary_calibrator()
        gate = DelegationGate(calibrator=cal)
        for _ in range(100):
            gate.record_outcome(_outcome(gate, actual_success=True, feedback=True))
        assert gate.compute_calibration_mode() == DelegationMode.MODERATE
        assert gate.ece_threshold == pytest.approx(0.15)
        assert gate.overconfident_risk_threshold == pytest.approx(
            RISK_THRESHOLD_CEILING
        )
        # the calibrator's ECE moving across the boundary still switches the
        # regime, even though the gate's risk cutoff sits at its ceiling
        for _ in range(60):
            cal.record(0.9, False)
        assert gate.compute_calibration_mode() != DelegationMode.MODERATE
        assert gate.ece_threshold == pytest.approx(0.15)


class TestDirectionMatchesTheDocstring:
    """High accuracy -> fewer delegations; low accuracy -> more."""

    def test_high_accuracy_narrows_an_overconfident_gate(self):
        gate = _overconfident_gate()
        assert gate.compute_mode() == DelegationMode.OVERCONFIDENT
        assert gate.check(_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        assert gate.check(_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE
        assert gate.overconfident_risk_threshold == pytest.approx(2.0)

        for _ in range(3):
            gate.record_outcome(_outcome(gate, actual_success=True))

        assert gate.overconfident_risk_threshold == pytest.approx(2.0 * 1.02)
        assert gate.overconfident_risk_threshold > 2.0
        # MODERATE (2) now sits below the cutoff; HIGH (3) still delegates
        assert gate.check(_action(ActionRisk.MODERATE)) == DelegationDecision.EXECUTE
        assert gate.check(_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE

    def test_low_accuracy_widens_an_overconfident_gate(self):
        gate = _overconfident_gate()
        assert gate.check(_action(ActionRisk.LOW)) == DelegationDecision.EXECUTE
        for _ in range(3):
            gate.record_outcome(_outcome(gate, actual_success=False))
        assert gate.overconfident_risk_threshold == pytest.approx(2.0 * 0.98)
        assert gate.overconfident_risk_threshold < 2.0

    def test_low_accuracy_eventually_delegates_low_risk(self):
        gate = _overconfident_gate()
        delegated_low_at = None
        for i in range(1, 80):
            gate.record_outcome(_outcome(gate, actual_success=False))
            if (
                gate.check(_action(ActionRisk.LOW)) == DelegationDecision.DELEGATE
                and delegated_low_at is None
            ):
                delegated_low_at = i
        # 2.0 * 0.98**33 = 1.0271 (> 1), 34th adaptation hits the floor 1.0;
        # the first two outcomes are consumed by the <3 guard -> index 36.
        assert gate.overconfident_risk_threshold == pytest.approx(RISK_THRESHOLD_FLOOR)
        assert delegated_low_at == 37

    def test_midband_accuracy_changes_nothing(self):
        gate = _overconfident_gate()
        for success in (True, True, False, True, False):  # 3/5 = 0.6
            gate.record_outcome(_outcome(gate, actual_success=success))
        assert gate.overconfident_risk_threshold == pytest.approx(2.0)
        assert gate._threshold_adaptations == 0


class TestBoundsAndGuard:
    """The rule keeps its guard and gains explicit LOW..CRITICAL bounds."""

    def test_fewer_than_three_outcomes_do_not_adapt(self):
        gate = _overconfident_gate()
        gate.record_outcome(_outcome(gate, actual_success=True))
        gate.record_outcome(_outcome(gate, actual_success=True))
        assert gate.overconfident_risk_threshold == pytest.approx(2.0)
        assert gate._threshold_adaptations == 0

    def test_ceiling_is_critical_and_still_delegates_critical_risk(self):
        gate = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            overconfident_risk_threshold=3.9,
            adaptation_rate=0.5,
        )
        for _ in range(20):
            gate.record_outcome(_outcome(gate, actual_success=True))
        assert gate.overconfident_risk_threshold == pytest.approx(
            RISK_THRESHOLD_CEILING
        )
        assert RISK_THRESHOLD_CEILING == 4.0
        # the gate narrows but never closes: CRITICAL (4) still delegates
        assert gate.check(_action(ActionRisk.CRITICAL)) == DelegationDecision.DELEGATE
        assert gate.check(_action(ActionRisk.HIGH)) == DelegationDecision.EXECUTE

    def test_floor_is_low_and_delegates_low_risk(self):
        gate = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            adaptation_rate=0.5,
        )
        for _ in range(20):
            gate.record_outcome(_outcome(gate, actual_success=False))
        assert gate.overconfident_risk_threshold == pytest.approx(RISK_THRESHOLD_FLOOR)
        assert RISK_THRESHOLD_FLOOR == 1.0
        assert gate.check(_action(ActionRisk.LOW)) == DelegationDecision.DELEGATE
        # TRIVIAL never delegates, however low the cutoff
        assert gate.check(_action(ActionRisk.TRIVIAL)) == DelegationDecision.EXECUTE

    def test_adaptation_rate_still_scales_the_step(self):
        slow = _overconfident_gate()
        fast = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            adaptation_rate=0.10,
        )
        for gate in (slow, fast):
            for _ in range(3):
                gate.record_outcome(_outcome(gate, actual_success=True))
        assert slow.overconfident_risk_threshold == pytest.approx(2.0 * 1.02)
        assert fast.overconfident_risk_threshold == pytest.approx(2.0 * 1.10)

    def test_window_is_respected(self):
        """A window of 3 forgets old outcomes; once failures dominate it
        lowers the cutoff again."""
        gate = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            outcome_window=3,
        )
        for _ in range(3):
            gate.record_outcome(_outcome(gate, actual_success=True))
        raised = gate.overconfident_risk_threshold
        assert raised > 2.0
        for _ in range(3):
            gate.record_outcome(_outcome(gate, actual_success=False))
        assert gate.overconfident_risk_threshold < raised


class TestResetAndSerialization:
    def test_reset_restores_the_risk_threshold_and_the_boundary(self):
        gate = _overconfident_gate()
        for _ in range(10):
            gate.record_outcome(_outcome(gate, actual_success=True))
        assert gate.overconfident_risk_threshold > 2.0
        gate.ece_threshold = 0.40
        gate.reset_threshold()
        assert gate.overconfident_risk_threshold == pytest.approx(2.0)
        assert gate.ece_threshold == pytest.approx(0.10)  # the configured initial

    def test_reset_uses_the_configured_initial_value(self):
        gate = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            overconfident_risk_threshold=3.0,
        )
        for _ in range(10):
            gate.record_outcome(_outcome(gate, actual_success=False))
        assert gate.overconfident_risk_threshold < 3.0
        gate.reset_threshold()
        assert gate.overconfident_risk_threshold == pytest.approx(3.0)
        assert gate.ece_threshold == pytest.approx(0.10)

    def test_round_trip_keeps_adapted_value_and_initial(self):
        gate = DelegationGate(
            calibrator=_boundary_calibrator(),
            ece_threshold=0.10,
            overconfident_risk_threshold=3.0,
        )
        for _ in range(5):
            gate.record_outcome(_outcome(gate, actual_success=True))
        adapted = gate.overconfident_risk_threshold
        assert adapted > 3.0

        data = gate.to_dict()
        assert data["overconfident_risk_threshold"] == pytest.approx(adapted)
        assert data["overconfident_risk_threshold_initial"] == pytest.approx(3.0)

        restored = DelegationGate.from_dict(data)
        assert restored.overconfident_risk_threshold == pytest.approx(adapted)
        restored.reset_threshold()
        assert restored.overconfident_risk_threshold == pytest.approx(3.0)

    def test_legacy_payload_without_the_initial_key_restores(self):
        """A payload written before iter-053 has no
        overconfident_risk_threshold_initial; the restored initial is the
        restored value (reset is a no-op, never a crash)."""
        gate = _overconfident_gate()
        data = gate.to_dict()
        data.pop("overconfident_risk_threshold_initial")
        restored = DelegationGate.from_dict(data)
        assert restored.overconfident_risk_threshold == pytest.approx(2.0)
        restored.reset_threshold()
        assert restored.overconfident_risk_threshold == pytest.approx(2.0)

    def test_stats_reports_both_values(self):
        gate = _overconfident_gate()
        for _ in range(5):
            gate.record_outcome(_outcome(gate, actual_success=True))
        stats = gate.stats
        assert stats["overconfident_risk_threshold"] > 2.0
        assert stats["overconfident_risk_threshold_initial"] == pytest.approx(2.0)
        assert stats["ece_threshold"] == pytest.approx(0.10)


class TestUntouchedSurface:
    """DEP-030's do-not list: bands, default, clamp, decide() mapping."""

    def test_ece_threshold_default_and_clamp_unchanged(self):
        gate = DelegationGate()
        assert gate.ece_threshold == 0.15
        gate.ece_threshold = -1.0
        assert gate.ece_threshold == 0.0
        gate.ece_threshold = 2.0
        assert gate.ece_threshold == 1.0

    def test_mode_bands_unchanged(self):
        class _Cal:
            total_predictions = 20
            is_overconfident = True

            def __init__(self, ece):
                self._ece = ece

            def compute_ece(self):
                return self._ece

        assert DelegationGate(calibrator=_Cal(0.05)).compute_calibration_mode() == (
            DelegationMode.WELL_CALIBRATED
        )
        assert DelegationGate(calibrator=_Cal(0.150)).compute_calibration_mode() == (
            DelegationMode.MODERATE
        )
        assert DelegationGate(calibrator=_Cal(0.151)).compute_calibration_mode() == (
            DelegationMode.OVERCONFIDENT
        )

    def test_decision_mapping_unchanged_at_the_ceiling(self):
        gate = _overconfident_gate()
        gate._overconfident_risk_threshold = RISK_THRESHOLD_CEILING
        assert gate.check(_action(ActionRisk.MODERATE)) == DelegationDecision.EXECUTE
        assert gate.check(_action(ActionRisk.HIGH)) == DelegationDecision.EXECUTE
        assert gate.check(_action(ActionRisk.CRITICAL)) == DelegationDecision.DELEGATE
        assert gate.check(_action(ActionRisk.TRIVIAL)) == DelegationDecision.EXECUTE
