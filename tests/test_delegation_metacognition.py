"""Tests for metacognition-aware delegation (iter-035).

Covers the second, structural channel on DelegationGate: the five-dimensional
MetacognitiveProfile from iter-034 (DEP-003) is now an opt-in input that can
escalate delegation when ECE alone would have left the gate open.

  - DelegationMode.METACOGNITIVELY_BLIND: ECE-acceptable but structurally blind
  - weak_metacognitive_dimensions(): which structural dims, weakest first
  - escalation rules: threshold widening for OVER/UNDERCONFIDENT, mode
    upgrade for WELL_CALIBRATED/MODERATE, never for UNCALIBRATED
  - non-escalating dimensions: calibration (ECE channel) and calibration_range
  - records / stats / serialization round-trip / legacy from_dict
  - orchestrator + PraxisPillar + IsonomeAgent tick wiring
  - end-to-end with a real MetacognitiveProbe whose confidence is calibrated
    but carries no information (meta-AUC = 0.5)
"""

import json
import time
from uuid import uuid4

import pytest

from isonome.cognition.metacognition import MetacognitiveProbe, MetacognitiveProfile
from isonome.praxis.delegation import (
    STRUCTURAL_DIMENSIONS,
    DelegationDecision,
    DelegationGate,
    DelegationMode,
    DelegationRecord,
)
from isonome.praxis.orchestrator import Action, ActionOrchestrator, ActionRisk
from isonome.praxis.pillar import PraxisPillar

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


class StubCalibrator:
    def __init__(
        self, ece=0.03, bias=0.01, is_overconfident=False, total_predictions=20
    ):
        self._ece = ece
        self._bias = bias
        self._is_overconfident = is_overconfident
        self.total_predictions = total_predictions

    def compute_ece(self):
        return self._ece

    @property
    def is_overconfident(self):
        return self._is_overconfident

    @property
    def bias(self):
        return self._bias

    def calibrate_confidence(self, c):
        return c

    def record(self, predicted_confidence, actual_success):
        pass


def healthy_profile(**overrides) -> MetacognitiveProfile:
    """All five dimensions healthy (80/100)."""
    base = {
        "calibration": 80.0,
        "epistemic_vigilance": 80.0,
        "knowledge_boundary": 80.0,
        "calibration_range": 80.0,
        "chain_validation": 80.0,
        "trials": 50,
        "boundary_probes": 20,
        "ece": 0.05,
        "meta_auc": 0.8,
        "range_rho": 0.8,
    }
    base.update(overrides)
    return MetacognitiveProfile(**base)


def blind_profile(**overrides) -> MetacognitiveProfile:
    """Healthy except epistemic_vigilance (confidence uninformative)."""
    return healthy_profile(epistemic_vigilance=5.0, **overrides)


def make_action(risk=ActionRisk.HIGH, description="act"):
    return Action(description=description, tool_name="test_tool", risk=risk)


# ═══════════════════════════════════════════════════════════════════
# Backward compatibility: no profile ⇒ iter-019 behaviour
# ═══════════════════════════════════════════════════════════════════


class TestNoProfileUnchanged:
    def test_mode_and_check_identical_without_profile(self):
        gate = DelegationGate(calibrator=StubCalibrator(ece=0.03))
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED
        assert gate.compute_calibration_mode() == DelegationMode.WELL_CALIBRATED
        assert (
            gate.check(make_action(ActionRisk.CRITICAL)) == DelegationDecision.EXECUTE
        )

    def test_healthy_profile_does_not_escalate(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.10), metacognitive_profile=healthy_profile()
        )
        assert gate.compute_mode() == DelegationMode.MODERATE
        assert gate.weak_metacognitive_dimensions() == ()
        assert (
            gate.check(make_action(ActionRisk.CRITICAL)) == DelegationDecision.EXECUTE
        )

    def test_empty_profile_measures_nothing(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=MetacognitiveProfile()
        )
        assert gate.weak_metacognitive_dimensions() == ()
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED

    def test_clearing_profile_restores_ece_only_gating(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND
        gate.set_metacognitive_profile(None)
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.EXECUTE


# ═══════════════════════════════════════════════════════════════════
# Mode computation
# ═══════════════════════════════════════════════════════════════════


class TestMetacognitiveMode:
    @pytest.mark.parametrize("dim", STRUCTURAL_DIMENSIONS)
    def test_any_structural_dim_escalates_well_calibrated(self, dim):
        profile = healthy_profile(**{dim: 10.0})
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02), metacognitive_profile=profile
        )
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND
        assert gate.compute_calibration_mode() == DelegationMode.WELL_CALIBRATED

    def test_moderate_ece_also_escalates(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.10), metacognitive_profile=blind_profile()
        )
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND

    def test_calibration_dimension_alone_does_not_escalate(self):
        """The calibration dimension is the ECE channel; the gate already owns it."""
        profile = healthy_profile(calibration=5.0)
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.03), metacognitive_profile=profile
        )
        assert gate.weak_metacognitive_dimensions() == ()
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED

    def test_calibration_range_alone_does_not_escalate(self):
        profile = healthy_profile(calibration_range=5.0)
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.03), metacognitive_profile=profile
        )
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED

    def test_uncalibrated_never_escalates(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(total_predictions=3),
            metacognitive_profile=blind_profile(),
        )
        assert gate.compute_mode() == DelegationMode.UNCALIBRATED
        assert (
            gate.check(make_action(ActionRisk.CRITICAL)) == DelegationDecision.EXECUTE
        )

    def test_overconfident_mode_name_preserved(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=True),
            metacognitive_profile=blind_profile(),
        )
        assert gate.compute_mode() == DelegationMode.OVERCONFIDENT

    def test_underconfident_mode_name_preserved(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=False),
            metacognitive_profile=blind_profile(),
        )
        assert gate.compute_mode() == DelegationMode.UNDERCONFIDENT


class TestWeakDimensionReporting:
    def test_ordering_weakest_first(self):
        profile = healthy_profile(chain_validation=45.0, knowledge_boundary=20.0)
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=profile
        )
        assert gate.weak_metacognitive_dimensions() == (
            "knowledge_boundary",
            "chain_validation",
        )

    def test_threshold_is_configurable(self):
        profile = healthy_profile(epistemic_vigilance=40.0)
        default_gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=profile
        )
        assert default_gate.weak_metacognitive_dimensions() == ("epistemic_vigilance",)
        strict_gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=profile,
            metacognitive_threshold=30.0,
        )
        assert strict_gate.weak_metacognitive_dimensions() == ()

    def test_threshold_boundary_is_exclusive(self):
        profile = healthy_profile(epistemic_vigilance=50.0)
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=profile
        )
        assert gate.weak_metacognitive_dimensions() == ()

    def test_duck_typed_profile_accepted(self):
        class Duck:
            def __init__(self):
                self.available = {"epistemic_vigilance": 12.0, "calibration": 90.0}

        gate = DelegationGate(calibrator=StubCalibrator(), metacognitive_profile=Duck())
        assert gate.weak_metacognitive_dimensions() == ("epistemic_vigilance",)
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND


# ═══════════════════════════════════════════════════════════════════
# Decision behaviour
# ═══════════════════════════════════════════════════════════════════


class TestBlindDelegation:
    def test_moderate_and_above_delegate_when_blind(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE
        assert (
            gate.check(make_action(ActionRisk.CRITICAL)) == DelegationDecision.DELEGATE
        )

    def test_low_and_trivial_execute_when_weak_but_not_critical(self):
        # iter-036: only a *critical* dimension drops the threshold below
        # MODERATE.  A dimension at 40/100 is weak but not critical.
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        assert gate.metacognitive_severity == "weak"
        assert gate.check(make_action(ActionRisk.LOW)) == DelegationDecision.EXECUTE
        assert gate.check(make_action(ActionRisk.TRIVIAL)) == DelegationDecision.EXECUTE
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )

    def test_critical_dimension_lowers_threshold_to_low(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        assert gate.metacognitive_severity == "critical"
        assert gate.effective_metacognitive_risk_threshold == 1
        assert gate.check(make_action(ActionRisk.LOW)) == DelegationDecision.DELEGATE
        assert gate.check(make_action(ActionRisk.TRIVIAL)) == DelegationDecision.EXECUTE

    def test_blind_risk_threshold_configurable(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
            metacognitive_risk_threshold=3,
        )
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.EXECUTE
        )
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE

    def test_risk_value_override_respected(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        action = make_action(ActionRisk.TRIVIAL)
        assert gate.check(action, risk_value=4) == DelegationDecision.DELEGATE

    def test_escalation_recorded_with_dimensions_and_reason(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        action = make_action(ActionRisk.HIGH)
        gate.check(action)
        record = gate.records[-1]
        assert record.mode == DelegationMode.METACOGNITIVELY_BLIND
        assert record.decision == DelegationDecision.DELEGATE
        assert record.weak_dimensions == ("epistemic_vigilance",)
        assert record.escalated is True
        assert "metacognitive" in record.reason or "blind" in record.reason
        assert "WELL_CALIBRATED" in record.reason

    def test_non_escalated_execute_record_not_flagged(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        gate.check(make_action(ActionRisk.LOW))
        record = gate.records[-1]
        assert record.decision == DelegationDecision.EXECUTE
        assert record.escalated is False


class TestThresholdWidening:
    def test_underconfident_threshold_widens_with_weak_dim(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=False),
            metacognitive_profile=healthy_profile(chain_validation=15.0),
        )
        # Baseline UNDERCONFIDENT delegates only HIGH+ (3); widening allows MODERATE.
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )
        record = gate.records[-1]
        assert record.mode == DelegationMode.UNDERCONFIDENT
        assert record.escalated is True
        assert "chain_validation" in record.reason

    def test_underconfident_without_weak_dim_keeps_high_threshold(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=False),
            metacognitive_profile=healthy_profile(),
        )
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.EXECUTE
        )
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE

    def test_overconfident_threshold_already_low_no_double_escalation(self):
        # A weak-but-not-critical dimension leaves the overconfident
        # threshold at MODERATE: nothing changes, nothing is escalated.
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=True),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )
        assert gate.records[-1].escalated is False

    def test_overconfident_critical_dimension_escalates_to_low(self):
        # This test used to assert ``escalated is False`` for the critical
        # profile: the weakest dimension was 5/100 and the gate still left
        # LOW-risk actions to the blind agent.  iter-036 grades severity, so
        # that is now an escalation (threshold 2 → 1) and it is flagged.
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=True),
            metacognitive_profile=blind_profile(),
        )
        assert (
            gate.check(make_action(ActionRisk.LOW)) == DelegationDecision.DELEGATE
        )
        assert gate.records[-1].escalated is True

    def test_overconfident_widened_when_custom_threshold_high(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.3, is_overconfident=True),
            overconfident_risk_threshold=4,
            metacognitive_profile=blind_profile(),
        )
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )
        assert gate.records[-1].escalated is True


# ═══════════════════════════════════════════════════════════════════
# Stats, serialization, legacy data
# ═══════════════════════════════════════════════════════════════════


class TestStatsAndSerialization:
    def test_stats_expose_metacognitive_fields(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        gate.check(make_action(ActionRisk.HIGH))
        stats = gate.stats
        assert stats["metacognitive_attached"] is True
        assert stats["weak_metacognitive_dimensions"] == ["epistemic_vigilance"]
        assert stats["metacognitive_escalations"] == 1
        assert stats["mode"] == "METACOGNITIVELY_BLIND"
        assert stats["calibration_mode"] == "WELL_CALIBRATED"
        assert stats["metacognitive_risk_threshold"] == 2

    def test_escalation_count_only_counts_delegations(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        gate.check(make_action(ActionRisk.LOW))
        gate.check(make_action(ActionRisk.TRIVIAL))
        assert gate.stats["metacognitive_escalations"] == 0
        gate.check(make_action(ActionRisk.MODERATE))
        assert gate.stats["metacognitive_escalations"] == 1

    def test_roundtrip_preserves_metacognitive_state(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=blind_profile(),
            metacognitive_threshold=40.0,
            metacognitive_risk_threshold=3,
        )
        gate.check(make_action(ActionRisk.HIGH))
        data = gate.to_dict()
        restored = DelegationGate.from_dict(data, calibrator=StubCalibrator())

        assert restored.metacognitive_threshold == 40.0
        assert restored.metacognitive_risk_threshold == 3
        assert restored.stats["metacognitive_escalations"] == 1
        record = restored.records[-1]
        assert record.weak_dimensions == ("epistemic_vigilance",)
        assert record.escalated is True
        assert record.mode == DelegationMode.METACOGNITIVELY_BLIND

    def test_from_dict_legacy_payload_has_defaults(self):
        gate = DelegationGate(calibrator=StubCalibrator())
        gate.check(make_action(ActionRisk.HIGH))
        legacy = gate.to_dict()
        for key in (
            "metacognitive_threshold",
            "metacognitive_risk_threshold",
            "total_metacognitive_escalations",
        ):
            legacy.pop(key, None)
        for rec in legacy["records"]:
            rec.pop("weak_dimensions", None)
            rec.pop("escalated", None)

        restored = DelegationGate.from_dict(legacy, calibrator=StubCalibrator())
        assert restored.metacognitive_threshold == 50.0
        assert restored.metacognitive_risk_threshold == 2
        assert restored.records[-1].weak_dimensions == ()
        assert restored.records[-1].escalated is False

    def test_record_defaults_keep_positional_construction(self):
        rec = DelegationRecord(
            action_id=uuid4(),
            action_description="legacy",
            action_risk=2,
            mode=DelegationMode.MODERATE,
            decision=DelegationDecision.EXECUTE,
            ece=0.1,
            bias=0.0,
            reason="legacy",
        )
        assert rec.weak_dimensions == ()
        assert rec.escalated is False


# ═══════════════════════════════════════════════════════════════════
# Wiring: orchestrator / pillar / agent
# ═══════════════════════════════════════════════════════════════════


class TestWiring:
    def test_orchestrator_accepts_profile(self):
        orch = ActionOrchestrator()
        orch.set_delegation_gate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        gate = orch._delegation_gate
        assert gate is not None
        assert gate.metacognitive_profile is not None
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND

    def test_orchestrator_attaches_profile_to_existing_gate(self):
        gate = DelegationGate(calibrator=StubCalibrator())
        orch = ActionOrchestrator()
        orch.set_delegation_gate(gate, metacognitive_profile=blind_profile())
        assert orch._delegation_gate.metacognitive_profile is not None

    def test_praxis_pillar_keeps_profile_on_wired_gate(self):
        from isonome.types import AgentIdentity, AgentState

        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        pillar = PraxisPillar(delegation_gate=gate)
        pillar.initialize(AgentState(identity=AgentIdentity(agent_id="t", name="t")))
        wired = pillar.orchestrator._delegation_gate
        assert wired is gate
        assert wired.metacognitive_profile is not None
        assert wired.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND

    def test_orchestrator_batch_delegates_moderate_when_blind(self):
        executed: list = []

        def executor(action):
            executed.append(action.id)
            return "ok"

        gate = DelegationGate(calibrator=StubCalibrator(ece=0.02))
        gate.set_metacognitive_profile(blind_profile())
        orch = ActionOrchestrator()
        orch.set_delegation_gate(gate)
        orch.set_tension_profile(
            {"autonomy_safety": 1.0, "sequential_parallel": 0.0, "verify_execute": 0.0}
        )
        action = make_action(ActionRisk.MODERATE)
        orch.register_action(action)
        report = orch.execute_batch(executor)
        assert action.id not in executed
        assert report.delegation_count == 1
        assert report.delegation_mode == "METACOGNITIVELY_BLIND"
        assert report.actions_blocked >= 1


class TestAgentTickSync:
    def _build_agent(self):
        from isonome.agent import IsonomeAgent
        from isonome.cognition.pillar import CognitionPillar

        calibrator = StubCalibrator()
        gate = DelegationGate(calibrator=calibrator)
        cognition = CognitionPillar()
        praxis = PraxisPillar(delegation_gate=gate, confidence_calibrator=calibrator)
        agent = IsonomeAgent(name="meta-agent", cognition=cognition, praxis=praxis)
        agent.start()
        return agent, cognition, praxis, gate

    def test_tick_attaches_profile_to_gate(self):
        agent, cognition, praxis, gate = self._build_agent()
        for _ in range(12):
            cognition.metacognition.record_trial(0.9, True, chain_flag=False)
        cognition.metacognition.record_trial(0.9, False, chain_flag=True)

        assert gate.metacognitive_profile is None
        agent.tick()
        profile = gate.metacognitive_profile
        assert profile is not None
        assert profile.trials == 13
        assert gate.weak_metacognitive_dimensions() == ("epistemic_vigilance",)
        assert (
            gate.metacognitive_profile
            is praxis.orchestrator._delegation_gate.metacognitive_profile
        )

    def test_tick_without_probe_data_leaves_gate_open(self):
        agent, _cognition, _praxis, gate = self._build_agent()
        agent.tick()
        assert gate.metacognitive_profile is not None  # attached, but empty
        assert gate.weak_metacognitive_dimensions() == ()
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED

    def test_sync_is_noop_without_gate(self):
        from isonome.agent import IsonomeAgent
        from isonome.cognition.pillar import CognitionPillar

        cognition = CognitionPillar()
        praxis = PraxisPillar()  # no calibrator, no gate
        agent = IsonomeAgent(name="no-gate", cognition=cognition, praxis=praxis)
        agent.start()
        assert praxis.orchestrator._delegation_gate is None
        agent.tick()  # must not raise
        assert praxis.orchestrator._delegation_gate is None


# ═══════════════════════════════════════════════════════════════════
# End-to-end with the real probe
# ═══════════════════════════════════════════════════════════════════


class TestRealProbeIntegration:
    def test_calibrated_but_uninformative_confidence_delegates(self):
        """The exact failure mode the second channel exists for.

        50 trials at constant confidence 0.9 with 90% accuracy:
        ECE ≈ 0 → a pure-ECE gate calls this WELL_CALIBRATED and executes.
        But confidence is constant, so it ranks correct above incorrect at
        chance (meta-AUC = 0.5) and vigilance scores 0 → BLIND → delegate.
        """
        probe = MetacognitiveProbe()
        for i in range(50):
            probe.record_trial(0.9, correct=(i % 10 != 0))

        profile = probe.profile()
        assert profile.ece < 0.05
        assert profile.meta_auc == pytest.approx(0.5, abs=1e-6)
        assert profile.epistemic_vigilance is not None
        assert profile.epistemic_vigilance < 5.0

        gate = DelegationGate(
            calibrator=probe.calibrator, metacognitive_profile=profile
        )
        assert gate.compute_calibration_mode() == DelegationMode.WELL_CALIBRATED
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.DELEGATE

        # Same gate without the profile executes the identical action.
        ece_only = DelegationGate(calibrator=probe.calibrator)
        assert (
            ece_only.check(make_action(ActionRisk.HIGH)) == DelegationDecision.EXECUTE
        )

    def test_informative_confidence_stays_open(self):
        """Confidence that tracks correctness keeps the gate open."""
        probe = MetacognitiveProbe()
        # 0.95 confidence at 95% accuracy, 0.15 confidence at 15% accuracy:
        # both bins perfectly calibrated (ECE ≈ 0) AND confidence strongly
        # ranks correctness (meta-AUC = 1.0 → vigilance 100).
        for i in range(20):
            probe.record_trial(0.95, correct=(i % 20 != 0))
        for i in range(20):
            probe.record_trial(0.15, correct=(i % 20 in (0, 1, 2)))

        profile = probe.profile()
        assert profile.ece < 0.05
        assert profile.epistemic_vigilance > 70.0
        gate = DelegationGate(
            calibrator=probe.calibrator, metacognitive_profile=profile
        )
        assert gate.compute_mode() == DelegationMode.WELL_CALIBRATED
        assert gate.check(make_action(ActionRisk.HIGH)) == DelegationDecision.EXECUTE

# ═══════════════════════════════════════════════════════════════════
# Severity grading + magnitude channel (iter-036)
# ═══════════════════════════════════════════════════════════════════


class TestSeverityGrading:
    def test_severity_none_weak_critical(self):
        healthy = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=healthy_profile()
        )
        weak = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        critical = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        assert healthy.metacognitive_severity == "none"
        assert weak.metacognitive_severity == "weak"
        assert critical.metacognitive_severity == "critical"

    def test_severity_needs_a_profile(self):
        gate = DelegationGate(calibrator=StubCalibrator())
        assert gate.metacognitive_severity == "none"
        assert gate.effective_metacognitive_risk_threshold == 2
        assert gate.weak_metacognitive_scores() == ()

    def test_effective_threshold_only_drops_for_critical(self):
        weak = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
        )
        critical = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        assert weak.effective_metacognitive_risk_threshold == 2
        assert critical.effective_metacognitive_risk_threshold == 1

    def test_effective_threshold_never_below_low(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=blind_profile(),
            metacognitive_risk_threshold=1,
        )
        assert gate.effective_metacognitive_risk_threshold == 1

    def test_critical_drops_configured_threshold_one_notch(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=blind_profile(),
            metacognitive_risk_threshold=3,
        )
        assert gate.effective_metacognitive_risk_threshold == 2
        assert (
            gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE
        )

    def test_critical_fraction_zero_disables_grading(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=blind_profile(),
            metacognitive_critical_fraction=0.0,
        )
        assert gate.metacognitive_severity == "weak"
        assert gate.effective_metacognitive_risk_threshold == 2
        assert gate.check(make_action(ActionRisk.LOW)) == DelegationDecision.EXECUTE

    def test_critical_fraction_configurable(self):
        # threshold 50 * 0.9 = 45 → a dimension at 40 is critical
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=40.0),
            metacognitive_critical_fraction=0.9,
        )
        assert gate.metacognitive_severity == "critical"

    def test_boundary_is_strictly_below_hairline(self):
        # 50 * 0.5 = 25 → exactly 25 is still only "weak"
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(epistemic_vigilance=25.0),
        )
        assert gate.metacognitive_severity == "weak"

    def test_second_weak_dimension_decides_severity(self):
        # weakest is 40 (weak), second is 5 (critical) → severity is decided
        # by the weakest, which is 5 → critical
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(
                epistemic_vigilance=40.0, chain_validation=5.0
            ),
        )
        assert gate.metacognitive_severity == "critical"
        assert gate.weak_metacognitive_dimensions() == (
            "chain_validation",
            "epistemic_vigilance",
        )

    def test_weak_scores_carry_magnitudes(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=healthy_profile(
                knowledge_boundary=20.0, chain_validation=45.0
            ),
        )
        assert gate.weak_metacognitive_scores() == (
            ("knowledge_boundary", 20.0),
            ("chain_validation", 45.0),
        )

    def test_record_carries_scores_and_timestamp(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        before = time.time()
        gate.check(make_action(ActionRisk.HIGH))
        record = gate.records[-1]
        assert record.weak_dimension_scores == (("epistemic_vigilance", 5.0),)
        assert record.timestamp >= before
        assert record.timestamp > 0.0

    def test_records_are_orderable_by_timestamp(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        gate.check(make_action(ActionRisk.HIGH))
        gate.check(make_action(ActionRisk.HIGH))
        first, second = gate.records[-2:]
        assert second.timestamp >= first.timestamp

    def test_stats_expose_severity_and_effective_threshold(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        stats = gate.stats
        assert stats["metacognitive_severity"] == "critical"
        assert stats["weak_metacognitive_scores"] == [["epistemic_vigilance", 5.0]]
        assert stats["metacognitive_risk_threshold"] == 2
        assert stats["metacognitive_risk_threshold_effective"] == 1
        assert stats["metacognitive_critical_fraction"] == 0.5

    def test_reason_states_severity(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        gate.check(make_action(ActionRisk.HIGH))
        assert "critical" in gate.records[-1].reason

    def test_roundtrip_preserves_new_fields(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(),
            metacognitive_profile=blind_profile(),
            metacognitive_critical_fraction=0.25,
        )
        gate.check(make_action(ActionRisk.HIGH))
        data = gate.to_dict()
        restored = DelegationGate.from_dict(data, calibrator=StubCalibrator())
        assert restored.metacognitive_critical_fraction == 0.25
        record = restored.records[-1]
        assert record.weak_dimension_scores == (("epistemic_vigilance", 5.0),)
        assert record.timestamp == gate.records[-1].timestamp

    def test_legacy_payload_defaults_new_fields(self):
        gate = DelegationGate(
            calibrator=StubCalibrator(), metacognitive_profile=blind_profile()
        )
        gate.check(make_action(ActionRisk.HIGH))
        data = gate.to_dict()
        data.pop("metacognitive_critical_fraction")
        for r in data["records"]:
            r.pop("timestamp")
            r.pop("weak_dimension_scores")
        restored = DelegationGate.from_dict(data, calibrator=StubCalibrator())
        assert restored.metacognitive_critical_fraction == 0.5
        assert restored.records[-1].timestamp == 0.0
        assert restored.records[-1].weak_dimension_scores == ()
        assert restored.records[-1].weak_dimensions == ("epistemic_vigilance",)

    def test_restored_probe_keeps_gate_escalating_after_restart(self):
        """End-to-end restart: persisted probe → restored profile → blind gate."""
        probe = MetacognitiveProbe()
        for i in range(50):
            # constant confidence, 90% accuracy: ECE ≈ 0, meta-AUC = 0.5
            probe.record_trial(0.9, correct=(i % 10 != 0))

        snapshot = json.loads(json.dumps(probe.to_dict()))
        restored_probe = MetacognitiveProbe.from_dict(snapshot)
        profile = restored_probe.profile()

        gate = DelegationGate(
            calibrator=restored_probe.calibrator, metacognitive_profile=profile
        )
        assert gate.compute_mode() == DelegationMode.METACOGNITIVELY_BLIND
        assert gate.check(make_action(ActionRisk.MODERATE)) == DelegationDecision.DELEGATE

        # A cold probe would have produced no dimensions at all.
        cold = MetacognitiveProbe()
        assert cold.profile().available == {}
