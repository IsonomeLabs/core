"""Tests for the metacognitive probe window living inside the pillar snapshot (iter-037).

DEP-010: ``MetacognitiveProbe.to_dict()/from_dict()`` round-tripped in isolation
(iter-036), but ``CognitionPillar.serialize()`` did not embed it, so
``IsonomeAgent.to_dict()`` → ``from_dict()`` still dropped the window and a
restarted agent's delegation gate went back to a cold probe (every dimension
``None`` until MIN_SAMPLES new outcomes). These tests pin the enclosing-object
property: the documented save/load path carries the probe window, and a
restored agent's gate is structurally calibrated before its first tick.
"""

import json

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.metacognition import MetacognitiveProbe
from isonome.cognition.pillar import CognitionPillar
from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.delegation import DelegationGate
from isonome.praxis.pillar import PraxisPillar

# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════


def populate(probe: MetacognitiveProbe, n: int = 20) -> None:
    """Overconfident probe with an accurate boundary signal — weakly
    metacognitive on the vigilance dimension, fully measured otherwise."""
    for i in range(n):
        ok = i % 4 == 0
        probe.record_trial(confidence=0.9, correct=ok, task_type="reasoning")
    for i in range(n):
        known = i % 2 == 0
        probe.record_boundary_probe(self_reported_known=known, correct=known)


def make_agent(*, with_gate: bool = False) -> IsonomeAgent:
    if with_gate:
        calibrator = ConfidenceCalibrator()
        gate = DelegationGate(calibrator=calibrator)
        praxis = PraxisPillar(delegation_gate=gate, confidence_calibrator=calibrator)
    else:
        praxis = PraxisPillar()
    agent = IsonomeAgent(
        name="snapshot-agent",
        cognition=CognitionPillar(),
        praxis=praxis,
        mneme=MnemePillar(),
    )
    agent.start()
    return agent


def gate_of(agent: IsonomeAgent):
    return agent.praxis.orchestrator._delegation_gate


# ═══════════════════════════════════════════════════════════════════
# Pillar-level: serialize() carries the window
# ═══════════════════════════════════════════════════════════════════


class TestPillarSnapshotCarriesProbe:
    def test_serialize_includes_metacognition_key(self):
        pillar = CognitionPillar()
        assert "metacognition" in pillar.serialize()

    def test_serialize_payload_is_window_shaped(self):
        pillar = CognitionPillar()
        populate(pillar.metacognition, 12)
        payload = pillar.serialize()["metacognition"]
        assert len(payload["trials"]) == 12
        assert len(payload["boundary"]) == 12
        assert "calibrator" in payload
        # a profile (dimensions only) is not a snapshot of the data behind it
        assert "dimensions" not in payload

    def test_serialize_is_json_serializable(self):
        pillar = CognitionPillar()
        populate(pillar.metacognition, 8)
        json.dumps(pillar.serialize())  # must not raise

    def test_restore_rebuilds_window_and_profile(self):
        src = CognitionPillar()
        populate(src.metacognition, 25)
        before = src.metacognition.summary()

        dst = CognitionPillar()
        dst.restore(src.serialize())

        assert dst.metacognition.trials == 25
        assert dst.metacognition.boundary_probes == 25
        assert dst.metacognition.summary() == before

    def test_restore_does_not_double_count_calibrator(self):
        src = CognitionPillar()
        populate(src.metacognition, 20)
        src_predictions = src.metacognition.calibrator._total_predictions
        src_ece = src.metacognition.calibrator.compute_ece()

        dst = CognitionPillar()
        dst.restore(src.serialize())

        assert dst.metacognition.calibrator._total_predictions == src_predictions
        assert dst.metacognition.calibrator.compute_ece() == pytest.approx(src_ece)

    def test_restore_survives_json_round_trip(self):
        src = CognitionPillar()
        populate(src.metacognition, 15)
        payload = json.loads(json.dumps(src.serialize()))

        dst = CognitionPillar()
        dst.restore(payload)
        assert dst.metacognition.trials == 15
        assert dst.metacognition.summary() == src.metacognition.summary()


class TestPillarSnapshotBackCompat:
    def test_old_payload_without_key_restores_empty_probe(self):
        src = CognitionPillar()
        payload = src.serialize()
        payload.pop("metacognition")

        dst = CognitionPillar()
        dst.restore(payload)
        assert dst.metacognition.trials == 0
        # dimension scores stay None rather than being invented
        dims = dst.metacognition.summary()["dimensions"]
        assert all(v is None for v in dims.values())

    def test_profile_shaped_payload_is_rejected(self):
        src = CognitionPillar()
        populate(src.metacognition, 10)
        payload = src.serialize()
        payload["metacognition"] = src.metacognition.summary()  # dimensions only

        dst = CognitionPillar()
        dst.restore(payload)
        # Not silently replaced with an empty probe either — the field is
        # simply not treated as a window.
        assert dst.metacognition.trials == 0

    def test_malformed_payload_does_not_break_restore(self):
        src = CognitionPillar()
        payload = src.serialize()
        payload["metacognition"] = {"window_size": "not-a-number", "trials": []}

        dst = CognitionPillar()
        dst.restore(payload)  # must not raise
        assert dst.metacognition.trials == 0

    def test_non_dict_payload_ignored(self):
        src = CognitionPillar()
        payload = src.serialize()
        payload["metacognition"] = "garbage"

        dst = CognitionPillar()
        dst.restore(payload)
        assert dst.metacognition.trials == 0

    def test_restore_without_metacognition_preserves_preloaded_probe(self):
        """restore() replaces the probe only when a valid window is present."""
        dst = CognitionPillar()
        populate(dst.metacognition, 7)
        payload = dst.serialize()
        payload.pop("metacognition")

        dst.restore(payload)
        assert dst.metacognition.trials == 7


# ═══════════════════════════════════════════════════════════════════
# Agent-level: the documented save/load path carries it end to end
# ═══════════════════════════════════════════════════════════════════


class TestAgentRoundTripCarriesProbe:
    def test_agent_to_dict_includes_probe_window(self):
        agent = make_agent()
        populate(agent.cognition.metacognition, 14)

        data = agent.to_dict()
        assert "metacognition" in data["cognition"]
        assert len(data["cognition"]["metacognition"]["trials"]) == 14

    def test_agent_from_dict_restores_probe(self):
        agent = make_agent()
        populate(agent.cognition.metacognition, 18)
        before = agent.cognition.metacognition.summary()

        restored = IsonomeAgent.from_dict(agent.to_dict())

        assert restored.cognition.metacognition.trials == 18
        assert restored.cognition.metacognition.boundary_probes == 18
        assert restored.cognition.metacognition.summary() == before

    def test_agent_dict_is_json_serializable(self):
        agent = make_agent()
        populate(agent.cognition.metacognition, 6)
        json.dumps(agent.to_dict())  # must not raise

    def test_restored_profile_has_measured_dimensions(self):
        """The whole point: dimensions are scored right after restore."""
        agent = make_agent()
        populate(agent.cognition.metacognition, 20)

        restored = IsonomeAgent.from_dict(agent.to_dict())
        dims = restored.cognition.metacognition.summary()["dimensions"]
        assert dims["epistemic_vigilance"] is not None
        assert dims["knowledge_boundary"] is not None

    def test_agent_round_trip_is_idempotent(self):
        agent = make_agent()
        populate(agent.cognition.metacognition, 12)
        once = IsonomeAgent.from_dict(agent.to_dict())
        twice = IsonomeAgent.from_dict(once.to_dict())
        assert twice.cognition.metacognition.summary() == agent.cognition.metacognition.summary()


# ═══════════════════════════════════════════════════════════════════
# Consumer: the delegation gate is structurally calibrated pre-tick
# ═══════════════════════════════════════════════════════════════════


class TestRestoredGateIsWarm:
    def _weak_agent(self) -> IsonomeAgent:
        agent = make_agent(with_gate=True)
        populate(agent.cognition.metacognition, 20)
        agent._sync_metacognitive_profile()
        return agent

    def test_gate_profile_attached_by_from_dict(self):
        agent = self._weak_agent()
        restored = IsonomeAgent.from_dict(agent.to_dict())

        gate = gate_of(restored)
        assert gate is not None
        assert gate.metacognitive_profile is not None

    def test_gate_severity_survives_restore(self):
        agent = self._weak_agent()
        before = gate_of(agent).stats["metacognitive_severity"]
        restored = IsonomeAgent.from_dict(agent.to_dict())
        assert gate_of(restored).stats["metacognitive_severity"] == before
        assert before == "critical"  # fixture is deliberately boundary-blind

    def test_gate_profile_is_attached_before_any_tick(self):
        agent = self._weak_agent()
        restored = IsonomeAgent.from_dict(agent.to_dict())
        # No tick() — from_dict alone must have synced the profile
        assert gate_of(restored).metacognitive_profile is not None
        # and the restored probe itself is warm, so the next sync keeps it
        assert restored.cognition.metacognition.trials == 20

    def test_old_payload_leaves_gate_unelevated(self):
        """Back-compat: a pre-037 snapshot gates exactly as it did before.

        The probe comes back empty, so the synced profile is unmeasured and
        the gate reports severity "none" — no metacognitive escalation.
        """
        agent = self._weak_agent()
        data = agent.to_dict()
        data["cognition"].pop("metacognition")

        restored = IsonomeAgent.from_dict(data)
        assert restored.cognition.metacognition.trials == 0
        gate = gate_of(restored)
        assert gate.stats["metacognitive_severity"] == "none"
        assert gate.stats["weak_metacognitive_scores"] == []
        assert gate.stats["metacognitive_risk_threshold_effective"] == (
            gate.stats["metacognitive_risk_threshold"]
        )

    def test_empty_profile_and_no_profile_agree(self):
        """An all-None profile must not behave differently from None."""
        agent = make_agent(with_gate=True)
        restored = IsonomeAgent.from_dict(agent.to_dict())  # empty probe
        warm = self._weak_agent()

        without = gate_of(make_agent(with_gate=True))
        assert gate_of(restored).stats["metacognitive_severity"] == without.stats[
            "metacognitive_severity"
        ]
        assert gate_of(restored).compute_mode() == without.compute_mode()
        assert warm is not None

    def test_from_dict_without_pillars_is_noop(self):
        agent = IsonomeAgent(name="bare")
        restored = IsonomeAgent.from_dict(agent.to_dict())
        assert restored.cognition is None  # nothing to sync, no crash
