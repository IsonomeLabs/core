"""Tests for dashboard metacognition (iter-034) and delegation gate (iter-035) panels.

Verifies that ``extract_agent_state`` exposes the five-dimensional
metacognitive profile and the live delegation gate (stats + recent records),
and that the dashboard HTML contains the panels and render functions that
consume them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import LiveAgent, extract_agent_state
from isonome.agent import IsonomeAgent
from isonome.cognition.metacognition import MetacognitiveProfile
from isonome.cognition.pillar import CognitionPillar
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.delegation import DelegationGate
from isonome.praxis.orchestrator import Action, ActionRisk
from isonome.praxis.pillar import PraxisPillar

_DASHBOARD_HTML = Path(__file__).resolve().parent.parent.parent / "dashboard" / "index.html"


# ── Helpers ───────────────────────────────────────────────────────


class StubCalibrator:
    def __init__(self, ece=0.03, bias=0.01, total_predictions=20):
        self._ece = ece
        self._bias = bias
        self.total_predictions = total_predictions

    def compute_ece(self):
        return self._ece

    def compute_bias(self):
        return self._bias

    @property
    def is_overconfident(self):
        return False

    def calibrate_confidence(self, c):
        return c

    def record(self, predicted_confidence, actual_success):
        pass


def healthy_profile(**overrides) -> MetacognitiveProfile:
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


def make_action(risk=ActionRisk.HIGH, description="deploy service"):
    return Action(description=description, tool_name="test_tool", risk=risk)


def make_agent():
    agent = IsonomeAgent(
        name="viz-agent",
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    agent.start()
    return agent


@pytest.fixture
def fresh_agent():
    return make_agent()


# ── Metacognition extraction ──────────────────────────────────────


class TestMetacognitionState:
    def test_key_present_on_fresh_agent(self, fresh_agent):
        state = extract_agent_state(fresh_agent)
        assert "metacognition" in state
        assert state["metacognition"] is not None

    def test_dimensions_shape(self, fresh_agent):
        meta = extract_agent_state(fresh_agent)["metacognition"]
        assert set(meta["dimensions"]) == {
            "calibration",
            "epistemic_vigilance",
            "knowledge_boundary",
            "calibration_range",
            "chain_validation",
        }

    def test_unmeasured_dimensions_are_none(self, fresh_agent):
        meta = extract_agent_state(fresh_agent)["metacognition"]
        assert meta["trials"] == 0
        assert meta["metacognition_index"] is None
        assert all(v is None for v in meta["dimensions"].values())

    def test_populated_after_trials(self, fresh_agent):
        probe = fresh_agent.cognition.metacognition
        for i in range(30):
            conf = 0.4 + (i % 5) * 0.1
            probe.record_trial(confidence=conf, correct=(i % 3 != 0), task_type="reasoning")
            probe.record_boundary_probe(self_reported_known=(i % 2 == 0), correct=(i % 4 != 0))

        meta = extract_agent_state(fresh_agent)["metacognition"]
        assert meta["trials"] == 30
        assert meta["boundary_probes"] == 30
        assert meta["dimensions"]["calibration"] is not None
        assert meta["dimensions"]["knowledge_boundary"] is not None
        assert meta["metacognition_index"] is not None
        assert isinstance(meta["below_threshold"], list)

    def test_weak_dimension_flagged(self, fresh_agent):
        # All trials confident but wrong → calibration score collapses
        probe = fresh_agent.cognition.metacognition
        for _ in range(30):
            probe.record_trial(confidence=0.95, correct=False, task_type="reasoning")
        meta = extract_agent_state(fresh_agent)["metacognition"]
        assert meta["dimensions"]["calibration"] is not None
        assert meta["dimensions"]["calibration"] < 50.0
        assert "calibration" in meta["weakest_dimension"]


# ── Delegation gate extraction ────────────────────────────────────


class TestDelegationState:
    def test_none_when_no_gate(self, fresh_agent):
        state = extract_agent_state(fresh_agent)
        assert "delegation" in state
        assert state["delegation"] is None

    def test_gate_stats_exposed(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02),
            metacognitive_profile=healthy_profile(),
        )
        fresh_agent.praxis.set_delegation_gate(gate)

        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg is not None
        assert deleg["mode"] == "WELL_CALIBRATED"
        assert deleg["calibration_mode"] == "WELL_CALIBRATED"
        assert deleg["attached"] is True
        assert deleg["weak_dimensions"] == []
        assert deleg["total_checks"] == 0
        assert deleg["recent_records"] == []

    def test_blind_mode_surfaces_weak_dimensions(self, fresh_agent):
        profile = healthy_profile(epistemic_vigilance=5.0)
        gate = DelegationGate(calibrator=StubCalibrator(ece=0.02), metacognitive_profile=profile)
        fresh_agent.praxis.set_delegation_gate(gate)

        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["mode"] == "METACOGNITIVELY_BLIND"
        assert deleg["calibration_mode"] == "WELL_CALIBRATED"
        assert deleg["weak_dimensions"] == ["epistemic_vigilance"]

    def test_records_serialized(self, fresh_agent):
        profile = healthy_profile(epistemic_vigilance=5.0)
        gate = DelegationGate(calibrator=StubCalibrator(ece=0.02), metacognitive_profile=profile)
        fresh_agent.praxis.set_delegation_gate(gate)
        gate.check(make_action(ActionRisk.HIGH, "ship release"))
        gate.check(make_action(ActionRisk.TRIVIAL, "read file"))

        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["total_checks"] == 2
        records = deleg["recent_records"]
        assert len(records) == 2
        first = records[0]
        assert first["description"] == "ship release"
        assert first["risk"] == ActionRisk.HIGH.value
        assert first["mode"] == "METACOGNITIVELY_BLIND"
        assert first["decision"] == "DELEGATE"
        assert first["escalated"] is True
        assert first["weak_dimensions"] == ["epistemic_vigilance"]
        assert records[1]["decision"] == "EXECUTE"

    def test_recent_records_capped(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02), metacognitive_profile=healthy_profile()
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        for i in range(20):
            gate.check(make_action(ActionRisk.LOW, f"act-{i}"))

        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["total_checks"] == 20
        assert len(deleg["recent_records"]) == 12
        assert deleg["recent_records"][-1]["description"] == "act-19"


# ── Demo agent / live wiring ──────────────────────────────────────


@pytest.fixture(scope="module")
def live_demo_agent():
    return LiveAgent()


class TestLiveAgentDemo:
    def test_demo_metacognition_seeded(self, live_demo_agent):
        live = live_demo_agent
        meta = live.get_state()["metacognition"]
        assert meta["trials"] > 0
        assert meta["boundary_probes"] > 0
        assert meta["metacognition_index"] is not None

    def test_demo_delegation_gate_attached(self, live_demo_agent):
        deleg = live_demo_agent.get_state()["delegation"]
        assert deleg is not None
        assert deleg["attached"] is True
        assert deleg["mode"] != "UNKNOWN"

    def test_tick_keeps_state_valid(self, live_demo_agent):
        live = live_demo_agent
        live.tick()
        state = live.get_state()
        assert state["metacognition"] is not None
        assert state["delegation"] is not None


# ── HTML wiring ───────────────────────────────────────────────────


class TestDashboardHtmlWiring:
    def test_panels_present(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="meta-dim-list"' in html
        assert 'id="meta-index"' in html
        assert 'id="deleg-mode"' in html
        assert 'id="deleg-records"' in html

    def test_render_functions_registered(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderMetacognition(" in html
        assert "function renderDelegation(" in html
        assert "renderMetacognition(state);" in html
        assert "renderDelegation(state);" in html

    def test_metacognition_dimensions_rendered(self):
        html = _DASHBOARD_HTML.read_text()
        for dim in (
            "calibration",
            "epistemic_vigilance",
            "knowledge_boundary",
            "calibration_range",
            "chain_validation",
        ):
            assert f'key: "{dim}"' in html


# ── Severity grading + probe persistence (iter-036) ───────────────


class TestSeverityGradedDelegation:
    def test_healthy_gate_reports_none_severity(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02), metacognitive_profile=healthy_profile()
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["severity"] == "none"
        assert deleg["weak_dimension_scores"] == []
        assert deleg["metacognitive_risk_threshold_effective"] == deleg["metacognitive_risk_threshold"]

    def test_weak_severity_reports_magnitude(self, fresh_agent):
        # 30 is below the 50 threshold but above the critical hairline (25)
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02),
            metacognitive_profile=healthy_profile(epistemic_vigilance=30.0),
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["severity"] == "weak"
        assert deleg["weak_dimension_scores"] == [["epistemic_vigilance", 30.0]]
        assert deleg["critical_fraction"] == pytest.approx(0.5)

    def test_critical_severity_lowers_effective_risk_threshold(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02),
            metacognitive_profile=healthy_profile(knowledge_boundary=5.0),
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["severity"] == "critical"
        assert deleg["weak_dimension_scores"][0][0] == "knowledge_boundary"
        assert deleg["weak_dimension_scores"][0][1] == 5.0
        base = deleg["metacognitive_risk_threshold"]
        assert deleg["metacognitive_risk_threshold_effective"] == max(1, base - 1)

    def test_critical_severity_delegates_low_risk(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02),
            metacognitive_profile=healthy_profile(epistemic_vigilance=5.0),
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        gate.check(make_action(ActionRisk.LOW, "low risk step"))
        deleg = extract_agent_state(fresh_agent)["delegation"]
        assert deleg["recent_records"][0]["decision"] == "DELEGATE"
        assert deleg["recent_records"][0]["escalated"] is True

    def test_records_carry_timestamp_and_scores(self, fresh_agent):
        gate = DelegationGate(
            calibrator=StubCalibrator(ece=0.02),
            metacognitive_profile=healthy_profile(epistemic_vigilance=12.0),
        )
        fresh_agent.praxis.set_delegation_gate(gate)
        gate.check(make_action(ActionRisk.HIGH, "ship it"))
        rec = extract_agent_state(fresh_agent)["delegation"]["recent_records"][0]
        assert rec["timestamp"] > 0
        assert rec["weak_dimension_scores"] == [["epistemic_vigilance", 12.0]]
        assert rec["weak_dimensions"] == ["epistemic_vigilance"]


class TestProbePersistenceState:
    def test_persistence_block_present(self, fresh_agent):
        mp = extract_agent_state(fresh_agent)["meta_persistence"]
        assert mp is not None
        assert mp["available"] is True
        assert mp["snapshot_bytes"] > 0
        assert mp["min_samples"] == 10
        assert mp["trials_in_snapshot"] == 0
        assert mp["round_trip_ok"] is True

    def test_persistence_reflects_trial_window(self, fresh_agent):
        probe = fresh_agent.cognition.metacognition
        for i in range(15):
            probe.record_trial(confidence=0.5, correct=(i % 2 == 0), task_type="reasoning")
            probe.record_boundary_probe(self_reported_known=(i % 3 == 0), correct=(i % 2 == 0))
        mp = extract_agent_state(fresh_agent)["meta_persistence"]
        assert mp["trials_in_snapshot"] == 15
        assert mp["boundary_in_snapshot"] == 15
        assert mp["round_trip_ok"] is True

    def test_pillar_serialize_flag_matches_reality(self, fresh_agent):
        mp = extract_agent_state(fresh_agent)["meta_persistence"]
        ser = fresh_agent.cognition.serialize() or {}
        assert mp["pillar_serialize_includes_probe"] == ("metacognition" in ser)

    def test_demo_agent_persistence_live(self, live_demo_agent):
        mp = live_demo_agent.get_state()["meta_persistence"]
        assert mp["available"] is True
        assert mp["trials_in_snapshot"] > 0
        assert mp["round_trip_ok"] is True


class TestSeverityPersistenceHtmlWiring:
    def test_severity_and_persistence_ids_present(self):
        html = _DASHBOARD_HTML.read_text()
        for elem_id in (
            'id="deleg-severity"',
            'id="deleg-score-list"',
            'id="deleg-meta-risk-eff"',
            'id="deleg-crit-frac"',
            'id="meta-persist"',
        ):
            assert elem_id in html

    def test_renderers_present(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderMetaPersistence(" in html
        assert "renderMetaPersistence(state.meta_persistence);" in html
        assert "deleg-sev-" in html
        assert "PILLAR SERIALIZE" in html
