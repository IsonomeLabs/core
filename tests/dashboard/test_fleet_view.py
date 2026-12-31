"""Tests for the read-only fleet view (direction 4 / DEP-011 read-only phase).

The dashboard is the framework's only cross-agent surface, so it carries the
first fleet view: ``extract_fleet_state`` aggregates several real
``IsonomeAgent`` instances without touching any agent's error term
(``coupling_w`` = 0.0) and reports the plain mean *for contrast only*
alongside per-axis spread and worst-agent attribution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (  # noqa: E402
    FLEET_COUPLING_W,
    FLEET_STUCK_STRESS,
    Fleet,
    LiveAgent,
    extract_fleet_state,
)
from isonome.agent import IsonomeAgent  # noqa: E402
from isonome.cognition.pillar import CognitionPillar  # noqa: E402
from isonome.mneme.pillar import MnemePillar  # noqa: E402
from isonome.praxis.pillar import PraxisPillar  # noqa: E402
from isonome.types import Feedback  # noqa: E402

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_SERVER_PY = _PROJECT_ROOT / "dashboard" / "server.py"


# ── Helpers ───────────────────────────────────────────────────────


def make_agent(name: str = "fleet-test") -> IsonomeAgent:
    agent = IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    from isonome.equilibrium.velocity import TensionVelocityTracker

    tracker = TensionVelocityTracker()
    for axis in agent.engine._axes.values():
        tracker.register_axis(axis.id)
    agent.engine._velocity_tracker = tracker
    return agent


def push_bias(agent: IsonomeAgent, axis_id: str, signal: float, times: int) -> None:
    """Drive one axis away from its default with repeated feedback."""
    axis = agent.engine._axes[axis_id]
    for _ in range(times):
        agent.engine.apply_feedback(
            Feedback(
                source=axis.pillar,
                tension_axis_id=axis_id,
                signal=signal,
                confidence=0.9,
                reason="test bias",
            )
        )


@pytest.fixture
def two_agents():
    return [make_agent("alpha"), make_agent("beta")]


@pytest.fixture(scope="module")
def fleet_two():
    a = LiveAgent(name="fleet-a")
    b = LiveAgent(name="fleet-b", bias_axes={"explore_exploit": 0.9})
    for _ in range(15):
        a.tick()
        b.tick()
    return a, b


# ── Shape and read-only guarantees ───────────────────────────────


def test_fleet_view_is_observation_only(two_agents):
    state = extract_fleet_state(two_agents)
    assert state["mode"] == "observation_only"
    assert state["coupling_w"] == 0.0
    assert state["coupling_w"] == FLEET_COUPLING_W
    assert state["behaviour_changes"] is False
    assert state["n_agents"] == 2


def test_extraction_does_not_mutate_agents(two_agents):
    before = [
        {aid: (ax.position, ax.default_position) for aid, ax in a.engine._axes.items()}
        for a in two_agents
    ]
    extract_fleet_state(two_agents)
    after = [
        {aid: (ax.position, ax.default_position) for aid, ax in a.engine._axes.items()}
        for a in two_agents
    ]
    assert before == after


def test_agent_ids_are_unique_and_present(two_agents):
    state = extract_fleet_state(two_agents)
    ids = [row["agent_id"] for row in state["agents"]]
    assert all(ids)
    assert len(set(ids)) == 2
    assert state["agent_ids_unique"] is True
    assert state["duplicate_agent_ids"] is False


def test_duplicate_agent_ids_are_flagged(two_agents):
    alias = two_agents[0]
    state = extract_fleet_state([alias, alias])
    assert state["agent_ids_unique"] is False
    assert state["duplicate_agent_ids"] is True


def test_empty_fleet_is_safe():
    state = extract_fleet_state([])
    assert state["n_agents"] == 0
    assert state["fleet_mean_stress"] == 0.0
    assert state["worst_agent"] is None
    assert state["hidden_outlier"] is False
    assert state["agent_ids_unique"] is False


def test_single_agent_fleet(two_agents):
    state = extract_fleet_state([two_agents[0]])
    assert state["n_agents"] == 1
    row = state["agents"][0]
    assert state["worst_agent"] == row["name"]
    assert state["fleet_mean_stress"] == pytest.approx(row["stress"])


# ── Aggregate semantics: mean vs worst vs spread ─────────────────


def test_stuck_agent_is_surfaced_while_mean_stays_lower(two_agents):
    push_bias(two_agents[1], "explore_exploit", 1.0, 25)
    state = extract_fleet_state(two_agents)
    assert state["worst_agent"] == "beta"
    assert state["worst_agent_stress"] > state["fleet_mean_stress"]
    assert "beta" in state["stuck_agents"]
    assert state["n_stuck"] == len(state["stuck_agents"])
    assert state["mean_hides_worst"] == pytest.approx(
        state["worst_agent_stress"] - state["fleet_mean_stress"]
    )


def test_per_axis_attribution_names_the_outlier(two_agents):
    push_bias(two_agents[1], "explore_exploit", 1.0, 25)
    state = extract_fleet_state(two_agents)
    pa = state["per_axis"]["explore_exploit"]
    assert pa["worst_agent"] == "beta"
    assert pa["worst_agent_id"] == str(two_agents[1].identity.id)
    assert pa["worst_drift"] >= pa["mean_drift"]
    assert pa["spread"] == pytest.approx(pa["max_position"] - pa["min_position"])
    assert pa["hidden_drift"] == pytest.approx(pa["worst_drift"] - pa["mean_drift"])
    assert pa["spread"] > 0.0


def test_hidden_outlier_flag_triggers_on_gap(two_agents):
    push_bias(two_agents[1], "explore_exploit", 1.0, 25)
    state = extract_fleet_state(two_agents)
    gap = state["worst_agent_stress"] - state["fleet_mean_stress"]
    stuck_low_mean = (
        state["worst_agent_stress"] >= FLEET_STUCK_STRESS
        and state["fleet_mean_stress"] < FLEET_STUCK_STRESS
    )
    assert state["hidden_outlier"] == (
        stuck_low_mean or gap >= state["thresholds"]["hidden_gap"]
    )


def test_selected_axes_carry_normalised_slow_weights(two_agents):
    state = extract_fleet_state(two_agents)
    assert state["axes"], "expected the eight tension axes"
    weights = {a: state["per_axis"][a]["slow_weight"] for a in state["axes"]}
    assert sum(weights.values()) == pytest.approx(1.0)
    for axis_id, pa in state["per_axis"].items():
        if pa["selected"]:
            assert pa["slow_weight"] > 0.0
        else:
            assert pa["slow_weight"] == 0.0
    assert set(state["selected_axes"]) == {
        a for a, pa in state["per_axis"].items() if pa["selected"]
    }


def test_fast_oscillating_axis_is_not_selected(two_agents):
    agent = two_agents[0]
    vt = agent.engine._velocity_tracker
    assert vt is not None
    # Alternating position history -> high reversal rate on this axis only.
    vt._position_history["explore_exploit"] = [0.0, 0.6, 0.0, 0.6, 0.0, 0.6, 0.0]
    state = extract_fleet_state(two_agents)
    fast = state["per_axis"]["explore_exploit"]
    assert fast["mean_reversal_rate"] > 0.0
    assert fast["selected"] is False
    assert fast["slow_weight"] == 0.0
    assert "explore_exploit" not in state["selected_axes"]


def test_thresholds_reported(two_agents):
    state = extract_fleet_state(two_agents)
    assert state["thresholds"]["stuck_stress"] == FLEET_STUCK_STRESS
    assert state["thresholds"]["hidden_gap"] > 0.0
    assert "median_reversal_rate" in state["thresholds"]


def test_history_and_settling_echoed(two_agents):
    history = {"mean_stress": [0.1, 0.2], "worst_stress": [0.2, 0.4]}
    settling = {"alpha": {"settled": True, "settled_ticks": 3}}
    state = extract_fleet_state(two_agents, history=history, settling=settling)
    assert state["history"] == history
    assert state["settling"] == settling


def test_default_history_is_empty_lists(two_agents):
    state = extract_fleet_state(two_agents)
    assert state["history"] == {"mean_stress": [], "worst_stress": []}
    assert state["settling"] == {}


# ── Live behaviour: two real LiveAgents ──────────────────────────


def test_live_fleet_reports_biased_member_as_stuck(fleet_two):
    a, b = fleet_two
    state = extract_fleet_state([a.agent, b.agent])
    assert state["n_agents"] == 2
    assert state["agent_ids_unique"] is True
    assert state["worst_agent"] == "fleet-b"
    assert "fleet-b" in state["stuck_agents"]
    assert state["per_axis"]["explore_exploit"]["worst_agent"] == "fleet-b"
    assert state["per_axis"]["explore_exploit"]["spread"] > 0.0


def test_bias_is_local_to_its_member(fleet_two):
    """Observation is not coupling: member b's bias never reaches member a."""
    a, b = fleet_two
    state = extract_fleet_state([a.agent, b.agent])
    # alpha's explore_exploit drift must stay well below beta's
    drifts = {row["name"]: row["axes"]["explore_exploit"]["drift"] for row in state["agents"]}
    assert drifts["fleet-b"] > drifts["fleet-a"]


def test_fleet_history_grows_with_ticks():
    fleet = Fleet(size=2)
    assert fleet.tick_count == 0
    fleet.tick()
    fleet.tick()
    state = fleet.get_state()
    assert state["fleet_tick"] == 2
    assert len(state["history"]["mean_stress"]) == 2
    assert len(state["history"]["worst_stress"]) == 2
    assert state["n_agents"] == 2
    assert set(state["settling"]) == {"fleet-agent-1", "fleet-agent-2"}


def test_fleet_settling_streak_counts():
    fleet = Fleet(size=2)
    for _ in range(5):
        fleet.tick()
    state = fleet.get_state()
    settling = state["settling"]
    assert set(settling) == {"fleet-agent-1", "fleet-agent-2"}
    for name, payload in settling.items():
        if payload["settled"]:
            assert payload["settled_ticks"] >= 1
        else:
            assert payload["settled_ticks"] == 0


def test_fleet_member_names_and_ids():
    fleet = Fleet(size=3)
    assert [m.agent.identity.name for m in fleet.members] == [
        "fleet-agent-1",
        "fleet-agent-2",
        "fleet-agent-3",
    ]
    state = fleet.get_state()
    assert state["agent_ids_unique"] is True
    assert state["coupling_w"] == 0.0


# ── HTTP surface and HTML wiring ─────────────────────────────────


def test_api_fleet_route_registered():
    src = _SERVER_PY.read_text()
    assert '"/api/fleet"' in src
    assert "def _serve_fleet" in src
    assert "def run_fleet_ticker" in src
    assert "--fleet-size" in src
    assert "DashboardHandler.fleet = fleet" in src


def test_dashboard_html_fleet_panel_present():
    html = _DASHBOARD_HTML.read_text()
    for element_id in (
        'id="fleet-panel"',
        'id="fleet-mode"',
        'id="fleet-summary"',
        'id="fleet-warning"',
        'id="fleet-axis-list"',
        'id="fleet-thead"',
        'id="fleet-tbody"',
        'id="fleet-ids-ok"',
        'id="fleet-note"',
    ):
        assert element_id in html, element_id
    assert "function renderFleet" in html
    assert "async function fetchFleet" in html
    assert 'fetch("/api/fleet")' in html
    assert "OBSERVATION ONLY" in html
