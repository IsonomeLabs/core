"""Tests for the framework-side slow-mode axis selection (DEP-013, iter-047).

``slow_mode_weights`` owns the rule the dashboard fleet panel used to
re-implement: mean reversal rate per axis over the contributing agents, a
median split, and ``1/(1+rate)`` normalised over the slow half.  These tests
pin the rule (including the upper-median defect it corrects), the honest flags
(``uniform_weights`` / ``clean_split``), and the view integration
(``FleetTensionView.from_agents(derive_weights=True)``).
"""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import FleetTensionView, SlowModeSelection, slow_mode_weights
from isonome.equilibrium.slow_mode import slow_mode_weights as slow_mode_weights_fn
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, Pillar, TensionSnapshot

# ── Stubs: exact rates without running a wheel ────────────────────


class _Axis:
    def __init__(self, axis_id: str) -> None:
        self.id = axis_id


class _Tracker:
    def __init__(self, rates: dict[str, float]) -> None:
        self._rates = rates

    def get_reversal_rate(self, axis_id: str) -> float:
        return self._rates.get(axis_id, 0.0)


class _Engine:
    def __init__(self, rates: dict[str, float] | None, axes: list[str]) -> None:
        self.axes = tuple(_Axis(a) for a in axes)
        self.velocity_tracker = _Tracker(rates) if rates is not None else None

    def snapshot(self, *args, **kwargs):  # only ``hasattr`` is checked
        raise AssertionError("slow_mode_weights must not take a snapshot")


class _Agent:
    """Minimal stand-in: exposes only ``engine`` (what the helper reads)."""

    def __init__(self, rates: dict[str, float] | None, axes: list[str]) -> None:
        self.engine = _Engine(rates, axes)

    def snapshot(
        self, agent_id=None, trigger=None
    ) -> TensionSnapshot:  # pragma: no cover
        raise AssertionError("slow_mode_weights must not take a snapshot")


AXES8 = [
    "autonomy_safety",
    "consolidate_prune",
    "divergent_convergent",
    "explore_exploit",
    "sequential_parallel",
    "shallow_deep",
    "specific_general",
    "verify_execute",
]


def real_agent(name: str = "slow") -> IsonomeAgent:
    """A real agent with a velocity tracker bound (as the dashboard does)."""
    from isonome.equilibrium.velocity import TensionVelocityTracker

    agent = IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    agent.engine.velocity_tracker = TensionVelocityTracker()
    return agent


# ── The rule itself ───────────────────────────────────────────────


class TestRule:
    def test_even_count_clean_split_selects_exactly_half(self):
        rates = {
            "a1": 0.0,
            "a2": 0.1,
            "a3": 0.2,
            "a4": 0.3,
            "a5": 0.4,
            "a6": 0.5,
            "a7": 0.6,
            "a8": 0.7,
        }
        sel = slow_mode_weights([_Agent(rates, list(rates))])
        assert sel.median_rate == pytest.approx(0.35)
        assert sel.selected == ("a1", "a2", "a3", "a4")
        assert sel.n_selected == 4
        assert sel.clean_split is True
        assert sel.ties_at_boundary == 1
        assert sel.boundary_rate == pytest.approx(0.3)
        assert sel.fast_axes == ("a5", "a6", "a7", "a8")

    def test_odd_count_selects_the_majority_half(self):
        rates = {"a1": 0.0, "a2": 0.1, "a3": 0.2, "a4": 0.3, "a5": 0.4}
        sel = slow_mode_weights([_Agent(rates, ["a1", "a2", "a3", "a4", "a5"])])
        assert sel.median_rate == pytest.approx(0.2)
        assert sel.selected == ("a1", "a2", "a3")
        assert sel.n_selected == 3
        assert sel.clean_split is True
        assert sel.uniform_weights is False

    def test_weights_are_inverse_rate_normalised_over_selected(self):
        rates = {"a1": 0.0, "a2": 0.0, "a3": 1.0, "a4": 1.0}
        sel = slow_mode_weights([_Agent(rates, ["a1", "a2", "a3", "a4"])])
        # 1.0/1.0 + 1.0/1.0 = 2.0 -> each slow axis 0.5, fast axes 0.0
        assert sel.selected == ("a1", "a2")
        assert sel.weights["a1"] == pytest.approx(0.5)
        assert sel.weights["a2"] == pytest.approx(0.5)
        assert sel.weights["a3"] == 0.0
        assert sel.weights["a4"] == 0.0
        assert sum(sel.weights.values()) == pytest.approx(1.0)

    def test_clean_four_four_split_selects_the_four_slow_axes(self):
        """The defect the old upper-median cut had: 4x0.0 + 4x1.0 -> all 8."""
        rates = {
            "s1": 0.0,
            "s2": 0.0,
            "s3": 0.0,
            "s4": 0.0,
            "f1": 1.0,
            "f2": 1.0,
            "f3": 1.0,
            "f4": 1.0,
        }
        sel = slow_mode_weights([_Agent(rates, list(rates))])
        assert sel.median_rate == pytest.approx(0.5)
        assert sel.selected == ("s1", "s2", "s3", "s4")
        assert sel.n_selected == 4
        assert sel.uniform_weights is False
        # The boundary has a four-way tie; clean_split is about the *cut*, and
        # the tied boundary is entirely inside the selected half here, so the
        # selected count is still half.
        assert sel.ties_at_boundary == 4

    def test_tie_across_the_middle_widens_the_selection(self):
        rates = {
            "a1": 0.0,
            "a2": 0.1,
            "a3": 0.2,
            "a4": 0.3,
            "a5": 0.3,
            "a6": 0.4,
            "a7": 0.5,
            "a8": 0.6,
        }
        sel = slow_mode_weights([_Agent(rates, list(rates))])
        # middle two are both 0.3 -> median 0.3 -> both 0.3 axes are selected
        assert sel.median_rate == pytest.approx(0.3)
        assert sel.selected == ("a1", "a2", "a3", "a4", "a5")
        assert sel.n_selected == 5
        assert sel.ties_at_boundary == 2
        assert sel.clean_split is False

    def test_all_rates_zero_is_uniform_and_flagged(self):
        sel = slow_mode_weights([_Agent({a: 0.0 for a in AXES8}, AXES8)])
        assert sel.n_selected == 8
        assert sel.uniform_weights is True
        assert sel.clean_split is False
        assert sel.ties_at_boundary == 8
        assert sel.weights["autonomy_safety"] == pytest.approx(1.0 / 8)
        assert sel.rate_spread == 0.0

    def test_single_axis_is_uniform_not_a_subset(self):
        sel = slow_mode_weights([_Agent({"a1": 0.5}, ["a1"])])
        assert sel.selected == ("a1",)
        assert sel.weights["a1"] == pytest.approx(1.0)
        assert sel.uniform_weights is True

    def test_no_agents_is_empty_not_an_error(self):
        sel = slow_mode_weights([])
        assert sel.n_agents == 0
        assert sel.rates == {}
        assert sel.selected == ()
        assert sel.weights == {}
        assert sel.median_rate == 0.0
        assert sel.uniform_weights is False
        assert sel.clean_split is False


class TestAgentAggregation:
    def test_rate_is_the_mean_over_contributing_agents(self):
        agents = [
            _Agent({"a1": 0.2, "a2": 0.4}, ["a1", "a2"]),
            _Agent({"a1": 0.6, "a2": 0.4}, ["a1", "a2"]),
        ]
        sel = slow_mode_weights(agents)
        assert sel.rates["a1"] == pytest.approx(0.4)
        assert sel.rates["a2"] == pytest.approx(0.4)
        assert sel.counts == {"a1": 2, "a2": 2}
        assert sel.n_agents == 2

    def test_agent_without_engine_is_skipped_and_counted(self):
        class NoEngine:
            pass

        agents = [NoEngine(), _Agent({"a1": 0.1, "a2": 0.9}, ["a1", "a2"])]
        sel = slow_mode_weights(agents)
        assert sel.n_agents == 1
        assert sel.skipped_agents == 1
        assert sel.selected == ("a1",)
        assert sel.counts["a1"] == 1

    def test_agent_without_tracker_contributes_zero(self):
        agents = [
            _Agent(None, ["a1", "a2"]),
            _Agent({"a1": 0.8, "a2": 0.2}, ["a1", "a2"]),
        ]
        sel = slow_mode_weights(agents)
        assert sel.rates["a1"] == pytest.approx(0.4)
        assert sel.rates["a2"] == pytest.approx(0.1)
        assert sel.n_agents == 2

    def test_missing_axis_is_averaged_over_the_agents_that_have_it(self):
        agents = [
            _Agent({"a1": 0.2}, ["a1"]),
            _Agent({"a1": 0.4, "a2": 0.0}, ["a1", "a2"]),
        ]
        sel = slow_mode_weights(agents)
        assert sel.rates["a1"] == pytest.approx(0.3)
        assert sel.rates["a2"] == pytest.approx(0.0)
        assert sel.counts["a2"] == 1

    def test_axis_ids_restricts_and_never_introduces_an_axis(self):
        agents = [_Agent({"a1": 0.1, "a2": 0.9}, ["a1", "a2"])]
        sel = slow_mode_weights(agents, axis_ids=["a2", "nope"])
        assert sel.axis_ids == ("a2",)
        assert sel.selected == ("a2",)
        assert "nope" not in sel.rates


class TestRealAgents:
    def test_oscillating_axis_is_excluded_and_drift_is_selected(self):
        agent = real_agent()
        tracker = agent.engine.velocity_tracker
        assert tracker is not None
        tracker._position_history["explore_exploit"] = [
            0.0,
            0.6,
            0.0,
            0.6,
            0.0,
            0.6,
            0.0,
        ]
        sel = slow_mode_weights([agent])
        assert sel.rates["explore_exploit"] > 0.0
        assert sel.rates["shallow_deep"] == 0.0
        assert "explore_exploit" not in sel.selected
        assert "shallow_deep" in sel.selected
        assert sel.weights["explore_exploit"] == 0.0

    def test_public_tracker_binding_registers_missing_axes_only(self):
        from isonome.equilibrium.velocity import TensionVelocityTracker

        agent = real_agent("bind")
        assert agent.engine.velocity_tracker is not None  # set by real_agent
        tracker = TensionVelocityTracker()
        one = agent.engine.axes[0].id
        tracker.register_axis(one)
        tracker._position_history[one].extend([0.0, 0.4, 0.0, 0.4, 0.0])
        kept = list(tracker._position_history[one])

        agent.engine.velocity_tracker = tracker
        # Pre-existing axis history survives (register_axis would reset it)...
        assert list(tracker._position_history[one]) == kept
        # ...and every other axis was registered.
        assert set(tracker.all_velocities()) == {a.id for a in agent.engine.axes}

    def test_tracker_can_be_unbound(self):
        agent = real_agent("unbind")
        agent.engine.velocity_tracker = None
        assert agent.engine.velocity_tracker is None
        sel = slow_mode_weights([agent])
        # no tracker -> rate 0.0 -> uniform, honest plain mean
        assert sel.uniform_weights is True

    def test_feedback_run_produces_a_valid_selection(self):
        agents = [real_agent("a"), real_agent("b")]
        for _ in range(30):
            for agent in agents:
                for axis in agent.engine.axes:
                    agent.engine.apply_feedback(
                        Feedback(
                            source=axis.pillar,
                            tension_axis_id=axis.id,
                            signal=0.4,
                            confidence=0.9,
                            reason="slow-mode test",
                        )
                    )
        sel = slow_mode_weights(agents)
        assert sel.n_axes == 8
        assert set(sel.selected) <= set(sel.rates)
        assert sum(sel.weights.values()) == pytest.approx(1.0)
        assert all(sel.weights[a] > 0.0 for a in sel.selected)
        assert all(sel.weights[a] == 0.0 for a in sel.fast_axes)


# ── View integration ──────────────────────────────────────────────


class TestViewIntegration:
    def test_from_agents_derive_weights_uses_the_selection(self):
        agents = [real_agent("a")]
        tracker = agents[0].engine.velocity_tracker
        assert tracker is not None
        tracker._position_history["explore_exploit"] = [
            0.0,
            0.6,
            0.0,
            0.6,
            0.0,
            0.6,
            0.0,
        ]
        selection = slow_mode_weights(agents)
        view = FleetTensionView.from_agents(agents, derive_weights=True)
        assert view.slow_mode is selection or (
            view.slow_mode is not None and view.slow_mode.selected == selection.selected
        )
        assert view.axis_weights is not None
        for axis_id, weight in selection.weights.items():
            assert view.axis_weights[axis_id] == pytest.approx(weight)
        s = view.summary()
        assert s["weights_source"] == "derived_slow_mode"
        assert s["slow_mode"]["n_selected"] == selection.n_selected
        assert s["plain_mean_equivalent"] is False

    def test_derive_weights_and_axis_weights_are_mutually_exclusive(self):
        agents = [real_agent("a")]
        with pytest.raises(ValueError, match="either axis_weights or derive_weights"):
            FleetTensionView.from_agents(
                agents, axis_weights={"explore_exploit": 1.0}, derive_weights=True
            )

    def test_default_still_uniform_and_plain_mean(self):
        s = FleetTensionView.from_agents([real_agent("a")]).summary()
        assert s["weights_source"] == "uniform_default"
        assert s["plain_mean_equivalent"] is True
        assert s["slow_mode"] is None

    def test_fresh_fleet_derived_weights_are_reported_as_plain_mean(self):
        view = FleetTensionView.from_agents([real_agent("a")], derive_weights=True)
        s = view.summary()
        assert s["weights_source"] == "derived_slow_mode"
        assert s["slow_mode"]["uniform_weights"] is True
        assert s["plain_mean_equivalent"] is True

    def test_caller_map_is_still_caller_not_plain_mean(self):
        view = FleetTensionView.from_agents(
            [real_agent("a")], axis_weights={"explore_exploit": 1.0}
        )
        s = view.summary()
        assert s["weights_source"] == "caller"
        assert s["plain_mean_equivalent"] is False

    def test_aged_keeps_the_selection_and_source(self):
        agents = [real_agent("a")]
        view = FleetTensionView.from_agents(agents, derive_weights=True)
        old = view.aged(0.0, now=datetime.now(UTC) + timedelta(seconds=5))
        assert old.weights_source == "derived_slow_mode"
        assert old.slow_mode is view.slow_mode
        assert old.summary()["slow_mode"] is not None

    def test_weighted_deviation_matches_the_derived_weights(self):
        agent = real_agent("a")
        for _ in range(12):
            agent.engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id="explore_exploit",
                    signal=0.5,
                    confidence=0.9,
                    reason="drift",
                )
            )
        view = FleetTensionView.from_agents([agent], derive_weights=True)
        table = view.weight_table()["axes"]
        per_axis = view.fleet_deviation()
        total = sum(table[a]["weight"] for a in per_axis)
        expected = (
            sum(table[a]["weight"] * abs(per_axis[a]) for a in per_axis) / total
            if total
            else 0.0
        )
        assert view.weighted_deviation() == pytest.approx(expected)

    def test_summary_is_json_serialisable_with_slow_mode(self):
        view = FleetTensionView.from_agents([real_agent("a")], derive_weights=True)
        blob = json.dumps(view.summary())
        assert json.loads(blob)["slow_mode"]["rule"] == "median_reversal_rate_split"


class TestSelectionSurface:
    def test_summary_shape_and_json(self):
        sel = slow_mode_weights([_Agent({a: 0.0 for a in AXES8}, AXES8)])
        blob = json.dumps(sel.summary())
        parsed = json.loads(blob)
        for key in (
            "rule",
            "n_agents",
            "skipped_agents",
            "n_axes",
            "n_selected",
            "median_rate",
            "boundary_rate",
            "ties_at_boundary",
            "clean_split",
            "rate_spread",
            "uniform_weights",
            "selected",
            "fast_axes",
            "rates",
            "counts",
            "weights",
        ):
            assert key in parsed

    def test_as_weights_is_a_plain_dict_copy(self):
        sel = slow_mode_weights([_Agent({"a1": 0.1, "a2": 0.9}, ["a1", "a2"])])
        weights = sel.as_weights()
        assert isinstance(weights, dict)
        weights["a1"] = 99.0
        assert sel.weights["a1"] != 99.0

    def test_frozen_selection_rejects_mutation(self):
        sel = slow_mode_weights([])
        with pytest.raises(FrozenInstanceError):
            sel.median_rate = 1.0  # type: ignore[misc]

    def test_helper_is_exported_from_the_package(self):
        from isonome.equilibrium import slow_mode_weights as exported

        assert exported is slow_mode_weights_fn
        assert SlowModeSelection is not None

    def test_rate_spread_and_boundary_on_a_flat_then_split_fleet(self):
        sel = slow_mode_weights(
            [_Agent({"a1": 0.1, "a2": 0.5, "a3": 0.9}, ["a1", "a2", "a3"])]
        )
        assert sel.rate_spread == pytest.approx(0.8)
        assert sel.boundary_rate == pytest.approx(0.5)
        assert math.isclose(sel.median_rate, 0.5)
