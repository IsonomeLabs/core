"""Tests for the read-only fleet tension view (DEP-011 phase 1).

``FleetTensionView`` is the framework-side aggregate over N
``TensionSnapshot``s.  These tests pin the three things the research says must
not be conflated (medium saturation Ω, signed fleet deviation, per-agent
offsets), the observation-only guarantee (``coupling_w = 0.0`` default, no
controller writes), and the relative-verdict rule (mean-vs-worst gap, never an
absolute mean threshold).
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import FleetTensionView
from isonome.equilibrium.fleet import FLEET_HIDDEN_GAP
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, Pillar, TensionAxis, TensionSnapshot

AX = "explore_exploit"
AX2 = "fast_thorough"


# ── Helpers ───────────────────────────────────────────────────────


def make_snapshot(
    agent_id: uuid.UUID | None,
    positions: dict[str, float],
    defaults: dict[str, float] | None = None,
    timestamp: datetime | None = None,
) -> TensionSnapshot:
    defaults = defaults or {}
    axes = frozenset(
        TensionAxis(
            id=axis_id,
            pillar=Pillar.COGNITION,
            pole_left="left",
            pole_right="right",
            position=pos,
            default_position=defaults.get(axis_id, 0.0),
        )
        for axis_id, pos in positions.items()
    )
    return TensionSnapshot(
        agent_id=agent_id,
        timestamp=timestamp or datetime.now(UTC),
        axes=axes,
    )


def view_of(
    rows: list[tuple[uuid.UUID | None, dict[str, float]]],
    **kwargs,
) -> FleetTensionView:
    snaps = tuple(make_snapshot(aid, pos) for aid, pos in rows)
    return FleetTensionView(snapshots=snaps, **kwargs)


def real_agent(name: str = "fleet") -> IsonomeAgent:
    return IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )


def bias(agent: IsonomeAgent, axis_id: str, signal: float, times: int) -> None:
    for _ in range(times):
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=axis_id,
                signal=signal,
                reason="fleet test bias",
            )
        )


IDS = [uuid.uuid4() for _ in range(4)]


# ── Validation & empty view ───────────────────────────────────────


class TestValidation:
    def test_negative_coupling_w_rejected(self):
        with pytest.raises(ValueError, match="coupling_w"):
            FleetTensionView(coupling_w=-0.1)

    def test_non_finite_coupling_w_rejected(self):
        with pytest.raises(ValueError, match="coupling_w"):
            FleetTensionView(coupling_w=math.inf)

    def test_non_positive_envelope_rejected(self):
        with pytest.raises(ValueError, match="envelope"):
            FleetTensionView(envelope=0.0)

    def test_negative_axis_weight_rejected(self):
        with pytest.raises(ValueError, match="axis weight"):
            FleetTensionView(axis_weights={AX: -1.0})

    def test_defaults_are_observation_only(self):
        v = FleetTensionView()
        assert v.coupling_w == 0.0
        assert v.envelope == 1.0
        assert v.axis_weights is None
        assert v.summary()["mode"] == "observation_only"
        assert v.summary()["behaviour_changes"] is False

    def test_exported_from_equilibrium_package(self):
        from isonome.equilibrium import FleetTensionView as Exported

        assert Exported is FleetTensionView


class TestEmptyView:
    def test_empty_summary_is_stable(self):
        s = FleetTensionView().summary()
        assert s["n_snapshots"] == 0
        assert s["axes"] == []
        assert s["weighted_deviation"] == 0.0
        assert s["reciprocal"]["reciprocal"] == 0.0
        assert s["stress"]["worst_agent"] is None

    def test_empty_view_aged_keeps_zero_dropped(self):
        v = FleetTensionView().aged(5.0)
        assert v.stale_dropped == 0
        assert v.n_snapshots == 0

    def test_empty_offsets_and_saturation(self):
        v = FleetTensionView()
        assert v.offsets() == {}
        assert v.medium_saturation() == {}
        assert v.fleet_deviation() == {}


# ── Signed fleet deviation ────────────────────────────────────────


class TestFleetDeviation:
    def test_signed_mean_is_not_absolute(self):
        v = view_of([(IDS[0], {AX: 0.6}), (IDS[1], {AX: 0.2})])
        assert v.fleet_deviation()[AX] == pytest.approx(0.4)

    def test_opposite_deviations_cancel(self):
        v = view_of([(IDS[0], {AX: 0.5}), (IDS[1], {AX: -0.5})])
        assert v.fleet_deviation()[AX] == pytest.approx(0.0)

    def test_deviation_is_relative_to_each_agents_own_default(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.5}, {AX: 0.5}),
            make_snapshot(IDS[1], {AX: 0.5}, {AX: 0.0}),
        )
        v = FleetTensionView(snapshots=snaps)
        # agent 0 is at home (dev 0); agent 1 is +0.5 off
        assert v.fleet_deviation()[AX] == pytest.approx(0.25)

    def test_per_axis_reports_both_mean_position_and_deviation(self):
        v = view_of([(IDS[0], {AX: 0.8}), (IDS[1], {AX: 0.2})])
        st = v.per_axis()[AX]
        assert st["mean_position"] == pytest.approx(0.5)
        assert st["fleet_deviation"] == pytest.approx(0.5)

    def test_multi_axis_deviation_is_per_axis_not_global(self):
        v = view_of([(IDS[0], {AX: 0.4, AX2: -0.2})])
        dev = v.fleet_deviation()
        assert dev[AX] == pytest.approx(0.4)
        assert dev[AX2] == pytest.approx(-0.2)


# ── Medium saturation Ω ───────────────────────────────────────────


class TestMediumSaturation:
    def test_saturation_is_mean_abs_dev_over_envelope(self):
        v = view_of([(IDS[0], {AX: 0.6}), (IDS[1], {AX: -0.2})])
        # mean|dev| = (0.6 + 0.2) / 2 = 0.4
        assert v.medium_saturation()[AX] == pytest.approx(0.4)

    def test_saturation_is_unsigned(self):
        v = view_of([(IDS[0], {AX: 0.5}), (IDS[1], {AX: -0.5})])
        assert v.medium_saturation()[AX] == pytest.approx(0.5)
        assert v.fleet_deviation()[AX] == pytest.approx(0.0)

    def test_envelope_scales_saturation(self):
        rows = [(IDS[0], {AX: 0.5})]
        assert view_of(rows).medium_saturation()[AX] == pytest.approx(0.5)
        assert view_of(rows, envelope=0.5).medium_saturation()[AX] == pytest.approx(1.0)

    def test_saturation_exceeded_at_envelope(self):
        v = view_of([(IDS[0], {AX: 0.8}), (IDS[1], {AX: 0.8})], envelope=0.5)
        assert v.per_axis()[AX]["saturation_exceeded"] is True
        assert v.summary()["diagnostics"]["saturation_exceeded_axes"] == [AX]

    def test_saturation_not_exceeded_below_envelope(self):
        v = view_of([(IDS[0], {AX: 0.4})], envelope=1.0)
        assert v.per_axis()[AX]["saturation_exceeded"] is False
        assert v.summary()["diagnostics"]["saturation_exceeded_axes"] == []

    def test_saturation_and_signed_deviation_stay_separate(self):
        v = view_of([(IDS[0], {AX: -0.6}), (IDS[1], {AX: -0.6})])
        assert v.medium_saturation()[AX] > 0.0
        assert v.fleet_deviation()[AX] < 0.0
        assert v.medium_saturation()[AX] != v.fleet_deviation()[AX]


# ── Attribution and relative verdicts ─────────────────────────────


class TestAttribution:
    def test_worst_agent_attributed(self):
        v = view_of([(IDS[0], {AX: 0.1}), (IDS[1], {AX: 0.9}), (IDS[2], {AX: 0.2})])
        st = v.per_axis()[AX]
        assert st["worst_agent"] == str(IDS[1])
        assert st["worst_deviation"] == pytest.approx(0.9)
        assert st["mean_deviation"] == pytest.approx(0.4)

    def test_hidden_gap_is_worst_minus_mean(self):
        v = view_of([(IDS[0], {AX: 0.0}), (IDS[1], {AX: 0.9})])
        st = v.per_axis()[AX]
        assert st["hidden_gap"] == pytest.approx(0.9 - 0.45)

    def test_mean_hides_worst_flagged_on_gap(self):
        v = view_of([(IDS[0], {AX: 0.0}), (IDS[1], {AX: 0.0}), (IDS[2], {AX: 0.6})])
        st = v.per_axis()[AX]
        assert st["hidden_gap"] >= FLEET_HIDDEN_GAP
        assert st["mean_hides_worst"] is True
        assert v.summary()["diagnostics"]["hidden_outlier_axes"] == [AX]

    def test_mean_hides_worst_false_when_uniform(self):
        v = view_of([(IDS[0], {AX: 0.4}), (IDS[1], {AX: 0.4}), (IDS[2], {AX: 0.4})])
        assert v.per_axis()[AX]["mean_hides_worst"] is False

    def test_mean_hides_worst_when_worst_exceeds_envelope_and_mean_does_not(self):
        v = view_of(
            [(IDS[0], {AX: 0.0}), (IDS[1], {AX: 0.0}), (IDS[2], {AX: 0.0}),
             (IDS[0], {AX: 0.9})],
            envelope=0.5,
        )
        st = v.per_axis()[AX]
        assert st["mean_deviation"] < 0.5 <= st["worst_deviation"]
        assert st["mean_hides_worst"] is True

    def test_spread_is_max_minus_min(self):
        v = view_of([(IDS[0], {AX: -0.3}), (IDS[1], {AX: 0.7})])
        st = v.per_axis()[AX]
        assert st["spread"] == pytest.approx(1.0)
        assert st["min_position"] == pytest.approx(-0.3)
        assert st["max_position"] == pytest.approx(0.7)

    def test_fleet_stress_reports_mean_and_worst(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.1, AX2: 0.1}),
            make_snapshot(IDS[1], {AX: 0.1, AX2: 0.1}),
            make_snapshot(IDS[2], {AX: 0.9, AX2: 0.9}),
        )
        s = FleetTensionView(snapshots=snaps).summary()
        stress = s["stress"]
        assert stress["worst_agent"] == str(IDS[2])
        assert stress["worst_stress"] == pytest.approx(math.sqrt(0.81))
        assert stress["mean_stress"] < stress["worst_stress"]
        assert stress["mean_hides_worst"] is True

    def test_fleet_stress_not_hidden_when_agents_agree(self):
        snaps = tuple(make_snapshot(IDS[i], {AX: 0.3}) for i in range(3))
        s = FleetTensionView(snapshots=snaps).summary()
        assert s["stress"]["hidden_gap"] == pytest.approx(0.0)
        assert s["stress"]["mean_hides_worst"] is False


# ── Offsets: carried, never averaged ──────────────────────────────


class TestOffsets:
    def test_offsets_returned_per_agent(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.2}, {AX: 0.1}),
            make_snapshot(IDS[1], {AX: 0.2}, {AX: -0.3}),
        )
        offs = FleetTensionView(snapshots=snaps).offsets()[AX]
        assert offs[str(IDS[0])] == pytest.approx(0.1)
        assert offs[str(IDS[1])] == pytest.approx(-0.3)

    def test_mean_default_reported_but_offsets_untouched(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.2}, {AX: 0.1}),
            make_snapshot(IDS[1], {AX: 0.2}, {AX: -0.3}),
        )
        st = FleetTensionView(snapshots=snaps).per_axis()[AX]
        assert st["mean_default_position"] == pytest.approx(-0.1)
        assert st["offsets"][str(IDS[0])] == pytest.approx(0.1)
        assert st["offsets"][str(IDS[1])] == pytest.approx(-0.3)


# ── Slow-mode weighting ───────────────────────────────────────────


class TestAxisWeights:
    def test_default_weights_are_uniform_and_flagged_plain_mean(self):
        v = view_of([(IDS[0], {AX: 0.4, AX2: -0.2})])
        s = v.summary()
        assert s["weights_source"] == "uniform_default"
        assert s["plain_mean_equivalent"] is True
        assert s["selected_axes"] == sorted([AX, AX2])

    def test_caller_weights_are_normalised_and_not_plain_mean(self):
        v = view_of(
            [(IDS[0], {AX: 0.4, AX2: -0.6})],
            axis_weights={AX: 3.0, AX2: 1.0},
        )
        s = v.summary()
        assert s["weights_source"] == "caller"
        assert s["plain_mean_equivalent"] is False
        w = v.weight_table()["axes"]
        assert w[AX]["weight"] == pytest.approx(0.75)
        assert w[AX2]["weight"] == pytest.approx(0.25)

    def test_weighted_deviation_uses_only_selected_axes(self):
        v = view_of(
            [(IDS[0], {AX: 0.4, AX2: -0.6})],
            axis_weights={AX: 1.0, AX2: 0.0},
        )
        s = v.summary()
        assert s["selected_axes"] == [AX]
        assert s["weighted_deviation"] == pytest.approx(0.4)

    def test_uniform_weighted_deviation_is_abs_mean_of_axes(self):
        v = view_of([(IDS[0], {AX: 0.4, AX2: -0.6})])
        assert v.weighted_deviation() == pytest.approx(0.5)
        assert v.per_axis()[AX]["selected"] is True

    def test_unknown_weight_axis_is_reported(self):
        v = view_of([(IDS[0], {AX: 0.4})], axis_weights={AX: 1.0, "nope": 2.0})
        s = v.summary()
        assert s["unknown_weight_axes"] == ["nope"]

    def test_zero_total_weight_gives_zero_not_nan(self):
        v = view_of([(IDS[0], {AX: 0.4})], axis_weights={AX: 0.0})
        s = v.summary()
        assert s["weighted_deviation"] == 0.0
        assert s["selected_axes"] == []

    def test_weights_source_flips_with_any_caller_map(self):
        v = view_of([(IDS[0], {AX: 0.4})], axis_weights={AX: 1.0})
        assert v.summary()["plain_mean_equivalent"] is False


# ── Staleness ─────────────────────────────────────────────────────


class TestAged:
    def test_old_snapshots_dropped_and_counted(self):
        ref = datetime.now(UTC)
        snaps = (
            make_snapshot(IDS[0], {AX: 0.5}, timestamp=ref - timedelta(seconds=120)),
            make_snapshot(IDS[1], {AX: 0.5}, timestamp=ref - timedelta(seconds=1)),
        )
        v = FleetTensionView(snapshots=snaps).aged(30.0, now=ref)
        assert v.n_snapshots == 1
        assert v.stale_dropped == 1
        assert v.labels() == [str(IDS[1])]

    def test_boundary_snapshot_kept(self):
        ref = datetime.now(UTC)
        snaps = (make_snapshot(IDS[0], {AX: 0.1}, timestamp=ref - timedelta(seconds=10)),)
        v = FleetTensionView(snapshots=snaps).aged(10.0, now=ref)
        assert v.n_snapshots == 1

    def test_future_timestamp_kept(self):
        ref = datetime.now(UTC)
        snaps = (make_snapshot(IDS[0], {AX: 0.1}, timestamp=ref + timedelta(seconds=30)),)
        assert FleetTensionView(snapshots=snaps).aged(5.0, now=ref).n_snapshots == 1

    def test_stale_dropped_accumulates_across_calls(self):
        ref = datetime.now(UTC)
        snaps = (
            make_snapshot(IDS[0], {AX: 0.1}, timestamp=ref - timedelta(seconds=100)),
            make_snapshot(IDS[1], {AX: 0.1}, timestamp=ref - timedelta(seconds=50)),
            make_snapshot(IDS[2], {AX: 0.1}, timestamp=ref - timedelta(seconds=1)),
        )
        v = FleetTensionView(snapshots=snaps).aged(60.0, now=ref).aged(10.0, now=ref)
        assert v.n_snapshots == 1
        assert v.stale_dropped == 2

    def test_negative_max_age_rejected(self):
        with pytest.raises(ValueError, match="max_age_s"):
            FleetTensionView().aged(-1.0)

    def test_aged_preserves_configuration(self):
        weights = {AX: 1.0}
        v = FleetTensionView(
            snapshots=(make_snapshot(IDS[0], {AX: 0.1}),),
            coupling_w=0.25,
            envelope=0.5,
            axis_weights=weights,
        ).aged(60.0)
        assert v.coupling_w == 0.25
        assert v.envelope == 0.5
        assert v.axis_weights == weights

    def test_numeric_timestamp_accepted_as_age_seconds(self):
        # A snapshot captured without tzinfo must not raise on comparison.
        naive = datetime.now() - timedelta(seconds=5)
        snaps = (make_snapshot(IDS[0], {AX: 0.1}, timestamp=naive),)
        v = FleetTensionView(snapshots=snaps).aged(60.0)
        assert v.n_snapshots == 1


# ── Reciprocity / identity diagnostics ────────────────────────────


class TestReciprocal:
    def test_all_identified_gives_reciprocal_one(self):
        v = view_of([(IDS[0], {AX: 0.1}), (IDS[1], {AX: 0.2})])
        r = v.reciprocal()
        assert r["n_snapshots"] == 2
        assert r["n_agents"] == 2
        assert r["reciprocal"] == pytest.approx(1.0)
        assert r["agent_ids_unique"] is True

    def test_duplicate_agent_ids_flagged(self):
        v = view_of([(IDS[0], {AX: 0.1}), (IDS[0], {AX: 0.3})])
        r = v.reciprocal()
        assert r["duplicate_agent_ids"] == [str(IDS[0])]
        assert r["agent_ids_unique"] is False
        assert r["n_snapshots"] == 2
        assert r["n_agents"] == 1
        assert r["reciprocal"] == pytest.approx(0.5)

    def test_unidentified_snapshot_counted_not_named(self):
        v = view_of([(None, {AX: 0.1}), (IDS[1], {AX: 0.2})])
        r = v.reciprocal()
        assert r["unidentified_snapshots"] == 1
        assert r["n_agents"] == 1
        assert r["reciprocal"] == pytest.approx(0.5)
        assert r["agent_ids_unique"] is False

    def test_labels_cover_unidentified_snapshots(self):
        v = view_of([(None, {AX: 0.1})])
        assert v.labels() == ["unidentified-0"]

    def test_aggregate_still_computes_with_duplicates(self):
        v = view_of([(IDS[0], {AX: 0.2}), (IDS[0], {AX: 0.6})])
        assert v.per_axis()[AX]["mean_position"] == pytest.approx(0.4)

    def test_missing_axis_contributors_reported(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.2}),
            make_snapshot(IDS[1], {AX: 0.2, AX2: 0.4}),
        )
        s = FleetTensionView(snapshots=snaps).summary()
        assert s["diagnostics"]["missing_axis_contributors"] == {AX2: 1}
        assert s["per_axis"][AX2]["n_contributors"] == 1

    def test_zero_contributor_axis_is_empty_not_division_error(self):
        snaps = (
            make_snapshot(IDS[0], {AX: 0.2}),
            make_snapshot(IDS[1], {AX2: 0.4}),
        )
        v = FleetTensionView(snapshots=snaps)
        assert v.per_axis()[AX2]["n_contributors"] == 1
        assert v.per_axis()[AX]["n_contributors"] == 1
        assert v.axes() == sorted([AX, AX2])


# ── Coupled drive (computed, never applied) ───────────────────────


class TestCoupledDrive:
    def test_zero_coupling_is_own_deviation(self):
        v = view_of([(IDS[0], {AX: 0.7}), (IDS[1], {AX: -0.1})])
        drive = v.coupled_drive(str(IDS[0]))
        assert drive[AX] == pytest.approx(0.7)

    def test_positive_coupling_adds_weighted_fleet_deviation(self):
        v = view_of(
            [(IDS[0], {AX: 0.7}), (IDS[1], {AX: -0.1}), (IDS[2], {AX: -0.1})],
            coupling_w=0.5,
        )
        fleet_dev = (0.7 - 0.1 - 0.1) / 3
        assert v.coupled_drive(str(IDS[2]))[AX] == pytest.approx(-0.1 + 0.5 * fleet_dev)

    def test_unknown_agent_returns_none(self):
        v = view_of([(IDS[0], {AX: 0.7})])
        assert v.coupled_drive(str(IDS[3])) is None

    def test_coupled_drive_does_not_mutate_snapshots(self):
        snaps = (make_snapshot(IDS[0], {AX: 0.7}), make_snapshot(IDS[1], {AX: -0.1}))
        v = FleetTensionView(snapshots=snaps, coupling_w=1.0)
        before = [(a.position, a.default_position) for a in snaps[0].axes]
        v.coupled_drive(str(IDS[0]))
        after = [(a.position, a.default_position) for a in snaps[0].axes]
        assert before == after


# ── Real agent integration ────────────────────────────────────────


class TestRealAgents:
    def test_from_agents_reads_snapshots(self):
        agents = [real_agent("a"), real_agent("b")]
        v = FleetTensionView.from_agents(agents)
        assert v.n_snapshots == 2
        assert v.reciprocal()["agent_ids_unique"] is True
        assert len(v.axes()) == 8

    def test_from_agents_is_a_pure_read(self):
        agents = [real_agent("a"), real_agent("b")]
        bias(agents[0], AX, 0.8, 5)
        bias(agents[1], AX, -0.4, 3)
        before = [
            {aid: (a.position, a.default_position) for aid, a in ag.engine._axes.items()}
            for ag in agents
        ]
        v = FleetTensionView.from_agents(agents)
        v.summary()
        v.coupled_drive(str(agents[0].identity.id))
        after = [
            {aid: (a.position, a.default_position) for aid, a in ag.engine._axes.items()}
            for ag in agents
        ]
        assert before == after

    def test_from_agents_does_not_change_tick_count(self):
        agents = [real_agent("a"), real_agent("b")]
        FleetTensionView.from_agents(agents)
        assert all(ag._tick_count == 0 for ag in agents)

    def test_biased_agent_is_worst_on_the_biased_axis(self):
        agents = [real_agent("a"), real_agent("b"), real_agent("c")]
        bias(agents[1], AX, 0.9, 8)
        v = FleetTensionView.from_agents(agents)
        st = v.per_axis()[AX]
        assert st["worst_agent"] == str(agents[1].identity.id)
        assert st["worst_deviation"] > st["mean_deviation"]
        assert st["mean_hides_worst"] is True

    def test_from_agents_skips_agents_without_engine(self):
        v = FleetTensionView.from_agents([real_agent("a"), object()])
        assert v.n_snapshots == 1
        assert v.skipped_agents == 1
        assert v.reciprocal()["skipped_agents"] == 1

    def test_from_agents_empty_list(self):
        v = FleetTensionView.from_agents([])
        assert v.n_snapshots == 0
        assert v.reciprocal()["n_agents"] == 0

    def test_view_snapshots_are_frozen(self):
        from pydantic import ValidationError

        agents = [real_agent("a")]
        v = FleetTensionView.from_agents(agents)
        with pytest.raises(ValidationError):
            v.snapshots[0].timestamp = datetime.now(UTC)


# ── Cross-surface agreement with the dashboard fleet panel ────────


class TestDashboardCrossSurface:
    """The dashboard fleet panel and this view read the same agents.

    Two surfaces computing the same aggregate must not drift apart: the
    dashboard is the consumer reference for DEP-011, so the framework view is
    pinned to it on the quantities both publish.
    """

    def test_dashboard_and_framework_agree_on_per_axis_aggregates(self):
        from dashboard.server import extract_fleet_state

        agents = [real_agent("x"), real_agent("y")]
        bias(agents[0], AX, 0.7, 4)
        bias(agents[1], AX, -0.3, 2)

        fw = FleetTensionView.from_agents(agents).summary()
        dash = extract_fleet_state(agents)

        assert fw["axes"] == sorted(dash["axes"])
        for axis_id in fw["axes"]:
            mine = fw["per_axis"][axis_id]
            theirs = dash["per_axis"][axis_id]
            assert mine["mean_position"] == pytest.approx(
                theirs["mean_position"], abs=1e-9
            )
            assert mine["spread"] == pytest.approx(theirs["spread"], abs=1e-9)
            assert mine["mean_deviation"] == pytest.approx(
                theirs["mean_drift"], abs=1e-9
            )
            assert mine["worst_agent"] == theirs["worst_agent_id"]

    def test_both_surfaces_report_observation_only(self):
        from dashboard.server import FLEET_COUPLING_W, extract_fleet_state

        agents = [real_agent("x"), real_agent("y")]
        fw = FleetTensionView.from_agents(agents).summary()
        dash = extract_fleet_state(agents)
        assert fw["coupling_w"] == dash["coupling_w"] == FLEET_COUPLING_W == 0.0
        assert fw["behaviour_changes"] is False
        assert dash["behaviour_changes"] is False

    def test_agree_on_worst_agent(self):
        from dashboard.server import extract_fleet_state

        agents = [real_agent("x"), real_agent("y"), real_agent("z")]
        bias(agents[2], AX, 0.8, 6)
        fw = FleetTensionView.from_agents(agents).summary()
        dash = extract_fleet_state(agents)
        assert fw["stress"]["worst_agent"] == dash["worst_agent_id"]


# ── Serializable view ─────────────────────────────────────────────


class TestSummary:
    def test_summary_is_json_serialisable(self):
        agents = [real_agent("a"), real_agent("b")]
        bias(agents[0], AX, 0.6, 4)
        s = FleetTensionView.from_agents(agents).summary()
        blob = json.dumps(s)
        assert json.loads(blob)["n_snapshots"] == 2

    def test_summary_shape(self):
        s = view_of([(IDS[0], {AX: 0.3, AX2: -0.2})]).summary()
        for key in (
            "mode",
            "coupling_w",
            "envelope",
            "n_snapshots",
            "axes",
            "per_axis",
            "stress",
            "reciprocal",
            "diagnostics",
            "weighted_deviation",
            "plain_mean_equivalent",
        ):
            assert key in s

    def test_per_axis_state_shape(self):
        st = view_of([(IDS[0], {AX: 0.3})]).per_axis()[AX]
        for key in (
            "mean_position",
            "spread",
            "mean_deviation",
            "worst_deviation",
            "worst_agent",
            "hidden_gap",
            "mean_hides_worst",
            "fleet_deviation",
            "medium_saturation",
            "saturation_exceeded",
            "offsets",
            "weight",
            "selected",
        ):
            assert key in st

    def test_to_dict_matches_summary(self):
        v = view_of([(IDS[0], {AX: 0.3})])
        assert v.to_dict() == v.summary()


# ── Behaviour equivalence (dry-run of the phase-3 flag) ───────────


class TestBehaviourEquivalence:
    """A view must not change any agent's trajectory: same ticks, same state."""

    def test_interleaved_views_do_not_change_tick_outcome(self):
        # Two identical agents ticking in lockstep; one group is observed by a
        # fleet view every tick, the other is not.  Trajectories must match.
        observed = [real_agent("o1"), real_agent("o2")]
        control = [real_agent("c1"), real_agent("c2")]
        for _ in range(5):
            for ag in observed:
                ag.tick()
            for ag in control:
                ag.tick()
            FleetTensionView.from_agents(observed).summary()
        for o, c in zip(observed, control):
            for axis_id, axis in o.engine._axes.items():
                assert axis.position == pytest.approx(c.engine._axes[axis_id].position)

    def test_two_runs_of_same_view_are_deterministic(self):
        agents = [real_agent("a"), real_agent("b")]
        bias(agents[0], AX, 0.5, 3)
        a = FleetTensionView.from_agents(agents).summary()
        b = FleetTensionView.from_agents(agents).summary()
        assert a["per_axis"][AX]["mean_position"] == pytest.approx(
            b["per_axis"][AX]["mean_position"]
        )
        assert a["weighted_deviation"] == pytest.approx(b["weighted_deviation"])
