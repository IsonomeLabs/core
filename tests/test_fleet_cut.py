"""DEP-026: the fleet aggregate's logical-time cut.

``TensionSnapshot.tick`` is the *agent* tick counter at capture time (never
the engine's event ordinal, DEP-025).  ``FleetTensionView.cut()`` labels a
reading: which ticks the members were read at, the skew between them, and
whether the aggregate is ``mixed`` (mixes ticks) or incomplete (a member with
no tick).  Nothing in the aggregate arithmetic reads the tick — these tests pin
that the numbers do not move when it is present.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from isonome.agent import IsonomeAgent
from isonome.base import BasePillar
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EquilibriumEngine, FleetTensionView
from isonome.equilibrium.descriptor import AgentDescriptor, DescriptorSnapshot
from isonome.equilibrium.fleet import _agent_tick, _snapshot_tick
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, Pillar, TensionAxis, TensionSnapshot

AX = "explore_exploit"
AX2 = "fast_thorough"


# ── helpers ───────────────────────────────────────────────────────


def real_agent(name: str = "cut") -> IsonomeAgent:
    return IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )


def tick_agent(agent: IsonomeAgent, ticks: int, signal: float = 0.3) -> None:
    """Apply one feedback per tick, then tick the agent."""
    for _ in range(ticks):
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=AX,
                signal=signal,
                confidence=0.8,
                reason="cut test",
            )
        )
        agent.tick()


def snapshot(
    agent_id: uuid.UUID | None,
    position: float = 0.1,
    *,
    tick: int | None = None,
    when: datetime | None = None,
) -> TensionSnapshot:
    axes = frozenset(
        {
            TensionAxis(
                id=AX,
                pillar=Pillar.COGNITION,
                pole_left="left",
                pole_right="right",
                position=position,
                default_position=0.0,
            )
        }
    )
    return TensionSnapshot(
        agent_id=agent_id,
        axes=axes,
        tick=tick,
        timestamp=when or datetime.now(UTC),
    )


# ── the snapshot field ────────────────────────────────────────────


class TestSnapshotTick:
    def test_default_is_none(self):
        snap = snapshot(None)
        assert snap.tick is None

    def test_field_is_additive_and_legacy_payloads_restore(self):
        legacy = {
            "axes": [],
            "agent_id": None,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        restored = TensionSnapshot.model_validate(legacy)
        assert restored.tick is None
        assert "tick" in TensionSnapshot.model_fields

    def test_negative_tick_is_rejected(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            snapshot(None, tick=-1)

    def test_zero_is_a_legal_tick(self):
        assert snapshot(None, tick=0).tick == 0

    def test_snapshot_is_still_frozen(self):
        from pydantic import ValidationError

        snap = snapshot(None, tick=3)
        with pytest.raises(ValidationError):
            snap.tick = 4

    def test_engine_snapshot_accepts_a_tick(self):
        engine = EquilibriumEngine()
        assert engine.snapshot().tick is None
        assert engine.snapshot(tick=7).tick == 7

    def test_engine_does_not_substitute_its_event_ordinal(self):
        """With a log attached ``_tick`` counts events; tick stays unset."""
        engine = EquilibriumEngine(enable_event_log=True)
        for _ in range(5):
            engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=AX,
                    signal=0.4,
                    reason="ordinal must not leak into tick",
                )
            )
        assert engine._tick == 5
        assert engine.snapshot().tick is None


# ── the agent stamps its own tick ─────────────────────────────────


class TestAgentStampsTick:
    def test_birth_snapshot_is_tick_zero(self):
        agent = real_agent()
        assert agent.tick_count == 0
        assert agent.state.tensions is not None
        assert agent.state.tensions.tick == 0

    def test_tick_returns_a_snapshot_labelled_with_its_tick(self):
        agent = real_agent()
        for n in range(1, 5):
            snap = agent.tick()
            assert snap.tick == n
            assert agent.tick_count == n
            assert agent.state.tensions.tick == n

    def test_tick_label_is_the_agent_counter_not_the_event_ordinal(self):
        """10 ticks on a log-enabled agent: tick 10, ordinal > 10."""
        agent = IsonomeAgent(
            name="logged",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
            enable_event_log=True,
        )
        tick_agent(agent, 10)
        last = agent.state.tensions
        assert last.tick == agent.tick_count == 10
        assert agent.engine._tick != 10  # the ordinal is events, not steps
        # hand-applied feedback is recorded before the tick that counts it,
        # so those events are attributed 0..9 (DEP-025 discovery) — never to
        # the ordinal.
        assert {e.agent_tick for e in agent.engine.event_log.events()} == set(range(10))

    def test_tick_driven_feedback_still_lands_on_the_tick_it_belongs_to(self):
        """A pillar drained inside tick(): events and the snapshot share the tick."""

        class Nudge(BasePillar):
            def __init__(self) -> None:
                super().__init__(name="nudge")

            @property
            def pillar(self) -> Pillar:
                return Pillar.PRAXIS

            def _on_initialize(self, state) -> None:
                pass

            def _on_signal(self, signal) -> None:
                pass

            def _on_shutdown(self) -> None:
                pass

            def drain_feedback(self) -> list[Feedback]:
                return [
                    Feedback(
                        source=Pillar.PRAXIS,
                        tension_axis_id=AX,
                        signal=0.2,
                        confidence=0.6,
                        reason="nudge",
                    )
                ]

        agent = IsonomeAgent(name="driven", cognition=CognitionPillar(), praxis=Nudge())
        for n in range(1, 4):
            snap = agent.tick()
            assert snap.tick == n == agent.tick_count
            assert agent.state.tensions.tick == n


# ── the cut descriptor ────────────────────────────────────────────


class TestCutOnAgents:
    def test_uneven_fleet_reports_skew_and_mixed(self):
        """The exit question: 12/10/4 → min 4, max 12, skew 8, mixed True."""
        agents = [real_agent(f"a{i}") for i in range(3)]
        for agent, n in zip(agents, (12, 10, 4)):
            tick_agent(agent, n)

        view = FleetTensionView.from_agents(agents)
        cut = view.cut()
        assert cut["min_tick"] == 4
        assert cut["max_tick"] == 12
        assert cut["skew"] == 8
        assert cut["mixed"] is True
        assert cut["complete"] is True
        assert cut["unit"] == "agent_tick"
        assert cut["missing_tick"] == []

    def test_even_fleet_is_not_mixed(self):
        agents = [real_agent(f"e{i}") for i in range(3)]
        for agent in agents:
            tick_agent(agent, 6)
        cut = FleetTensionView.from_agents(agents).cut()
        assert (cut["min_tick"], cut["max_tick"], cut["skew"]) == (6, 6, 0)
        assert cut["mixed"] is False
        assert cut["complete"] is True

    def test_members_carry_the_agent_tick(self):
        agents = [real_agent(f"m{i}") for i in range(2)]
        tick_agent(agents[0], 3)
        view = FleetTensionView.from_agents(agents)
        labels = view.labels()
        cut = view.cut()
        assert cut["members"] == {labels[0]: 3, labels[1]: 0}
        assert [s.tick for s in view.snapshots] == [3, 0]

    def test_cut_agrees_with_the_descriptor_path(self):
        agents = [real_agent(f"d{i}") for i in range(3)]
        for agent, n in zip(agents, (12, 10, 4)):
            tick_agent(agent, n)
        descriptors = [AgentDescriptor.from_agent(a) for a in agents]
        from_agents = FleetTensionView.from_agents(agents).cut()
        from_descriptors = FleetTensionView.from_descriptors(descriptors).cut()
        assert from_descriptors == from_agents
        assert from_descriptors["skew"] == 8

    def test_descriptor_snapshot_carries_the_descriptor_tick(self):
        agent = real_agent()
        tick_agent(agent, 5)
        descriptor = AgentDescriptor.from_agent(agent)
        assert descriptor.to_snapshot().tick == descriptor.tick == 5
        assert DescriptorSnapshot(
            timestamp=descriptor.timestamp, axes=(), agent_id=None
        ).tick is None

    def test_cut_is_on_the_summary(self):
        agents = [real_agent(f"s{i}") for i in range(2)]
        tick_agent(agents[0], 2)
        view = FleetTensionView.from_agents(agents)
        summary = view.summary()
        assert summary["cut"] == view.cut()
        assert json.loads(json.dumps(summary))["cut"]["skew"] == 2

    def test_from_agents_does_not_modify_the_agents(self):
        agents = [real_agent(f"r{i}") for i in range(2)]
        tick_agent(agents[0], 4)
        before = [(a.tick_count, a.engine._tick) for a in agents]
        FleetTensionView.from_agents(agents).summary()
        assert [(a.tick_count, a.engine._tick) for a in agents] == before

    def test_agents_without_a_usable_tick_count_are_unknown(self):
        class FakeEngine:
            def snapshot(self, agent_id=None, trigger=None):
                return snapshot(None)

        class FakeAgent:
            engine = FakeEngine()
            tick_count = True  # bool is not a tick

        view = FleetTensionView.from_agents([FakeAgent()])
        cut = view.cut()
        assert cut["members"] == {"unidentified-0": None}
        assert cut["complete"] is False
        assert cut["mixed"] is False
        assert cut["skew"] is None


# ── cut on hand-built snapshots ───────────────────────────────────


class TestCutOnSnapshots:
    def test_mixed_members_report_skew(self):
        view = FleetTensionView(
            snapshots=(
                snapshot(uuid.uuid4(), tick=10),
                snapshot(uuid.uuid4(), tick=2),
            )
        )
        cut = view.cut()
        assert (cut["min_tick"], cut["max_tick"], cut["skew"]) == (2, 10, 8)
        assert cut["mixed"] is True
        assert cut["complete"] is True

    def test_unknown_member_makes_the_cut_incomplete_not_zero(self):
        known, unknown = uuid.uuid4(), uuid.uuid4()
        view = FleetTensionView(
            snapshots=(snapshot(known, tick=7), snapshot(unknown, tick=None))
        )
        cut = view.cut()
        assert cut["complete"] is False
        assert cut["missing_tick"] == [str(unknown)]
        assert cut["members"] == {str(known): 7, str(unknown): None}
        assert (cut["min_tick"], cut["max_tick"], cut["skew"]) == (7, 7, 0)
        assert cut["mixed"] is False

    def test_no_known_ticks_means_no_cut(self):
        view = FleetTensionView(snapshots=(snapshot(None), snapshot(None)))
        cut = view.cut()
        assert cut["min_tick"] is None
        assert cut["max_tick"] is None
        assert cut["skew"] is None
        assert cut["mixed"] is False
        assert cut["complete"] is False

    def test_empty_view_has_no_cut(self):
        cut = FleetTensionView().cut()
        assert cut["skew"] is None
        assert cut["mixed"] is False
        assert cut["complete"] is False
        assert cut["members"] == {}

    def test_aged_view_recomputes_the_cut(self):
        now = datetime.now(UTC)
        old, fresh = uuid.uuid4(), uuid.uuid4()
        view = FleetTensionView(
            snapshots=(
                snapshot(old, tick=1, when=now - timedelta(seconds=60)),
                snapshot(fresh, tick=9, when=now),
            )
        )
        assert view.cut()["mixed"] is True
        dropped = view.aged(30.0, now=now)
        cut = dropped.cut()
        assert dropped.stale_dropped == 1
        assert cut["members"] == {str(fresh): 9}
        assert cut["mixed"] is False
        assert cut["skew"] == 0

    def test_cut_does_not_change_the_aggregate_arithmetic(self):
        """The tick is a label: the numbers are identical with or without it."""
        a, b = uuid.uuid4(), uuid.uuid4()
        unlabelled = FleetTensionView(
            snapshots=(snapshot(a, 0.4, tick=None), snapshot(b, 0.2, tick=None)),
            envelope=0.9,
        )
        labelled = FleetTensionView(
            snapshots=(snapshot(a, 0.4, tick=1), snapshot(b, 0.2, tick=8)),
            envelope=0.9,
        )
        assert labelled.weighted_deviation() == unlabelled.weighted_deviation()
        assert labelled.per_axis() == unlabelled.per_axis()
        assert labelled.medium_saturation() == unlabelled.medium_saturation()
        assert labelled.fleet_deviation() == unlabelled.fleet_deviation()
        s_lab, s_unlab = labelled.summary(), unlabelled.summary()
        assert s_lab["stress"] == s_unlab["stress"]
        assert s_lab["per_axis"] == s_unlab["per_axis"]
        assert s_lab["cut"] != s_unlab["cut"]

    def test_cut_is_read_only_and_repeatable(self):
        view = FleetTensionView(snapshots=(snapshot(uuid.uuid4(), tick=3),))
        first, second = view.cut(), view.cut()
        assert first == second
        # Mutating the returned dict must not affect the view.
        first["members"]["injected"] = 99
        assert "injected" not in view.cut()["members"]


# ── guards ────────────────────────────────────────────────────────


class TestTickGuards:
    def test_helpers_reject_bool_and_negative(self):
        class A:
            tick_count = -3

        class B:
            tick_count = True

        class C:
            tick_count = 0

        assert _agent_tick(A()) is None
        assert _agent_tick(B()) is None
        assert _agent_tick(C()) == 0
        assert _snapshot_tick(snapshot(None, tick=None)) is None
        assert _snapshot_tick(snapshot(None, tick=0)) == 0

    def test_snapshot_tick_is_not_the_engine_ordinal_even_with_events(self):
        """A view read after 8 feedbacks reports the agent tick, not 8 events."""
        agent = IsonomeAgent(
            name="ordinal",
            cognition=CognitionPillar(),
            enable_event_log=True,
        )
        for _ in range(8):
            agent.engine.apply_feedback(
                Feedback(source=Pillar.COGNITION, tension_axis_id=AX, signal=0.1, reason="x")
            )
        view = FleetTensionView.from_agents([agent])
        assert agent.engine._tick == 8  # events recorded
        assert view.cut()["max_tick"] == agent.tick_count == 0
