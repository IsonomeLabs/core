"""DEP-025: event identity — event_id, agent_id, agent_tick, dropped_before.

The event log's ``tick`` is the engine's *event ordinal* (incremented once per
recorded event, only while a log is attached), not the agent tick.  Before this
change an event carried no id and no agent id, so two agents' logs collided on
1..N with nothing to separate them and FIFO eviction was silent.

The contract pinned here:

* ``event_id`` — issued by the log, 0, 1, 2, … , never reused;
* ``agent_id`` / ``agent_tick`` — stamped from the attribution the agent binds
  (``IsonomeAgent`` in ``__init__`` and at the top of ``tick()``);
* ``dropped_before`` — how many events FIFO eviction discarded; the oldest
  kept event's id equals it;
* ``IsonomeAgent(enable_event_log=...)`` — opt-in, default off (memory cost);

Exit question: for two agents ticked 10 times each with 8 axes, does
``agent_tick`` read 10 while the ordinal reads 80, and does a merged log keep
the agent attribution?  Predicted: yes — see
``TestTickDrivenAgent::test_ten_ticks_eight_axes`` and
``TestMergedLog``.
"""

from __future__ import annotations

import pytest

from isonome.agent import IsonomeAgent
from isonome.base import BasePillar
from isonome.equilibrium import EquilibriumEngine
from isonome.equilibrium.event_log import (
    TensionEvent,
    TensionEventLog,
    TensionEventType,
)
from isonome.types import Feedback, Pillar

# ── helpers ───────────────────────────────────────────────────────────


def _event(**over):
    data = {
        "event_type": TensionEventType.FEEDBACK_APPLIED,
        "axis_id": "explore_exploit",
        "source_pillar": Pillar.COGNITION,
        "position_before": 0.0,
        "position_after": 0.1,
        "delta": 0.1,
        "confidence": 0.8,
        "tick": 1,
    }
    data.update(over)
    return TensionEvent(**data)


def _record(log: TensionEventLog, *, tick: int, **over) -> None:
    data = {
        "event_type": TensionEventType.FEEDBACK_APPLIED,
        "axis_id": "explore_exploit",
        "source_pillar": Pillar.COGNITION,
        "position_before": 0.0,
        "position_after": 0.1,
        "delta": 0.1,
        "confidence": 0.8,
        "tick": tick,
    }
    data.update(over)
    log.record(**data)


class NudgePillar(BasePillar):
    """One feedback per axis on every tick, drained inside ``agent.tick()``."""

    def __init__(self, axis_ids: tuple[str, ...]):
        super().__init__(name="nudge")
        self._axis_ids = axis_ids

    @property
    def pillar(self) -> Pillar:
        return Pillar.COGNITION

    def _on_initialize(self, state) -> None:
        pass

    def _on_signal(self, signal) -> None:
        pass

    def _on_shutdown(self) -> None:
        pass

    def drain_feedback(self) -> list[Feedback]:
        return [
            Feedback(
                source=self.pillar,
                tension_axis_id=axis_id,
                signal=0.2 if i % 2 == 0 else -0.2,
                confidence=0.6,
                reason="dep-025 test",
            )
            for i, axis_id in enumerate(self._axis_ids)
        ]


def _axis_ids() -> tuple[str, ...]:
    return tuple(sorted(a.id for a in EquilibriumEngine.DEFAULT_AXES))


def _nudge_agent(name: str = "alpha", **kwargs) -> IsonomeAgent:
    return IsonomeAgent(name=name, cognition=NudgePillar(_axis_ids()), **kwargs)


# ── the event / log ───────────────────────────────────────────────────


class TestEventIdentityFields:
    def test_defaults_are_none_not_guessed(self):
        e = _event()
        assert e.event_id is None
        assert e.agent_id is None
        assert e.agent_tick is None

    def test_fields_are_serialized(self):
        e = _event(event_id=7, agent_id="agent-1", agent_tick=3)
        d = e.to_dict()
        assert d["event_id"] == 7
        assert d["agent_id"] == "agent-1"
        assert d["agent_tick"] == 3
        # the ordinal key is still called "tick" (no rename in this change)
        assert d["tick"] == 1

    def test_round_trip_keeps_identity(self):
        e = _event(event_id=7, agent_id="agent-1", agent_tick=3)
        again = TensionEvent.from_dict(e.to_dict())
        assert (again.event_id, again.agent_id, again.agent_tick) == (7, "agent-1", 3)

    def test_legacy_payload_restores_none(self):
        """A pre-DEP-025 event has no identity keys: they read None."""
        legacy = {
            "event_type": "feedback_applied",
            "axis_id": "explore_exploit",
            "source_pillar": "cognition",
            "position_before": 0.0,
            "position_after": 0.1,
            "delta": 0.1,
            "confidence": 0.8,
            "tick": 5,
        }
        e = TensionEvent.from_dict(legacy)
        assert e.event_id is None
        assert e.agent_id is None
        assert e.agent_tick is None
        assert e.tick == 5

    def test_slots_include_the_new_fields(self):
        e = _event()
        with pytest.raises(AttributeError):
            e.not_a_field = 1  # __slots__: no __dict__


class TestEventIdsIssuedByTheLog:
    def test_ids_are_sequential_from_zero(self):
        log = TensionEventLog()
        for i in range(4):
            _record(log, tick=i + 1)
        assert [e.event_id for e in log.events()] == [0, 1, 2, 3]
        assert log.next_event_id == 4

    def test_id_is_not_the_ordinal(self):
        """event_id counts records, tick is the engine's ordinal — both per log."""
        log = TensionEventLog()
        _record(log, tick=10)
        e = log.events()[0]
        assert e.event_id == 0
        assert e.tick == 10

    def test_ids_are_never_reused_after_eviction(self):
        log = TensionEventLog(max_events=5)
        for i in range(8):
            _record(log, tick=i + 1)
        assert [e.event_id for e in log.events()] == [3, 4, 5, 6, 7]
        assert log.dropped_before == 3
        assert log.events()[0].event_id == log.dropped_before
        assert log.next_event_id == 8

    def test_preserved_id_advances_the_counter(self):
        log = TensionEventLog()
        _record(log, tick=1, event_id=41)
        _record(log, tick=2)
        assert [e.event_id for e in log.events()] == [41, 42]
        assert log.next_event_id == 43

    def test_dropped_before_is_zero_until_eviction(self):
        log = TensionEventLog(max_events=5)
        for i in range(5):
            _record(log, tick=i + 1)
        assert log.dropped_before == 0
        _record(log, tick=6)
        assert log.dropped_before == 1

    def test_reset_starts_a_new_epoch(self):
        log = TensionEventLog(max_events=2)
        for i in range(4):
            _record(log, tick=i + 1)
        assert log.dropped_before == 2
        log.reset()
        assert log.dropped_before == 0
        assert log.next_event_id == 0
        _record(log, tick=1)
        assert log.events()[0].event_id == 0


class TestQueryByAgent:
    def test_filters_on_agent_id(self):
        log = TensionEventLog()
        _record(log, tick=1, agent_id="a", agent_tick=1)
        _record(log, tick=2, agent_id="b", agent_tick=1)
        _record(log, tick=3, agent_id="a", agent_tick=2)
        assert [e.tick for e in log.query(agent_id="a")] == [1, 3]
        assert [e.tick for e in log.query(agent_id="b")] == [2]
        assert len(log.query()) == 3

    def test_agent_filter_combines_with_the_others(self):
        log = TensionEventLog()
        _record(log, tick=1, agent_id="a", event_type=TensionEventType.FEEDBACK_APPLIED)
        _record(log, tick=2, agent_id="a", event_type=TensionEventType.CLIPPED)
        _record(log, tick=3, agent_id="b", event_type=TensionEventType.FEEDBACK_APPLIED)
        got = log.query(agent_id="a", event_type=TensionEventType.FEEDBACK_APPLIED)
        assert [e.tick for e in got] == [1]


class TestLogSerializationIdentity:
    def test_round_trip_keeps_ids_and_counters(self):
        log = TensionEventLog(max_events=5)
        for i in range(8):
            _record(log, tick=i + 1, agent_id="agent-1", agent_tick=i)
        data = log.to_dict()
        assert data["dropped_before"] == 3
        assert data["next_event_id"] == 8
        restored = TensionEventLog.from_dict(data)
        assert restored.dropped_before == 3
        assert restored.next_event_id == 8
        assert [e.event_id for e in restored.events()] == [3, 4, 5, 6, 7]
        assert all(e.agent_id == "agent-1" for e in restored.events())
        # the next record continues the id sequence, it does not restart it
        _record(restored, tick=9, agent_id="agent-1", agent_tick=8)
        assert restored.events()[-1].event_id == 8

    def test_legacy_payload_restores_without_ids(self):
        legacy = {
            "max_events": 5,
            "total_events": 8,
            "events": [
                {
                    "event_type": "feedback_applied",
                    "axis_id": "explore_exploit",
                    "source_pillar": "cognition",
                    "position_before": 0.0,
                    "position_after": 0.1,
                    "delta": 0.1,
                    "confidence": 0.8,
                    "tick": i,
                }
                for i in (1, 2)
            ],
            "positions_at_tick": {"1": {"explore_exploit": 0.1}},
        }
        restored = TensionEventLog.from_dict(legacy)
        assert [e.event_id for e in restored.events()] == [None, None]
        assert [e.agent_id for e in restored.events()] == [None, None]
        assert restored.dropped_before == 0
        assert restored.next_event_id == 0
        _record(restored, tick=3)
        assert restored.events()[-1].event_id == 0


# ── the engine ────────────────────────────────────────────────────────


class TestEngineAttribution:
    def test_bare_engine_leaves_attribution_unset(self):
        engine = EquilibriumEngine(enable_event_log=True)
        engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id="explore_exploit",
                signal=0.2,
                confidence=0.8,
                reason="bare",
            )
        )
        e = engine.event_log.events()[0]
        assert e.agent_id is None
        assert e.agent_tick is None
        assert e.event_id == 0
        assert e.tick == 1  # the ordinal

    def test_set_event_attribution_is_stamped_on_the_next_event(self):
        engine = EquilibriumEngine(enable_event_log=True)
        engine.set_event_attribution(agent_id="agent-9", agent_tick=4)
        engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id="explore_exploit",
                signal=0.2,
                confidence=0.8,
                reason="stamped",
            )
        )
        e = engine.event_log.events()[0]
        assert (e.agent_id, e.agent_tick) == ("agent-9", 4)
        assert engine.event_attribution == {"agent_id": "agent-9", "agent_tick": 4}

    def test_no_log_means_no_ordinal_no_event(self):
        engine = EquilibriumEngine()
        assert engine.event_log is None
        engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id="explore_exploit",
                signal=0.2,
                confidence=0.8,
                reason="no log",
            )
        )
        assert engine.event_ordinal == 0
        assert engine.event_log is None

    def test_ordinal_and_attribution_survive_serialization(self):
        engine = EquilibriumEngine(enable_event_log=True)
        engine.set_event_attribution(agent_id="agent-1", agent_tick=5)
        for _ in range(3):
            engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id="explore_exploit",
                    signal=0.2,
                    confidence=0.8,
                    reason="serialize",
                )
            )
        data = engine.to_dict()
        assert data["event_ordinal"] == 3
        assert data["event_attribution"] == {"agent_id": "agent-1", "agent_tick": 5}
        restored = EquilibriumEngine.from_dict(data)
        assert restored.event_ordinal == 3
        assert restored.event_attribution == {"agent_id": "agent-1", "agent_tick": 5}
        restored.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id="explore_exploit",
                signal=0.2,
                confidence=0.8,
                reason="after restore",
            )
        )
        e = restored.event_log.events()[-1]
        assert e.tick == 4  # continues, does not restart at 1
        assert e.event_id == 3  # and the log's id sequence continues too
        assert e.agent_id == "agent-1"

    def test_legacy_engine_payload_has_no_ordinal(self):
        engine = EquilibriumEngine(enable_event_log=True)
        data = engine.to_dict()
        data.pop("event_ordinal")
        data.pop("event_attribution")
        restored = EquilibriumEngine.from_dict(data)
        assert restored.event_ordinal == 0
        assert restored.event_attribution == {"agent_id": None, "agent_tick": None}


# ── the agent ─────────────────────────────────────────────────────────


class TestAgentEventLogFlag:
    def test_log_is_off_by_default(self):
        agent = _nudge_agent()
        assert agent.engine.event_log is None
        assert agent.engine.event_ordinal == 0
        for _ in range(3):
            agent.tick()
        assert agent.engine.event_ordinal == 0

    def test_enable_event_log_opts_in(self):
        agent = _nudge_agent(enable_event_log=True)
        assert agent.engine.event_log is not None
        agent.tick()
        assert agent.engine.event_log.total_events > 0

    def test_event_log_max_events_is_honoured(self):
        agent = _nudge_agent(enable_event_log=True, event_log_max_events=7)
        assert agent.engine.event_log.max_events == 7
        for _ in range(3):
            agent.tick()
        assert len(agent.engine.event_log.events()) == 7
        assert agent.engine.event_log.dropped_before > 0

    def test_agent_id_is_bound_at_construction(self):
        agent = _nudge_agent(enable_event_log=True)
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id="explore_exploit",
                signal=0.2,
                confidence=0.8,
                reason="before any tick",
            )
        )
        e = agent.engine.event_log.events()[0]
        assert e.agent_id == str(agent.identity.id)
        assert e.agent_tick == 0  # no tick yet, and it says so


class TestTickDrivenAgent:
    def test_ten_ticks_eight_axes(self):
        """The exit question: agent_tick 10 while the ordinal reads 80."""
        agent = _nudge_agent(enable_event_log=True)
        for _ in range(10):
            agent.tick()
        events = agent.engine.event_log.events()
        feedback = [
            e for e in events if e.event_type == TensionEventType.FEEDBACK_APPLIED
        ]
        assert agent.tick_count == 10
        assert len(feedback) == 80
        assert max(e.tick for e in events) == agent.engine.event_ordinal >= 80
        assert sorted({e.agent_tick for e in feedback}) == list(range(1, 11))
        assert max(e.agent_tick for e in feedback) == 10
        assert all(e.agent_id == str(agent.identity.id) for e in events)
        assert [e.event_id for e in events] == list(range(len(events)))

    def test_one_agent_cannot_be_confused_with_another(self):
        a = _nudge_agent("a", enable_event_log=True)
        b = _nudge_agent("b", enable_event_log=True)
        for _ in range(3):
            a.tick()
            b.tick()
        ea = a.engine.event_log.events()
        eb = b.engine.event_log.events()
        assert {e.agent_id for e in ea} == {str(a.identity.id)}
        assert {e.agent_id for e in eb} == {str(b.identity.id)}
        # the ordinals collide — that is why the attribution matters
        assert {e.tick for e in ea} & {e.tick for e in eb}

    def test_agent_restore_rebinds_attribution(self):
        """A restored agent stamps its own id and tick, and continues the
        ordinal/id sequence instead of reusing 1..N at event_id 0."""
        from isonome.cognition.pillar import CognitionPillar

        agent = IsonomeAgent(
            name="restore-me", cognition=CognitionPillar(), enable_event_log=True
        )
        axis_id = min(agent.engine._axes.keys())
        for _ in range(2):
            agent.engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=axis_id,
                    signal=0.2,
                    confidence=0.8,
                    reason="before restore",
                )
            )
            agent.tick()
        before = len(agent.engine.event_log.events())
        restored = IsonomeAgent.from_dict(agent.to_dict())
        assert restored.identity.id == agent.identity.id
        assert restored.engine.event_attribution["agent_id"] == str(restored.identity.id)
        assert restored.engine.event_attribution["agent_tick"] == restored.tick_count
        restored.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=axis_id,
                signal=0.1,
                confidence=0.8,
                reason="after restore",
            )
        )
        e = restored.engine.event_log.events()[-1]
        assert e.agent_id == str(restored.identity.id)
        # the ordinal and the id both continue past the restored log
        assert e.tick == restored.engine.event_ordinal
        assert e.tick > 2
        assert e.event_id == before


# ── merged log ────────────────────────────────────────────────────────


class TestMergedLog:
    def _merge(self, logs: list[TensionEventLog], max_events: int = 100_000):
        merged = TensionEventLog(max_events=max_events)
        for log in logs:
            for e in log.events():
                merged.record(
                    event_type=e.event_type,
                    axis_id=e.axis_id,
                    source_pillar=e.source_pillar,
                    position_before=e.position_before,
                    position_after=e.position_after,
                    delta=e.delta,
                    confidence=e.confidence,
                    tick=e.tick,
                    event_id=e.event_id,
                    agent_id=e.agent_id,
                    agent_tick=e.agent_tick,
                )
        return merged

    def test_two_agents_ticked_ten_times_keep_attribution(self):
        a = _nudge_agent("a", enable_event_log=True)
        b = _nudge_agent("b", enable_event_log=True)
        for _ in range(10):
            a.tick()
            b.tick()
        ea = a.engine.event_log.events()
        eb = b.engine.event_log.events()
        merged = self._merge([a.engine.event_log, b.engine.event_log])
        assert len(merged.events()) == len(ea) + len(eb)
        assert len(merged.query(agent_id=str(a.identity.id))) == len(ea)
        assert len(merged.query(agent_id=str(b.identity.id))) == len(eb)
        # ordinals collide across the two agents...
        assert len({e.tick for e in merged.events()}) < len(merged.events())
        # ...but (agent_id, event_id) is unique
        keys = {(e.agent_id, e.event_id) for e in merged.events()}
        assert len(keys) == len(merged.events())
        # and agent_tick still reads the agent's own tick, not the ordinal
        for agent in (a, b):
            mine = merged.query(agent_id=str(agent.identity.id))
            assert max(e.agent_tick for e in mine) == 10

    def test_merge_does_not_reissue_ids_when_preserved(self):
        a = _nudge_agent("a", enable_event_log=True)
        a.tick()
        merged = self._merge([a.engine.event_log])
        assert [e.event_id for e in merged.events()] == [
            e.event_id for e in a.engine.event_log.events()
        ]
