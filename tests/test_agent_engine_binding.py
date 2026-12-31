"""Tests for iteration-041: a freshly constructed IsonomeAgent binds its
pillars to its own engine.

Before this, ``bind_engine`` was called for pillars in exactly one place —
``IsonomeAgent.from_dict`` — so an agent built in-process had
``pillar._engine is None`` forever and ``BasePillar.process_queued()`` skipped
the whole pull mechanism: no PillarEquilibriumView, no ``_on_equilibrium_sync``
hook, no per-tick Mneme consolidation, no momentum-aware modulation (iter-024),
no stress-reactive feedback. The same agent restored from a snapshot did get
all of it, so behaviour depended on how the agent was constructed.

These tests pin the wiring from the fresh-construction side and re-check the
opt-out (``unbind_engine``) and the collision (pillar already bound elsewhere).
"""

from __future__ import annotations

import pytest

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EquilibriumEngine
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import IsonomeError


def _agent(**kw) -> IsonomeAgent:
    return IsonomeAgent(
        name="binding-probe",
        cognition=CognitionPillar(name="cognition"),
        praxis=PraxisPillar(name="praxis"),
        mneme=MnemePillar(name="memory"),
        **kw,
    )


class TestBindingOnConstruction:
    def test_every_pillar_is_bound_to_the_agent_engine(self):
        agent = _agent()
        assert len(agent._pillar_map) == 3
        for pillar in agent._pillar_map.values():
            assert pillar._engine is agent.engine

    def test_equilibrium_view_exists_before_the_first_tick(self):
        agent = _agent()
        for pillar in agent._pillar_map.values():
            assert pillar.equilibrium_view is not None

    def test_tick_refreshes_the_view(self):
        agent = _agent()
        agent.start()
        views_before = {
            p.pillar: id(p.equilibrium_view) for p in agent._pillar_map.values()
        }
        agent.tick()
        for pillar in agent._pillar_map.values():
            assert pillar.equilibrium_view is not None
            assert id(pillar.equilibrium_view) != views_before[pillar.pillar]


class TestPullMechanismIsLive:
    def test_mneme_consolidates_each_tick(self):
        """The DEP-015 trigger path: _on_equilibrium_sync -> consolidate()."""
        agent = _agent()
        agent.start()
        entry = agent._mneme.mneme.store("tick decay probe", significance=0.0)
        assert entry.last_decayed is None  # never decayed yet

        agent.tick()

        got = agent._mneme.mneme._working[entry.id]
        assert got.last_decayed is not None
        assert got.last_decayed > entry.last_rehearsed

    def test_repeated_ticks_do_not_drain_working_memory(self):
        """iter-040 + iter-041: fast ticks are wall-clock decay, not per-call."""
        agent = _agent()
        agent.start()
        entry = agent._mneme.mneme.store("survivor", significance=0.0)
        for _ in range(50):
            agent.tick()
        got = agent._mneme.mneme._working[entry.id]
        assert got.is_forgotten() is False
        assert got.strength > 0.99

    def test_unbind_disables_the_pull_path(self):
        agent = _agent()
        agent.start()
        agent._mneme.unbind_engine()
        entry = agent._mneme.mneme.store("no-pull", significance=0.0)

        agent.tick()

        assert agent._mneme.equilibrium_view is None
        assert agent._mneme.mneme._working[entry.id].last_decayed is None


class TestCollision:
    def test_pillar_already_bound_to_another_engine_raises(self):
        foreign = EquilibriumEngine()
        pillar = MnemePillar(name="memory")
        pillar.bind_engine(foreign)

        with pytest.raises(IsonomeError, match="already bound"):
            IsonomeAgent(name="collision", mneme=pillar)

    def test_unbinding_first_lets_the_pillar_be_handed_over(self):
        foreign = EquilibriumEngine()
        pillar = MnemePillar(name="memory")
        pillar.bind_engine(foreign)
        pillar.unbind_engine()

        agent = IsonomeAgent(name="handover", mneme=pillar)
        assert pillar._engine is agent.engine


class TestRestoreParity:
    def test_restored_agent_keeps_the_same_binding(self):
        agent = _agent()
        agent.start()
        agent.tick()
        restored = IsonomeAgent.from_dict(agent.to_dict())

        for pillar in restored._pillar_map.values():
            assert pillar._engine is restored.engine
            assert pillar.equilibrium_view is not None
        assert restored.engine is not agent.engine
