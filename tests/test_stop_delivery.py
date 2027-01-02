"""Tests for the stop delivery policy and its re-arm path (DEP-080).

DEP-080: the watchdog latched a zero stop command and nothing delivered it.  A
single miss is not a stop — a **cold** first tick measures 35.8 ms against the
10 ms budget on a healthy agent (1.01 ms steady state), so a policy that
delivered on the first miss would stop a healthy agent at start-up.

Two halves:

* ``DeliveryPolicy`` (``isonome/core/safety.py``) — warm-up observations are
  not evidence, the stop is delivered on the second consecutive over-budget
  observation, the decision is latched and ``reset()`` re-arms;
* ``Agent`` wiring — ``tick()`` asks the policy after the watchdog check,
  delivers exactly one zero command, sets ``SAFE_STOP`` and stops the tick;
  ``clear_stop()`` re-arms and makes the agent runnable again.

One observation is one armed ``record_tick()``/``check()`` pair, which with
the chunk cursor (DEP-073) is one chunk load — the tests drive it by resetting
the cursor between ticks.
"""

from __future__ import annotations

import asyncio
import pathlib
import time

import pytest

from isonome.core.safety import AgentMode, DeliveryPolicy

URDF = pathlib.Path(__file__).resolve().parents[1] / "examples" / "robot_arm.urdf"


# ---------------------------------------------------------------------------
# DeliveryPolicy — the decision, without an agent
# ---------------------------------------------------------------------------


class TestDeliveryPolicy:
    def test_defaults(self) -> None:
        policy = DeliveryPolicy()
        assert policy.consecutive_misses == 2
        assert policy.warmup_ticks == 1
        assert policy.observations == 0
        assert policy.consecutive == 0
        assert policy.warmup_remaining == 1
        assert policy.delivered is False
        assert policy.delivered_at is None

    def test_first_observation_is_warmup_and_is_not_evidence(self) -> None:
        policy = DeliveryPolicy()
        assert policy.observe(miss=True) is False
        assert policy.observations == 1
        assert policy.consecutive == 0  # the warm-up miss is not counted
        assert policy.warmup_remaining == 0
        assert policy.delivered is False

    def test_a_warmup_miss_does_not_arm_the_run(self) -> None:
        policy = DeliveryPolicy()
        assert policy.observe(miss=True) is False  # warm-up
        assert policy.observe(miss=True) is False  # consecutive 1
        assert policy.consecutive == 1
        assert policy.observe(miss=True) is True  # consecutive 2 -> deliver
        assert policy.delivered is True
        assert policy.delivered_at == 3
        assert policy.observations == 3

    def test_an_observation_inside_budget_resets_the_run(self) -> None:
        policy = DeliveryPolicy(warmup_ticks=0)
        assert policy.observe(miss=True) is False
        assert policy.consecutive == 1
        assert policy.observe(miss=False) is False
        assert policy.consecutive == 0
        # one miss after the reset is not a second consecutive miss
        assert policy.observe(miss=True) is False
        assert policy.delivered is False
        assert policy.observe(miss=True) is True
        assert policy.delivered_at == 4

    def test_a_healthy_warmup_does_not_break_the_run(self) -> None:
        policy = DeliveryPolicy()
        assert policy.observe(miss=False) is False  # warm-up, not evidence
        assert policy.observe(miss=True) is False
        assert policy.observe(miss=True) is True
        assert policy.delivered_at == 3

    def test_the_decision_is_latched(self) -> None:
        policy = DeliveryPolicy(warmup_ticks=0)
        assert policy.observe(miss=True) is False
        assert policy.observe(miss=True) is True
        for _ in range(5):
            assert policy.observe(miss=True) is False
        assert policy.delivered is True
        assert policy.delivered_at == 2

    def test_reset_rearms(self) -> None:
        policy = DeliveryPolicy(warmup_ticks=0)
        policy.observe(miss=True)
        assert policy.observe(miss=True) is True
        policy.reset()
        assert policy.observations == 0
        assert policy.consecutive == 0
        assert policy.delivered is False
        assert policy.delivered_at is None
        # with warmup_ticks == 0 the next two misses decide again
        assert policy.observe(miss=True) is False
        assert policy.observe(miss=True) is True
        assert policy.delivered_at == 2

    def test_reset_restores_the_warmup(self) -> None:
        policy = DeliveryPolicy()
        policy.observe(miss=True)  # warm-up consumed
        assert policy.warmup_remaining == 0
        policy.reset()
        assert policy.warmup_remaining == 1
        assert policy.observe(miss=True) is False  # warm-up again
        assert policy.consecutive == 0

    def test_warmup_ticks_zero_delivers_on_the_second_miss(self) -> None:
        policy = DeliveryPolicy(warmup_ticks=0)
        assert policy.observe(miss=True) is False
        assert policy.observe(miss=True) is True
        assert policy.delivered_at == 2

    def test_one_miss_policy_is_available_but_not_the_default(self) -> None:
        policy = DeliveryPolicy(consecutive_misses=1, warmup_ticks=0)
        assert policy.observe(miss=True) is True
        assert policy.delivered_at == 1
        assert DeliveryPolicy().consecutive_misses == 2

    def test_zero_consecutive_misses_is_refused(self) -> None:
        with pytest.raises(ValueError, match="consecutive_misses must be >= 1"):
            DeliveryPolicy(consecutive_misses=0)

    def test_negative_warmup_is_refused(self) -> None:
        with pytest.raises(ValueError, match="warmup_ticks must be >= 0"):
            DeliveryPolicy(warmup_ticks=-1)

    def test_summarize(self) -> None:
        policy = DeliveryPolicy()
        policy.observe(miss=True)
        policy.observe(miss=True)
        assert policy.summarize() == {
            "consecutive_misses": 2,
            "warmup_ticks": 1,
            "observations": 2,
            "consecutive": 1,
            "warmup_remaining": 0,
            "delivered": False,
            "delivered_at": None,
        }
        policy.observe(miss=True)
        assert policy.summarize()["delivered"] is True
        assert policy.summarize()["delivered_at"] == 3

    def test_the_decision_is_logged_at_critical(self, caplog) -> None:
        policy = DeliveryPolicy(warmup_ticks=0)
        policy.observe(miss=True)
        with caplog.at_level("CRITICAL", logger="isonome.safety.delivery"):
            policy.observe(miss=True)
        assert any(
            r.getMessage() == "delivery_policy_stop_decided" for r in caplog.records
        )


# ---------------------------------------------------------------------------
# Agent wiring — one zero command, SAFE_STOP, and a re-arm
# ---------------------------------------------------------------------------


def _make_agent():
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name="delivery_test",
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


def _record_acts(agent) -> list:
    acts: list = []

    def record(cmd):
        acts.append(cmd.commands.detach().clone())

    agent.soma.act = record  # type: ignore[method-assign]
    return acts


def _nonzero_plan(agent) -> None:
    """Make the plan non-zero so a planned command is distinguishable from a stop."""
    import torch

    from isonome.core.state import CanonicalActionChunk

    chunk = torch.ones(5, 14, dtype=torch.float32) * 0.25

    async def fake_deliberate(raw, prompt, advice):
        return CanonicalActionChunk(actions=chunk, source="test")

    agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]


def _slow_process(agent, seconds: float = 0.020) -> None:
    original = agent.reflex.process

    def slow(chunk):
        time.sleep(seconds)
        return original(chunk)

    agent.reflex.process = slow  # type: ignore[method-assign]


def _zero(command) -> bool:
    return float(command.abs().max()) == 0.0


class TestAgentDelivery:
    def test_the_agent_owns_a_default_policy(self) -> None:
        agent = _make_agent()
        assert isinstance(agent.stop_policy, DeliveryPolicy)
        assert agent.stop_policy.consecutive_misses == 2
        assert agent.stop_policy.warmup_ticks == 1

    def test_a_cold_first_miss_does_not_deliver(self) -> None:
        # DEP-080's boundary: the first observation is warm-up, so one slow
        # tick still plays its planned command and stays in RUNTIME.
        agent = _make_agent()
        acts = _record_acts(agent)
        _nonzero_plan(agent)
        _slow_process(agent)

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()

        asyncio.run(main())
        assert agent.reflex_watchdog.tripped is True
        assert agent.reflex_watchdog.misses == 1
        assert agent.stop_policy.observations == 1
        assert agent.stop_policy.consecutive == 0
        assert agent.mode is AgentMode.RUNTIME
        assert agent._stop_delivered is False
        assert len(acts) == 1
        assert not _zero(acts[0])

    def test_two_consecutive_misses_deliver_one_zero_command(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)
        _nonzero_plan(agent)
        _slow_process(agent)

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()  # warm-up observation
            agent.chunk_cursor.reset()  # next chunk load
            await agent.tick()  # miss 1 of 2
            agent.chunk_cursor.reset()
            await agent.tick()  # miss 2 of 2 -> deliver

        asyncio.run(main())
        assert agent.stop_policy.delivered is True
        assert agent.stop_policy.delivered_at == 3
        assert agent._stop_delivered is True
        assert agent.mode is AgentMode.SAFE_STOP
        assert len(acts) == 3
        assert [_zero(a) for a in acts] == [False, False, True]
        assert acts[-1].shape == (1, agent.soma.naive_mapper.joint_count)

    def test_no_tick_runs_after_the_delivered_stop(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)
        _slow_process(agent)

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            agent.chunk_cursor.reset()
            await agent.tick()
            agent.chunk_cursor.reset()
            await agent.tick()
            for _ in range(3):
                agent.chunk_cursor.reset()
                await agent.tick()

        asyncio.run(main())
        assert len(acts) == 3  # the three ticks above; later ticks are gated
        assert agent.mode is AgentMode.SAFE_STOP

    def test_a_healthy_observation_breaks_the_run(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)
        _nonzero_plan(agent)
        healthy_process = agent.reflex.process
        _slow_process(agent, 0.020)

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()  # warm-up miss
            agent.chunk_cursor.reset()
            await agent.tick()  # miss 1 of 2
            agent.reflex.process = healthy_process  # fast again
            agent.chunk_cursor.reset()
            await agent.tick()  # inside budget -> streak resets to 0
            _slow_process(agent, 0.020)
            agent.chunk_cursor.reset()
            await agent.tick()  # miss 1 of 2 again

        asyncio.run(main())
        assert agent.stop_policy.delivered is False
        assert agent.mode is AgentMode.RUNTIME
        assert len(acts) == 4
        assert not any(_zero(a) for a in acts)

    def test_clear_stop_rearms_and_the_agent_ticks_again(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)
        _nonzero_plan(agent)
        healthy_process = agent.reflex.process
        _slow_process(agent)

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            agent.chunk_cursor.reset()
            await agent.tick()
            agent.chunk_cursor.reset()
            await agent.tick()  # delivers
            assert agent.clear_stop() is True
            agent.reflex.process = healthy_process  # a healthy body again
            agent.chunk_cursor.reset()
            await agent.tick()

        asyncio.run(main())
        assert agent._stop_delivered is False
        assert agent.mode is AgentMode.RUNTIME
        assert agent.reflex_watchdog.tripped is False
        assert agent.reflex_watchdog.fires == 0
        assert agent.stop_policy.delivered is False
        assert agent.stop_policy.observations == 1  # fresh warm-up after re-arm
        assert len(acts) == 4
        assert _zero(acts[2]) is True
        assert _zero(acts[3]) is False  # a real command again

    def test_clear_stop_is_false_when_nothing_is_latched(self) -> None:
        agent = _make_agent()

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()

        asyncio.run(main())
        assert agent.clear_stop() is False

    def test_clear_stop_releases_a_reflex_kill(self) -> None:
        agent = _make_agent()

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            agent.safety.emergency_stop()  # SAFE_STOP + reflex.kill()
            assert agent.reflex.process.__self__._emergency_stop is True
            assert agent.clear_stop() is True
            await agent.tick()  # would raise EmergencyStop if still killed

        asyncio.run(main())
        assert agent.mode is AgentMode.RUNTIME
        assert agent.reflex._emergency_stop is False

    def test_clear_stop_returns_the_agent_to_runtime_only_from_safe_stop(self) -> None:
        agent = _make_agent()

        async def main() -> None:
            await agent.boot()
            agent.mode = AgentMode.IDLE
            await agent.tick()  # IDLE: nothing latched, nothing happens
            assert agent.clear_stop() is False
            agent.mode = AgentMode.RUNTIME

        asyncio.run(main())
        assert agent.mode is AgentMode.RUNTIME
