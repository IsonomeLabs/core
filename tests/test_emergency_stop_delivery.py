"""Tests for the unified e-stop and the delivered zero stop (DEP-076).

Direction 15 P3 left four defects in the e-stop path, all pointing the same
way — nothing actually stopped:

* ``isonome.core.layers.reflex.EmergencyStop`` and
  ``isonome.core.safety.EmergencyStop`` were two classes, and ``Agent.run``
  caught only the second: a reflex kill escaped the loop;
* ``SafetyGovernor.emergency_stop()`` set ``SAFE_STOP`` and the loop kept
  calling tick() until the duration ran out (11 tick calls in 0.12 s);
* no zero command was ever sent to the body;
* ``shutdown()`` reset the mode to ``IDLE``, so a stop was indistinguishable
  from a clean exit.

These tests pin the fix: one class, the loop exits on ``SAFE_STOP``, exactly
one zero command reaches the body, and the mode survives ``shutdown()``.  They
also pin the boundary: a **single missed deadline does not stop the agent** —
the first observation is the delivery policy's warm-up (DEP-080), so the
watchdog latches a stop and the tick still plays its command.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib

import pytest
import torch

from isonome.core.safety import AgentMode

URDF = pathlib.Path(__file__).resolve().parents[1] / "examples" / "robot_arm.urdf"
REPO = pathlib.Path(__file__).resolve().parents[1]


def _make_agent(*, urdf: pathlib.Path | None = URDF):
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name="estop_test",
        soma=SomaConfig(urdf_path=str(urdf) if urdf else None),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


async def _booted(agent) -> None:
    await agent.boot()
    agent.mode = AgentMode.RUNTIME


def _record_acts(agent) -> list:
    acts: list = []

    def record(cmd):
        acts.append(cmd.commands.detach().clone())

    agent.soma.act = record  # type: ignore[method-assign]
    return acts


def _counting_tick(agent, on_tick):
    """Wrap agent.tick so ``on_tick(n)`` runs before the n-th real tick."""
    calls: list[int] = []
    original = agent.tick

    async def counting() -> None:
        calls.append(1)
        on_tick(len(calls))
        await original()

    agent.tick = counting  # type: ignore[method-assign]
    return calls


def _is_zero(command: torch.Tensor) -> bool:
    return float(command.abs().max()) == 0.0


class TestOneClass:
    def test_reflex_reexports_the_safety_class(self) -> None:
        from isonome.core.layers.reflex import EmergencyStop as ReflexStop
        from isonome.core.safety import EmergencyStop as SafetyStop

        assert ReflexStop is SafetyStop
        assert issubclass(ReflexStop, SafetyStop)
        assert ReflexStop.__module__ == "isonome.core.safety"

    def test_one_class_definition_in_the_package(self) -> None:
        hits = []
        for path in sorted((REPO / "isonome").rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text()
            if "class EmergencyStop" in text:
                hits.append(path.relative_to(REPO).as_posix())
        assert hits == ["isonome/core/safety.py"]

    def test_reflex_process_raises_the_safety_class(self) -> None:
        from isonome.core.layers.reflex import EmergencyStop as ReflexStop
        from isonome.core.layers.reflex import ReflexLayer
        from isonome.core.safety import EmergencyStop as SafetyStop
        from isonome.core.state import CorrectedMotorCommand

        reflex = ReflexLayer()
        reflex.kill()
        with pytest.raises(SafetyStop):
            reflex.process(
                CorrectedMotorCommand(commands=torch.zeros(2, 2), robot_hash="t")
            )
        assert issubclass(ReflexStop, SafetyStop)


class TestGovernorStopStopsTheLoop:
    def test_no_tick_after_the_estop(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)

        async def main() -> int:
            await _booted(agent)
            calls = _counting_tick(
                agent, lambda n: agent.safety.emergency_stop() if n == 2 else None
            )
            await agent.run(duration_s=0.12)
            return len(calls)

        tick_calls = asyncio.run(main())
        assert tick_calls == 2  # the stop tick is the last one
        assert len(acts) == 2  # one planned command, one stop

    def test_exactly_one_zero_command_reaches_the_body(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)

        async def main() -> None:
            await _booted(agent)
            _counting_tick(
                agent, lambda n: agent.safety.emergency_stop() if n == 2 else None
            )
            await agent.run(duration_s=0.12)

        asyncio.run(main())
        after = acts[1:]
        assert len(after) == 1
        assert _is_zero(after[0])
        assert after[0].shape == (1, agent.soma.naive_mapper.joint_count)
        assert agent._stop_delivered is True

    def test_safe_stop_mode_is_kept_after_shutdown(self) -> None:
        agent = _make_agent()

        async def main() -> None:
            await _booted(agent)
            _counting_tick(
                agent, lambda n: agent.safety.emergency_stop() if n == 2 else None
            )
            await agent.run(duration_s=0.12)

        asyncio.run(main())
        assert agent.mode is AgentMode.SAFE_STOP

    def test_a_clean_shutdown_still_returns_to_idle(self) -> None:
        agent = _make_agent()

        async def main() -> None:
            await agent.boot()
            await agent.shutdown()

        asyncio.run(main())
        assert agent.mode is AgentMode.IDLE


class TestReflexKillIsCaught:
    def test_kill_does_not_escape_run(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)

        async def main() -> int:
            await _booted(agent)
            calls = _counting_tick(
                agent, lambda n: agent.reflex.kill() if n == 1 else None
            )
            await agent.run(duration_s=0.12)  # would raise before DEP-076
            return len(calls)

        tick_calls = asyncio.run(main())
        assert tick_calls == 1
        assert len(acts) == 1
        assert _is_zero(acts[0])
        assert agent.mode is AgentMode.SAFE_STOP
        assert agent.reflex_watchdog.tripped is True


class TestStopDelivery:
    def test_deliver_stop_is_idempotent(self) -> None:
        agent = _make_agent()
        acts = _record_acts(agent)

        async def main() -> tuple[bool, bool, bool]:
            await _booted(agent)
            first = await agent._deliver_stop()
            second = await agent._deliver_stop()
            return first, second, agent._stop_delivered

        first, second, latch = asyncio.run(main())
        assert (first, second, latch) == (True, False, True)
        assert len(acts) == 1
        assert _is_zero(acts[0])

    def test_stop_is_a_latch_on_the_watchdog(self) -> None:
        agent = _make_agent()
        _record_acts(agent)

        async def main() -> None:
            await _booted(agent)
            await agent._deliver_stop()

        asyncio.run(main())
        stop = agent.reflex_watchdog.stop_command
        assert stop is not None
        assert agent.reflex_watchdog.fires == 1
        assert torch.equal(stop.command, torch.zeros(agent.soma.naive_mapper.joint_count))

    def test_without_a_body_width_nothing_is_sent(self, caplog) -> None:
        agent = _make_agent(urdf=None)
        acts = _record_acts(agent)

        async def main() -> tuple[bool, bool]:
            await _booted(agent)
            agent.safety.emergency_stop()
            delivered = await agent._deliver_stop()
            await agent.shutdown()
            return delivered, agent._stop_delivered

        with caplog.at_level(logging.CRITICAL):
            delivered, latch = asyncio.run(main())
        assert agent.reflex_watchdog.dof is None
        assert delivered is False
        assert latch is False
        assert acts == []
        assert agent.mode is AgentMode.SAFE_STOP
        assert any(
            r.getMessage() == "agent_stop_not_delivered" for r in caplog.records
        )


class TestWatchdogMissIsNotAStop:
    def test_a_missed_deadline_records_and_keeps_going(self) -> None:
        # DEP-080: the watchdog latches a stop, but one observation is the
        # delivery policy's warm-up, so the tick still plays its command and
        # the mode stays RUNTIME.  Delivering on the first miss would stop the
        # agent on a cold tick (35.8 ms warm-up against a 10 ms budget, 1.01 ms
        # steady state); the policy delivers on the second consecutive
        # over-budget observation (tests/test_stop_delivery.py).
        agent = _make_agent()
        acts = _record_acts(agent)
        original = agent.reflex.process

        def slow(chunk):
            import time

            time.sleep(0.020)
            return original(chunk)

        agent.reflex.process = slow  # type: ignore[method-assign]

        async def main() -> None:
            await _booted(agent)
            await agent.tick()

        asyncio.run(main())
        assert agent.reflex_watchdog.tripped is True
        assert agent.reflex_watchdog.fires == 1
        assert agent.mode is AgentMode.RUNTIME
        assert len(acts) == 1  # the planned command was played, not a stop
        assert acts[0].shape == (1, agent.soma.naive_mapper.joint_count)
        assert agent._stop_delivered is False
