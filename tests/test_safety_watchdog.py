"""Tests for the armed reflex watchdog (DEP-075).

Direction 15 P3: ``ReflexWatchdog`` had 0 callers, lived in the deprecated
``isonome.safety`` package, measured "time since the last record_tick()"
without saying whether that was a latency or a period, and its
``emergency_stop()`` raised ``ValidationError`` because it built a
``MotorCommand`` with a field that does not exist.

These tests pin:

* the class now lives in ``isonome.core.safety``; the old module is a shim that
  re-exports the same object and warns;
* the measured quantity is a **latency**: ``record_tick()`` marks the start of
  the reflex work, ``check()`` the end; an elapsed time at or under the budget
  is healthy, strictly over it is a miss;
* a healthy check is silent and stateless (no log, no trip, no stop);
* the first miss fires **once**: one critical log, one stop command, a latched
  trip; a second check on the same trip is still False but does not fire again;
* the stop command is a valid zero ``MotorCommand`` of the declared dof;
  ``emergency_stop()`` is idempotent; without a dof it refuses (``ValueError``)
  and the miss is recorded with ``stop_error`` rather than a guessed shape;
* ``Agent.tick`` arms the watchdog around ``reflex.process`` with the budget
  from ``ReflexConfig.max_latency_ms`` and the dof from the URDF mapper: a slow
  reflex trips it, a healthy tick leaves it quiet;
* the exit question: on a tick whose reflex work exceeds 10 ms the watchdog
  fires exactly once and produces a valid zero command, and on a healthy tick
  it stays silent.
"""

from __future__ import annotations

import asyncio
import logging
import pathlib

import pytest
import torch

from isonome.core.safety import AgentMode, ReflexWatchdog
from isonome.core.state import MotorCommand

URDF = pathlib.Path(__file__).resolve().parents[1] / "examples" / "robot_arm.urdf"
BUDGET_MS = 10.0


class FakeClock:
    """A monotonic clock the test moves by hand (seconds)."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def _watchdog(dof: int | None = 2, **kwargs) -> tuple[ReflexWatchdog, FakeClock]:
    clock = FakeClock()
    return ReflexWatchdog(max_latency_ms=BUDGET_MS, dof=dof, clock=clock, **kwargs), clock


# ---------------------------------------------------------------------------
# where the class lives
# ---------------------------------------------------------------------------


class TestHome:
    def test_class_lives_in_core_safety(self) -> None:
        assert ReflexWatchdog.__module__ == "isonome.core.safety"

    def test_shim_re_exports_the_same_object(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from isonome.safety.reflex_watchdog import ReflexWatchdog as Shim

        assert Shim is ReflexWatchdog

    def test_importing_the_shim_warns(self) -> None:
        import importlib
        import sys

        sys.modules.pop("isonome.safety.reflex_watchdog", None)
        with pytest.warns(DeprecationWarning):
            importlib.import_module("isonome.safety.reflex_watchdog")

    def test_deprecated_package_export_is_the_core_class(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from isonome.safety import ReflexWatchdog as Export

        assert Export is ReflexWatchdog


# ---------------------------------------------------------------------------
# the measured quantity is a latency
# ---------------------------------------------------------------------------


class TestLatency:
    def test_default_budget_is_10ms(self) -> None:
        assert ReflexWatchdog().max_latency_ms == 10.0

    def test_check_before_any_record_is_healthy(self) -> None:
        watchdog, _ = _watchdog()
        assert watchdog.armed is False
        assert watchdog.check() is True
        assert watchdog.last_latency_ms is None

    def test_under_budget_is_healthy(self) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(5.0)
        assert watchdog.armed is True
        assert watchdog.check() is True
        assert watchdog.last_latency_ms == pytest.approx(5.0)

    def test_exactly_at_budget_is_healthy(self) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(BUDGET_MS)
        assert watchdog.check() is True

    def test_over_budget_is_a_miss(self) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(BUDGET_MS + 0.1)
        assert watchdog.check() is False
        assert watchdog.last_latency_ms == pytest.approx(BUDGET_MS + 0.1)
        assert watchdog.tripped is True

    def test_record_restarts_the_window(self) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(20.0)
        assert watchdog.check() is False
        watchdog.record_tick()
        clock.advance_ms(1.0)
        assert watchdog.last_latency_ms == pytest.approx(20.0)
        assert watchdog.check() is True
        assert watchdog.last_latency_ms == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# a healthy check is silent; a miss fires once
# ---------------------------------------------------------------------------


class TestSilenceAndFireOnce:
    def test_healthy_check_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        watchdog, clock = _watchdog()
        with caplog.at_level(logging.CRITICAL, logger="isonome.safety.watchdog"):
            watchdog.record_tick()
            clock.advance_ms(5.0)
            assert watchdog.check() is True
        assert [r.getMessage() for r in caplog.records if r.name == "isonome.safety.watchdog"] == []
        assert watchdog.fires == 0
        assert watchdog.misses == 0
        assert watchdog.stop_command is None

    def test_first_miss_fires_exactly_once(self, caplog: pytest.LogCaptureFixture) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(20.0)
        with caplog.at_level(logging.CRITICAL, logger="isonome.safety.watchdog"):
            assert watchdog.check() is False
            assert watchdog.check() is False
            assert watchdog.check() is False
        messages = [r.getMessage() for r in caplog.records if r.name == "isonome.safety.watchdog"]
        assert messages.count("watchdog_deadline_missed") == 1
        assert messages.count("watchdog_emergency_stop") == 1
        assert watchdog.fires == 1
        assert watchdog.misses == 3

    def test_fires_across_ticks_stay_latched(self) -> None:
        watchdog, clock = _watchdog()
        for _ in range(3):
            watchdog.record_tick()
            clock.advance_ms(20.0)
            assert watchdog.check() is False
        assert watchdog.fires == 1
        assert watchdog.misses == 3

    def test_reset_rearms_the_watchdog(self) -> None:
        watchdog, clock = _watchdog()
        watchdog.record_tick()
        clock.advance_ms(20.0)
        watchdog.check()
        watchdog.reset()
        assert watchdog.tripped is False
        assert watchdog.fires == 0
        assert watchdog.misses == 0
        assert watchdog.stop_command is None
        assert watchdog.last_latency_ms is None
        watchdog.record_tick()
        clock.advance_ms(20.0)
        assert watchdog.check() is False
        assert watchdog.fires == 1


# ---------------------------------------------------------------------------
# the stop command
# ---------------------------------------------------------------------------


class TestStopCommand:
    def test_miss_latches_a_zero_motor_command(self) -> None:
        watchdog, clock = _watchdog(dof=3)
        watchdog.record_tick()
        clock.advance_ms(20.0)
        assert watchdog.check() is False
        stop = watchdog.stop_command
        assert isinstance(stop, MotorCommand)
        assert stop.command.shape == (3,)
        assert torch.equal(stop.command, torch.zeros(3))
        assert watchdog.stop_error is None

    def test_emergency_stop_is_idempotent(self) -> None:
        watchdog, _ = _watchdog(dof=2)
        first = watchdog.emergency_stop()
        second = watchdog.emergency_stop()
        assert first is second
        assert watchdog.fires == 1
        assert watchdog.tripped is True
        assert torch.equal(first.command, torch.zeros(2))

    def test_explicit_dof_overrides_the_constructor_width(self) -> None:
        watchdog, _ = _watchdog(dof=None)
        stop = watchdog.emergency_stop(dof=4)
        assert stop.command.shape == (4,)

    def test_no_dof_is_refused_not_guessed(self) -> None:
        watchdog, _ = _watchdog(dof=None)
        with pytest.raises(ValueError, match="needs a dof"):
            watchdog.emergency_stop()
        assert watchdog.fires == 0
        assert watchdog.stop_command is None

    def test_miss_without_dof_records_the_error(self) -> None:
        watchdog, clock = _watchdog(dof=None)
        watchdog.record_tick()
        clock.advance_ms(20.0)
        assert watchdog.check() is False
        assert watchdog.tripped is True
        assert watchdog.fires == 0
        assert watchdog.stop_command is None
        assert "needs a dof" in (watchdog.stop_error or "")


# ---------------------------------------------------------------------------
# armed by Agent.tick
# ---------------------------------------------------------------------------


def _make_agent():
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name="watchdog_test",
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


def _slow_reflex(agent, ms: float) -> None:
    original = agent.reflex.process

    def slow(chunk):
        import time

        time.sleep(ms / 1000.0)
        return original(chunk)

    agent.reflex.process = slow  # type: ignore[method-assign]


class TestAgentWiring:
    def test_budget_comes_from_reflex_config(self) -> None:
        agent = _make_agent()
        assert agent.reflex_watchdog.max_latency_ms == agent._config.reflex.max_latency_ms
        assert agent.reflex_watchdog.max_latency_ms == 10.0

    def test_dof_comes_from_the_urdf_mapper(self) -> None:
        agent = _make_agent()
        assert agent.reflex_watchdog.dof == agent.soma.naive_mapper.joint_count

    def test_healthy_tick_is_silent(self) -> None:
        agent = _make_agent()

        async def run() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            await agent.shutdown()

        asyncio.run(run())
        watchdog = agent.reflex_watchdog
        assert watchdog.tripped is False
        assert watchdog.misses == 0
        assert watchdog.fires == 0
        assert watchdog.stop_command is None
        assert watchdog.last_latency_ms is not None
        assert watchdog.last_latency_ms <= BUDGET_MS

    def test_slow_reflex_trips_the_watchdog_once(self) -> None:
        agent = _make_agent()
        _slow_reflex(agent, 20.0)

        async def run() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            await agent.tick()
            await agent.shutdown()

        asyncio.run(run())
        watchdog = agent.reflex_watchdog
        assert watchdog.tripped is True
        assert watchdog.fires == 1
        # the second tick plays from the cursor — no reflex work, no arming
        assert watchdog.misses == 1
        stop = watchdog.stop_command
        assert isinstance(stop, MotorCommand)
        assert stop.command.shape == (agent.soma.naive_mapper.joint_count,)
        assert torch.equal(stop.command, torch.zeros(agent.soma.naive_mapper.joint_count))
        assert stop.command.abs().sum() == 0.0

    def test_watchdog_does_not_change_the_tick_result(self) -> None:
        # The tick records the miss and keeps going: delivering the stop is the
        # e-stop path (DEP-076), so a slow tick still executes its command.
        agent = _make_agent()
        acts: list = []
        agent.soma.act = lambda cmd: acts.append(cmd)  # type: ignore[method-assign]
        _slow_reflex(agent, 20.0)

        async def run() -> None:
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            await agent.shutdown()

        asyncio.run(run())
        assert agent.reflex_watchdog.tripped is True
        assert len(acts) == 1


# ---------------------------------------------------------------------------
# the exit question
# ---------------------------------------------------------------------------


class TestExitQuestion:
    def test_over_budget_fires_once_with_a_valid_zero_command(self) -> None:
        watchdog, clock = _watchdog(dof=2)
        watchdog.record_tick()
        clock.advance_ms(15.0)
        assert watchdog.check() is False
        assert watchdog.fires == 1
        assert torch.equal(watchdog.stop_command.command, torch.zeros(2))
        # a second check of the same overrun stays quiet
        assert watchdog.check() is False
        assert watchdog.fires == 1

    def test_healthy_tick_stays_silent(self) -> None:
        watchdog, clock = _watchdog(dof=2)
        for _ in range(10):
            watchdog.record_tick()
            clock.advance_ms(1.0)
            assert watchdog.check() is True
        assert watchdog.tripped is False
        assert watchdog.fires == 0
        assert watchdog.misses == 0
