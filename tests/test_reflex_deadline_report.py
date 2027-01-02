"""Tests for the read-only reflex deadline report (DEP-072, direction 15 P0).

``Agent.tick`` measures its own work with an injectable clock and compares it
with ``ReflexConfig.max_latency_ms``.  These tests pin:

* the report contract (``tick``, ``work_s``, ``period_s``, ``budget_s``,
  ``overrun``) and that ``period_s`` is the start-to-start interval that ended
  when the tick began (``None`` on the first tick);
* the boundary: ``overrun`` is strict (``work_s > budget_s``);
* lifetime counters (``overrun_count``, ``max_work_s``) survive the bounded
  history, and ``last_report`` / ``reports`` / ``summarize()`` read them;
* ``ReflexConfig.max_latency_ms`` is the budget (first reader);
* ``Agent.tick`` records a report per executed tick and nothing when the tick
  is skipped — the slow path is flagged, the idle path is not.
"""

from __future__ import annotations

import asyncio
import pathlib
from dataclasses import FrozenInstanceError

import pytest

from isonome.core.agent import Agent
from isonome.core.config import AppConfig, BridgeConfig, ReflexConfig, SomaConfig
from isonome.core.reflex_deadline import (
    DEFAULT_HISTORY,
    ReflexDeadlineMonitor,
    ReflexDeadlineReport,
)
from isonome.core.safety import AgentMode

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF = REPO / "examples" / "robot_arm.urdf"


class FakeClock:
    """Deterministic monotonic clock for deadline arithmetic."""

    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _make_agent() -> Agent:
    cfg = AppConfig(
        agent_name="deadline_test",
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


# ---------------------------------------------------------------------------
# report contract
# ---------------------------------------------------------------------------


class TestReportContract:
    def test_first_tick_has_no_period(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.004)
        report = monitor.end()
        assert report.tick == 1
        assert report.work_s == pytest.approx(0.004)
        assert report.period_s is None
        assert report.budget_s == pytest.approx(0.010)
        assert report.overrun is False

    def test_period_is_start_to_start(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.004)
        monitor.end()
        clock.advance(0.006)  # the sleep between ticks
        monitor.begin()
        clock.advance(0.004)
        second = monitor.end()
        assert second.tick == 2
        # start-to-start: the 4 ms work + the 6 ms sleep of the first tick
        assert second.period_s == pytest.approx(0.010)
        assert second.work_s == pytest.approx(0.004)
        assert second.overrun is False

    def test_to_dict_is_plain_values(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.003)
        report = monitor.end()
        assert report.to_dict() == {
            "tick": 1,
            "work_s": pytest.approx(0.003),
            "period_s": None,
            "budget_s": pytest.approx(0.010),
            "overrun": False,
        }
        assert set(report.to_dict()) == {
            "tick",
            "work_s",
            "period_s",
            "budget_s",
            "overrun",
        }

    def test_report_is_frozen(self) -> None:
        report = ReflexDeadlineReport(
            tick=1, work_s=0.0, period_s=None, budget_s=0.01, overrun=False
        )
        with pytest.raises(FrozenInstanceError):
            report.work_s = 1.0  # type: ignore[misc]

    def test_clock_going_backwards_clamps_to_zero(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(-0.002)
        report = monitor.end()
        assert report.work_s == 0.0
        assert report.overrun is False


# ---------------------------------------------------------------------------
# overrun boundary
# ---------------------------------------------------------------------------


class TestOverrun:
    def test_work_equal_to_budget_is_not_an_overrun(self) -> None:
        # 0.5 is exact in binary, so the boundary is tested without fp noise
        clock = FakeClock(start=0.0)
        monitor = ReflexDeadlineMonitor(budget_s=0.5, clock=clock)
        monitor.begin()
        clock.advance(0.5)
        assert monitor.end().overrun is False
        assert monitor.overrun_count == 0

    def test_work_over_budget_is_an_overrun(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.0101)
        report = monitor.end()
        assert report.overrun is True
        assert monitor.overrun_count == 1

    def test_slow_and_idle_ticks_are_distinguished(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        flags = []
        for work in (0.0015, 0.027, 0.0014, 0.031, 0.0016):
            monitor.begin()
            clock.advance(work)
            flags.append(monitor.end().overrun)
            clock.advance(0.010)
        assert flags == [False, True, False, True, False]
        assert monitor.overrun_count == 2
        assert monitor.max_work_s == pytest.approx(0.031)


# ---------------------------------------------------------------------------
# counters, history, summary
# ---------------------------------------------------------------------------


class TestCounters:
    def test_max_work_s_keeps_the_longest_tick(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        for work in (0.002, 0.030, 0.005):
            monitor.begin()
            clock.advance(work)
            monitor.end()
        assert monitor.max_work_s == pytest.approx(0.030)

    def test_history_is_bounded_but_counters_are_lifetime(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock, history=2)
        for work in (0.030, 0.001, 0.030, 0.001, 0.001):
            monitor.begin()
            clock.advance(work)
            monitor.end()
        assert monitor.tick == 5
        assert len(monitor.reports) == 2
        assert [r.tick for r in monitor.reports] == [4, 5]
        assert monitor.overrun_count == 2
        assert monitor.max_work_s == pytest.approx(0.030)
        assert monitor.last_report is not None
        assert monitor.last_report.tick == 5

    def test_summarize_reads_counters_and_window(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.002)
        monitor.end()
        clock.advance(0.008)
        monitor.begin()
        clock.advance(0.025)
        monitor.end()
        summary = monitor.summarize()
        assert summary["ticks"] == 2
        assert summary["retained"] == 2
        assert summary["overrun_count"] == 1
        assert summary["overrun_fraction"] == pytest.approx(0.5)
        assert summary["budget_s"] == pytest.approx(0.010)
        assert summary["max_work_s"] == pytest.approx(0.025)
        assert summary["mean_work_s"] == pytest.approx(0.0135)
        assert summary["mean_period_s"] == pytest.approx(0.010)
        assert summary["effective_hz"] == pytest.approx(100.0)

    def test_summarize_before_any_tick(self) -> None:
        monitor = ReflexDeadlineMonitor(clock=FakeClock())
        summary = monitor.summarize()
        assert summary["ticks"] == 0
        assert summary["overrun_count"] == 0
        assert summary["overrun_fraction"] == 0.0
        assert summary["max_work_s"] == 0.0
        assert summary["mean_work_s"] is None
        assert summary["mean_period_s"] is None
        assert summary["effective_hz"] is None
        assert monitor.last_report is None

    def test_reset_clears_everything(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.030)
        monitor.end()
        monitor.reset()
        assert monitor.tick == 0
        assert monitor.overrun_count == 0
        assert monitor.max_work_s == 0.0
        assert monitor.reports == ()
        assert monitor.last_report is None
        monitor.begin()
        clock.advance(0.001)
        assert monitor.end().tick == 1

    def test_end_without_begin_raises(self) -> None:
        monitor = ReflexDeadlineMonitor(clock=FakeClock())
        with pytest.raises(RuntimeError):
            monitor.end()

    def test_begin_without_end_restarts_the_period_reference(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor(budget_s=0.010, clock=clock)
        monitor.begin()
        clock.advance(0.020)
        monitor.begin()  # the first begin never closed
        clock.advance(0.003)
        report = monitor.end()
        assert report.tick == 1
        assert report.period_s == pytest.approx(0.020)
        assert report.work_s == pytest.approx(0.003)

    def test_history_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            ReflexDeadlineMonitor(history=0)

    def test_default_history_is_one_thousand(self) -> None:
        assert DEFAULT_HISTORY == 1024
        monitor = ReflexDeadlineMonitor(clock=FakeClock())
        assert monitor._reports.maxlen == 1024


# ---------------------------------------------------------------------------
# config: max_latency_ms is the budget
# ---------------------------------------------------------------------------


class TestFromConfig:
    def test_default_config_is_a_10ms_budget(self) -> None:
        monitor = ReflexDeadlineMonitor.from_config(ReflexConfig())
        assert monitor.budget_s == pytest.approx(0.010)

    def test_budget_follows_the_declared_latency(self) -> None:
        monitor = ReflexDeadlineMonitor.from_config(ReflexConfig(max_latency_ms=25.0))
        assert monitor.budget_s == pytest.approx(0.025)

    def test_clock_and_history_are_passed_through(self) -> None:
        clock = FakeClock()
        monitor = ReflexDeadlineMonitor.from_config(
            ReflexConfig(), clock=clock, history=4
        )
        assert monitor._clock is clock
        monitor.begin()
        clock.advance(0.012)
        assert monitor.end().overrun is True

    def test_config_import_is_annotation_only(self) -> None:
        import inspect

        from isonome.core import reflex_deadline

        src = inspect.getsource(reflex_deadline)
        assert "if TYPE_CHECKING:" in src
        assert src.index("if TYPE_CHECKING:") < src.index("from isonome.core.config import")


# ---------------------------------------------------------------------------
# agent wiring
# ---------------------------------------------------------------------------


class TestAgentWiring:
    def test_agent_has_a_monitor_with_the_config_budget(self) -> None:
        agent = _make_agent()
        assert isinstance(agent.deadline, ReflexDeadlineMonitor)
        assert agent.deadline.budget_s == pytest.approx(0.010)
        assert agent.deadline.tick == 0
        assert agent.deadline.overrun_count == 0

    def test_tick_records_a_report(self) -> None:
        async def run() -> tuple:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            await agent.tick()
            report = agent.deadline.last_report
            await agent.shutdown()
            return agent, report

        _agent, report = asyncio.run(run())
        assert report is not None
        assert report.tick == 1
        assert report.budget_s == pytest.approx(0.010)
        assert report.work_s > 0.0
        assert report.overrun is False
        assert report.period_s is None

    def test_skipped_tick_records_nothing(self) -> None:
        async def run() -> tuple:
            agent = _make_agent()
            await agent.boot()
            await agent.tick()  # IDLE: can_execute() is False
            idle_ticks = agent.deadline.tick
            agent.mode = AgentMode.RUNTIME
            await agent.shutdown()
            await agent.tick()  # not running
            return idle_ticks, agent.deadline.tick

        idle_ticks, after_shutdown = asyncio.run(run())
        assert idle_ticks == 0
        assert after_shutdown == 0

    def test_slow_tick_is_flagged_as_overrun(self) -> None:
        async def run() -> object:
            agent = _make_agent()
            await agent.boot()
            agent.mode = AgentMode.RUNTIME
            original = agent.jepa.deliberate

            async def slow_deliberate(raw, prompt, advice):
                await asyncio.sleep(0.025)
                return await original(raw, prompt, advice)

            agent.jepa.deliberate = slow_deliberate
            await agent.tick()
            report = agent.deadline.last_report
            await agent.shutdown()
            return report

        report = asyncio.run(run())
        assert report is not None
        assert report.work_s >= 0.025
        assert report.overrun is True

    def test_loop_run_records_periods(self) -> None:
        async def run() -> object:
            agent = _make_agent()
            await agent.run(duration_s=0.08)
            return agent.deadline

        monitor = asyncio.run(run())
        assert monitor.tick >= 2
        reports = monitor.reports
        assert reports[0].period_s is None
        assert all(r.period_s is not None and r.period_s > 0 for r in reports[1:])
        assert monitor.overrun_count == 0
