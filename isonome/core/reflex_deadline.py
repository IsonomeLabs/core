"""Reflex deadline accounting — a read-only report of work against the budget.

``Agent.tick`` measures its own duration with an injectable clock and compares
it with the declared budget ``ReflexConfig.max_latency_ms`` (DEP-072).  Nothing
in the loop consumes the report: the schedule, the sleep and the command path
are unchanged, and an overrun changes no behaviour.  The report exists so that
a slow tick is *visible* — an overrun is counted and its work recorded instead
of being silently absorbed into the next period.

The period a report carries is the start-to-start interval that *ended* when
that tick began.  A period cannot be known until it has elapsed, so the
``period_s`` on a report belongs to the previous tick's work; the first tick
has ``period_s is None``.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation only — core.config has no torch dependency
    from isonome.core.config import ReflexConfig

#: Reports retained for inspection.  At 100 Hz this is ~10 s of history; the
#: counters (``tick``, ``overrun_count``, ``max_work_s``) are never truncated.
DEFAULT_HISTORY = 1024


@dataclass(frozen=True)
class ReflexDeadlineReport:
    """One tick's deadline arithmetic.

    Attributes:
        tick: 1-based ordinal of the measured tick.
        work_s: measured duration of the tick (begin → end).
        period_s: start-to-start interval that ended when this tick began;
            ``None`` on the first tick (no previous start to measure from).
        budget_s: declared budget the work is compared with.
        overrun: ``work_s > budget_s``.
    """

    tick: int
    work_s: float
    period_s: float | None
    budget_s: float
    overrun: bool

    def to_dict(self) -> dict[str, object]:
        """Return the report as plain JSON-safe values."""
        return {
            "tick": self.tick,
            "work_s": self.work_s,
            "period_s": self.period_s,
            "budget_s": self.budget_s,
            "overrun": self.overrun,
        }


class ReflexDeadlineMonitor:
    """Count each tick's work against a declared budget.  Read-only.

    Usage mirrors a deadline check::

        monitor.begin()
        ... the tick's work ...
        report = monitor.end()
    """

    def __init__(
        self,
        budget_s: float = 0.010,
        clock: Callable[[], float] | None = None,
        history: int = DEFAULT_HISTORY,
    ) -> None:
        """Create a monitor.

        Args:
            budget_s: per-tick budget in seconds.  A tick whose measured work
                exceeds it is an overrun.
            clock: callable returning seconds (default ``time.monotonic``).
                Injected so tests and probes can drive the deadline without
                sleeping.
            history: number of reports retained (must be >= 1).
        """
        if history < 1:
            raise ValueError("history must be >= 1")
        self._budget_s = float(budget_s)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._reports: deque[ReflexDeadlineReport] = deque(maxlen=history)
        self._tick = 0
        self._open_start: float | None = None
        self._last_begin: float | None = None
        self._previous_begin: float | None = None
        self._overrun_count = 0
        self._max_work_s = 0.0

    @classmethod
    def from_config(
        cls,
        config: ReflexConfig,
        *,
        clock: Callable[[], float] | None = None,
        history: int = DEFAULT_HISTORY,
    ) -> ReflexDeadlineMonitor:
        """Build a monitor with budget ``ReflexConfig.max_latency_ms``.

        This is the first reader of ``max_latency_ms``: the declared latency
        becomes the budget the measured work is compared against.
        """
        return cls(
            budget_s=config.max_latency_ms / 1000.0,
            clock=clock,
            history=history,
        )

    # ------------------------------------------------------------------ state

    @property
    def budget_s(self) -> float:
        """Per-tick budget in seconds."""
        return self._budget_s

    @property
    def tick(self) -> int:
        """Number of completed (measured) ticks."""
        return self._tick

    @property
    def overrun_count(self) -> int:
        """Ticks whose work exceeded the budget."""
        return self._overrun_count

    @property
    def max_work_s(self) -> float:
        """Longest measured tick work seen (0.0 before the first tick)."""
        return self._max_work_s

    @property
    def last_report(self) -> ReflexDeadlineReport | None:
        """Most recent report, or ``None`` before the first tick."""
        return self._reports[-1] if self._reports else None

    @property
    def reports(self) -> tuple[ReflexDeadlineReport, ...]:
        """Retained reports, oldest first."""
        return tuple(self._reports)

    # ------------------------------------------------------------------- marks

    def begin(self) -> None:
        """Record the start of a tick's work."""
        now = self._clock()
        self._previous_begin = self._last_begin
        self._last_begin = now
        self._open_start = now

    def end(self) -> ReflexDeadlineReport:
        """Close the current tick, record its report, and return it."""
        if self._open_start is None:
            raise RuntimeError("end() called without a matching begin()")
        now = self._clock()
        work_s = max(0.0, now - self._open_start)
        period_s = (
            None
            if self._previous_begin is None
            else max(0.0, self._open_start - self._previous_begin)
        )
        overrun = work_s > self._budget_s
        self._tick += 1
        report = ReflexDeadlineReport(
            tick=self._tick,
            work_s=work_s,
            period_s=period_s,
            budget_s=self._budget_s,
            overrun=overrun,
        )
        self._reports.append(report)
        if overrun:
            self._overrun_count += 1
        self._max_work_s = max(self._max_work_s, work_s)
        self._open_start = None
        return report

    def reset(self) -> None:
        """Clear counters and retained reports."""
        self._reports.clear()
        self._tick = 0
        self._open_start = None
        self._last_begin = None
        self._previous_begin = None
        self._overrun_count = 0
        self._max_work_s = 0.0

    # ---------------------------------------------------------------- summary

    def summarize(self) -> dict[str, object]:
        """Summarise the retained window plus the lifetime counters."""
        reports = tuple(self._reports)
        periods = [r.period_s for r in reports if r.period_s is not None]
        works = [r.work_s for r in reports]
        mean_period = sum(periods) / len(periods) if periods else None
        return {
            "ticks": self._tick,
            "retained": len(reports),
            "overrun_count": self._overrun_count,
            "overrun_fraction": (
                self._overrun_count / self._tick if self._tick else 0.0
            ),
            "budget_s": self._budget_s,
            "max_work_s": self._max_work_s,
            "mean_work_s": (sum(works) / len(works)) if works else None,
            "mean_period_s": mean_period,
            "effective_hz": (1.0 / mean_period) if mean_period else None,
        }


__all__ = ["DEFAULT_HISTORY", "ReflexDeadlineMonitor", "ReflexDeadlineReport"]
