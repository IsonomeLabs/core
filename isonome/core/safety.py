"""Isonome v0.2 Core Safety.

SafetyGovernor gates execution and kernel loading based on agent mode.
EmergencyStop bypasses all layers.

ReflexWatchdog measures the reflex work of one tick against the declared
latency budget (``ReflexConfig.max_latency_ms``) and latches a zero stop
command on the first miss (DEP-075).  It lives here, not in the deprecated
``isonome.safety`` package, because ``Agent.tick`` arms it.

DeliveryPolicy is the separate decision of *when* a latched stop is delivered
(DEP-080): a cold first tick misses the budget on a healthy agent, so one miss
is not a stop — ``Agent.tick`` asks the policy and delivers the one zero
command through ``Agent._deliver_stop``.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING

from isonome.utils.logging import get_layer_logger

if TYPE_CHECKING:
    from isonome.core.state import MotorCommand


class AgentMode(str, Enum):
    BOOT = "boot"
    CALIBRATING = "calibrating"
    RUNTIME = "runtime"
    IDLE = "idle"
    SAFE_STOP = "safe_stop"


class EmergencyStop(Exception):
    """Exception that bypasses all layers and stops the robot immediately."""

    pass


class SafetyGovernor:
    """Gates execution and kernel loading based on agent lifecycle mode."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self._logger = get_layer_logger("safety.governor")

    def can_execute(self) -> bool:
        """Return True if the agent is allowed to execute motor commands."""
        return self.agent.mode in {AgentMode.RUNTIME, AgentMode.CALIBRATING}

    def can_load_kernel(self) -> bool:
        """Return True if the agent is allowed to load a kernel."""
        return self.agent.mode in {AgentMode.BOOT, AgentMode.IDLE}

    def emergency_stop(self) -> None:
        """Trigger emergency stop. Sets agent mode to SAFE_STOP and kills reflex."""
        self._logger.critical("safety_emergency_stop_triggered")
        self.agent.mode = AgentMode.SAFE_STOP
        self.agent.reflex.kill()


class ReflexWatchdog:
    """Deadline watchdog for the reflex work of one tick (DEP-075).

    Armed *around* the work it watches: ``record_tick()`` marks the start of
    the reflex work and ``check()`` the end, measured against
    ``max_latency_ms``.  The quantity is therefore a **latency** (one tick's
    reflex work), not the period between two ticks — a 100 Hz loop's 10 ms
    period would sit on the budget by construction, which is why the
    record/check pair is documented as start/end and not as "last tick".

    ``check()`` returns True while the work is inside the budget and stays
    silent (no log, no state change).  On the first miss it **fires once**:
    the miss is counted, the deadline is logged at critical, and
    ``emergency_stop()`` latches a zero ``MotorCommand`` (``stop_command``).
    A later check on the same trip returns False without firing again;
    ``reset()`` is the manual re-arm.

    The clock is injectable (``clock``) so the deadline can be exercised
    without sleeping.  ``dof`` is the body width the zero command must have;
    without it the stop cannot be built, and ``check()`` records the miss with
    ``stop_error`` set (``fires`` stays 0) rather than inventing a width.
    """

    def __init__(
        self,
        max_latency_ms: float = 10.0,
        *,
        dof: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_latency_ms = float(max_latency_ms)
        self._dof = dof
        self._clock = clock
        self._logger = get_layer_logger("safety.watchdog")
        self._armed_at: float | None = None
        self._last_latency_ms: float | None = None
        self._tripped = False
        self._misses = 0
        self._fires = 0
        self._stop_command: MotorCommand | None = None
        self._stop_error: str | None = None

    @property
    def max_latency_ms(self) -> float:
        """Declared budget for one tick's reflex work, in milliseconds."""
        return self._max_latency_ms

    @property
    def dof(self) -> int | None:
        """Body width of the stop command, or None when the body is unknown."""
        return self._dof

    @property
    def armed(self) -> bool:
        """True while a recorded start has not been checked yet."""
        return self._armed_at is not None

    @property
    def last_latency_ms(self) -> float | None:
        """Elapsed work time of the last ``check()``, or None before one."""
        return self._last_latency_ms

    @property
    def tripped(self) -> bool:
        """True once a deadline miss has latched (sticky until ``reset``)."""
        return self._tripped

    @property
    def is_emergency(self) -> bool:
        """Backward-compatible alias of ``tripped``."""
        return self._tripped

    @property
    def misses(self) -> int:
        """Number of ``check()`` calls that came back over budget."""
        return self._misses

    @property
    def fires(self) -> int:
        """Number of stop commands issued — latched, so 0 or 1."""
        return self._fires

    @property
    def stop_command(self) -> MotorCommand | None:
        """The latched zero command, or None while no stop was built."""
        return self._stop_command

    @property
    def stop_error(self) -> str | None:
        """Why no zero command could be built on the trip, if it could not."""
        return self._stop_error

    def record_tick(self) -> None:
        """Mark the start of the reflex work that ``check()`` will judge."""
        self._armed_at = self._clock()

    def check(self) -> bool:
        """True if the work is inside the budget; False on a miss.

        A healthy check is silent.  The first miss fires once: it is logged,
        the trip is latched and the zero stop command is built when a ``dof``
        is known.
        """
        if self._armed_at is None:
            return True
        latency_ms = (self._clock() - self._armed_at) * 1000.0
        self._last_latency_ms = latency_ms
        if latency_ms <= self._max_latency_ms:
            return True
        self._misses += 1
        if self._tripped:
            return False
        self._logger.critical(
            "watchdog_deadline_missed",
            extra={"latency_ms": latency_ms, "budget_ms": self._max_latency_ms},
        )
        try:
            self.emergency_stop()
        except ValueError as exc:
            self._tripped = True
            self._stop_error = str(exc)
            self._logger.critical("watchdog_stop_unavailable", extra={"error": str(exc)})
        return False

    def emergency_stop(self, dof: int | None = None) -> MotorCommand:
        """Return the zero stop command and latch the trip (idempotent).

        A stop is a latch, not a repeat: the first call builds the zero
        command and later calls return the same object.  Needs a body width —
        ``dof`` here, else the ``dof`` given to the constructor.  Without one
        this raises ``ValueError`` naming the missing width instead of
        guessing a command shape.
        """
        if self._stop_command is not None:
            return self._stop_command
        width = dof if dof is not None else self._dof
        if width is None or width <= 0:
            raise ValueError(
                "ReflexWatchdog.emergency_stop needs a dof: pass dof= to the "
                "stop or construct the watchdog with dof=<body width>"
            )
        import torch

        from isonome.core.state import MotorCommand

        self._tripped = True
        self._stop_command = MotorCommand(command=torch.zeros(width))
        self._fires += 1
        self._logger.critical("watchdog_emergency_stop", extra={"dof": width})
        return self._stop_command

    def reset(self) -> None:
        """Clear the trip and all readings (manual re-arm after a stop)."""
        self._armed_at = None
        self._last_latency_ms = None
        self._tripped = False
        self._misses = 0
        self._fires = 0
        self._stop_command = None
        self._stop_error = None
        self._logger.info("watchdog_reset")


class DeliveryPolicy:
    """When a watchdog miss becomes a delivered stop (DEP-080).

    The watchdog is a detector: the first miss latches a stop command and
    nothing else happens.  ``DeliveryPolicy`` is the separate decision — one
    miss is not a stop, because a **cold** first tick measures 35.8 ms against
    the 10 ms budget while a steady-state idle tick measures 1.01 ms (measured,
    direction 15).  A policy that delivered on that first miss would stop a
    healthy agent on start-up.

    The unit is one **observation**: one armed ``record_tick()``/``check()``
    pair.  With the chunk cursor (DEP-073) the watchdog is armed once per chunk
    load, so consecutive observations are consecutive chunk loads, not
    consecutive ticks — the reflex work only recurs when a new chunk is
    interpolated.

    Two rules, both counted over observations:

    * **warm-up** — the first ``warmup_ticks`` observations cannot deliver and
      are not evidence in either direction (a slow warm-up does not arm the
      run, a fast one does not break it);
    * **consecutive misses** — the stop is delivered on the
      ``consecutive_misses``-th over-budget observation in a row; an
      observation inside the budget resets the run.

    ``observe(miss)`` returns True exactly once, on the observation that
    decides the stop; afterwards the decision is latched and further calls
    return False until ``reset()`` (the manual re-arm, ``Agent.clear_stop``).
    """

    def __init__(self, consecutive_misses: int = 2, warmup_ticks: int = 1) -> None:
        if consecutive_misses < 1:
            raise ValueError(
                "DeliveryPolicy.consecutive_misses must be >= 1 — a policy that "
                "delivers on zero misses would stop a healthy agent"
            )
        if warmup_ticks < 0:
            raise ValueError("DeliveryPolicy.warmup_ticks must be >= 0")
        self._required = int(consecutive_misses)
        self._warmup_ticks = int(warmup_ticks)
        self._logger = get_layer_logger("safety.delivery")
        self._observations = 0
        self._consecutive = 0
        self._warmup_remaining = int(warmup_ticks)
        self._delivered_at: int | None = None

    @property
    def consecutive_misses(self) -> int:
        """Over-budget observations in a row required before the stop."""
        return self._required

    @property
    def warmup_ticks(self) -> int:
        """Observations excluded from the decision (the cold tick)."""
        return self._warmup_ticks

    @property
    def observations(self) -> int:
        """Observations seen so far (armed record/check pairs)."""
        return self._observations

    @property
    def consecutive(self) -> int:
        """Current run of over-budget observations (0 when inside budget)."""
        return self._consecutive

    @property
    def warmup_remaining(self) -> int:
        """Warm-up observations still to be excluded."""
        return self._warmup_remaining

    @property
    def delivered(self) -> bool:
        """True once the policy has decided to deliver the stop."""
        return self._delivered_at is not None

    @property
    def delivered_at(self) -> int | None:
        """Observation number (1-based) that decided the stop, or None."""
        return self._delivered_at

    def observe(self, miss: bool) -> bool:
        """Record one observation; True when the stop must be delivered now."""
        self._observations += 1
        if self._warmup_remaining > 0:
            self._warmup_remaining -= 1
            return False
        self._consecutive = self._consecutive + 1 if miss else 0
        if self._delivered_at is not None:
            return False
        if self._consecutive >= self._required:
            self._delivered_at = self._observations
            self._logger.critical(
                "delivery_policy_stop_decided",
                extra={
                    "consecutive_misses": self._consecutive,
                    "observation": self._observations,
                },
            )
            return True
        return False

    def summarize(self) -> dict[str, object]:
        """Plain-data view of the policy's state (for probes and panels)."""
        return {
            "consecutive_misses": self._required,
            "warmup_ticks": self._warmup_ticks,
            "observations": self._observations,
            "consecutive": self._consecutive,
            "warmup_remaining": self._warmup_remaining,
            "delivered": self.delivered,
            "delivered_at": self._delivered_at,
        }

    def reset(self) -> None:
        """Re-arm: clear the streak, the delivered latch and the warm-up."""
        self._observations = 0
        self._consecutive = 0
        self._warmup_remaining = self._warmup_ticks
        self._delivered_at = None
        self._logger.info("delivery_policy_reset")
