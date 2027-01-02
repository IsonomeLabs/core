"""Reflex Layer — interpolation, safety enforcement, and execution.

Orchestrates: interpolate → enforce → execute at control frequency.
"""
from __future__ import annotations

from typing import Iterator, List

import torch

from isonome.core.layers.base import LayerBase
from isonome.core.state import (
    CorrectedMotorCommand,
    JointLimits,
    MotorCommand,
    MotorCommandChunk,
    SafeMotorCommand,
)
from isonome.utils.logging import get_layer_logger


class ActionInterpolator:
    """Interpolate a low-frequency policy chunk to high-frequency control commands."""

    def __init__(self, control_freq: float = 100.0, policy_freq: float = 1.0) -> None:
        self.ratio = int(control_freq / policy_freq)
        if self.ratio < 1:
            self.ratio = 1

    def interpolate(self, chunk: MotorCommandChunk) -> Iterator[MotorCommand]:
        """Yield exactly ``chunk_size * ratio`` commands, ending on the last waypoint.

        Segment ``i`` covers samples ``[i * ratio, (i + 1) * ratio)`` with
        ``alpha = step / ratio`` between waypoint ``i`` and waypoint ``i + 1``;
        the final waypoint is held for its own ``ratio`` samples.  Every
        waypoint is therefore emitted and the last command equals the chunk's
        last waypoint (DEP-073: previously alpha stopped at ``(ratio - 1) /
        ratio``, the stream was ``(n - 1) * ratio`` long and the last waypoint
        was never commanded).
        """
        commands = chunk.commands  # [chunk_size, robot_dof]
        if commands.shape[0] == 1:
            for _ in range(self.ratio):
                yield MotorCommand(command=commands[0])
            return

        n = commands.shape[0]
        for i in range(n):
            start = commands[i]
            # the last waypoint is held: start == end for the final segment
            end = commands[i + 1] if i + 1 < n else commands[i]
            for step in range(self.ratio):
                alpha = step / self.ratio
                interp = start + alpha * (end - start)
                yield MotorCommand(command=interp)


class DofMismatchError(ValueError):
    """The command and the joint limits do not have the same number of joints.

    A safety check that cannot be applied must fail closed: the enforcer raises
    this instead of returning the command unclamped with ``was_clamped False``
    (DEP-074).  The message names both dof counts and says the command was
    refused.
    """


class SafetyEnforcer:
    """Clamp commands to joint limits, bound their rate, check emergency stop.

    Two separate safety functions (DEP-074):

    * **position** — the stateless box clamp (``lower``/``upper``), unchanged;
    * **rate** — a stateful per-tick delta bound derived from
      ``JointLimits.max_velocity`` (units/s) times the control period ``dt``.
      The reference is the previous *commanded* value; the first call only
      establishes it, so no rate clamp is applied to a command with no
      predecessor.  The candidate is rate-clamped first and position-clamped
      second (a position clamp can only shorten a step from a previous command
      that is itself inside the box, so both bounds hold).

    With ``max_velocity=None`` the enforcer keeps no state and its output is
    bit-identical to the pre-074 enforcer.  A dof mismatch raises
    :class:`DofMismatchError`.
    """

    def __init__(self) -> None:
        self._previous: torch.Tensor | None = None

    def reset(self) -> None:
        """Forget the previous command (the rate reference)."""
        self._previous = None

    @property
    def previous_command(self) -> torch.Tensor | None:
        """The last command this enforcer returned, or ``None`` before one."""
        return None if self._previous is None else self._previous.clone()

    def enforce(
        self,
        cmd: MotorCommand,
        joint_limits: JointLimits | None,
        dt: float | None = None,
    ) -> SafeMotorCommand:
        """Clamp to joint limits and return a SafeMotorCommand.

        ``dt`` is the control period in seconds; it is required when
        ``joint_limits.max_velocity`` declares a rate bound (the enforcer does
        not guess a frequency).  Raises :class:`DofMismatchError` when the
        command's dof differs from the limits'.
        """
        command = cmd.command.clone()
        was_clamped = False
        clamp_reason: str | None = None
        rate_active = False

        if joint_limits is not None:
            lower = joint_limits.lower
            upper = joint_limits.upper
            if command.shape != lower.shape:
                raise DofMismatchError(
                    f"refusing command: {command.shape[0]} joints vs "
                    f"{lower.shape[0]} in the limits (no clamp applied)"
                )
            max_velocity = joint_limits.max_velocity
            if max_velocity is not None:
                if dt is None:
                    raise ValueError(
                        "max_velocity declares a rate bound; pass dt (the "
                        "control period in seconds) to enforce it"
                    )
                if dt <= 0:
                    raise ValueError(f"dt must be positive, got {dt}")
                if max_velocity.shape != lower.shape:
                    raise DofMismatchError(
                        f"refusing command: max_velocity has "
                        f"{max_velocity.shape[0]} joints vs {lower.shape[0]} "
                        f"in the limits"
                    )
                rate_active = True
                reference = self._previous
                if reference is not None and reference.shape == command.shape:
                    max_delta = max_velocity * dt
                    bounded = torch.clamp(
                        command, reference - max_delta, reference + max_delta
                    )
                    if not torch.equal(bounded, command):
                        was_clamped = True
                        clamp_reason = "rate"
                    command = bounded
            clamped = torch.clamp(command, lower, upper)
            if not torch.equal(clamped, command):
                was_clamped = True
                clamp_reason = (
                    "position" if clamp_reason is None else f"{clamp_reason}+position"
                )
            command = clamped
            if rate_active:
                self._previous = command.clone()

        return SafeMotorCommand(
            command=command,
            was_clamped=was_clamped,
            emergency_stop=False,
            clamp_reason=clamp_reason,
        )


class EmergencyStop(Exception):
    """Bypasses all layers and stops the robot immediately."""

    pass


class ReflexLayer(LayerBase):
    """Hard real-time reactive control. Runs at ~100Hz.

    Orchestrates interpolation → safety enforcement → execution.
    """

    def __init__(
        self,
        frequency_hz: float = 100.0,
        control_freq: float = 100.0,
        policy_freq: float = 1.0,
    ) -> None:
        super().__init__(name="reflex", frequency_hz=frequency_hz)
        self._interpolator = ActionInterpolator(control_freq, policy_freq)
        self._control_dt = 1.0 / control_freq if control_freq > 0 else None
        self._enforcer = SafetyEnforcer()
        self._joint_limits: JointLimits | None = None
        self._emergency_stop = False
        self._logger = get_layer_logger("reflex")

    def set_joint_limits(self, limits: JointLimits) -> None:
        self._joint_limits = limits

    def process(
        self, corrected_chunk: CorrectedMotorCommand
    ) -> List[SafeMotorCommand]:
        """Interpolate, enforce safety, and return safe commands."""
        if self._emergency_stop:
            raise EmergencyStop("Emergency stop is active")

        chunk = MotorCommandChunk(commands=corrected_chunk.commands)
        safe_commands: List[SafeMotorCommand] = []
        for cmd in self._interpolator.interpolate(chunk):
            safe = self._enforcer.enforce(cmd, self._joint_limits, dt=self._control_dt)
            if safe.emergency_stop:
                raise EmergencyStop("Safety enforcer triggered emergency stop")
            safe_commands.append(safe)
        return safe_commands

    def kill(self) -> None:
        """Trigger emergency stop."""
        self._emergency_stop = True
        self._logger.critical("reflex_emergency_stop_activated")

    def reset_emergency_stop(self) -> None:
        """Clear emergency stop (requires manual reset)."""
        self._emergency_stop = False
        self._logger.info("reflex_emergency_stop_reset")

    async def on_boot(self) -> None:
        self._logger.info("reflex_layer_booting")

    async def on_tick(self) -> None:
        pass  # tick logic driven externally by agent.py

    async def on_shutdown(self) -> None:
        self._logger.info("reflex_layer_shutdown")
