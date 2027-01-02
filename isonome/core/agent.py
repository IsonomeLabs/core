"""Agent — Four-layer orchestrator for v0.2 Frozen Brain + Learned Nervous System.

Tick enforces the one-frame delay invariant:
  1. Read RAW state
  2. Cortex builds prompt from previous tick's discrepancy
  3. JEPA generates canonical intent from RAW state
  4. SomaKernel corrects canonical intent for THIS body
  5. Reflex interpolates to control frequency and enforces safety
  6. Execute
  7. Observe result for NEXT tick's discrepancy analysis
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import TYPE_CHECKING, Optional

from isonome.bridge.factory import build_body_bridge
from isonome.core.chunk_cursor import ChunkCursor
from isonome.core.config import AppConfig
from isonome.core.reflex_deadline import ReflexDeadlineMonitor
from isonome.core.safety import (
    AgentMode,
    DeliveryPolicy,
    EmergencyStop,
    ReflexWatchdog,
    SafetyGovernor,
)
from isonome.core.state import (
    CanonicalActionChunk,
    CorrectedMotorCommand,
    ExecutionResult,
    RawSensorState,
)
from isonome.utils.logging import get_layer_logger
from isonome.utils.optional_deps import torch as _torch

if TYPE_CHECKING:  # the layer stack is torch-backed; annotations only here
    from isonome.core.layers.cortex import CortexLayer
    from isonome.core.layers.jepa import JEPALayer
    from isonome.core.layers.plasticity import PlasticityLayer
    from isonome.core.layers.reflex import ReflexLayer
    from isonome.core.layers.soma import SomaLayer


def _import_layers():
    """Import the torch-backed layer stack on first construction.

    The four-layer kernel is implemented in torch, which is an optional
    (``vla``) dependency.  Importing it at module scope would make
    ``import isonome.core.agent`` fail on the declared install; instead the
    error is raised when an Agent is constructed and it names the extra
    (DEP-044).
    """
    _torch()  # raises MissingOptionalDependency naming the extra if absent
    from isonome.core.layers.cortex import CortexLayer
    from isonome.core.layers.jepa import JEPALayer
    from isonome.core.layers.plasticity import PlasticityLayer
    from isonome.core.layers.reflex import ReflexLayer
    from isonome.core.layers.soma import SomaLayer

    return SomaLayer, JEPALayer, CortexLayer, ReflexLayer, PlasticityLayer


class Agent:
    """Four-layer orchestrator — the framework kernel.

    Manages Soma → JEPA → Cortex → Reflex pipeline with strict invariants.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._logger = get_layer_logger(f"agent.{config.agent_name}")
        self._mode = AgentMode.BOOT

        SomaLayer, JEPALayer, CortexLayer, ReflexLayer, PlasticityLayer = (
            _import_layers()
        )

        # Body bridge — the integration point between core and sim/hardware
        self._body_bridge = build_body_bridge(config)

        # Core layers
        self.soma = SomaLayer(
            urdf_path=Path(config.soma.urdf_path) if config.soma.urdf_path else None,
            frequency_hz=config.reflex.frequency_hz,
            body_bridge=self._body_bridge,
        )
        self.jepa = JEPALayer(
            frequency_hz=config.jepa.frequency_hz,
            backend=config.jepa.backend,
            model_id=config.jepa.model_id,
        )
        self.cortex = CortexLayer(frequency_hz=config.cortex.frequency_hz)
        self.reflex = ReflexLayer(
            frequency_hz=config.reflex.frequency_hz,
            control_freq=config.reflex.control_freq_hz,
            policy_freq=config.reflex.policy_freq_hz,
        )
        self.plasticity = PlasticityLayer(
            kernel_dir=config.plasticity.kernel_dir,
        )

        # Safety
        self.safety = SafetyGovernor(self)
        # One stop per agent lifetime (DEP-076): the zero command is delivered
        # once, then latched so a second e-stop path cannot re-send it.
        self._stop_delivered = False

        # Timing state
        self._last_cortex_tick = 0.0
        self._running = False

        # Deadline accounting (DEP-072) — read-only report of each tick's work
        # against the declared latency budget (ReflexConfig).
        self.deadline = ReflexDeadlineMonitor.from_config(config.reflex)

        # Chunk playback (DEP-073) — plays an interpolated stream one command
        # per tick; a new chunk is interpolated only when the cursor is empty.
        self.chunk_cursor = ChunkCursor()

        # Deadline watchdog (DEP-075) — armed around the reflex work in tick()
        # with the declared latency budget; a miss latches a zero stop command.
        # The body width is only known once a URDF is parsed; without one the
        # watchdog still measures, but cannot build the stop.
        mapper = getattr(self.soma, "naive_mapper", None)
        self.reflex_watchdog = ReflexWatchdog(
            max_latency_ms=config.reflex.max_latency_ms,
            dof=getattr(mapper, "joint_count", None),
        )
        # Delivery policy (DEP-080) — when a latched stop is delivered: not on
        # the first miss (a cold first tick measures 35.8 ms against the 10 ms
        # budget on a healthy agent), but on the second consecutive over-budget
        # observation.  One observation is one armed record/check pair.
        self.stop_policy = DeliveryPolicy()

    @property
    def mode(self) -> AgentMode:
        return self._mode

    @mode.setter
    def mode(self, value: AgentMode) -> None:
        self._logger.info("agent_mode_change", extra={"from": self._mode.value, "to": value.value})
        self._mode = value

    async def boot(self) -> None:
        self.mode = AgentMode.BOOT
        for layer in (self.soma, self.jepa, self.cortex, self.reflex, self.plasticity):
            await layer.boot()
        self._running = True
        self.mode = AgentMode.IDLE

    async def shutdown(self) -> None:
        self._running = False
        for layer in (self.plasticity, self.cortex, self.jepa, self.reflex, self.soma):
            await layer.shutdown()
        # An e-stop is sticky (DEP-076): a clean shutdown returns to IDLE, but a
        # SAFE_STOP must stay readable as SAFE_STOP — "we stopped because
        # something tripped" is not the same state as "we were told to stop".
        if self.mode is not AgentMode.SAFE_STOP:
            self.mode = AgentMode.IDLE

    async def load_kernel(self, path: Optional[Path] = None) -> None:
        """Load a calibrated kernel, transitioning through CALIBRATING."""
        if not self.safety.can_load_kernel():
            raise RuntimeError(f"Cannot load kernel in mode {self.mode.value}")
        self.mode = AgentMode.CALIBRATING
        if path is None:
            if self._config.soma.kernel_path:
                path = Path(self._config.soma.kernel_path)
            else:
                robot_hash = self.soma._robot_hash()
                path = self.plasticity.kernel_path(robot_hash)
        self.soma.load_kernel(path)
        self.mode = AgentMode.RUNTIME

    async def tick(self) -> None:
        """Single tick of the agent loop.

        Enforces the invariant: JEPA never sees corrected or post-execution state.
        """
        if not self._running:
            return
        if not self.safety.can_execute():
            return

        # Deadline accounting (DEP-072): measure this tick's work against the
        # declared budget.  Read-only — the report is recorded, nothing reads
        # it back into the loop, and the schedule is unchanged.
        self.deadline.begin()
        try:
            # 1. Read RAW state (never corrected)
            raw_state = await self._async_perceive()

            # 2. Cortex builds prompt from previous tick's discrepancy
            advice = self.cortex.advise()
            prompt = self.cortex.build_prompt(raw_state, advice)

            # 3. JEPA generates canonical intent from RAW state
            #    INVARIANT: JEPA never sees corrected or post-execution state
            canonical_chunk = await self.jepa.deliberate(raw_state, prompt, advice)

            # 4. SomaKernel corrects canonical intent for THIS body
            #    If no calibrated kernel exists, fall back to naive mapping
            if self.soma.has_calibrated_kernel:
                corrected_chunk = self.soma.apply_kernel(canonical_chunk, raw_state)
            else:
                corrected_chunk = self._naive_map(canonical_chunk)

            # 5. Reflex interpolates to control frequency and enforces safety.
            #    A chunk is played by a cursor (DEP-073): the stream is
            #    interpolated once, when the cursor is empty, and each tick
            #    executes exactly one command from it.
            safe_commands: list = []
            if self.chunk_cursor.exhausted:
                # Armed deadline (DEP-075): record the start of the reflex work
                # and check the end against ReflexConfig.max_latency_ms.  A miss
                # latches a zero stop command on the watchdog; whether that
                # latch is *delivered* is the delivery policy's decision
                # (DEP-080): one miss is not a stop, because a cold first tick
                # measures 35.8 ms against a 10 ms budget and 1.01 ms
                # steady-state.  The policy counts observations — with the
                # chunk cursor (DEP-073) one per chunk load — and delivers on
                # the second consecutive over-budget observation after a
                # one-observation warm-up.
                self.reflex_watchdog.record_tick()
                safe_commands = self.reflex.process(corrected_chunk)
                inside_budget = self.reflex_watchdog.check()
                deliver = self.stop_policy.observe(miss=not inside_budget)
                if not inside_budget:
                    self._logger.critical(
                        "tick_reflex_over_budget",
                        extra={
                            "latency_ms": self.reflex_watchdog.last_latency_ms,
                            "budget_ms": self.reflex_watchdog.max_latency_ms,
                            "stop_command": self.reflex_watchdog.stop_command is not None,
                            "deliver_stop": deliver,
                        },
                    )
                if deliver:
                    # Stop here: the zero command goes out and the tick does
                    # not play the planned command after it.
                    self.mode = AgentMode.SAFE_STOP
                    await self._deliver_stop()
                    return

            # 6. Execute one command from the chunk cursor
            await self._async_act(safe_commands)

            # 7. Observe result for NEXT tick's discrepancy analysis
            execution_result = await self._async_observe_result()
            self.cortex.buffer.add(canonical_chunk, execution_result, raw_state)
        finally:
            self.deadline.end()

    async def _deliver_stop(self) -> bool:
        """Deliver the one zero command that stops the body (DEP-076).

        The stop command itself is the watchdog's latch (it already holds the
        body width from the URDF mapper and refuses to invent one): this method
        only sends it, once.  A second call is a no-op — an e-stop is a latch,
        not a repeat.  Without a body width the stop cannot be built; that is
        logged (``agent_stop_not_delivered``) and nothing is sent.
        """
        if self._stop_delivered:
            return False
        try:
            stop = self.reflex_watchdog.emergency_stop()
        except ValueError as exc:
            self._logger.critical("agent_stop_not_delivered", extra={"error": str(exc)})
            return False
        cmd = CorrectedMotorCommand(
            commands=stop.command.unsqueeze(0),
            robot_hash=self.soma._robot_hash(),
        )
        if self._body_bridge is not None and self._body_bridge.is_connected:
            await self._body_bridge.act(cmd)
        else:
            self.soma.act(cmd)
        self._stop_delivered = True
        self._logger.critical(
            "agent_stop_delivered", extra={"dof": int(stop.command.shape[-1])}
        )
        return True

    def clear_stop(self) -> bool:
        """Re-arm after a delivered or latched stop (DEP-080).

        The manual, symmetric half of the delivery policy: clears the one-shot
        stop latch (``_stop_delivered``), the watchdog trip and the policy's
        streak, and releases a reflex ``kill()`` (a governor e-stop sets one),
        then returns the mode to ``RUNTIME`` when it was ``SAFE_STOP``.  The
        next tick measures again from a fresh warm-up.

        Returns True when something was cleared, False when the agent was not
        stopped and had nothing latched.
        """
        latched = (
            self._stop_delivered
            or self.reflex_watchdog.tripped
            or self.mode is AgentMode.SAFE_STOP
        )
        if not latched:
            return False
        self._stop_delivered = False
        self.reflex_watchdog.reset()
        self.stop_policy.reset()
        self.reflex.reset_emergency_stop()
        if self.mode is AgentMode.SAFE_STOP:
            self.mode = AgentMode.RUNTIME
        self._logger.warning("agent_stop_cleared")
        return True

    async def _async_perceive(self) -> RawSensorState:
        """Async wrapper around soma.perceive() or the body bridge."""
        if self._body_bridge is not None and self._body_bridge.is_connected:
            return await self._body_bridge.perceive()
        return self.soma.perceive()

    def _naive_map(self, canonical_chunk: CanonicalActionChunk) -> CorrectedMotorCommand:
        """Fallback naive mapping when no calibrated kernel is loaded."""
        mapped = self.soma.naive_mapper.map(canonical_chunk.actions)
        return CorrectedMotorCommand(
            commands=mapped,
            robot_hash=self.soma._robot_hash(),
        )

    async def _async_act(self, safe_commands: list | None = None) -> None:
        """Execute one command per tick from the chunk cursor.

        ``safe_commands`` is a freshly interpolated stream; the cursor loads it
        only when it is exhausted, so a chunk offered mid-stream is ignored and
        the current chunk is played to its last waypoint before the next plan
        starts (DEP-073).
        """
        safe = self.chunk_cursor.next(safe_commands or None)
        if safe is None:
            return
        cmd = CorrectedMotorCommand(
            commands=safe.command.unsqueeze(0),
            robot_hash=self.soma._robot_hash(),
        )
        if self._body_bridge is not None and self._body_bridge.is_connected:
            await self._body_bridge.act(cmd)
        else:
            self.soma.act(cmd)

    async def _async_observe_result(self) -> ExecutionResult:
        """Async wrapper around soma.observe_result() or the body bridge."""
        if self._body_bridge is not None and self._body_bridge.is_connected:
            return await self._body_bridge.observe_result()
        return self.soma.observe_result()

    async def run(self, duration_s: float | None = None) -> None:
        """Main agent loop."""
        await self.boot()
        self.mode = AgentMode.RUNTIME
        start = time.monotonic()
        try:
            while self._running and self.mode != AgentMode.SAFE_STOP:
                if duration_s and (time.monotonic() - start) >= duration_s:
                    break
                await self.tick()
                await asyncio.sleep(self.reflex.tick_period)
        except EmergencyStop:
            # One EmergencyStop class (DEP-076): `SafetyGovernor.emergency_stop`
            # and `ReflexLayer.kill` now raise/enter the same state, so a reflex
            # kill lands here instead of escaping the loop.
            self._logger.critical("agent_emergency_stop")
            self.mode = AgentMode.SAFE_STOP
        except asyncio.CancelledError:
            pass
        finally:
            if self.mode is AgentMode.SAFE_STOP:
                # Stop the body before shutting the layers down (DEP-076); the
                # delivery is a latch, so a stop already sent in tick() or by
                # the watchdog is not repeated.
                await self._deliver_stop()
            await self.shutdown()
