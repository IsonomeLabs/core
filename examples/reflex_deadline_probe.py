"""Probe: does the reflex path have a deadline? (direction 15)

The architecture claims a reflex layer at 1 kHz on a dedicated CPU thread with
joint clamping, velocity limits and an emergency stance.  This probe asks the
smaller, answerable question the claim implies: **what deadline does the
reflex path actually have, who measures it, and what happens on a miss?**

Five cells, all read-only:

* A — loop: the ``Agent.run`` loop is ``await tick(); await sleep(tick_period)``,
  so the period is work + sleep.  Measured with a 25 ms JEPA: the 100 Hz
  reflex tick runs at ~25 Hz; the read-only ``ReflexDeadlineMonitor`` now
  records each tick's work against ``ReflexConfig.max_latency_ms`` and flags
  every slow tick as an overrun (DEP-072, fixed — the schedule is unchanged);
* B — interpolation: a 5-waypoint chunk at 1 Hz policy / 100 Hz control emits
  ``chunk_size * ratio`` commands (500), every waypoint including the last, and
  the ``ChunkCursor`` plays one command per tick — 500 executed over 500 ticks
  ending on the last waypoint (DEP-073, fixed);
* C — rate limit: ``SafetyEnforcer`` clamps position only by default (the
  legacy arm is unchanged: −1 → +1 at delta 2.0 passes with ``was_clamped
  False``); ``JointLimits.max_velocity`` adds a stateful per-tick delta bound
  (1 unit/s at 100 Hz → 0.01 per tick, ``was_clamped True``, reason ``rate``)
  and a dof mismatch now raises ``DofMismatchError`` instead of returning the
  command unclamped (DEP-074, fixed — the default path stays stateless);
* D — watchdog: ``ReflexWatchdog`` now lives in ``isonome.core.safety`` and is
  armed by ``Agent.tick`` around ``reflex.process`` with the budget from
  ``ReflexConfig.max_latency_ms``; the measured quantity is a latency (elapsed
  reflex work), a miss fires once and latches a zero ``MotorCommand`` (DEP-075,
  fixed — delivering the stop is DEP-076);
* E — e-stop: one ``EmergencyStop`` class; ``SAFE_STOP`` now exits the loop
  (no tick after it), sends the body exactly one zero command, and survives
  ``shutdown()``; a reflex kill is caught by ``Agent.run`` instead of escaping
  it (DEP-076, fixed).  A missed deadline still only latches the stop — the
  delivery policy is DEP-080 (a warm-up tick misses the 10 ms budget at 35.8 ms
  against 1.01 ms steady-state).

Run: ``python examples/reflex_deadline_probe.py`` (~8 s, read-only).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import pathlib
import re
import time
from typing import Any

import torch

from isonome.core.agent import Agent
from isonome.core.config import AppConfig, BridgeConfig, ReflexConfig, SomaConfig
from isonome.core.layers.reflex import EmergencyStop as ReflexEmergencyStop
from isonome.core.layers.reflex import DofMismatchError, ReflexLayer, SafetyEnforcer
from isonome.core.safety import AgentMode, DeliveryPolicy, ReflexWatchdog
from isonome.core.safety import EmergencyStop as SafetyEmergencyStop
from isonome.core.state import (
    CanonicalActionChunk,
    CorrectedMotorCommand,
    JointLimits,
    MotorCommand,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF = REPO / "examples" / "robot_arm.urdf"
TARGET_HZ = 100.0  # ReflexConfig.frequency_hz default
POLICY_HZ = 1.0  # ReflexConfig.policy_freq_hz default
CONTROL_HZ = 100.0  # ReflexConfig.control_freq_hz default
MAX_LATENCY_MS = 10.0  # ReflexConfig.max_latency_ms default
SLOW_JEPA_S = 0.025  # a slow deliberate() (VLA inference)
LOOP_TICKS = 5
CHUNK_LEN = 5
DOF = 2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_agent() -> Agent:
    cfg = AppConfig(
        agent_name="reflex_probe",
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


def _source_hits(pattern: str, subdir: str = "isonome") -> list[str]:
    """Files under ``subdir`` whose *text* mentions ``pattern`` (code grep)."""
    hits: list[str] = []
    root = REPO / subdir
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text()
        except OSError:
            continue
        if re.search(pattern, text):
            hits.append(str(path.relative_to(REPO)))
    return hits


# ---------------------------------------------------------------------------
# cell A — the loop: period = work + sleep; the deadline report counts the slip
# ---------------------------------------------------------------------------


async def _loop_async() -> dict[str, Any]:
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    # Cold start: the first tick of a fresh process pays one-time warm-up
    # (torch kernels, lazily imported modules).  Measured 35.8 ms against the
    # 10 ms budget → overrun true — a *cold* tick is not the steady-state idle
    # tick, so it is recorded and then the monitor is reset (DEP-080).
    t_cold = time.perf_counter()
    await agent.tick()
    cold_ms = (time.perf_counter() - t_cold) * 1000.0
    cold_report = agent.deadline.last_report
    agent.deadline.reset()

    t0 = time.perf_counter()
    await agent.tick()
    idle_ms = (time.perf_counter() - t0) * 1000.0
    idle_report = agent.deadline.last_report

    original = agent.jepa.deliberate

    async def slow_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
        await asyncio.sleep(SLOW_JEPA_S)
        return await original(raw, prompt, advice)

    agent.jepa.deliberate = slow_deliberate  # type: ignore[method-assign]

    for _ in range(LOOP_TICKS):
        await agent.tick()
        await asyncio.sleep(agent.reflex.tick_period)

    reports = agent.deadline.reports
    # the idle tick is report 1; the slow ticks are the rest
    slow_reports = reports[1:]
    works = [r.work_s for r in slow_reports]
    # a report's period_s is the start-to-start interval that ended when that
    # tick began, i.e. the period produced by the previous tick's work
    periods = [r.period_s for r in slow_reports[1:] if r.period_s is not None]

    overrun_attrs = [
        name
        for name in dir(agent)
        if re.search("deadline|overrun|miss|slip|latency|budget", name)
    ]
    reflex_overrun_attrs = [
        name
        for name in dir(agent.reflex)
        if re.search("deadline|overrun|miss|slip|latency|budget", name)
    ]
    summary = agent.deadline.summarize()
    await agent.shutdown()

    mean_period = sum(periods) / len(periods)
    return {
        "tick_period_s": agent.reflex.tick_period,
        "target_hz": round(1.0 / agent.reflex.tick_period, 1),
        "cold_first_tick_ms": round(cold_ms, 3),
        "cold_first_overrun": bool(cold_report.overrun) if cold_report else None,
        "idle_tick_ms": round(idle_ms, 3),
        "idle_report": idle_report.to_dict() if idle_report else None,
        "idle_overrun": bool(idle_report.overrun) if idle_report else None,
        "slow_jepa_ms": SLOW_JEPA_S * 1000.0,
        "work_ms": [round(w * 1000.0, 2) for w in works],
        "periods_ms": [round(p * 1000.0, 2) for p in periods],
        "effective_hz": round(1.0 / mean_period, 2),
        "period_exceeds_sleep_s": all(p > agent.reflex.tick_period for p in periods),
        "slip_ms_over_period": round(
            (mean_period - agent.reflex.tick_period) * 1000.0, 2
        ),
        "deadline_counters_on_agent": overrun_attrs,
        "deadline_counters_on_reflex": reflex_overrun_attrs,
        "budget_s": agent.deadline.budget_s,
        "slow_ticks": len(slow_reports),
        "slow_overrun_flags": [r.overrun for r in slow_reports],
        "slow_overrun_count": sum(1 for r in slow_reports if r.overrun),
        "overrun_count": agent.deadline.overrun_count,
        "max_work_s": round(agent.deadline.max_work_s, 4),
        "summary": summary,
    }


def loop_cell() -> dict[str, Any]:
    return asyncio.run(_loop_async())


# ---------------------------------------------------------------------------
# cell B — interpolation: 500 of 500 emitted, last waypoint commanded, cursor
# ---------------------------------------------------------------------------


async def _execution_async() -> dict[str, Any]:
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    chunk = (
        torch.arange(CHUNK_LEN * 14, dtype=torch.float32).reshape(CHUNK_LEN, 14) * 0.01
    )

    async def fake_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
        return CanonicalActionChunk(actions=chunk, source="probe")

    agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]

    executed: list[Any] = []
    original_act = agent.soma.act

    def record_act(cmd: CorrectedMotorCommand) -> None:
        executed.append(cmd.commands.detach().clone())

    agent.soma.act = record_act  # type: ignore[method-assign]
    await agent.tick()
    agent.soma.act = original_act  # type: ignore[method-assign]
    await agent.shutdown()

    rows = [int(c.shape[0]) for c in executed]
    interpolated = agent.reflex._interpolator.ratio * CHUNK_LEN
    return {
        "chunk_len": CHUNK_LEN,
        "interpolator_ratio": agent.reflex._interpolator.ratio,
        "act_calls_per_tick": len(executed),
        "commands_executed_per_tick": sum(rows),
        "commands_interpolated_per_tick": interpolated,
        "executed_fraction": round(
            (sum(rows) / interpolated) if interpolated else 0.0, 6
        ),
    }


async def _cursor_async() -> dict[str, Any]:
    """DEP-073 exit question: 5 waypoints at 1 Hz / 100 Hz = 500 commands over 500 ticks."""
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    chunk = (
        torch.arange(CHUNK_LEN * 14, dtype=torch.float32).reshape(CHUNK_LEN, 14) * 0.01
    )
    mapped = agent.soma.naive_mapper.map(chunk)

    async def fake_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
        return CanonicalActionChunk(actions=chunk, source="probe")

    agent.jepa.deliberate = fake_deliberate  # type: ignore[method-assign]

    executed: list[Any] = []
    original_act = agent.soma.act

    def record_act(cmd: CorrectedMotorCommand) -> None:
        executed.append(cmd.commands.detach().clone())

    agent.soma.act = record_act  # type: ignore[method-assign]

    interpolations = 0
    original_process = agent.reflex.process

    def counting_process(corrected: CorrectedMotorCommand) -> list[Any]:
        nonlocal interpolations
        interpolations += 1
        return original_process(corrected)

    agent.reflex.process = counting_process  # type: ignore[method-assign]

    ticks = CHUNK_LEN * agent.reflex._interpolator.ratio
    for _ in range(ticks):
        await agent.tick()

    commands_executed = sum(int(c.shape[0]) for c in executed)
    acts = len(executed)
    remaining_at_chunk_end = agent.chunk_cursor.remaining
    interpolations_for_chunk = interpolations
    values = [round(float(c[0, 0]), 6) for c in executed]
    expected = [round(float(v), 6) for v in mapped[:, 0]]
    waypoints_hit = sum(1 for w in expected if any(abs(v - w) < 1e-6 for v in values))
    last_waypoint = round(float(mapped[-1, 0]), 6)

    # the tick after the stream is spent re-plans: the cursor refills
    await agent.tick()
    refilled_length = agent.chunk_cursor.chunk_length
    refilled_first = round(float(executed[-1][0, 0]), 6)

    agent.soma.act = original_act  # type: ignore[method-assign]
    agent.reflex.process = original_process  # type: ignore[method-assign]
    await agent.shutdown()

    return {
        "ticks": ticks,
        "act_calls": acts,
        "commands_executed": commands_executed,
        "commands_per_tick": max((int(c.shape[0]) for c in executed), default=0),
        "first": values[0],
        "last": values[-1],
        "last_waypoint": last_waypoint,
        "reaches_last_waypoint": abs(values[-1] - last_waypoint) < 1e-6,
        "waypoints_hit": waypoints_hit,
        "waypoints_expected": len(expected),
        "interpolations_for_chunk": interpolations_for_chunk,
        "cursor_remaining_after_chunk": remaining_at_chunk_end,
        "cursor_refilled_on_next_tick": refilled_length > 0,
        "refilled_first": refilled_first,
        "cursor_is_shared": agent.chunk_cursor is not None,
        "interpolated_stream_len": CHUNK_LEN * agent.reflex._interpolator.ratio,
    }


def interpolation_cell() -> dict[str, Any]:
    reflex = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    chunk = torch.arange(CHUNK_LEN, dtype=torch.float32).reshape(CHUNK_LEN, 1)
    corrected = CorrectedMotorCommand(commands=chunk, robot_hash="probe")
    times_ms: list[float] = []
    safe: list[Any] = []
    for _ in range(3):
        t0 = time.perf_counter()
        safe = reflex.process(corrected)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    values = [float(s.command.reshape(-1)[0]) for s in safe]
    median_ms = sorted(times_ms)[len(times_ms) // 2]
    ratio = reflex._interpolator.ratio

    big = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    big_chunk = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    b0 = time.perf_counter()
    big.process(CorrectedMotorCommand(commands=big_chunk, robot_hash="probe"))
    big_ms = (time.perf_counter() - b0) * 1000.0

    fast_policy = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=10.0
    )
    f0 = time.perf_counter()
    fast_safe = fast_policy.process(
        CorrectedMotorCommand(commands=big_chunk, robot_hash="probe")
    )
    fast_ms = (time.perf_counter() - f0) * 1000.0

    return {
        "ratio": ratio,
        "emitted": len(values),
        "flat_expected": CHUNK_LEN * ratio,
        "missing": CHUNK_LEN * ratio - len(values),
        "last_emitted": round(values[-1], 6),
        "last_waypoint": CHUNK_LEN - 1.0,
        "reaches_last_waypoint": any(abs(v - (CHUNK_LEN - 1.0)) < 1e-6 for v in values),
        "process_ms_median": round(median_ms, 3),
        "process_ms_chunk16": round(big_ms, 3),
        "policy10hz": {
            "ratio": fast_policy._interpolator.ratio,
            "emitted": len(fast_safe),
            "process_ms": round(fast_ms, 3),
        },
        "process_exceeds_declared_budget": bool(
            max(median_ms, big_ms) > MAX_LATENCY_MS
        ),
        "declared_budget_ms": MAX_LATENCY_MS,
        "execution": asyncio.run(_execution_async()),
        "cursor": asyncio.run(_cursor_async()),
    }


# ---------------------------------------------------------------------------
# cell C — rate bound (DEP-074): the box is position-only; the rate bound is
#          additive, stateful and off by default; a dof mismatch is refused
# ---------------------------------------------------------------------------

RATE_UNITS_PER_S = 1.0  # JointLimits.max_velocity for the bounded arm
RATE_DT_S = 1.0 / CONTROL_HZ  # one control tick at 100 Hz


def rate_limit_cell() -> dict[str, Any]:
    limits = JointLimits(
        lower=torch.tensor([-1.0, -1.0]), upper=torch.tensor([1.0, 1.0])
    )
    enforcer = SafetyEnforcer()
    first = enforcer.enforce(MotorCommand(command=torch.tensor([-1.0, -1.0])), limits)
    second = enforcer.enforce(MotorCommand(command=torch.tensor([1.0, 1.0])), limits)
    delta = (second.command - first.command).abs().max().item()

    # a mismatched dof is refused, not returned unclamped (DEP-074)
    dof_error = ""
    dof_command: list[float] | None = None
    try:
        odd = enforcer.enforce(
            MotorCommand(command=torch.tensor([5.0, 5.0, 5.0, 5.0])), limits
        )
        dof_command = [round(float(v), 6) for v in odd.command]
    except DofMismatchError as exc:
        dof_error = f"{type(exc).__name__}: {exc}"

    # bounded arm: max_velocity = 1 unit/s per joint at 100 Hz -> 0.01 per tick
    bounded = JointLimits(
        lower=torch.tensor([-1.0, -1.0]),
        upper=torch.tensor([1.0, 1.0]),
        max_velocity=torch.tensor([RATE_UNITS_PER_S, RATE_UNITS_PER_S]),
    )
    bounded_enforcer = SafetyEnforcer()
    ref = bounded_enforcer.enforce(
        MotorCommand(command=torch.tensor([-1.0, -1.0])), bounded, dt=RATE_DT_S
    )
    step = bounded_enforcer.enforce(
        MotorCommand(command=torch.tensor([1.0, 1.0])), bounded, dt=RATE_DT_S
    )
    back = bounded_enforcer.enforce(
        MotorCommand(command=torch.tensor([-1.0, -1.0])), bounded, dt=RATE_DT_S
    )
    step_delta = (step.command - ref.command).abs().max().item()
    back_delta = (back.command - step.command).abs().max().item()

    # the bound is per joint: joint 0 bound 0.5/s -> 0.005/tick, joint 1 2.0/s
    per_joint = JointLimits(
        lower=torch.tensor([-1.0, -1.0]),
        upper=torch.tensor([1.0, 1.0]),
        max_velocity=torch.tensor([0.5, 2.0]),
    )
    pj = SafetyEnforcer()
    pj.enforce(MotorCommand(command=torch.tensor([-1.0, -1.0])), per_joint, dt=RATE_DT_S)
    pj_step = pj.enforce(
        MotorCommand(command=torch.tensor([1.0, 1.0])), per_joint, dt=RATE_DT_S
    )

    # a rate bound and the position box can both bind: max_delta > the box
    wide = JointLimits(
        lower=torch.tensor([-1.0, -1.0]),
        upper=torch.tensor([1.0, 1.0]),
        max_velocity=torch.tensor([500.0, 500.0]),
    )
    wide_enforcer = SafetyEnforcer()
    wide_enforcer.enforce(
        MotorCommand(command=torch.tensor([1.0, 1.0])), wide, dt=RATE_DT_S
    )
    both = wide_enforcer.enforce(
        MotorCommand(command=torch.tensor([10.0, 10.0])), wide, dt=RATE_DT_S
    )

    # a rate bound with no dt is refused rather than silently skipped
    no_dt_error = ""
    try:
        SafetyEnforcer().enforce(
            MotorCommand(command=torch.tensor([0.0, 0.0])), bounded
        )
    except ValueError as exc:
        no_dt_error = f"{type(exc).__name__}: {exc}"

    # through the layer: the interpolated stream (0.02/tick) is rate-limited
    reflex = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    reflex.set_joint_limits(bounded)
    layer_step = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    layer_safe = reflex.process(
        CorrectedMotorCommand(commands=layer_step, robot_hash="probe")
    )
    layer_values = [float(s.command[0]) for s in layer_safe]
    layer_deltas = [
        abs(layer_values[i] - layer_values[i - 1])
        for i in range(1, len(layer_values))
    ]

    # the legacy (unbounded) layer path is unchanged
    legacy_reflex = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    legacy_reflex.set_joint_limits(limits)
    legacy_safe = legacy_reflex.process(
        CorrectedMotorCommand(commands=layer_step, robot_hash="probe")
    )
    legacy_values = [float(s.command[0]) for s in legacy_safe]
    legacy_step = max(
        abs(legacy_values[i] - legacy_values[i - 1]) for i in range(1, len(legacy_values))
    )
    fields = sorted(ReflexConfig.model_fields)
    limit_fields = sorted(JointLimits.model_fields)
    return {
        "first_command": [round(float(v), 6) for v in first.command],
        "second_command": [round(float(v), 6) for v in second.command],
        "enforcer_step_delta": round(float(delta), 6),
        "enforcer_was_clamped": [bool(first.was_clamped), bool(second.was_clamped)],
        "enforcer_has_previous_state": enforcer.previous_command is not None,
        "enforcer_clamp_reason": [first.clamp_reason, second.clamp_reason],
        "dof_mismatch_refused": bool(dof_error),
        "dof_mismatch_error": dof_error,
        "dof_mismatch_command": dof_command,
        "limits_dof": int(limits.lower.shape[0]),
        "limits_fields": limit_fields,
        "limits_has_velocity_bound": "max_velocity" in limit_fields,
        "bounded": {
            "max_velocity": [RATE_UNITS_PER_S, RATE_UNITS_PER_S],
            "dt": RATE_DT_S,
            "max_delta": RATE_UNITS_PER_S * RATE_DT_S,
            "first_command": [round(float(v), 6) for v in ref.command],
            "first_was_clamped": bool(ref.was_clamped),
            "step_command": [round(float(v), 6) for v in step.command],
            "step_was_clamped": bool(step.was_clamped),
            "step_clamp_reason": step.clamp_reason,
            "step_delta": round(float(step_delta), 6),
            "back_command": [round(float(v), 6) for v in back.command],
            "back_delta": round(float(back_delta), 6),
            "max_step_delta": round(float(max(step_delta, back_delta)), 6),
            "keeps_previous_state": bounded_enforcer.previous_command is not None,
        },
        "per_joint": {
            "max_velocity": [0.5, 2.0],
            "step_command": [round(float(v), 6) for v in pj_step.command],
            "reasons": pj_step.clamp_reason,
        },
        "both_bounds": {
            "command": [round(float(v), 6) for v in both.command],
            "was_clamped": bool(both.was_clamped),
            "clamp_reason": both.clamp_reason,
        },
        "no_dt_error": no_dt_error,
        "layer_rate_limited": {
            "emitted": len(layer_safe),
            "max_step_delta": round(float(max(layer_deltas)), 6),
            "first": round(layer_values[0], 6),
            "last": round(layer_values[-1], 6),
            "clamped_count": sum(1 for s in layer_safe if s.was_clamped),
        },
        "layer_legacy": {
            "emitted": len(legacy_safe),
            "max_step_delta": round(float(legacy_step), 6),
            "last": round(legacy_values[-1], 6),
            "clamped_count": sum(1 for s in legacy_safe if s.was_clamped),
        },
        "interpolated_emitted": len(layer_safe),
        "interpolated_step_delta_max": round(float(legacy_step), 6),
        "interpolated_last_emitted": round(legacy_values[-1], 6),
        "interpolated_reaches_end": any(abs(v - 1.0) < 1e-9 for v in legacy_values),
        "ratio": reflex._interpolator.ratio,
        "velocity_limit_tokens": _source_hits(
            r"velocity_limit|max_velocity|rate_limit|max_delta|joint_velocity"
        ),
        "reflex_config_fields": fields,
        "config_has_velocity_bound": any("vel" in f or "rate" in f for f in fields),
    }


# ---------------------------------------------------------------------------
# cell D — the watchdog: armed by the tick, a latency, a working stop
# ---------------------------------------------------------------------------


async def _watchdog_tick_async() -> dict[str, Any]:
    """The agent tick: a cold first miss is warm-up, the second delivers (DEP-080)."""
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME
    acts: list[Any] = []
    agent.soma.act = lambda cmd: acts.append(cmd.commands.detach().clone())
    original = agent.reflex.process

    def slow_process(chunk: Any) -> Any:
        time.sleep(0.020)
        return original(chunk)

    agent.reflex.process = slow_process  # type: ignore[method-assign]

    # observation 1 — the warm-up: one slow tick must not stop the agent
    await agent.tick()
    w = agent.reflex_watchdog
    first = {
        "latency_ms": round(w.last_latency_ms or 0.0, 2),
        "tripped": w.tripped,
        "fires": w.fires,
        "misses": w.misses,
        "policy_observations": agent.stop_policy.observations,
        "policy_consecutive": agent.stop_policy.consecutive,
        "stop_delivered": agent._stop_delivered,
        "mode_after_tick": str(agent.mode.value),
        "acts": len(acts),
    }

    # observations 2 and 3 — the next two chunk loads, both over budget
    agent.chunk_cursor.reset()  # the next chunk load is the next observation
    await agent.tick()
    agent.chunk_cursor.reset()
    before = len(acts)
    await agent.tick()
    delivery = {
        "observations_until_stop": agent.stop_policy.delivered_at,
        "policy_observations": agent.stop_policy.observations,
        "policy_consecutive": agent.stop_policy.consecutive,
        "policy_delivered": agent.stop_policy.delivered,
        "stop_delivered": agent._stop_delivered,
        "mode_after_tick": str(agent.mode.value),
        "acts_total": len(acts),
        "acts_in_delivery_tick": len(acts) - before,
        "latency_ms": round(w.last_latency_ms or 0.0, 2),
        "misses": w.misses,
        "fires": w.fires,
        "stop_command_len": None if w.stop_command is None else len(w.stop_command.command.tolist()),
    }

    # re-arm: clear the latch, then a healthy tick must run again
    agent.reflex.process = original  # type: ignore[method-assign]
    cleared = agent.clear_stop()
    mode_after_clear = str(agent.mode.value)
    agent.chunk_cursor.reset()
    before = len(acts)
    await agent.tick()
    rearm = {
        "cleared": cleared,
        "mode_after_clear": mode_after_clear,
        "tick_after_clear_acts": len(acts) - before,
        "mode_after_rearm_tick": str(agent.mode.value),
        "watchdog_tripped": w.tripped,
        "stop_delivered_latch": agent._stop_delivered,
        "policy_delivered": agent.stop_policy.delivered,
        "policy_observations": agent.stop_policy.observations,
    }
    policy = agent.stop_policy.summarize()
    await agent.shutdown()
    return {
        "budget_from_config_ms": w.max_latency_ms,
        "dof_from_urdf": w.dof,
        "first_observation": first,
        "delivery": delivery,
        "rearm": rearm,
        "policy": policy,
        "policy_type": type(agent.stop_policy).__name__,
        "policy_module": type(agent.stop_policy).__module__,
    }


def watchdog_cell() -> dict[str, Any]:
    readers = [
        p for p in _source_hits(r"max_latency_ms") if not p.endswith("core/config.py")
    ]
    callers = [
        p
        for p in _source_hits(r"ReflexWatchdog|reflex_watchdog")
        if p
        not in {
            "isonome/core/safety.py",
            "isonome/safety/reflex_watchdog.py",
            "isonome/safety/__init__.py",
        }
    ]
    # a healthy tick: armed and checked inside the budget -> quiet, no stop
    healthy = ReflexWatchdog(max_latency_ms=MAX_LATENCY_MS, dof=2)
    healthy.record_tick()
    immediate = healthy.check()
    healthy_state = {
        "tripped": healthy.tripped,
        "fires": healthy.fires,
        "misses": healthy.misses,
        "stop_command": healthy.stop_command,
        "latency_ms": round(healthy.last_latency_ms or 0.0, 3),
    }
    # a slow tick: 20 ms of reflex work against a 10 ms budget
    watchdog = ReflexWatchdog(max_latency_ms=MAX_LATENCY_MS, dof=2)
    watchdog.record_tick()
    time.sleep(0.020)
    after_20ms = watchdog.check()
    latency = watchdog.last_latency_ms
    fire_once = {
        "fires": watchdog.fires,
        "misses": watchdog.misses,
        "tripped": watchdog.tripped,
    }
    second = watchdog.check()
    after_second = {"fires": watchdog.fires, "misses": watchdog.misses}
    emergency = watchdog.emergency_stop()
    again = watchdog.emergency_stop()
    return {
        "config_max_latency_ms": MAX_LATENCY_MS,
        "config_readers": readers,
        "watchdog_callers": callers,
        "watchdog_module": ReflexWatchdog.__module__,
        "check_immediately_after_record": immediate,
        "check_after_20ms_interval": after_20ms,
        "measured_quantity": (
            "elapsed reflex work between record_tick() and check() (a latency)"
        ),
        "healthy": healthy_state,
        "latency_after_20ms_ms": round(latency or 0.0, 2),
        "fire_once": fire_once,
        "second_check": {"healthy": second, **after_second},
        "emergency_stop_returned": type(emergency).__name__,
        "emergency_stop_error": "",
        "emergency_stop_idempotent": emergency is again,
        "stop_command": emergency.command.tolist(),
        "is_emergency_after_failed_estop": watchdog.is_emergency,
        "agent_tick": asyncio.run(_watchdog_tick_async()),
        # DEP-080 — the delivery decision and its re-arm, outside the agent
        "delivery_policy": DeliveryPolicy().summarize(),
        "delivery_policy_module": DeliveryPolicy.__module__,
        "delivery_policy_hits": _source_hits(r"stop_policy|clear_stop"),
    }


# ---------------------------------------------------------------------------
# cell E — one EmergencyStop class; SAFE_STOP stops the loop and the body
# ---------------------------------------------------------------------------


def _is_zero(cmd: Any) -> bool:
    """True when the command the body received is all zeros."""
    return float(cmd.commands.abs().max()) == 0.0


async def _safe_stop_async() -> dict[str, Any]:
    """What the governor's e-stop does to the running loop (DEP-076)."""
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    acts: list[Any] = []
    agent.soma.act = lambda cmd: acts.append(cmd)  # type: ignore[method-assign]

    calls: list[int] = []
    original_tick = agent.tick

    async def counting_tick() -> None:
        calls.append(1)
        if len(calls) == 2:
            agent.safety.emergency_stop()
        await original_tick()

    agent.tick = counting_tick  # type: ignore[method-assign]
    mode_during: list[str] = []

    async def observe() -> None:
        await asyncio.sleep(0.06)
        mode_during.append(str(agent.mode.value))

    await asyncio.gather(agent.run(duration_s=0.12), observe())
    after = acts[1:]  # tick 1 executed one planned command before the stop
    return {
        "tick_calls": len(calls),
        "acts_total": len(acts),
        "acts_after_estop": len(after),
        "zero_commands_after_estop": sum(1 for c in after if _is_zero(c)),
        "zero_command_sent_after_estop": any(_is_zero(c) for c in after),
        "mode_during_run_after_estop": mode_during,
        "mode_after_run": str(agent.mode.value),
        "stop_delivered_latch": agent._stop_delivered,
        "stopped": len(calls) <= 2,
    }


async def _reflex_kill_async() -> dict[str, Any]:
    """`reflex.kill()` during a run: the loop must exit, the body gets a zero."""
    agent = _make_agent()
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    acts: list[Any] = []
    agent.soma.act = lambda cmd: acts.append(cmd)  # type: ignore[method-assign]

    calls: list[int] = []
    original_tick = agent.tick

    async def killing_tick() -> None:
        calls.append(1)
        if len(calls) == 1:
            agent.reflex.kill()
        await original_tick()

    agent.tick = killing_tick  # type: ignore[method-assign]
    escaped: str | None = None
    try:
        await agent.run(duration_s=0.12)
    except BaseException as exc:  # noqa: BLE001
        escaped = type(exc).__name__
    return {
        "tick_calls": len(calls),
        "escaped_run": escaped,
        "acts_total": len(acts),
        "zero_command_sent": bool(acts) and _is_zero(acts[-1]),
        "mode_after_run": str(agent.mode.value),
        "stopped": len(calls) == 1,
    }


def estop_cell() -> dict[str, Any]:
    reflex = ReflexLayer(
        frequency_hz=TARGET_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    reflex.kill()
    raised: BaseException | None = None
    try:
        reflex.process(
            CorrectedMotorCommand(commands=torch.zeros(2, 2), robot_hash="probe")
        )
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    caught_by_run = isinstance(raised, SafetyEmergencyStop)
    return {
        "reflex_stop_module": ReflexEmergencyStop.__module__,
        "safety_stop_module": SafetyEmergencyStop.__module__,
        "same_class": ReflexEmergencyStop is SafetyEmergencyStop,
        "reflex_stop_is_safety_stop": issubclass(
            ReflexEmergencyStop, SafetyEmergencyStop
        ),
        "kill_raised": type(raised).__name__ if raised else None,
        "caught_by_agent_run_handler": caught_by_run,
        "safe_stop": asyncio.run(_safe_stop_async()),
        "reflex_kill": asyncio.run(_reflex_kill_async()),
    }


def run() -> dict[str, Any]:
    return {
        "A_loop": loop_cell(),
        "B_interpolation": interpolation_cell(),
        "C_rate_limit": rate_limit_cell(),
        "D_watchdog": watchdog_cell(),
        "E_estop": estop_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", default="", help="one cell letter, e.g. A")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.cell:
        key = next(k for k in result if k.startswith(args.cell.upper()))
        result = {key: result[key]}

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
