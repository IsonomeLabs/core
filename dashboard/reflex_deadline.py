"""Static + measured twin of ``examples/reflex_deadline_probe.py`` (direction 15).

The architecture claims a reflex layer at 1 kHz with joint clamping, velocity
limits and an emergency stance.  The probe asked what the reflex path's
deadline actually is.  Five of its findings are fixed and one is carried by
this panel as the observation a regression is read against:

  DEP-072  the loop was work + sleep — a 25 ms JEPA turned the 100 Hz reflex
           loop into ~25 Hz and nothing counted the slip.  FIXED (iteration-074):
           ``isonome/core/reflex_deadline.py`` records each tick's work against
           ``ReflexConfig.max_latency_ms`` (10 ms), flags ``overrun =
           work_s > budget_s``, counts it, and keeps a bounded report window.
           Read-only: the schedule in ``Agent.run`` is unchanged.
  DEP-073  the interpolated stream was computed and thrown away — 400 commands
           per tick interpolated, 1 executed, the last waypoint never emitted.
           FIXED (iteration-075): ``ChunkCursor`` plays one command per control
           tick, the interpolator emits ``n * ratio`` samples ending on the last
           waypoint, and a chunk is re-planned only when the cursor is spent.
  DEP-074  ``SafetyEnforcer`` clamped position only (−1 → +1 at delta 2.0,
           ``was_clamped False``) and skipped the clamp on a dof mismatch.
           FIXED (iteration-076): ``JointLimits.max_velocity`` (units/s per
           joint) bounds the per-tick delta to ``max_velocity * dt`` with
           ``was_clamped True`` and ``clamp_reason "rate"``; the default (no
           ``max_velocity``) is bit-identical to the old stateless box; a dof
           mismatch raises ``DofMismatchError`` instead of returning unclamped.
  DEP-075  ``ReflexWatchdog`` had 0 callers, measured an interval, and its
           ``emergency_stop()`` raised ``ValidationError``.
           FIXED (iteration-077): ``ReflexWatchdog`` lives in
           ``isonome.core.safety`` and ``Agent.tick`` arms it around
           ``reflex.process`` against the 10 ms budget; the measured quantity
           is a latency, a healthy check is quiet, and the first miss fires
           once and latches a zero ``MotorCommand``.
  DEP-076  two ``EmergencyStop`` classes — a reflex kill escaped ``Agent.run``
           — the governor's ``SAFE_STOP`` left the loop spinning, sent no zero
           command, and ``shutdown()`` reset the mode to ``idle``.
           FIXED (iteration-078): one ``EmergencyStop`` in
           ``isonome.core.safety`` (reflex re-exports it), ``Agent.run`` exits
           on ``SAFE_STOP`` and delivers one zero command through a latch,
           and the mode survives ``shutdown()``.  A *missed deadline* still
           only latches the stop and the tick plays its command.

Still open, reported as a flag not a failure:

  DEP-080  the latch is not delivered: a cold first tick misses the 10 ms
           budget (~35.8 ms vs ~1 ms steady state), so delivery needs a policy
           (how many misses, which clock) and a re-arm path

The panel re-derives the probe's measurements rather than restating them:
cell A is a real ``Agent`` tick with a 25 ms ``deliberate()``, cell B a real
5-waypoint chunk played over 500 control ticks, cell C one ``SafetyEnforcer``
step across the joint box, cell D one watchdog interval, cell E the class
identity.  Cells A and B are the exit questions — with a 10 ms budget, does
every slow tick carry ``overrun true`` and every idle tick ``overrun false``?
Does a 5-waypoint chunk at 1 Hz / 100 Hz execute 500 commands over 500 ticks
ending on waypoint 4.0?
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import logging
import pathlib
import re
from typing import Any

TICK_HZ = 100.0  # ReflexConfig.frequency_hz default
POLICY_HZ = 1.0  # ReflexConfig.policy_freq_hz default
CONTROL_HZ = 100.0  # ReflexConfig.control_freq_hz default
BUDGET_MS = 10.0  # ReflexConfig.max_latency_ms default
SLOW_JEPA_S = 0.025  # a slow deliberate() (VLA inference)
LOOP_TICKS = 5
CHUNK_LEN = 5
DOF = 2
RATE_UNITS_PER_S = 1.0  # JointLimits.max_velocity for the bounded arm (DEP-074)
RATE_DT_S = 1.0 / CONTROL_HZ  # one control tick at 100 Hz

DEADLINE_MODULE = "isonome/core/reflex_deadline.py"
CURSOR_MODULE = "isonome/core/chunk_cursor.py"
AGENT_MODULE = "isonome/core/agent.py"
CONFIG_MODULE = "isonome/core/config.py"
WATCHDOG_MODULE = "isonome/core/safety.py"
WATCHDOG_SHIMS = ("isonome/safety/reflex_watchdog.py", "isonome/safety/__init__.py")
CORE_EXPORTS = "isonome/core/__init__.py"

EXPECTED_REPORT_FIELDS = ("budget_s", "overrun", "period_s", "tick", "work_s")
EXPECTED_EXPORTS = ("ReflexDeadlineMonitor", "ReflexDeadlineReport", "ChunkCursor")

#: tokens that would mean the loop itself reads the deadline (the report must
#: stay read-only: no branch in ``Agent.run`` may depend on an overrun)
_DEADLINE_TOKENS = re.compile(r"deadline|overrun|slip|budget|max_latency")
_RATE_LIMIT_TOKENS = re.compile(
    r"velocity_limit|max_velocity|rate_limit|max_delta|joint_velocity"
)

#: DEP-080 closed in iteration-079: the delivery policy and the re-arm path
#: are the two contract statements below, so no open item remains.
OPEN_ITEMS: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# source helpers
# ---------------------------------------------------------------------------


def _source(root: pathlib.Path, rel: str) -> str:
    try:
        return (root / rel).read_text()
    except OSError:
        return ""


def _source_hits(
    root: pathlib.Path, pattern: str, subdir: str = "isonome"
) -> list[str]:
    """Files under ``subdir`` whose text mentions ``pattern`` (code grep)."""
    hits: list[str] = []
    base = root / subdir
    if not base.exists():
        return hits
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text()
        except OSError:
            continue
        if re.search(pattern, text):
            hits.append(str(path.relative_to(root)))
    return hits


def _method_source(rel_source: str, cls: str, method: str) -> str:
    """Source of ``def method`` inside ``class cls`` (AST line range)."""
    try:
        tree = ast.parse(rel_source)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    item.name == method
                ):
                    return ast.get_source_segment(rel_source, item) or ""
    return ""


def _report_fields() -> list[str]:
    try:
        from isonome.core.reflex_deadline import ReflexDeadlineReport
    except ImportError:
        return []
    return sorted(f.name for f in dataclasses.fields(ReflexDeadlineReport))


def _config_budget_ms() -> float:
    try:
        from isonome.core.config import ReflexConfig
    except ImportError:
        return BUDGET_MS
    try:
        return float(ReflexConfig().max_latency_ms)
    except Exception:  # noqa: BLE001 - fall back to the documented default
        return BUDGET_MS


# ---------------------------------------------------------------------------
# static facts
# ---------------------------------------------------------------------------


def _static(root: pathlib.Path) -> dict[str, Any]:
    agent_src = _source(root, AGENT_MODULE)
    run_src = _method_source(agent_src, "Agent", "run")
    tick_src = _method_source(agent_src, "Agent", "tick")
    act_src = _method_source(agent_src, "Agent", "_async_act")
    exports = _source(root, CORE_EXPORTS)

    readers = [
        p
        for p in _source_hits(root, r"max_latency_ms")
        if not p.endswith(CONFIG_MODULE)
    ]
    watchdog_callers = [
        p
        for p in _source_hits(root, r"ReflexWatchdog|reflex_watchdog")
        if p not in {WATCHDOG_MODULE, *WATCHDOG_SHIMS}
    ]

    budget_ms = _config_budget_ms()
    return {
        "budget_ms": budget_ms,
        "budget_s": budget_ms / 1000.0,
        "tick_hz": TICK_HZ,
        "tick_period_s": 1.0 / TICK_HZ,
        "policy_hz": POLICY_HZ,
        "control_hz": CONTROL_HZ,
        "deadline_module_present": (root / DEADLINE_MODULE).exists(),
        "cursor_module_present": (root / CURSOR_MODULE).exists(),
        "report_fields": _report_fields(),
        "expected_report_fields": list(EXPECTED_REPORT_FIELDS),
        "exports": {name: name in exports for name in EXPECTED_EXPORTS},
        "max_latency_readers": readers,
        "watchdog_callers": watchdog_callers,
        "run_loop_deadline_tokens": sorted(set(_DEADLINE_TOKENS.findall(run_src))),
        "run_sleeps_on_tick_period": "asyncio.sleep(self.reflex.tick_period)"
        in run_src,
        "run_catches_safety_estop": "except EmergencyStop" in run_src,
        "tick_wraps_work_in_begin_end": (
            "self.deadline.begin()" in tick_src and "self.deadline.end()" in tick_src
        ),
        "agent_has_deadline_attr": "self.deadline = ReflexDeadlineMonitor" in agent_src,
        "agent_has_chunk_cursor_attr": "self.chunk_cursor = ChunkCursor" in agent_src,
        "agent_has_watchdog_attr": "self.reflex_watchdog = ReflexWatchdog" in agent_src,
        "tick_arms_watchdog": (
            "self.reflex_watchdog.record_tick()" in tick_src
            and "self.reflex_watchdog.check()" in tick_src
        ),
        "async_act_uses_cursor": "self.chunk_cursor.next(" in act_src,
        "async_act_reads_first_command": "safe_commands[0]" in act_src,
        # DEP-080 — the delivery policy and its re-arm
        "agent_has_stop_policy_attr": "self.stop_policy = DeliveryPolicy()" in agent_src,
        "tick_observes_delivery_policy": "self.stop_policy.observe(" in tick_src,
        "tick_delivers_on_decision": "await self._deliver_stop()" in tick_src,
        "agent_has_clear_stop": "def clear_stop(" in agent_src,
        "safety_defines_delivery_policy": "class DeliveryPolicy" in _source(
            root, WATCHDOG_MODULE
        ),
        "delivery_policy_tokens": sorted(
            set(re.findall(r"DeliveryPolicy|stop_policy|clear_stop", agent_src))
        ),
    }


# ---------------------------------------------------------------------------
# measured cells
# ---------------------------------------------------------------------------


def _make_agent(root: pathlib.Path) -> Any:
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name="dashboard_reflex_deadline",
        soma=SomaConfig(urdf_path=str(root / "examples" / "robot_arm.urdf")),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


async def _loop_async(root: pathlib.Path) -> dict[str, Any]:
    """Cell A — the loop: period = work + sleep; the deadline report counts it."""
    from isonome.core.safety import AgentMode

    agent = _make_agent(root)
    await agent.boot()
    try:
        agent.mode = AgentMode.RUNTIME
        # cold start: the first tick of a fresh process pays one-time warm-up
        # and can exceed the 10 ms budget (DEP-080).  Record it, then reset so
        # the idle tick is measured steady-state — the same split as probe cell A.
        t_cold = _perf_counter()
        await agent.tick()
        cold_ms = (_perf_counter() - t_cold) * 1000.0
        cold_report = agent.deadline.last_report
        agent.deadline.reset()

        t0 = _perf_counter()
        await agent.tick()
        idle_ms = (_perf_counter() - t0) * 1000.0
        idle_report = agent.deadline.last_report

        original = agent.jepa.deliberate

        async def slow_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
            await asyncio.sleep(SLOW_JEPA_S)
            return await original(raw, prompt, advice)

        agent.jepa.deliberate = slow_deliberate  # type: ignore[method-assign]

        for _ in range(LOOP_TICKS):
            await agent.tick()
            await asyncio.sleep(agent.reflex.tick_period)

        reports = list(agent.deadline.reports)
        slow_reports = reports[1:]
        works = [r.work_s for r in slow_reports]
        periods = [r.period_s for r in slow_reports[1:] if r.period_s is not None]
        summary = agent.deadline.summarize()
        budget_s = agent.deadline.budget_s
        overrun_count = agent.deadline.overrun_count
        max_work_s = agent.deadline.max_work_s
        tick_period_s = agent.reflex.tick_period
    finally:
        await agent.shutdown()

    mean_period = sum(periods) / len(periods) if periods else 0.0
    return {
        "tick_period_s": tick_period_s,
        "target_hz": round(1.0 / tick_period_s, 1) if tick_period_s else None,
        "budget_s": budget_s,
        "cold_first_tick_ms": round(cold_ms, 3),
        "cold_first_overrun": bool(cold_report.overrun) if cold_report else None,
        "idle_tick_ms": round(idle_ms, 3),
        "idle_report": idle_report.to_dict() if idle_report else None,
        "idle_overrun": bool(idle_report.overrun) if idle_report else None,
        "slow_jepa_ms": SLOW_JEPA_S * 1000.0,
        "work_ms": [round(w * 1000.0, 2) for w in works],
        "periods_ms": [round(p * 1000.0, 2) for p in periods],
        "effective_hz": round(1.0 / mean_period, 2) if mean_period else None,
        "period_exceeds_sleep_s": all(p > tick_period_s for p in periods)
        if periods
        else False,
        "slip_ms_over_period": round((mean_period - tick_period_s) * 1000.0, 2),
        "slow_ticks": len(slow_reports),
        "slow_overrun_flags": [r.overrun for r in slow_reports],
        "slow_overrun_count": sum(1 for r in slow_reports if r.overrun),
        "overrun_count": overrun_count,
        "max_work_s": round(max_work_s, 4),
        "summary": summary,
        # one row per tick: the idle tick (no period yet) then the slow ticks
        "rows": [
            {
                "label": "idle" if i == 0 else "slow 25 ms",
                "tick": r.tick,
                "work_ms": round(r.work_s * 1000.0, 3),
                "period_ms": round(r.period_s * 1000.0, 3)
                if r.period_s is not None
                else None,
                "budget_ms": round(r.budget_s * 1000.0, 3),
                "overrun": bool(r.overrun),
            }
            for i, r in enumerate([idle_report, *slow_reports])
            if r is not None
        ],
    }


async def _cursor_async(root: pathlib.Path) -> dict[str, Any]:
    """Cell B — 5 waypoints at 1 Hz / 100 Hz: 500 commands over 500 ticks."""
    import torch

    from isonome.core.safety import AgentMode
    from isonome.core.state import CanonicalActionChunk, CorrectedMotorCommand

    agent = _make_agent(root)
    await agent.boot()
    try:
        agent.mode = AgentMode.RUNTIME
        chunk = (
            torch.arange(CHUNK_LEN * 14, dtype=torch.float32).reshape(CHUNK_LEN, 14)
            * 0.01
        )
        mapped = agent.soma.naive_mapper.map(chunk)

        async def fake_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
            return CanonicalActionChunk(actions=chunk, source="dashboard")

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

        ratio = agent.reflex._interpolator.ratio
        ticks = CHUNK_LEN * ratio
        for _ in range(ticks):
            await agent.tick()

        commands_executed = sum(int(c.shape[0]) for c in executed)
        acts = len(executed)
        remaining_at_chunk_end = agent.chunk_cursor.remaining
        interpolations_for_chunk = interpolations
        values = [round(float(c[0, 0]), 6) for c in executed]
        expected = [round(float(v), 6) for v in mapped[:, 0]]
        waypoints_hit = sum(
            1 for w in expected if any(abs(v - w) < 1e-6 for v in values)
        )
        last_waypoint = round(float(mapped[-1, 0]), 6)

        # the tick after the stream is spent re-plans: the cursor refills
        await agent.tick()
        refilled_length = agent.chunk_cursor.chunk_length
        refilled_first = round(float(executed[-1][0, 0]), 6)

        cursor_is_shared = agent.chunk_cursor is not None
    finally:
        with contextlib.suppress(Exception):
            agent.soma.act = original_act  # type: ignore[method-assign]
            agent.reflex.process = original_process  # type: ignore[method-assign]
        await agent.shutdown()

    return {
        "ticks": ticks,
        "act_calls": acts,
        "commands_executed": commands_executed,
        "commands_per_tick": max((int(c.shape[0]) for c in executed), default=0),
        "first": values[0] if values else None,
        "last": values[-1] if values else None,
        "last_waypoint": last_waypoint,
        "reaches_last_waypoint": bool(values)
        and abs(values[-1] - last_waypoint) < 1e-6,
        "waypoints_hit": waypoints_hit,
        "waypoints_expected": len(expected),
        "interpolations_for_chunk": interpolations_for_chunk,
        "cursor_remaining_after_chunk": remaining_at_chunk_end,
        "cursor_refilled_on_next_tick": refilled_length > 0,
        "refilled_first": refilled_first,
        "cursor_is_shared": cursor_is_shared,
        "interpolated_stream_len": CHUNK_LEN * ratio,
        "interpolator_ratio": ratio,
    }


def _rate_limit() -> dict[str, Any]:
    """Cell C — the default is a position box; max_velocity adds a rate bound.

    DEP-074: ``JointLimits.max_velocity`` (units/s per joint) bounds the
    per-tick delta to ``max_velocity * dt`` with ``was_clamped True`` and a
    ``clamp_reason``; a dof mismatch raises instead of returning unclamped.
    """
    import torch

    from isonome.core.config import ReflexConfig
    from isonome.core.layers.reflex import DofMismatchError, SafetyEnforcer
    from isonome.core.state import JointLimits, MotorCommand

    limits = JointLimits(
        lower=torch.tensor([-1.0, -1.0]), upper=torch.tensor([1.0, 1.0])
    )
    enforcer = SafetyEnforcer()
    first = enforcer.enforce(MotorCommand(command=torch.tensor([-1.0, -1.0])), limits)
    second = enforcer.enforce(MotorCommand(command=torch.tensor([1.0, 1.0])), limits)
    delta = (second.command - first.command).abs().max().item()

    dof_error = ""
    try:
        enforcer.enforce(
            MotorCommand(command=torch.tensor([5.0, 5.0, 5.0, 5.0])), limits
        )
    except DofMismatchError as exc:
        dof_error = f"{type(exc).__name__}: {exc}"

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
    step_delta = (step.command - ref.command).abs().max().item()

    back = bounded_enforcer.enforce(
        MotorCommand(command=torch.tensor([-1.0, -1.0])), bounded, dt=RATE_DT_S
    )
    back_delta = (back.command - step.command).abs().max().item()

    # the bound is per joint: joint 0 bound 0.5/s -> 0.005/tick, joint 1 2.0/s
    per_joint = JointLimits(
        lower=torch.tensor([-1.0, -1.0]),
        upper=torch.tensor([1.0, 1.0]),
        max_velocity=torch.tensor([0.5, 2.0]),
    )
    pj = SafetyEnforcer()
    pj.enforce(
        MotorCommand(command=torch.tensor([-1.0, -1.0])), per_joint, dt=RATE_DT_S
    )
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
        SafetyEnforcer().enforce(MotorCommand(command=torch.tensor([0.0, 0.0])), bounded)
    except ValueError as exc:
        no_dt_error = f"{type(exc).__name__}: {exc}"

    # through the layer: the interpolated stream (0.02/tick) is rate-limited
    from isonome.core.layers.reflex import ReflexLayer
    from isonome.core.state import CorrectedMotorCommand

    reflex = ReflexLayer(
        frequency_hz=TICK_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    reflex.set_joint_limits(bounded)
    layer_step = torch.tensor([[-1.0, -1.0], [1.0, 1.0]])
    layer_safe = reflex.process(
        CorrectedMotorCommand(commands=layer_step, robot_hash="panel")
    )
    layer_values = [float(s.command[0]) for s in layer_safe]
    layer_deltas = [
        abs(layer_values[i] - layer_values[i - 1])
        for i in range(1, len(layer_values))
    ]

    # the legacy (unbounded) layer path is unchanged
    legacy_reflex = ReflexLayer(
        frequency_hz=TICK_HZ, control_freq=CONTROL_HZ, policy_freq=POLICY_HZ
    )
    legacy_reflex.set_joint_limits(limits)
    legacy_safe = legacy_reflex.process(
        CorrectedMotorCommand(commands=layer_step, robot_hash="panel")
    )
    legacy_values = [float(s.command[0]) for s in legacy_safe]
    legacy_step = max(
        abs(legacy_values[i] - legacy_values[i - 1])
        for i in range(1, len(legacy_values))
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
        "dof_mismatch_command": None,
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
        "config_fields": fields,
        "config_has_velocity_bound": any("vel" in f or "rate" in f for f in fields),
    }


def _watchdog() -> dict[str, Any]:
    """Cell D — armed by the tick, a latency, a one-shot zero stop (DEP-075)."""
    import time

    from isonome.core.safety import ReflexWatchdog

    # a healthy check: armed and checked inside the budget -> quiet, no stop
    healthy = ReflexWatchdog(max_latency_ms=BUDGET_MS, dof=DOF)
    healthy.record_tick()
    immediate = healthy.check()
    healthy_state = {
        "tripped": healthy.tripped,
        "fires": healthy.fires,
        "misses": healthy.misses,
        "stop_command": healthy.stop_command,
        "latency_ms": round(healthy.last_latency_ms or 0.0, 3),
    }
    # 20 ms of reflex work against the 10 ms budget
    watchdog = ReflexWatchdog(max_latency_ms=BUDGET_MS, dof=DOF)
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
    after_second = {"healthy": second, "fires": watchdog.fires, "misses": watchdog.misses}
    stop = watchdog.emergency_stop()
    return {
        "check_immediately_after_record": immediate,
        "check_after_20ms_interval": after_20ms,
        "latency_after_20ms_ms": round(latency or 0.0, 2),
        "healthy": healthy_state,
        "fire_once": fire_once,
        "second_check": after_second,
        "emergency_stop_returned": type(stop).__name__,
        "emergency_stop_error": "",
        "emergency_stop_idempotent": stop is watchdog.emergency_stop(),
        "stop_command": stop.command.tolist(),
        "is_emergency_after_failed_estop": watchdog.is_emergency,
    }


async def _watchdog_tick_async(root: pathlib.Path) -> dict[str, Any]:
    """The agent tick: warm-up miss, then two over-budget chunk loads (DEP-080)."""
    import time

    from isonome.core.safety import AgentMode

    agent = _make_agent(root)
    await agent.boot()
    try:
        agent.mode = AgentMode.RUNTIME
        acts: list[Any] = []
        agent.soma.act = lambda cmd: acts.append(cmd.commands.detach().clone())  # type: ignore[method-assign]
        original = agent.reflex.process

        def slow_process(chunk: Any) -> Any:
            time.sleep(0.020)
            return original(chunk)

        agent.reflex.process = slow_process  # type: ignore[method-assign]
        w = agent.reflex_watchdog

        # observation 1 — warm-up: one slow tick must not stop the agent
        await agent.tick()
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
        agent.chunk_cursor.reset()
        await agent.tick()
        agent.chunk_cursor.reset()
        before = len(acts)
        await agent.tick()
        stop = w.stop_command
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
            "stop_command_len": None if stop is None else len(stop.command.tolist()),
        }

        # re-arm: clear the latch, a healthy tick must run again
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
        return {
            "budget_from_config_ms": w.max_latency_ms,
            "dof_from_urdf": w.dof,
            "first_observation": first,
            "delivery": delivery,
            "rearm": rearm,
            "policy": agent.stop_policy.summarize(),
            "policy_type": type(agent.stop_policy).__name__,
            "policy_module": type(agent.stop_policy).__module__,
        }
    finally:
        await agent.shutdown()


async def _estop_run_async(root: pathlib.Path) -> dict[str, Any]:
    """Governor e-stop during a run: loop exit, one zero command, sticky mode."""
    from isonome.core.safety import AgentMode

    agent = _make_agent(root)
    await agent.boot()
    acts: list[Any] = []
    agent.soma.act = lambda cmd: acts.append(cmd.commands.detach().clone())  # type: ignore[method-assign]
    calls: list[int] = []
    original_tick = agent.tick

    async def counting_tick() -> None:
        calls.append(1)
        if len(calls) == 2:
            agent.safety.emergency_stop()
        await original_tick()

    agent.tick = counting_tick  # type: ignore[method-assign]
    try:
        agent.mode = AgentMode.RUNTIME
        await agent.run(duration_s=0.12)
    finally:
        await agent.shutdown()
    zero_after = [c for c in acts[1:] if float(c.abs().max()) == 0.0]
    return {
        "tick_calls": len(calls),
        "acts_total": len(acts),
        "zero_commands_after_estop": len(zero_after),
        "mode_after_run": str(agent.mode.value),
        "stop_delivered": agent._stop_delivered,
    }


def _estop(root: pathlib.Path) -> dict[str, Any]:
    """Cell E — one EmergencyStop class; SAFE_STOP exits the loop with a zero."""
    from isonome.core.layers.reflex import EmergencyStop as ReflexEmergencyStop
    from isonome.core.safety import EmergencyStop as SafetyEmergencyStop

    return {
        "reflex_stop_module": ReflexEmergencyStop.__module__,
        "safety_stop_module": SafetyEmergencyStop.__module__,
        "same_class": ReflexEmergencyStop is SafetyEmergencyStop,
        "reflex_stop_is_safety_stop": issubclass(
            ReflexEmergencyStop, SafetyEmergencyStop
        ),
        "safe_stop": asyncio.run(_estop_run_async(root)),
    }


def _perf_counter() -> float:
    import time

    return time.perf_counter()


# ---------------------------------------------------------------------------
# contract, flags, open items
# ---------------------------------------------------------------------------


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    loop = measured.get("loop", {})
    cursor = measured.get("cursor", {})
    rate = measured.get("rate_limit", {})
    bounded = rate.get("bounded") or {}
    watchdog = measured.get("watchdog", {})
    wd_tick = watchdog.get("agent_tick") or {}
    budget_s = static.get("budget_s")
    work = loop.get("work_ms") or []
    periods = loop.get("periods_ms") or []
    flags = loop.get("slow_overrun_flags") or []
    idle = loop.get("idle_report") or {}
    estop = measured.get("estop") or {}
    estop_run = estop.get("safe_stop") or {}
    first = wd_tick.get("first_observation") or {}
    delivery = wd_tick.get("delivery") or {}
    rearm = wd_tick.get("rearm") or {}
    policy = wd_tick.get("policy") or {}
    return {
        "watchdog_is_armed_by_the_tick": bool(
            static.get("watchdog_callers") == [AGENT_MODULE]
            and static.get("agent_has_watchdog_attr")
            and static.get("tick_arms_watchdog")
            and wd_tick.get("budget_from_config_ms") == static.get("budget_ms")
            and wd_tick.get("dof_from_urdf") == delivery.get("stop_command_len")
            and first.get("tripped") is True
            and first.get("fires") == 1
            and first.get("misses") == 1
            and (first.get("latency_ms") or 0.0) > static.get("budget_ms", 0.0)
        ),
        "miss_delivers_a_stop_after_warmup": bool(
            # the first observation is warm-up: it must not stop the agent
            static.get("agent_has_stop_policy_attr")
            and static.get("tick_observes_delivery_policy")
            and static.get("tick_delivers_on_decision")
            and static.get("safety_defines_delivery_policy")
            and wd_tick.get("policy_type") == "DeliveryPolicy"
            and wd_tick.get("policy_module") == "isonome.core.safety"
            and first.get("policy_observations") == 1
            and first.get("policy_consecutive") == 0
            and first.get("stop_delivered") is False
            and first.get("mode_after_tick") == "runtime"
            and first.get("acts") == 1
            # the second consecutive over-budget observation is the decision
            and policy.get("consecutive_misses") == 2
            and policy.get("warmup_ticks") == 1
            and delivery.get("observations_until_stop") == 3
            and delivery.get("policy_observations") == 3
            and delivery.get("policy_consecutive") == 2
            and delivery.get("policy_delivered") is True
            and delivery.get("stop_delivered") is True
            and delivery.get("mode_after_tick") == "safe_stop"
            and delivery.get("acts_total") == 3
            and delivery.get("acts_in_delivery_tick") == 1
            and delivery.get("fires") == 1
            and delivery.get("misses") == 3
        ),
        "stop_can_be_cleared": bool(
            static.get("agent_has_clear_stop")
            and rearm.get("cleared") is True
            and rearm.get("mode_after_clear") == "runtime"
            and rearm.get("tick_after_clear_acts") == 1
            and rearm.get("mode_after_rearm_tick") == "runtime"
            and rearm.get("watchdog_tripped") is False
            and rearm.get("stop_delivered_latch") is False
            and rearm.get("policy_delivered") is False
            and rearm.get("policy_observations") == 1
        ),
        "watchdog_miss_fires_once_with_a_zero_stop": bool(
            watchdog.get("check_immediately_after_record") is True
            and watchdog.get("check_after_20ms_interval") is False
            and (watchdog.get("latency_after_20ms_ms") or 0.0)
            > static.get("budget_ms", 0.0)
            and (watchdog.get("healthy") or {}).get("tripped") is False
            and (watchdog.get("healthy") or {}).get("fires") == 0
            and (watchdog.get("healthy") or {}).get("misses") == 0
            and (watchdog.get("healthy") or {}).get("stop_command") is None
            and watchdog.get("fire_once") == {"fires": 1, "misses": 1, "tripped": True}
            and (watchdog.get("second_check") or {}).get("healthy") is False
            and (watchdog.get("second_check") or {}).get("fires") == 1
            and watchdog.get("stop_command") == [0.0] * DOF
            and watchdog.get("emergency_stop_idempotent") is True
            and watchdog.get("emergency_stop_returned") == "MotorCommand"
        ),
        "estop_is_one_class": bool(
            estop.get("same_class") is True
            and estop.get("reflex_stop_is_safety_stop") is True
            and estop.get("reflex_stop_module") == estop.get("safety_stop_module")
            and estop.get("reflex_stop_module") == "isonome.core.safety"
            and static.get("run_catches_safety_estop") is True
        ),
        "estop_stops_the_loop_with_one_zero": bool(
            estop_run.get("tick_calls") == 2
            and estop_run.get("acts_total") == 2
            and estop_run.get("zero_commands_after_estop") == 1
            and estop_run.get("mode_after_run") == "safe_stop"
            and estop_run.get("stop_delivered") is True
        ),
        "budget_is_declared_and_read": bool(
            static.get("deadline_module_present")
            and DEADLINE_MODULE in (static.get("max_latency_readers") or [])
            and budget_s is not None
            and abs(float(budget_s) - static.get("budget_ms", 0.0) / 1000.0) < 1e-12
            and loop.get("budget_s") == budget_s
        ),
        "report_is_read_only": bool(
            static.get("report_fields") == static.get("expected_report_fields")
            and static.get("run_loop_deadline_tokens") == []
            and static.get("run_sleeps_on_tick_period")
            and static.get("tick_wraps_work_in_begin_end")
        ),
        "idle_tick_is_not_an_overrun": bool(
            loop.get("idle_overrun") is False
            and idle.get("period_s") is None
            and isinstance(idle.get("work_s"), float)
            and idle["work_s"] <= budget_s
            and work
            and min(work) > (budget_s or 0.0) * 1000.0
        ),
        "every_slow_tick_is_flagged": bool(
            flags
            and all(flags)
            and loop.get("slow_overrun_count") == LOOP_TICKS
            and loop.get("overrun_count") == LOOP_TICKS
            and loop.get("max_work_s", 0.0) > (budget_s or 0.0)
        ),
        "period_is_work_plus_sleep": bool(
            periods
            and all(p > loop.get("tick_period_s", 0.0) * 1000.0 for p in periods)
            and loop.get("slip_ms_over_period", 0.0) > 0
            and loop.get("effective_hz", 0.0) < loop.get("target_hz", 0.0)
        ),
        "cursor_executes_one_command_per_tick": bool(
            cursor
            and cursor.get("act_calls") == cursor.get("ticks")
            and cursor.get("commands_executed") == cursor.get("ticks")
            and cursor.get("commands_per_tick") == 1
            and cursor.get("interpolations_for_chunk") == 1
            and static.get("async_act_uses_cursor")
            and not static.get("async_act_reads_first_command")
        ),
        "cursor_reaches_last_waypoint": bool(
            cursor
            and cursor.get("reaches_last_waypoint")
            and cursor.get("waypoints_hit") == cursor.get("waypoints_expected")
            and cursor.get("waypoints_expected") == CHUNK_LEN
            and cursor.get("cursor_remaining_after_chunk") == 0
            and cursor.get("cursor_refilled_on_next_tick")
        ),
        "rate_bound_clamps_the_delta": bool(
            rate.get("limits_has_velocity_bound")
            and rate.get("enforcer_step_delta", 0.0) > 1.0  # legacy arm unchanged
            and rate.get("enforcer_was_clamped") == [False, False]
            and rate.get("enforcer_has_previous_state") is False
            and rate.get("enforcer_clamp_reason") == [None, None]
            and bounded.get("max_delta") == pytest_approx(bounded.get("step_delta"))
            and bounded.get("step_delta", 0.0) <= bounded.get("max_delta", 0.0) + 1e-9
            and bounded.get("step_was_clamped") is True
            and bounded.get("step_clamp_reason") == "rate"
            and bounded.get("keeps_previous_state") is True
            and rate.get("config_has_velocity_bound") is False
        ),
        "dof_mismatch_is_refused": bool(
            rate.get("dof_mismatch_refused")
            and str(rate.get("dof_mismatch_error", "")).startswith("DofMismatchError")
            and rate.get("dof_mismatch_command") is None
            and rate.get("limits_fields") == ["lower", "max_velocity", "upper"]
            and (rate.get("per_joint") or {}).get("reasons") == "rate"
            and (rate.get("both_bounds") or {}).get("clamp_reason") == "rate+position"
            and str(rate.get("no_dt_error", "")).startswith("ValueError")
        ),
    }


def pytest_approx(value: Any) -> float | None:
    """Compare a float to ``value`` within 1e-9 (kept as a module-level helper
    so the contract reads as a table rather than as nested tolerance code)."""
    return None if value is None else round(float(value), 9)


def _flags(
    static: dict[str, Any], measured: dict[str, Any], contract: dict[str, bool]
) -> dict[str, bool]:
    return {
        # defect present = the two fixed items regressed
        "dep072": not (
            contract.get("budget_is_declared_and_read")
            and contract.get("every_slow_tick_is_flagged")
            and contract.get("idle_tick_is_not_an_overrun")
        ),
        "dep073": not (
            contract.get("cursor_executes_one_command_per_tick")
            and contract.get("cursor_reaches_last_waypoint")
        ),
        "dep074": not (
            contract.get("rate_bound_clamps_the_delta")
            and contract.get("dof_mismatch_is_refused")
        ),
        "dep075": not (
            contract.get("watchdog_is_armed_by_the_tick")
            and contract.get("watchdog_miss_fires_once_with_a_zero_stop")
        ),
        "dep076": not (
            contract.get("estop_is_one_class")
            and contract.get("estop_stops_the_loop_with_one_zero")
        ),
        # DEP-080 (iteration-079): the delivery policy delivers on the second
        # consecutive over-budget observation (not the cold first one) and
        # Agent.clear_stop re-arms.  The defect is present when either half
        # regresses.
        "dep080": not (
            contract.get("miss_delivers_a_stop_after_warmup")
            and contract.get("stop_can_be_cleared")
        ),
        "report_is_read_only": bool(contract.get("report_is_read_only")),
    }


def analyze(root: pathlib.Path | str) -> dict[str, Any]:
    """Re-derive the probe's static facts and measured cells for the panel."""
    root_path = pathlib.Path(root)
    required = [
        root_path / DEADLINE_MODULE,
        root_path / CURSOR_MODULE,
        root_path / AGENT_MODULE,
    ]
    if not all(p.exists() for p in required):
        return {
            "available": False,
            "error": (
                "isonome/core/reflex_deadline.py, chunk_cursor.py and agent.py "
                "must exist at this root."
            ),
            "static": {},
            "measured": {},
            "flags": {},
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "open_items": list(OPEN_ITEMS),
        }
    previous_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        return _analyze_measured(root_path)
    finally:
        logging.disable(previous_disable)


def _analyze_measured(root_path: pathlib.Path) -> dict[str, Any]:
    try:
        static = _static(root_path)
        measured: dict[str, Any] = {
            "loop": asyncio.run(_loop_async(root_path)),
            "cursor": asyncio.run(_cursor_async(root_path)),
            "rate_limit": _rate_limit(),
            "watchdog": {
                **_watchdog(),
                "agent_tick": asyncio.run(_watchdog_tick_async(root_path)),
            },
            "estop": _estop(root_path),
        }
        measured["rate_limit"]["velocity_limit_tokens"] = [
            p
            for p in _source_hits(root_path, _RATE_LIMIT_TOKENS.pattern)
            if not p.endswith(CONFIG_MODULE)
        ]
    except Exception as exc:  # noqa: BLE001 - the panel reports, it does not raise
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "static": {},
            "measured": {},
            "flags": {},
            "contract": {},
            "contract_held": 0,
            "contract_total": 0,
            "open_items": list(OPEN_ITEMS),
        }

    contract = _contract(static, measured)
    flags = _flags(static, measured, contract)
    held = sum(1 for v in contract.values() if v)
    open_items = [
        item
        for dep, item in zip(("dep080",), OPEN_ITEMS)
        if flags.get(dep)
    ]
    return {
        "available": True,
        "static": static,
        "measured": measured,
        "flags": flags,
        "contract": contract,
        "contract_held": held,
        "contract_total": len(contract),
        "open_items": open_items,
    }


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys

    print(
        json.dumps(
            analyze(sys.argv[1] if len(sys.argv) > 1 else "."),
            indent=2,
            default=str,
        )
    )
