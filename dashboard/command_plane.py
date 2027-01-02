"""Command plane · who carries a command between components — the dashboard's read
of DEP-081..085 (direction 17).

The architecture (diagram 8) draws a ROS 2 topic graph: a
``/isonome/agents/{id}/partial_action`` per agent, a
``/isonome/coordinator/full_action``, a ``/isonome/reflex/safe_action`` and a
``/isonome/fsm/phase``.  architecture-gaps §7 says "no ROS2 integration
anywhere".  ``examples/transport_probe.py`` measured what carries a command
instead, and what would have to be true for one to cross a process boundary:

  DEP-081  ``Coordinator.boot()`` leaves sub-agents IDLE and ``_safe_agent_tick``
           promotes every mode outside ``("runtime", "idle")`` — so IDLE is never
           ticked (0 sub-agent acts) and a latched ``SAFE_STOP`` is re-armed to
           ``runtime`` by one tick.
  DEP-082  ``_extract_command`` reads ``soma._last_command``, which only the
           no-bridge ``soma.act()`` path writes: with a body bridge attached
           every partial is zeros, the merged ``FullAction`` is zeros, and the
           coordinator writes it **last** to the shared bridge — three acts per
           tick, last write 0.0.
  DEP-083  no command type carries a tick, clock, sequence or phase, and
           ``model_dump()`` is one-way (``PartialAction(**dump)`` raises on
           ``dof_slice``); two identical ticks are byte-identical payloads.
  DEP-084  ``MessageBus`` — the only transport object — has 0 production
           importers, no QoS attribute, drops at depth 100 without a counter and
           skips the subscriber for a dropped message.
  DEP-085  the coordinator's 5 ms (200 Hz) loop drives 100 Hz sub-agents at
           ~143 Hz, so a tick-counted 1 Hz chunk lasts 0.70 s.

All five are open; the panel reports them as flags, not failures, and the
contract statements describe the measurement — a fix flips a flag and fails the
statement that names the defect.

This module is the dashboard's static + measured twin of
``examples/transport_probe.py`` cells A–D, re-derived rather than imported:
cell B dumps and reloads the five command types, cell C boots a real
``Coordinator`` with two sub-agents and a shared body bridge and counts every
``act()``, cell D runs 20 coordinator ticks and measures the sub-agent rate,
publishes 150 messages on a real ``MessageBus``, runs ``Coordinator.run()`` for
60 ms and times a loopback pipe round trip.  The static side reads the source:
``rclpy``/``DDS`` hits, ``MessageBus`` importers, the command-type fields, the
``_last_command`` reader and the ``_safe_agent_tick`` mode check.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import pathlib
import re
import statistics
import time
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF_REL = "examples/robot_arm.urdf"

COORD_MODULE = "isonome/core/coordination/coordinator.py"
AGENT_MODULE = "isonome/core/agent.py"
STATE_MODULE = "isonome/core/state.py"
BUS_MODULE = "isonome/core/bus.py"
SOMA_MODULE = "isonome/core/layers/soma.py"
CLI_MODULE = "isonome/cli.py"

COMMAND_TYPES = (
    "PartialAction",
    "FullAction",
    "CorrectedMotorCommand",
    "SafeMotorCommand",
)
STATE_TYPES = COMMAND_TYPES + ("FSMStateSnapshot",)

#: a field name that would make a message self-describing on the wire
STAMP_RX = re.compile(r"tick|clock|time|seq|sequence|stamp|phase")

SLICE_A = slice(0, 4)
SLICE_B = slice(4, 7)
TICK_COUNT = 3
RUN_TICKS = 20
RUN_SECONDS = 0.06
BUS_PUBLISHED = 150
PIPE_CROSSES = 2000
CONST_VALUE = 0.5
CONST_DIM = 14

OPEN_ITEMS = ("DEP-081", "DEP-082", "DEP-083", "DEP-084", "DEP-085")


# ---------------------------------------------------------------------------
# source helpers
# ---------------------------------------------------------------------------


def _source(root: pathlib.Path, rel: str) -> str:
    try:
        return (root / rel).read_text()
    except OSError:
        return ""


def _source_hits(root: pathlib.Path, pattern: str, subdir: str = "isonome") -> int:
    rx = re.compile(pattern)
    hits = 0
    base = root / subdir
    if not base.exists():
        return 0
    for path in base.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        try:
            hits += len(rx.findall(path.read_text(errors="ignore")))
        except OSError:
            continue
    return hits


def _source_files(root: pathlib.Path, pattern: str, subdir: str = "isonome") -> list[str]:
    rx = re.compile(pattern)
    found: list[str] = []
    base = root / subdir
    if not base.exists():
        return found
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            if rx.search(path.read_text(errors="ignore")):
                found.append(str(path.relative_to(root)))
        except OSError:
            continue
    return found


def _class_node(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _class_fields(tree: ast.Module, name: str) -> list[str]:
    node = _class_node(tree, name)
    if node is None:
        return []
    fields: list[str] = []
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            fields.append(stmt.target.id)
    return fields


def _bus_importers(root: pathlib.Path) -> list[str]:
    """Files under isonome/ that import the bus (excluding bus.py itself)."""
    base = root / "isonome"
    if not base.exists():
        return []
    importers: list[str] = []
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts or path.as_posix().endswith(BUS_MODULE):
            continue
        try:
            tree = ast.parse(path.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "bus" in node.module.split("."):
                importers.append(str(path.relative_to(root)))
                break
            if isinstance(node, ast.Import) and any(
                "bus" in (alias.name.split(".")) for alias in node.names
            ):
                importers.append(str(path.relative_to(root)))
                break
    return sorted(set(importers))


def _mode_check_tuple(root: pathlib.Path) -> dict[str, Any]:
    """The literal mode tuple ``_safe_agent_tick`` compares against, parsed from source."""
    text = _source(root, COORD_MODULE)
    result: dict[str, Any] = {
        "found": False,
        "compared_modes": [],
        "promotes_idle": None,
        "promotes_safe_stop": None,
    }
    if not text:
        return result
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return result
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != "_safe_agent_tick":
            continue
        result["found"] = True
        for sub in ast.walk(node):
            if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(
                sub.ops[0], (ast.NotIn, ast.In)
            ):
                target = sub.comparators[0]
                if isinstance(target, (ast.Tuple, ast.List, ast.Set)):
                    modes = [
                        elt.value
                        for elt in target.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
                    if modes:
                        result["compared_modes"] = sorted(modes)
                        is_in = isinstance(sub.ops[0], ast.In)
                        # `promote when mode not in (...)` → the listed modes are NOT promoted
                        listed_promoted = is_in
                        result["promotes_idle"] = ("idle" in modes) == listed_promoted
                        result["promotes_safe_stop"] = ("safe_stop" in modes) == listed_promoted
                        break
        break
    return result


def _static(root: pathlib.Path) -> dict[str, Any]:
    state_src = _source(root, STATE_MODULE)
    try:
        state_tree = ast.parse(state_src) if state_src else ast.Module(body=[], type_ignores=[])
    except SyntaxError:
        state_tree = ast.Module(body=[], type_ignores=[])
    fields = {name: _class_fields(state_tree, name) for name in STATE_TYPES}
    stamped = {
        name: [f for f in fields.get(name, []) if STAMP_RX.search(f)]
        for name in STATE_TYPES
    }
    coord_src = _source(root, COORD_MODULE)
    agents_src = _source(root, AGENT_MODULE)
    soma_src = _source(root, SOMA_MODULE)
    reads_sub_agent_rate = bool(
        re.search(
            r"agent\.(?:reflex\.)?frequency|slot\.agent\.tick_period|min\([^)]*frequency",
            coord_src,
        )
    )
    return {
        "source_hits": {
            "rclpy": _source_hits(root, r"\brclpy\b"),
            "ros2": _source_hits(root, r"ros2"),
            "dds": _source_hits(root, r"\bDDS\b"),
            "partial_action": _source_hits(root, r"partial_action"),
            "safe_action": _source_hits(root, r"safe_action"),
            "fsm_phase": _source_hits(root, r"fsm[/_]phase"),
        },
        "ros2_files": _source_files(root, r"ros2"),
        "message_bus_production_importers": _bus_importers(root),
        "message_bus_has_drop_counter_source": bool(
            re.search(r"_drop|drop_count|dropped", _source(root, BUS_MODULE))
        ),
        "command_fields": fields,
        "stamped_fields": stamped,
        "stamped_command_types": [n for n in COMMAND_TYPES if stamped.get(n)],
        "coordinator_reads_private_last_command": "_last_command" in coord_src,
        "agent_writes_private_last_command": "_last_command" in (agents_src + soma_src),
        "safe_agent_tick": _mode_check_tuple(root),
        "coordinator_reads_sub_agent_rate": reads_sub_agent_rate,
        "has_rclpy_import": bool(re.search(r"import rclpy|from rclpy", _source(root, COORD_MODULE) + agents_src)),
    }


# ---------------------------------------------------------------------------
# measured · cell B (message schema), C (write path), D (rate and queue)
# ---------------------------------------------------------------------------


class _ConstPolicy:
    """Deterministic nonzero chunk: 14 canonical dims, all 0.5."""

    def __init__(self, value: float = CONST_VALUE, dim: int = CONST_DIM) -> None:
        self.value = value
        self.dim = dim
        self.calls = 0

    def infer(self, raw_state: Any, prompt: str) -> Any:
        import torch

        self.calls += 1
        return torch.full((1, self.dim), self.value)


def _make_agent(root: pathlib.Path, name: str, engine: str) -> Any:
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name=name,
        soma=SomaConfig(urdf_path=str(root / URDF_REL)),
        bridge=BridgeConfig(engine=engine),
    )
    return Agent(cfg)


def _fsm() -> Any:
    from isonome.core.coordination import FSMCompiler, FSMExecutor

    return FSMExecutor(FSMCompiler().add_state("idle", initial=True).compile())


def _instrument(bridge: Any, label: str, acts: list[tuple[str, float, int, str]]) -> None:
    original = bridge.act

    async def counting(cmd: Any) -> None:
        caller = "coord" if getattr(cmd, "robot_hash", "") == "coordinator" else label
        acts.append(
            (
                caller,
                round(float(cmd.commands.abs().max()), 4),
                int(cmd.commands.shape[-1]),
                getattr(cmd, "robot_hash", ""),
            )
        )
        await original(cmd)

    bridge.act = counting  # type: ignore[method-assign]


def _message_schema_cell() -> dict[str, Any]:
    import json

    import torch

    from isonome.core.state import (
        CorrectedMotorCommand,
        FSMStateSnapshot,
        FullAction,
        PartialAction,
        SafeMotorCommand,
    )

    types: dict[str, Any] = {
        "PartialAction": PartialAction,
        "FullAction": FullAction,
        "CorrectedMotorCommand": CorrectedMotorCommand,
        "SafeMotorCommand": SafeMotorCommand,
        "FSMStateSnapshot": FSMStateSnapshot,
    }
    fields = {name: list(cls.model_fields) for name, cls in types.items()}
    stamped = {
        name: [f for f in cls.model_fields if STAMP_RX.search(f)] for name, cls in types.items()
    }

    partial = PartialAction(
        agent_id="viz", commands=torch.zeros(7), dof_slice=slice(0, 7), priority=1
    )
    dump = partial.model_dump()
    dump_slice = list(dump.get("dof_slice", ()))
    roundtrip = None
    roundtrip_error = None
    try:
        roundtrip = PartialAction(**json.loads(json.dumps(dump)))
    except Exception as exc:  # noqa: BLE001 - the panel reports, it does not raise
        roundtrip_error = f"{type(exc).__name__}: {exc}"

    payloads: dict[str, str] = {}

    def _payload(dof: int, value: float) -> str:
        message = PartialAction(
            agent_id="viz",
            commands=torch.full((dof,), value),
            dof_slice=slice(0, dof),
            priority=1,
            weight=1.0,
        )
        return json.dumps(message.model_dump())

    for dof in (7, 14, 32):
        payloads[f"dof_{dof}"] = _payload(dof, 0.1)
    zero = _payload(7, 0.0)
    two = [_payload(7, 0.0), _payload(7, 0.0)]
    return {
        "partial_fields": fields["PartialAction"],
        "full_fields": fields["FullAction"],
        "plane_fields": fields,
        "stamp_fields": stamped,
        "types_with_a_stamp": [n for n, f in stamped.items() if f],
        "dump_dof_slice": dump_slice,
        "slice_roundtrip_equal": slice(*dump_slice) == partial.dof_slice,
        "roundtrip_ok": roundtrip is not None,
        "roundtrip_error": roundtrip_error,
        "payload_bytes": {k: len(v.encode()) for k, v in payloads.items()},
        "payload_bytes_zero_7": len(zero.encode()),
        "consecutive_payloads_identical": two[0] == two[1],
        "identical_payloads_indistinguishable": two[0] == two[1],
        "sequence_observable": any(STAMP_RX.search(f) for f in fields["PartialAction"]),
    }


async def _stop_latch_arm(root: pathlib.Path) -> dict[str, Any]:
    from isonome.core.coordination import Coordinator, PriorityMerger, SubAgentSlot
    from isonome.core.safety import AgentMode

    a = _make_agent(root, "viz_stop_a", "mock")
    b = _make_agent(root, "viz_stop_b", "mock")
    coord = Coordinator(
        slots=[
            SubAgentSlot(agent=a, agent_id="a", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=b, agent_id="b", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        total_dof=7,
    )
    await coord.boot()
    a.mode = AgentMode.SAFE_STOP
    before = a.mode.value
    await coord.tick()
    after = a.mode.value
    await coord.shutdown()
    return {
        "mode_before_coordinator_tick": before,
        "mode_after_coordinator_tick": after,
        "stop_latch_survives_coordinator_tick": after == "safe_stop",
    }


async def _command_plane_async(root: pathlib.Path) -> dict[str, Any]:
    from isonome.core.coordination import Coordinator, PriorityMerger, SubAgentSlot
    from isonome.core.safety import AgentMode

    a = _make_agent(root, "viz_a", "mock")
    b = _make_agent(root, "viz_b", "mock")
    acts: list[tuple[str, float, int, str]] = []

    coord = Coordinator(
        slots=[
            SubAgentSlot(agent=a, agent_id="a", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=b, agent_id="b", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        body_bridge=a._body_bridge,
        total_dof=7,
    )
    await coord.boot()
    a.jepa._policy = _ConstPolicy()
    b.jepa._policy = _ConstPolicy()
    _instrument(a._body_bridge, "a", acts)
    _instrument(b._body_bridge, "b", acts)

    modes_after_boot = [s.agent.mode.value for s in coord.slots]

    full_as_booted = await coord.tick()
    acts_as_booted = list(acts)
    acts.clear()

    for slot in coord.slots:
        slot.agent.mode = AgentMode.RUNTIME
    full = await coord.tick()
    acts_forced = list(acts)

    arm2b = await _stop_latch_arm(root)

    result = {
        "modes_after_coordinator_boot": modes_after_boot,
        "as_booted_acts": len(acts_as_booted),
        "as_booted_act_labels": [x[0] for x in acts_as_booted],
        "as_booted_full_action_norm": round(float(full_as_booted.commands.abs().max()), 4),
        "as_booted_merged_from": full_as_booted.merged_from,
        "sub_agents_that_executed_as_booted": len(
            [x for x in acts_as_booted if x[0] != "coord"]
        ),
        "forced_acts": len(acts_forced),
        "forced_act_labels": [x[0] for x in acts_forced],
        "forced_act_norms": {x[0]: x[1] for x in acts_forced},
        "act_calls_per_coordinator_tick": len(acts_forced),
        "writers_on_the_shared_bridge": len({x[0] for x in acts_forced if x[0] in ("a", "coord")}),
        "sub_agent_command_norm": max(
            (x[1] for x in acts_forced if x[0] != "coord"), default=None
        ),
        "coordinator_full_action_norm": round(float(full.commands.abs().max()), 4),
        "last_write_norm": acts_forced[-1][1] if acts_forced else None,
        "last_write_is_zero": (acts_forced[-1][1] == 0.0) if acts_forced else None,
        "full_action_commands": [round(float(x), 4) for x in full.commands.reshape(-1)],
        "merged_from": full.merged_from,
        "soma_last_command_after_tick": (
            None
            if a.soma._last_command is None
            else round(float(a.soma._last_command.abs().max()), 4)
        ),
        "extracted_partial_is_zeros": float(full.commands.abs().max()) == 0.0,
        "coordinator_reads_soma_private_attr": "soma._last_command",
        "stop_latch": arm2b,
        "stop_latch_survives_coordinator_tick": arm2b["stop_latch_survives_coordinator_tick"],
        "stop_mode_after_coordinator_tick": arm2b["mode_after_coordinator_tick"],
    }
    await coord.shutdown()

    # --- no body bridge at all (engine="none") ---------------------------
    c = _make_agent(root, "viz_c", "none")
    d = _make_agent(root, "viz_d", "none")
    coord2 = Coordinator(
        slots=[
            SubAgentSlot(agent=c, agent_id="c", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=d, agent_id="d", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        total_dof=7,
    )
    await coord2.boot()
    c.jepa._policy = _ConstPolicy()
    d.jepa._policy = _ConstPolicy()
    for slot in coord2.slots:
        slot.agent.mode = AgentMode.RUNTIME
    full2 = await coord2.tick()
    result.update(
        {
            "no_bridge_soma_last_command": (
                None
                if c.soma._last_command is None
                else round(float(c.soma._last_command.abs().max()), 4)
            ),
            "no_bridge_full_action_norm": round(float(full2.commands.abs().max()), 4),
            "no_bridge_merged_from": full2.merged_from,
            "no_bridge_full_commands": [round(float(x), 4) for x in full2.commands.reshape(-1)],
        }
    )
    await coord2.shutdown()
    return result


async def _rate_async(root: pathlib.Path) -> dict[str, Any]:
    from isonome.core.bus import Channel, MessageBus
    from isonome.core.coordination import Coordinator, PriorityMerger, SubAgentSlot
    from isonome.core.safety import AgentMode

    a = _make_agent(root, "viz_rate_a", "mock")
    b = _make_agent(root, "viz_rate_b", "mock")
    coord = Coordinator(
        slots=[
            SubAgentSlot(agent=a, agent_id="a", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=b, agent_id="b", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        total_dof=7,
    )
    await coord.boot()
    a.jepa._policy = _ConstPolicy()
    b.jepa._policy = _ConstPolicy()
    for slot in coord.slots:
        slot.agent.mode = AgentMode.RUNTIME
    times: list[float] = []
    for _ in range(TICK_COUNT):
        start = time.perf_counter()
        await coord.tick()
        times.append(time.perf_counter() - start)
    tick_ms = statistics.median(times) * 1000.0
    agent_tick_period = a.reflex.tick_period
    coord_period = coord.tick_period

    sub_ticks = 0
    original_tick = a.tick

    async def counting_tick() -> None:
        nonlocal sub_ticks
        sub_ticks += 1
        await original_tick()

    a.tick = counting_tick  # type: ignore[method-assign]
    t0 = time.perf_counter()
    for _ in range(RUN_TICKS):
        await coord.tick()
        await asyncio.sleep(coord_period)
    elapsed = time.perf_counter() - t0
    sub_rate = sub_ticks / elapsed
    a.tick = original_tick  # type: ignore[method-assign]

    await coord.shutdown()
    await b.shutdown()

    # --- MessageBus: the only transport object in the package -------------
    bus = MessageBus()
    await bus.start()
    received: list[int] = []

    async def subscriber(message: Any) -> None:
        received.append(message)

    bus.subscribe(Channel.SENSORS, subscriber)
    before = len(asyncio.all_tasks())
    publish_us = 0.0
    t0 = time.perf_counter()
    for i in range(BUS_PUBLISHED):
        await bus.publish(Channel.SENSORS, i)
    publish_us = (time.perf_counter() - t0) / BUS_PUBLISHED * 1e6
    tasks_after_publish = len(asyncio.all_tasks())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    queue_depth = bus._queues[Channel.SENSORS].qsize()
    delivered_callbacks = len(received)
    drop_counter_attrs = [n for n in dir(bus) if re.search("drop|lost|overflow", n)]
    qos_attrs = [n for n in dir(bus) if re.search("reliab|durab|deadline|liveliness|history|qos|depth", n)]
    await bus.stop()

    # --- what Coordinator.run() does as shipped ---------------------------
    ra = _make_agent(root, "viz_run_a", "mock")
    rb = _make_agent(root, "viz_run_b", "mock")
    r_acts: list[tuple[str, float, int, str]] = []
    rcoord = Coordinator(
        slots=[
            SubAgentSlot(agent=ra, agent_id="a", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=rb, agent_id="b", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        body_bridge=ra._body_bridge,
        total_dof=7,
    )
    await rcoord.boot()
    _instrument(ra._body_bridge, "a", r_acts)
    _instrument(rb._body_bridge, "b", r_acts)
    t0 = time.perf_counter()
    await rcoord.run(duration_s=RUN_SECONDS)
    run_elapsed = time.perf_counter() - t0
    run_arm = {
        "seconds": round(run_elapsed, 3),
        "acts": len(r_acts),
        "acts_per_second": round(len(r_acts) / run_elapsed, 1),
        "sub_agent_acts": len([x for x in r_acts if x[0] != "coord"]),
        "zero_acts": len([x for x in r_acts if x[1] == 0.0]),
    }

    # --- what a crossing costs on this box --------------------------------
    read_fd, write_fd = os.pipe()
    payload = b'{"agent_id":"a","commands":[0.1,0.2]}'
    t0 = time.perf_counter()
    for _ in range(PIPE_CROSSES):
        os.write(write_fd, payload)
        os.read(read_fd, len(payload))
    pipe_us = (time.perf_counter() - t0) / PIPE_CROSSES * 1e6
    os.close(read_fd)
    os.close(write_fd)

    msgs_per_tick = 5
    messages_per_second = msgs_per_tick * (1.0 / agent_tick_period)
    return {
        "coordinator_default_hz": round(1.0 / coord_period, 1),
        "coordinator_tick_period_ms": round(coord_period * 1000.0, 2),
        "agent_tick_period_ms": round(agent_tick_period * 1000.0, 2),
        "agent_tick_hz": round(1.0 / agent_tick_period, 1),
        "sub_agent_ticks_under_coordinator": sub_ticks,
        "sub_agent_tick_hz_under_coordinator": round(sub_rate, 1),
        "sub_agent_rate_vs_declared": round(sub_rate / (1.0 / agent_tick_period), 2),
        "coordinator_tick_ms_median": round(tick_ms, 2),
        "coordinator_max_rate_hz": round(1000.0 / tick_ms, 1),
        "consumer_outruns_producer": round(1.0 / coord_period, 1) > round(1.0 / agent_tick_period, 1),
        "messages_per_tick": msgs_per_tick,
        "messages_per_second_at_agent_rate": round(messages_per_second, 1),
        "architecture_vla_publish_hz": 200,
        "per_agent_200hz_possible": (1.0 / agent_tick_period) >= 200.0,
        "bus_publish_us": round(publish_us, 2),
        "bus_messages_published": BUS_PUBLISHED,
        "bus_queue_maxsize": bus._queues[Channel.SENSORS].maxsize,
        "bus_queue_depth_after_publish": queue_depth,
        "bus_dropped": BUS_PUBLISHED - queue_depth,
        "bus_delivered_callbacks": delivered_callbacks,
        "bus_tasks_spawned_by_publish": tasks_after_publish - before,
        "bus_has_drop_counter": bool(drop_counter_attrs),
        "bus_qos_attrs": qos_attrs,
        "bus_buffer_horizon_s": round(queue_depth / messages_per_second, 3),
        "pipe_roundtrip_us": round(pipe_us, 1),
        "pipe_cost_fraction_of_5ms_budget": round(pipe_us / 1000.0 / 5.0, 5),
        "run_loop": run_arm,
    }


# ---------------------------------------------------------------------------
# contract · flags · open items
# ---------------------------------------------------------------------------


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    schema = measured["message_schema"]
    plane = measured["command_plane"]
    rate = measured["rate_and_queue"]
    hits = static.get("source_hits") or {}
    mode = static.get("safe_agent_tick") or {}
    run_loop = rate.get("run_loop") or {}
    payload = schema.get("payload_bytes") or {}

    return {
        "no_transport_object_in_the_package": (
            hits.get("rclpy") == 0
            and hits.get("dds") == 0
            and static.get("ros2_files") == [CLI_MODULE]
            and static.get("message_bus_production_importers") == []
            and static.get("has_rclpy_import") is False
        ),
        "the_command_crosses_by_private_attribute": (
            static.get("coordinator_reads_private_last_command") is True
            and plane.get("soma_last_command_after_tick") is None
            and plane.get("no_bridge_soma_last_command") == CONST_VALUE
            and plane.get("no_bridge_full_action_norm") == CONST_VALUE
        ),
        "the_message_has_no_stamp": (
            static.get("stamped_command_types") == []
            and schema.get("types_with_a_stamp") == ["FSMStateSnapshot"]
            and schema.get("sequence_observable") is False
        ),
        "the_dump_cannot_be_loaded": (
            schema.get("roundtrip_ok") is False
            and "dof_slice" in str(schema.get("roundtrip_error") or "")
        ),
        "two_identical_ticks_are_indistinguishable": (
            schema.get("consecutive_payloads_identical") is True
            and bool(payload)
            and payload.get("dof_7", 0) < payload.get("dof_14", 0) < payload.get("dof_32", 0)
        ),
        "a_bridge_zeros_every_partial": (
            plane.get("extracted_partial_is_zeros") is True
            and plane.get("no_bridge_full_action_norm") == CONST_VALUE
            and plane.get("sub_agent_command_norm") == CONST_VALUE
        ),
        "a_tick_writes_three_times_and_the_last_is_zero": (
            plane.get("act_calls_per_coordinator_tick") == 3
            and plane.get("writers_on_the_shared_bridge") == 2
            and plane.get("last_write_norm") == 0.0
            and plane.get("forced_act_labels") == ["a", "b", "coord"]
        ),
        "the_coordinator_boots_its_agents_idle": (
            plane.get("modes_after_coordinator_boot") == ["idle", "idle"]
            and plane.get("as_booted_acts") == 1
            and plane.get("sub_agents_that_executed_as_booted") == 0
            and mode.get("found") is True
            and mode.get("promotes_idle") is False
        ),
        "a_latched_stop_does_not_survive_a_tick": (
            plane.get("stop_latch_survives_coordinator_tick") is False
            and plane.get("stop_mode_after_coordinator_tick") == "runtime"
            and mode.get("promotes_safe_stop") is True
        ),
        "the_coordinator_outruns_the_agent_declared_rate": (
            rate.get("coordinator_default_hz") == 200.0
            and rate.get("agent_tick_hz") == 100.0
            and float(rate.get("sub_agent_rate_vs_declared", 0.0)) >= 1.15
            and static.get("coordinator_reads_sub_agent_rate") is False
        ),
        "the_bus_drops_messages_without_counting_them": (
            rate.get("bus_queue_maxsize") == 100
            and rate.get("bus_dropped") == BUS_PUBLISHED - 100
            and rate.get("bus_delivered_callbacks") == 100
            and rate.get("bus_has_drop_counter") is False
            and rate.get("bus_qos_attrs") == []
            and static.get("message_bus_has_drop_counter_source") is False
        ),
        "the_crossing_is_cheap_relative_to_the_budget": (
            float(rate.get("pipe_roundtrip_us", 1e9)) < 100.0
            and float(rate.get("pipe_cost_fraction_of_5ms_budget", 1.0)) < 0.01
        ),
        "the_fleet_loop_writes_zeros_and_ticks_nobody": (
            run_loop.get("sub_agent_acts") == 0
            and run_loop.get("zero_acts") == run_loop.get("acts")
            and int(run_loop.get("acts", 0)) > 0
        ),
    }


def _flags(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    plane = measured["command_plane"]
    rate = measured["rate_and_queue"]
    schema = measured["message_schema"]
    hits = static.get("source_hits") or {}
    run_loop = rate.get("run_loop") or {}
    return {
        "dep081": (
            plane.get("modes_after_coordinator_boot") == ["idle", "idle"]
            and plane.get("sub_agents_that_executed_as_booted") == 0
            and plane.get("stop_latch_survives_coordinator_tick") is False
        ),
        "dep082": (
            plane.get("extracted_partial_is_zeros") is True
            and plane.get("soma_last_command_after_tick") is None
            and plane.get("writers_on_the_shared_bridge") == 2
            and plane.get("last_write_norm") == 0.0
        ),
        "dep083": (
            static.get("stamped_command_types") == []
            and schema.get("roundtrip_ok") is False
            and schema.get("consecutive_payloads_identical") is True
        ),
        "dep084": (
            static.get("message_bus_production_importers") == []
            and rate.get("bus_has_drop_counter") is False
            and int(rate.get("bus_dropped", 0)) > 0
        ),
        "dep085": float(rate.get("sub_agent_rate_vs_declared", 0.0)) >= 1.15
        and static.get("coordinator_reads_sub_agent_rate") is False,
        # informational
        "rclpy_present": hits.get("rclpy", 0) > 0,
        "one_writer": plane.get("writers_on_the_shared_bridge") == 1,
        "schema_roundtrips": bool(schema.get("roundtrip_ok")),
        "bus_has_drop_counter": bool(rate.get("bus_has_drop_counter")),
        "fleet_loop_ticks_agents": int(run_loop.get("sub_agent_acts", 0)) > 0,
    }


def analyze(root: str | pathlib.Path) -> dict[str, Any]:
    """Static + measured twin of ``examples/transport_probe.py`` cells A–D."""
    root_path = pathlib.Path(root)
    required = (
        root_path / COORD_MODULE,
        root_path / AGENT_MODULE,
        root_path / STATE_MODULE,
        root_path / BUS_MODULE,
    )
    if not all(p.exists() for p in required):
        return {
            "available": False,
            "error": (
                "isonome/core/coordination/coordinator.py, agent.py, state.py and bus.py must "
                "exist at this root."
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
        measured = {
            "message_schema": _message_schema_cell(),
            "command_plane": asyncio.run(_command_plane_async(root_path)),
            "rate_and_queue": asyncio.run(_rate_async(root_path)),
        }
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
    flags = _flags(static, measured)
    held = sum(1 for v in contract.values() if v)
    keys = ("dep081", "dep082", "dep083", "dep084", "dep085")
    open_items = [dep for key, dep in zip(keys, OPEN_ITEMS, strict=True) if flags.get(key)]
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
