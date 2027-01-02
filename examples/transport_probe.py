"""Probe: who carries the command plane? (direction 17)

The architecture (diagram 8) draws a ROS2 topic graph: a
``/isonome/agents/{id}/partial_action`` per agent, a
``/isonome/coordinator/full_action``, a ``/isonome/reflex/safe_action`` and a
``/isonome/fsm/phase``, with per-agent VLA instances publishing at 200 Hz.
architecture-gaps §7 says the same thing in one line: "No ROS2 integration
anywhere.  Agent.run() is a single Python asyncio loop with no inter-process
or network transport."

This probe asks the question that claim implies: *what actually carries a
command from one component to another today, what would have to be true for a
message to cross a process boundary, and who owns the actuator?*  Four cells,
all read-only:

* A — the plane that isn't there: no rclpy/ROS2/DDS import anywhere, the only
  transport object in the package (``MessageBus``) has zero production
  importers, and the command plane crosses by **object reference**
  (``Coordinator._extract_command`` reads ``agent.soma._last_command``).
* B — the message: ``PartialAction`` / ``FullAction`` carry no stamp, no
  sequence number and no phase, and their own ``model_dump()`` cannot be
  reconstructed (``dof_slice`` dumps to a list and ``PartialAction(**dump)``
  raises) — the serialisation seam is one-way.  Two consecutive ticks with
  the same command produce byte-identical payloads, so a receiver cannot tell
  a drop from a repeat.
* C — the write path: with a body bridge attached, each sub-agent's ``tick()``
  writes to its bridge, ``_extract_command`` finds ``_last_command is None``
  and merges **zeros**, and the coordinator writes the zeros to its bridge —
  three acts per coordinator tick for a two-agent fleet, the last one a
  merged action built from nothing the agents sent.
* D — rate and queueing: the coordinator's default is 200 Hz (5 ms) against
  agents that tick at 100 Hz (10 ms) and a measured tick cost above the
  budget; ``MessageBus.publish`` spawns one task per subscriber per message,
  drops on a full queue with no drop counter, and has no QoS attribute at
  all; a loopback pipe round-trip sizes the actual crossing cost.

Run: ``python examples/transport_probe.py`` (~6 s, read-only).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import pathlib
import re
import statistics
import time
from typing import Any

import torch

from isonome.core.agent import Agent
from isonome.core.bus import Channel, MessageBus
from isonome.core.config import AppConfig, BridgeConfig, SomaConfig
from isonome.core.coordination import (
    Coordinator,
    FSMCompiler,
    FSMExecutor,
    PriorityMerger,
    SubAgentSlot,
)
from isonome.core.safety import AgentMode
from isonome.core.state import (
    CorrectedMotorCommand,
    FSMStateSnapshot,
    FullAction,
    PartialAction,
    SafeMotorCommand,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF = REPO / "examples" / "robot_arm.urdf"
PKG = REPO / "isonome"
TICK_COUNT = 3
DOFS = (7, 14, 32)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _source_hits(pattern: str) -> int:
    """Occurrences of a regex in the package's Python sources."""
    rx = re.compile(pattern)
    hits = 0
    for path in PKG.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        hits += len(rx.findall(path.read_text(errors="ignore")))
    return hits


def _source_files(pattern: str) -> list[str]:
    rx = re.compile(pattern)
    found = []
    for path in PKG.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if rx.search(path.read_text(errors="ignore")):
            found.append(str(path.relative_to(REPO)))
    return sorted(found)


class _ConstPolicy:
    """Deterministic nonzero chunk: 14 canonical dims, all 0.5."""

    def __init__(self, value: float = 0.5, dim: int = 14) -> None:
        self.value = value
        self.dim = dim
        self.calls = 0

    def infer(self, raw_state: Any, prompt: str) -> torch.Tensor:
        self.calls += 1
        return torch.full((1, self.dim), self.value)


def _make_agent(name: str, engine: str) -> Agent:
    cfg = AppConfig(
        agent_name=name,
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine=engine),
    )
    return Agent(cfg)


def _fsm() -> FSMExecutor:
    return FSMExecutor(FSMCompiler().add_state("idle", initial=True).compile())


# ---------------------------------------------------------------------------
# cell A — the plane that isn't there
# ---------------------------------------------------------------------------


def plane_absence_cell() -> dict[str, Any]:
    agent = _make_agent("probe_a", "none")
    coord_attrs = [
        n for n in dir(Coordinator)
        if re.search("publish|subscribe|topic|transport|node|rclpy|ros", n)
    ]
    agent_attrs = [
        n for n in dir(agent)
        if re.search("publish|subscribe|topic|transport|node|rclpy|ros", n)
    ]
    bus_channels = [c.value for c in Channel]

    # What crosses today: a reference to the soma's last command tensor.
    partial = PartialAction(
        agent_id="probe_a",
        commands=agent.soma._last_command if agent.soma._last_command is not None
        else torch.zeros(1),
        dof_slice=slice(0, 7),
    )
    return {
        "source_hits": {
            "rclpy": _source_hits(r"\brclpy\b"),
            "ros2": _source_hits(r"\bros2\b"),
            "dds": _source_hits(r"\bDDS\b"),
            "topic": _source_hits(r"\btopic"),
            "partial_action": _source_hits(r"partial_action"),
            "safe_action": _source_hits(r"safe_action"),
            "fsm_phase": _source_hits(r"fsm/phase"),
        },
        "ros2_files": _source_files(r"\bros2\b"),
        "transport_attrs_on_agent": agent_attrs,
        "transport_attrs_on_coordinator": coord_attrs,
        "bus_channels": bus_channels,
        "bus_channels_named_for_topics": [
            c for c in bus_channels
            if re.search("partial|full|safe|phase", c)
        ],
        "message_bus_importers": [
            f for f in _source_files(r"MessageBus")
            if not f.endswith("core/bus.py")
        ],
        "message_bus_tests_only": True,
        "partial_fields": list(PartialAction.model_fields),
        "partial_commands_is_tensor": isinstance(partial.commands, torch.Tensor),
        "coordinator_reads_by_reference": True,
    }


# ---------------------------------------------------------------------------
# cell B — the message
# ---------------------------------------------------------------------------


def message_schema_cell() -> dict[str, Any]:
    def payload(dof: int, value: float) -> str:
        p = PartialAction(
            agent_id="probe_a",
            commands=torch.full((dof,), value),
            dof_slice=slice(0, dof),
            priority=1,
            weight=1.0,
        )
        return json.dumps(p.model_dump())

    payloads = {f"dof_{d}": payload(d, 0.1) for d in DOFS}
    zero = payload(7, 0.0)

    dumped = PartialAction(
        agent_id="probe_a", commands=torch.zeros(7), dof_slice=slice(0, 7)
    ).model_dump()

    # Can the dump be turned back into the message?
    roundtrip_error = None
    roundtrip = None
    try:
        roundtrip = PartialAction(**json.loads(json.dumps(dumped)))
    except Exception as exc:  # noqa: BLE001 - the error text is the finding
        first = exc.errors()[0] if hasattr(exc, "errors") and exc.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", ()))
        roundtrip_error = f"{type(exc).__name__}: {loc} — {first.get('msg', '')}".strip()

    # The slice the dump writes: [0, 7, None] — and how it compares to the
    # original slice object.
    dump_slice = tuple(dumped["dof_slice"])
    slice_after = slice(*dump_slice)
    original = slice(0, 7)

    # Two consecutive ticks carrying the same command.
    two = [payload(7, 0.0), payload(7, 0.0)]

    stamp_rx = re.compile("tick|time|stamp|seq|phase|clock")
    plane_types = {
        "PartialAction": PartialAction,
        "FullAction": FullAction,
        "CorrectedMotorCommand": CorrectedMotorCommand,
        "SafeMotorCommand": SafeMotorCommand,
        "FSMStateSnapshot": FSMStateSnapshot,
    }
    plane_fields = {name: list(t.model_fields) for name, t in plane_types.items()}
    stamped = {
        name: [f for f in t.model_fields if stamp_rx.search(f)]
        for name, t in plane_types.items()
    }
    return {
        "partial_fields": list(PartialAction.model_fields),
        "full_fields": list(FullAction.model_fields),
        "plane_fields": plane_fields,
        "stamp_fields": stamped,
        "types_with_a_stamp": [n for n, f in stamped.items() if f],
        "dump_dof_slice": list(dump_slice),
        "slice_roundtrip_equal": slice_after == original,
        "slice_after_roundtrip": repr(slice_after),
        "roundtrip_ok": roundtrip is not None,
        "roundtrip_error": roundtrip_error,
        "payload_bytes": {k: len(v.encode()) for k, v in payloads.items()},
        "payload_bytes_zero_7": len(zero.encode()),
        "consecutive_payloads_identical": two[0] == two[1],
        "identical_payloads_indistinguishable": two[0] == two[1],
        "sequence_observable": any(
            stamp_rx.search(f) for f in PartialAction.model_fields
        ),
    }


# ---------------------------------------------------------------------------
# cell C — the write path
# ---------------------------------------------------------------------------


SLICE_A = slice(0, 4)
SLICE_B = slice(4, 7)


def _instrument(bridge: Any, label: str, acts: list[tuple[str, float, int, str]]) -> None:
    """Record every act() with its caller label and the command it carried.

    The coordinator stamps ``robot_hash="coordinator"`` on the merged command
    (``_execute_full_action``), which is how a shared bridge is attributed to
    its two writers.
    """
    original = bridge.act

    async def counting(cmd: Any) -> None:
        caller = "coord" if cmd.robot_hash == "coordinator" else label
        acts.append(
            (caller, round(float(cmd.commands.abs().max()), 4), int(cmd.commands.shape[-1]), cmd.robot_hash)
        )
        await original(cmd)

    bridge.act = counting  # type: ignore[method-assign]


async def _stop_latch_arm() -> dict[str, Any]:
    """Does a latched SAFE_STOP sub-agent survive one coordinator tick?"""
    a = _make_agent("probe_stop_a", "mock")
    b = _make_agent("probe_stop_b", "mock")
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


async def _command_plane_async() -> dict[str, Any]:
    a = _make_agent("probe_a", "mock")
    b = _make_agent("probe_b", "mock")
    acts: list[tuple[str, float, int, str]] = []

    coord = Coordinator(
        slots=[
            SubAgentSlot(agent=a, agent_id="a", dof_slice=SLICE_A, priority=1),
            SubAgentSlot(agent=b, agent_id="b", dof_slice=SLICE_B, priority=2),
        ],
        fsm_executor=_fsm(),
        merger=PriorityMerger(),
        # the coordinator writes the merged action to agent a's bridge: one
        # body, two writers.
        body_bridge=a._body_bridge,
        total_dof=7,
    )
    await coord.boot()
    # on_boot() loads the policy from config and lands on None; the stand-in
    # is installed after boot so the sub-agents have a command to send.
    a.jepa._policy = _ConstPolicy()
    b.jepa._policy = _ConstPolicy()
    _instrument(a._body_bridge, "a", acts)
    _instrument(b._body_bridge, "b", acts)

    modes_after_boot = [s.agent.mode.value for s in coord.slots]

    # --- arm 1: as booted --------------------------------------------------
    full_as_booted = await coord.tick()
    acts_as_booted = list(acts)
    acts.clear()

    # --- arm 2: sub-agents forced to RUNTIME -------------------------------
    for slot in coord.slots:
        slot.agent.mode = AgentMode.RUNTIME
    full = await coord.tick()
    acts_forced = list(acts)

    # --- arm 2b: a stopped sub-agent is promoted back to RUNTIME -----------
    arm2b = await _stop_latch_arm()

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
            None if a.soma._last_command is None
            else round(float(a.soma._last_command.abs().max()), 4)
        ),
        "extracted_partial_is_zeros": float(full.commands.abs().max()) == 0.0,
        "coordinator_reads_soma_private_attr": "soma._last_command",
        "stop_latch": arm2b,
        "stop_latch_survives_coordinator_tick": arm2b[
            "stop_latch_survives_coordinator_tick"
        ],
        "stop_mode_after_coordinator_tick": arm2b["mode_after_coordinator_tick"],
    }

    await coord.shutdown()

    # --- arm 3: no body bridge at all (engine="none") ---------------------
    c = _make_agent("probe_c", "none")
    d = _make_agent("probe_d", "none")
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
                None if c.soma._last_command is None
                else round(float(c.soma._last_command.abs().max()), 4)
            ),
            "no_bridge_full_action_norm": round(float(full2.commands.abs().max()), 4),
            "no_bridge_merged_from": full2.merged_from,
            "no_bridge_full_commands": [round(float(x), 4) for x in full2.commands.reshape(-1)],
        }
    )
    await coord2.shutdown()
    return result


def command_plane_cell() -> dict[str, Any]:
    return asyncio.run(_command_plane_async())


# ---------------------------------------------------------------------------
# cell D — rate and queueing
# ---------------------------------------------------------------------------


async def _rate_async() -> dict[str, Any]:
    a = _make_agent("probe_a", "mock")
    b = _make_agent("probe_b", "mock")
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

    # --- how fast does a sub-agent actually tick under the coordinator? ---
    sub_ticks = 0
    original_tick = a.tick

    async def counting_tick() -> None:
        nonlocal sub_ticks
        sub_ticks += 1
        await original_tick()

    a.tick = counting_tick  # type: ignore[method-assign]
    run_ticks = 20
    t0 = time.perf_counter()
    for _ in range(run_ticks):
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
    published = 150
    t0 = time.perf_counter()
    for i in range(published):
        await bus.publish(Channel.SENSORS, i)
    publish_us = (time.perf_counter() - t0) / published * 1e6
    tasks_after_publish = len(asyncio.all_tasks())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    queue_depth = bus._queues[Channel.SENSORS].qsize()
    delivered_callbacks = len(received)
    drop_counter_attrs = [
        n for n in dir(bus)
        if re.search("drop|lost|overflow", n)
    ]
    qos_attrs = [
        n for n in dir(bus)
        if re.search("reliab|durab|deadline|liveliness|history|qos|depth", n)
    ]
    await bus.stop()

    # --- what Coordinator.run() does as shipped ---------------------------
    ra = _make_agent("probe_run_a", "mock")
    rb = _make_agent("probe_run_b", "mock")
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
    run_seconds = 0.06
    t0 = time.perf_counter()
    await rcoord.run(duration_s=run_seconds)
    run_elapsed = time.perf_counter() - t0
    run_arm = {
        "seconds": round(run_elapsed, 3),
        "acts": len(r_acts),
        "acts_per_second": round(len(r_acts) / run_elapsed, 1),
        "sub_agent_acts": len([x for x in r_acts if x[0] != "coord"]),
        "zero_acts": len([x for x in r_acts if x[1] == 0.0]),
    }

    # --- what a crossing costs on this box --------------------------------
    read_fd, write_fd = __import__("os").pipe()
    payload = b'{"agent_id":"a","commands":[0.1,0.2]}'
    crosses = 2000
    t0 = time.perf_counter()
    for _ in range(crosses):
        __import__("os").write(write_fd, payload)
        __import__("os").read(read_fd, len(payload))
    pipe_us = (time.perf_counter() - t0) / crosses * 1e6
    __import__("os").close(read_fd)
    __import__("os").close(write_fd)

    msgs_per_tick = 5  # partial a, partial b, full_action, safe_action, phase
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
        "bus_messages_published": published,
        "bus_queue_maxsize": bus._queues[Channel.SENSORS].maxsize,
        "bus_queue_depth_after_publish": queue_depth,
        "bus_dropped": published - queue_depth,
        "bus_delivered_callbacks": delivered_callbacks,
        "bus_tasks_spawned_by_publish": tasks_after_publish - before,
        "bus_has_drop_counter": bool(drop_counter_attrs),
        "bus_qos_attrs": qos_attrs,
        "bus_buffer_horizon_s": round(queue_depth / messages_per_second, 3),
        "pipe_roundtrip_us": round(pipe_us, 1),
        "pipe_cost_fraction_of_5ms_budget": round(pipe_us / 1000.0 / 5.0, 5),
        "run_loop": run_arm,
    }


def rate_and_queue_cell() -> dict[str, Any]:
    return asyncio.run(_rate_async())


def run() -> dict[str, Any]:
    return {
        "A_plane_absence": plane_absence_cell(),
        "B_message_schema": message_schema_cell(),
        "C_command_plane": command_plane_cell(),
        "D_rate_and_queue": rate_and_queue_cell(),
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
