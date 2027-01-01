"""Probe: which distributed-systems contracts does an isonome fleet actually have?

Research direction 4.1 (distributed systems architecture).  A fleet of
``IsonomeAgent``s is a distributed system in the honest sense — every agent has
its own equilibrium engine, its own tick counter and its own Mneme store, and
nothing but a read-time aggregate crosses the boundary.  The literature for
this regime (Lamport 1978; Chandy & Lamport 1985; Gray & Cheriton 1989;
Kleppmann 2016; Helland 2012) names four separable contracts, and this probe
asks which of them the framework can state *at all*:

  A  cut          does a fleet aggregate name a logical time?  (Chandy-Lamport)
  B  event log    is the audit trail an ordered, attributable, replayable log?
  C  bus          what are the delivery semantics of the only message channel?
  D  idempotency  can a duplicated write be recognised?  (Helland; Kafka KIP-98)

Everything measured is a read: no controller is written, no production path
changes.  The only private access is attaching a ``TensionEventLog`` to an
already-constructed engine (``IsonomeAgent`` does not enable one) and reading
``_working`` for an entry count.

Usage:
    python examples/distributed_semantics_probe.py
    python examples/distributed_semantics_probe.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import pathlib
import re

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.core.bus import Channel, MessageBus
from isonome.equilibrium import FleetTensionView
from isonome.equilibrium.descriptor import AgentDescriptor
from isonome.equilibrium.event_log import TensionEventLog
from isonome.mneme.hierarchical import HierarchicalMneme
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, Pillar, TensionSnapshot

PACKAGE = pathlib.Path(__file__).resolve().parent.parent / "isonome"


def make_agent(name: str) -> IsonomeAgent:
    return IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )


def walk(agent: IsonomeAgent, ticks: int, seed: int = 0) -> None:
    """Apply one deterministic feedback per axis per tick, then tick."""
    axis_ids = sorted(agent.engine._axes.keys())
    for t in range(ticks):
        for i, axis_id in enumerate(axis_ids):
            signal = ((t * 7 + i * 3 + seed) % 11 - 5) / 5.0 * 0.4
            agent.engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=axis_id,
                    signal=signal,
                    reason="distributed semantics probe",
                )
            )
        agent.tick()


# ── A: cut ────────────────────────────────────────────────────────────────


def cell_cut(plan: tuple[int, ...] = (12, 10, 4)) -> dict:
    """Build a fleet view from agents that have ticked different amounts."""
    agents = [make_agent(f"c{i}") for i in range(len(plan))]
    for i, (agent, n) in enumerate(zip(agents, plan)):
        walk(agent, n, seed=i)

    view = FleetTensionView.from_agents(agents)
    snapshot_fields = sorted(TensionSnapshot.model_fields)
    summary = view.summary()
    summary_has_tick = _keys_with(summary, "tick")
    view_attrs = [a for a in dir(view) if "tick" in a]
    stamps = [getattr(s, "timestamp", None) for s in view.snapshots]
    stamps = [
        s.timestamp() if hasattr(s, "timestamp") else float(s)
        for s in stamps
        if s is not None
    ]
    descriptor_ticks = [AgentDescriptor.from_agent(a).tick for a in agents]

    return {
        "snapshot_fields": snapshot_fields,
        "snapshot_has_tick": "tick" in snapshot_fields,
        "snapshot_has_agent_id": "agent_id" in snapshot_fields,
        "view_summary_tick_keys": summary_has_tick,
        "view_tick_attrs": view_attrs,
        "member_tick_counts": [a.tick_count for a in agents],
        "engine_ticks": [a.engine._tick for a in agents],
        "tick_skew": max(plan) - min(plan),
        "member_timestamp_skew_s": (max(stamps) - min(stamps)) if stamps else None,
        "descriptor_ticks": descriptor_ticks,
        "descriptor_carries_tick": all(isinstance(t, int) for t in descriptor_ticks),
        "cut_can_name_a_tick": bool(summary_has_tick or view_attrs),
    }


def _keys_with(obj: object, needle: str) -> list[str]:
    """Keys of a nested dict structure that contain ``needle``."""
    found: list[str] = []

    def rec(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if needle in str(k):
                    found.append(str(k))
                rec(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                rec(v)

    rec(obj)
    return found


# ── B: event log ──────────────────────────────────────────────────────────


def cell_event_log(ticks: int = 10) -> dict:
    agents = [make_agent(f"e{i}") for i in range(3)]
    for agent in agents:
        # IsonomeAgent never enables an event log; attach one read-only.
        agent.engine._event_log = TensionEventLog(max_events=100_000)
    default_log = make_agent("default").engine.event_log is None
    for i, agent in enumerate(agents):
        walk(agent, ticks, seed=i)

    per_agent = {
        f"e{i}": agent.engine.event_log.events() for i, agent in enumerate(agents)
    }
    one = next(iter(per_agent.values()))[0]
    fields = sorted(one.to_dict())
    ticks_by_agent = {
        name: sorted({e.tick for e in evs}) for name, evs in per_agent.items()
    }
    shared = set.intersection(*(set(v) for v in ticks_by_agent.values()))
    per_agent_tick_multiplicity = {
        name: _max_multiplicity(evs) for name, evs in per_agent.items()
    }

    # FIFO eviction: a bounded log keeps the newest and loses the rest.
    small = TensionEventLog(max_events=5)
    for i in range(8):
        small.record(
            event_type=one.event_type,
            axis_id=one.axis_id,
            source_pillar=one.source_pillar,
            position_before=0.0,
            position_after=0.0,
            delta=0.0,
            confidence=1.0,
            tick=i,
        )

    return {
        "event_fields": fields,
        "has_event_id": any(f in fields for f in ("event_id", "id", "seq", "sequence")),
        "has_agent_id": "agent_id" in fields,
        "agent_has_event_log_by_default": default_log,
        "events_per_agent": {k: len(v) for k, v in per_agent.items()},
        "agent_ticks": [a.tick_count for a in agents],
        "event_counter_ticks": [a.engine._tick for a in agents],
        "event_tick_equals_agent_tick": all(
            max(v) == a.tick_count for v, a in zip(ticks_by_agent.values(), agents) if v
        ),
        "ticks_per_agent": ticks_by_agent,
        "ticks_present_in_every_agent": len(shared),
        "tick_is_global": len(shared) == 0,
        "max_events_per_tick": max(per_agent_tick_multiplicity.values()),
        "log_max_events": 100_000,
        "bounded_log_keeps": len(small.events()),
        "bounded_log_total": small.total_events,
        "bounded_log_evicts_oldest": (
            len(small.events()) == 5 and small.total_events == 8
        ),
    }


def _max_multiplicity(events: list) -> int:
    counts: dict[int, int] = {}
    for e in events:
        counts[e.tick] = counts.get(e.tick, 0) + 1
    return max(counts.values()) if counts else 0


# ── C: bus ────────────────────────────────────────────────────────────────


async def _bus() -> dict:
    # (1) capacity: publish past maxsize and count what survives
    bus = MessageBus(maxsize=5)
    await bus.start()
    returned = [await bus.publish(Channel.SENSORS, i) for i in range(8)]
    got = []
    while True:
        ok, msg = await bus.try_receive(Channel.SENSORS)
        if not ok:
            break
        got.append(msg)

    # (2) subscriber ordering: a handler that sleeps by index
    bus2 = MessageBus(maxsize=50)
    await bus2.start()
    order: list[int] = []

    async def slow(msg: int) -> None:
        await asyncio.sleep(0.01 * (5 - msg))
        order.append(msg)

    bus2.subscribe(Channel.SENSORS, slow)
    for i in range(5):
        await bus2.publish(Channel.SENSORS, i)
    await asyncio.sleep(0.2)

    # (3) handler failure: does the publisher learn?
    loop = asyncio.get_running_loop()
    reported: list[str] = []
    previous = loop.get_exception_handler()

    def handler(loop_: asyncio.AbstractEventLoop, ctx: dict) -> None:
        reported.append(str(ctx.get("message", "")))

    loop.set_exception_handler(handler)
    bus3 = MessageBus(maxsize=10)
    await bus3.start()

    async def boom(msg: int) -> None:
        raise RuntimeError("handler failed")

    bus3.subscribe(Channel.SENSORS, boom)
    publish_ret = await bus3.publish(Channel.SENSORS, 1)
    await asyncio.sleep(0.02)
    gc.collect()
    await asyncio.sleep(0.02)
    loop.set_exception_handler(previous)

    # (4) publish before start() is a silent no-op
    bus4 = MessageBus(maxsize=10)
    await bus4.publish(Channel.SENSORS, 1)
    ok4, _ = await bus4.try_receive(Channel.SENSORS)

    callers = _production_callers("MessageBus")
    return {
        "maxsize": 5,
        "published": 8,
        "delivered": len(got),
        "dropped": 8 - len(got),
        "publish_returns": type(returned[0]).__name__,
        "delivered_order": got,
        "subscriber_completion_order": order,
        "subscriber_reorders": order != sorted(order, reverse=False) and order != [],
        "handler_raises_reported_to_publisher": publish_ret is not None,
        "loop_reported_handler_errors": len(reported),
        "publish_before_start_delivers": bool(ok4),
        "production_callers": callers,
    }


def _production_callers(name: str) -> int:
    hits = 0
    for path in PACKAGE.rglob("*.py"):
        if path.name == "bus.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits += len(re.findall(rf"\b{name}\b", text))
    return hits


# ── D: idempotency ────────────────────────────────────────────────────────


def cell_idempotency() -> dict:
    mneme = HierarchicalMneme()
    a = mneme.store("the deploy failed on retry")
    b = mneme.store("the deploy failed on retry")
    working = len(mneme._working)
    hashes_equal = a.content_hash() == b.content_hash()
    batch = HierarchicalMneme()
    batch.store_batch([("same", 0.5), ("same", 0.5)])
    hash_users = 0
    for path in PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        hash_users += len(re.findall(r"\.content_hash\(", text))
    return {
        "stores": 2,
        "entries_after_two_identical_stores": working,
        "distinct_entry_ids": a.id != b.id,
        "content_hashes_equal": hashes_equal,
        "batch_entries_after_duplicate": len(batch._working),
        "deduplicated": working < 2,
        "content_hash_call_sites_in_package": hash_users,
    }


# ── runner ────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    result = {
        "cut": cell_cut(),
        "event_log": cell_event_log(),
        "bus": asyncio.run(_bus()),
        "idempotency": cell_idempotency(),
    }
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    c, e, b, d = (
        result["cut"],
        result["event_log"],
        result["bus"],
        result["idempotency"],
    )
    print("A cut")
    print(f"  snapshot fields            {c['snapshot_fields']}")
    print(f"  snapshot has tick          {c['snapshot_has_tick']}")
    print(f"  view can name a tick       {c['cut_can_name_a_tick']}")
    print(
        f"  member tick counts         {c['member_tick_counts']}  engine ticks {c['engine_ticks']}"
    )
    print(f"  timestamp skew (s)         {c['member_timestamp_skew_s']}")
    print(f"  descriptor ticks           {c['descriptor_ticks']}")
    print("B event log")
    print(f"  fields                     {e['event_fields']}")
    print(f"  has event id / agent id    {e['has_event_id']} / {e['has_agent_id']}")
    print(f"  agent log on by default    {not e['agent_has_event_log_by_default']}")
    print(f"  events per agent           {e['events_per_agent']}")
    print(
        f"  agent ticks / event ticks  {e['agent_ticks']} / {e['event_counter_ticks']}"
    )
    print(f"  ticks shared across agents {e['ticks_present_in_every_agent']}")
    print(f"  max events per tick        {e['max_events_per_tick']}")
    print(
        f"  bounded log keeps/total    {e['bounded_log_keeps']}/{e['bounded_log_total']}"
    )
    print("C bus")
    print(
        f"  published/delivered/drop   {b['published']}/{b['delivered']}/{b['dropped']}"
    )
    print(f"  publish returns            {b['publish_returns']}")
    print(f"  subscriber completion      {b['subscriber_completion_order']}")
    print(f"  loop-reported handler errs {b['loop_reported_handler_errors']}")
    print(f"  production callers         {b['production_callers']}")
    print("D idempotency")
    print(
        f"  entries after 2 identical  {d['entries_after_two_identical_stores']}  batch dup {d['batch_entries_after_duplicate']}"
    )
    print(f"  content hashes equal       {d['content_hashes_equal']}")
    print(f"  content_hash call sites    {d['content_hash_call_sites_in_package']}")


if __name__ == "__main__":
    main()
