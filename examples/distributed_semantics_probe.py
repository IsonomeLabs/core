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
changes.  The only private access is reading ``_tick`` (the event ordinal) and
``_working`` for an entry count.

Cell B has two halves.  The first keeps the original hand-applied walk
(feedback to the engine, then ``agent.tick()``) and measures the identity
fields now present.  The second is the exit question of DEP-025: a pillar that
emits one feedback per axis *inside* ``agent.tick()`` — 10 agent ticks × 8
axes — reports ``agent_tick`` 10 while the event ordinal reads 80.

Cell A carries DEP-026: after iteration-051 the aggregate names the ticks it
mixes (``FleetTensionView.cut()``, ``TensionSnapshot.tick``), so the cell now
reports the cut of an uneven fleet (12/10/4 → skew 8, mixed True), the cut of
an even one (skew 0, mixed False), the descriptor path agreeing with the agent
path, and a bare ``engine.snapshot()`` (no tick) reported as an incomplete cut
rather than silently counted as tick 0.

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
from isonome.base import BasePillar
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


def make_agent(
    name: str,
    *,
    enable_event_log: bool = False,
    event_log_max_events: int = 1000,
) -> IsonomeAgent:
    return IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
        enable_event_log=enable_event_log,
        event_log_max_events=event_log_max_events,
    )


class NudgePillar(BasePillar):
    """Emits one feedback per axis on every tick, drained inside ``tick()``.

    The hand-applied ``walk()`` pushes feedback into the engine *before* the
    agent tick, so those events are attributed to the tick count at that
    moment (0…9).  This pillar is the real path: the feedback is drained and
    applied inside ``IsonomeAgent.tick()``, after ``tick_count`` has been
    incremented, so the events of tick 10 carry ``agent_tick == 10``.
    """

    def __init__(self, axis_ids: tuple[str, ...]):
        super().__init__(name="nudge")
        self._axis_ids = axis_ids

    @property
    def pillar(self) -> Pillar:
        return Pillar.COGNITION

    def _on_initialize(self, state) -> None:
        pass

    def _on_signal(self, signal) -> None:
        pass

    def _on_shutdown(self) -> None:
        pass

    def drain_feedback(self) -> list[Feedback]:
        return [
            Feedback(
                source=self.pillar,
                tension_axis_id=axis_id,
                signal=0.2 if i % 2 == 0 else -0.2,
                confidence=0.6,
                reason="tick-driven probe feedback",
            )
            for i, axis_id in enumerate(self._axis_ids)
        ]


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
    """The logical-time surface of a fleet reading (DEP-026).

    Three agents ticked 12 / 10 / 4: the question is whether the aggregate can
    say *which ticks* it mixes.  Before DEP-026 it could not name a tick at
    all — the only timestamp on a member was read time (µs skew) while the
    logical skew was 8 ticks.
    """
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
    descriptors = [AgentDescriptor.from_agent(a) for a in agents]

    cut = view.cut()
    desc_cut = FleetTensionView.from_descriptors(descriptors).cut()
    tick_skew = max(plan) - min(plan)

    # An evenly ticked fleet: the same reading is simultaneous.
    even_agents = [make_agent(f"e{i}") for i in range(len(plan))]
    for i, agent in enumerate(even_agents):
        walk(agent, 6, seed=i)
    even_cut = FleetTensionView.from_agents(even_agents).cut()

    # A snapshot built straight off an engine carries no tick (the engine
    # cannot know the agent tick: its own counter is the event ordinal).
    bare = agents[0].engine.snapshot(agent_id=str(agents[0].identity.id))
    bare_cut = FleetTensionView(snapshots=(bare,), envelope=1.0).cut()

    return {
        "snapshot_fields": snapshot_fields,
        "snapshot_has_tick": "tick" in snapshot_fields,
        "snapshot_has_agent_id": "agent_id" in snapshot_fields,
        "view_summary_tick_keys": summary_has_tick,
        "view_tick_attrs": view_attrs,
        "member_tick_counts": [a.tick_count for a in agents],
        "member_snapshot_ticks": [getattr(s, "tick", None) for s in view.snapshots],
        "engine_ticks": [a.engine._tick for a in agents],
        "tick_skew": tick_skew,
        "member_timestamp_skew_s": (max(stamps) - min(stamps)) if stamps else None,
        "descriptor_ticks": descriptor_ticks,
        "descriptor_carries_tick": all(isinstance(t, int) for t in descriptor_ticks),
        "cut_can_name_a_tick": bool(summary_has_tick or view_attrs),
        "cut": cut,
        "cut_skew_matches_tick_skew": cut["skew"] == tick_skew,
        "summary_cut_present": summary.get("cut") == cut,
        "descriptor_cut_agrees": desc_cut == cut,
        "even_cut": {
            "min_tick": even_cut["min_tick"],
            "max_tick": even_cut["max_tick"],
            "skew": even_cut["skew"],
            "mixed": even_cut["mixed"],
            "complete": even_cut["complete"],
        },
        "bare_snapshot_tick": getattr(bare, "tick", None),
        "bare_cut": {
            "min_tick": bare_cut["min_tick"],
            "max_tick": bare_cut["max_tick"],
            "skew": bare_cut["skew"],
            "mixed": bare_cut["mixed"],
            "complete": bare_cut["complete"],
            "missing_tick": bare_cut["missing_tick"],
            "members": bare_cut["members"],
        },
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
    """The event log's identity surface (DEP-025).

    Two drivers, because they attribute differently:

    * the hand-applied ``walk()`` (feedback to the engine, then ``tick()``) —
      events land *before* the tick that counts them, so they carry the tick
      count at that moment (0…9);
    * a pillar drained *inside* ``tick()`` — the real path — where the events
      of tick 10 carry ``agent_tick == 10`` while the engine's event ordinal
      has reached 80.
    """
    # (1) a bare agent: no log by default, ordinal 0, and the ordinal only
    #     moves while a log is attached.
    plain = make_agent("plain")
    default_log_off = plain.engine.event_log is None
    plain_ordinal_before = plain.engine._tick
    walk(plain, 2, seed=0)
    plain_ordinal_after = plain.engine._tick

    # (2) the agent can ask for a log: enable_event_log=True
    agents = [make_agent(f"e{i}", enable_event_log=True, event_log_max_events=100_000)
              for i in range(3)]
    asked_agent_has_log = all(a.engine.event_log is not None for a in agents)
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
    first = per_agent["e0"]
    ids = [e.event_id for e in first]
    agent_ticks_seen = sorted({e.agent_tick for e in first})

    # (3) the exit question: a pillar drained inside tick(), 10 ticks x 8 axes
    axis_ids = tuple(sorted(agents[0].engine._axes.keys()))
    driven = IsonomeAgent(
        name="driven", cognition=NudgePillar(axis_ids), enable_event_log=True
    )
    for _ in range(ticks):
        driven.tick()
    driven_events = driven.engine.event_log.events()
    driven_feedback = [e for e in driven_events if e.event_type.value == "feedback_applied"]
    driven_ticks = sorted({e.agent_tick for e in driven_feedback})
    driven_agent_tick_equals_ordinal = (
        max(e.tick for e in driven_events) == driven.tick_count
    )

    # (4) merge two agents' logs: attribution survives, ordinals collide.
    merged = TensionEventLog(max_events=100_000)
    for events in (per_agent["e0"], per_agent["e1"]):
        for e in events:
            merged.record(
                event_type=e.event_type,
                axis_id=e.axis_id,
                source_pillar=e.source_pillar,
                position_before=e.position_before,
                position_after=e.position_after,
                delta=e.delta,
                confidence=e.confidence,
                tick=e.tick,
                event_id=e.event_id,
                agent_id=e.agent_id,
                agent_tick=e.agent_tick,
            )
    merged_e0 = merged.query(agent_id=str(agents[0].identity.id))
    merged_e1 = merged.query(agent_id=str(agents[1].identity.id))
    merged_ordinals = {e.tick for e in merged.events()}

    # (5) FIFO eviction: a bounded log keeps the newest and now says what it
    #     dropped; ids are never reused.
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
            tick=i + 1,
        )

    return {
        "event_fields": fields,
        "has_event_id": any(f in fields for f in ("event_id", "id", "seq", "sequence")),
        "has_agent_id": "agent_id" in fields,
        "has_agent_tick": "agent_tick" in fields,
        "agent_has_event_log_by_default": default_log_off,
        "agent_enables_log_on_request": asked_agent_has_log,
        "plain_ordinal_before_after_walk": [plain_ordinal_before, plain_ordinal_after],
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
        "event_ids_monotone": ids == list(range(len(ids))),
        "event_id_first_last": [ids[0], ids[-1]],
        "agent_id_matches_recorder": all(
            e.agent_id == str(agents[0].identity.id) for e in first
        ),
        "hand_applied_agent_ticks": agent_ticks_seen,
        "hand_applied_agent_tick_max": max(agent_ticks_seen),
        "tick_driven": {
            "agent_ticks": driven.tick_count,
            "events": len(driven_events),
            "feedback_events": len(driven_feedback),
            "ordinal": driven.engine.event_ordinal,
            "agent_tick_values": driven_ticks,
            "agent_tick_max": max(driven_ticks) if driven_ticks else None,
            "agent_tick_equals_ordinal": driven_agent_tick_equals_ordinal,
            "agent_id_ok": all(
                e.agent_id == str(driven.identity.id) for e in driven_events
            ),
            "event_ids_monotone": [e.event_id for e in driven_events]
            == list(range(len(driven_events))),
        },
        "merged": {
            "events": len(merged.events()),
            "by_agent": [len(merged_e0), len(merged_e1)],
            "attribution_kept": (
                len(merged_e0) == len(per_agent["e0"])
                and len(merged_e1) == len(per_agent["e1"])
            ),
            "distinct_agent_ids": len({e.agent_id for e in merged.events()}),
            "ordinals_collide": len(merged_ordinals) < len(merged.events()),
            "ids_unique_per_agent": len({e.event_id for e in merged_e0}) == len(merged_e0),
        },
        "bounded_log_keeps": len(small.events()),
        "bounded_log_total": small.total_events,
        "bounded_log_evicts_oldest": (
            len(small.events()) == 5 and small.total_events == 8
        ),
        "bounded_log_dropped_before": small.dropped_before,
        "bounded_log_first_event_id": small.events()[0].event_id,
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
    print(f"  snapshot has tick          {c['snapshot_has_tick']}  (member ticks {c['member_snapshot_ticks']})")
    print(f"  view can name a tick       {c['cut_can_name_a_tick']}  keys {c['view_summary_tick_keys']}")
    print(
        f"  member tick counts         {c['member_tick_counts']}  engine ticks {c['engine_ticks']}"
    )
    print(f"  timestamp skew (s)         {c['member_timestamp_skew_s']}")
    print(f"  descriptor ticks           {c['descriptor_ticks']}")
    cc = c["cut"]
    print(
        f"  cut                        min {cc['min_tick']} max {cc['max_tick']} "
        f"skew {cc['skew']} mixed {cc['mixed']} complete {cc['complete']}"
    )
    print(f"  cut members                {cc['members']}")
    print(f"  descriptor cut agrees      {c['descriptor_cut_agrees']}")
    ec, bc = c["even_cut"], c["bare_cut"]
    print(
        f"  even fleet cut             skew {ec['skew']} mixed {ec['mixed']} complete {ec['complete']}"
    )
    print(
        f"  bare engine snapshot       tick {c['bare_snapshot_tick']}  skew {bc['skew']} "
        f"mixed {bc['mixed']} complete {bc['complete']} missing {bc['missing_tick']}"
    )
    print("B event log")
    print(f"  fields                     {e['event_fields']}")
    print(f"  has event id / agent id    {e['has_event_id']} / {e['has_agent_id']} / agent_tick {e['has_agent_tick']}")
    print(f"  agent log off by default   {e['agent_has_event_log_by_default']}  on request {e['agent_enables_log_on_request']}")
    print(f"  plain ordinal no log       {e['plain_ordinal_before_after_walk']}")
    print(f"  events per agent           {e['events_per_agent']}")
    print(
        f"  agent ticks / event ticks  {e['agent_ticks']} / {e['event_counter_ticks']}"
    )
    print(f"  ticks shared across agents {e['ticks_present_in_every_agent']}")
    print(f"  max events per tick        {e['max_events_per_tick']}")
    print(f"  event ids monotone         {e['event_ids_monotone']}  range {e['event_id_first_last']}")
    print(f"  agent id matches recorder  {e['agent_id_matches_recorder']}")
    print(f"  hand-applied agent_tick    {e['hand_applied_agent_ticks'][0]}..{e['hand_applied_agent_tick_max']}  (events land before the tick)")
    td = e["tick_driven"]
    print(f"  tick-driven 10x8           agent ticks {td['agent_ticks']}  events {td['events']}  ordinal {td['ordinal']}")
    print(f"  tick-driven agent_tick     {td['agent_tick_values']}  equals ordinal: {td['agent_tick_equals_ordinal']}")
    mg = e["merged"]
    print(f"  merged log                 events {mg['events']}  by agent {mg['by_agent']}  attribution kept {mg['attribution_kept']}")
    print(f"  merged ordinals collide    {mg['ordinals_collide']}  agent ids {mg['distinct_agent_ids']}")
    print(
        f"  bounded log keeps/total    {e['bounded_log_keeps']}/{e['bounded_log_total']}  dropped_before {e['bounded_log_dropped_before']}  first id {e['bounded_log_first_event_id']}"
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
