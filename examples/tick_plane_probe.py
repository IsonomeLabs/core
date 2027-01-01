"""Probe: does one isonome tick carry more than one criticality class?

DEP-017 evidence (research: TOPIC_RESEARCH content/robotics/
control-plane-data-plane-robotics.md §7). The question is whether the tick is a
control loop with some maintenance on the side, or an archival pass with a
control loop inside it.

Three measurements on real ``IsonomeAgent``s, no controller writes:

  (a) phase decomposition of ``tick()`` — median / p99 per phase, 300 ticks at
      1,000 Mneme entries;
  (b) tick latency vs Mneme store size (0 / 100 / 1,000 / 5,000 entries);
  (c) burst drain — store N entries, then time the next four ticks
      (``EPISODIC_CAPACITY`` is 1,000, so a burst overflows it and the overflow
      is drained inside one tick).

Reference numbers from the 2026-12-31 run (default agent, MnemePillar only,
Python 3.11, Linux container):

  (a) engine 7.8 us median / 51.5 us p99; Mneme ``process_queued``
      3,554.7 us median / 4,975.1 us p99  ->  99.5% of the tick is archival
  (b) tick median 19.5 / 362.9 / 3,570.3 / 3,617.0 us
  (c) next-tick 1.98 / 3.73 / 308.19 / 1,515.90 ms for bursts of
      500 / 1,000 / 2,000 / 4,000

Usage:
    python examples/tick_plane_probe.py
    python examples/tick_plane_probe.py --ticks 300 --bursts 500 1000 2000 4000
"""

from __future__ import annotations

import argparse
import statistics
import time

from isonome.agent import IsonomeAgent
from isonome.mneme.pillar import MnemePillar

PHASES = (
    "drain_feedback",
    "engine",
    "signal_routing",
    "pillar_process_queued",
    "exec_outcomes",
    "metacog_sync",
)


def build(n_entries: int) -> IsonomeAgent:
    """Default agent with a Mneme store of ``n_entries`` entries."""
    agent = IsonomeAgent(name="probe", mneme=MnemePillar(name="memory"))
    agent.start()
    for i in range(n_entries):
        agent._mneme.mneme.store(
            f"entry {i} content about task {i % 17}", significance=0.5
        )
    return agent


def _tick_phases(agent: IsonomeAgent) -> tuple[float, ...]:
    """Mirror of ``IsonomeAgent.tick()`` with a timer between phases."""
    t0 = time.perf_counter()
    feedback = []
    for pillar in agent._pillar_map.values():
        feedback.extend(pillar.drain_feedback())
    t1 = time.perf_counter()
    if feedback:
        agent.engine.apply_feedback_batch(feedback)
    else:
        agent.engine.snapshot()
    t2 = time.perf_counter()
    for pillar in agent._pillar_map.values():
        for sig in pillar.drain_signals():
            target = agent._pillar_map.get(sig.target)
            if target is not None:
                target.receive_signal(sig)
    t3 = time.perf_counter()
    for pillar in agent._pillar_map.values():
        pillar.process_queued()
    t4 = time.perf_counter()
    agent._process_execution_outcomes()
    t5 = time.perf_counter()
    agent._sync_metacognitive_profile()
    t6 = time.perf_counter()
    return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)


def phase_decomposition(agent: IsonomeAgent, ticks: int) -> dict[str, tuple[float, float]]:
    rows = [_tick_phases(agent) for _ in range(ticks)]
    out: dict[str, tuple[float, float]] = {}
    for i, name in enumerate(PHASES):
        vals = sorted(r[i] for r in rows)
        out[name] = (
            statistics.median(vals) * 1e6,
            vals[int(0.99 * len(vals)) - 1] * 1e6,
        )
    return out


def tick_latency(agent: IsonomeAgent, ticks: int) -> dict[str, float]:
    vals = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        agent.tick()
        vals.append((time.perf_counter() - t0) * 1e6)
    vals.sort()
    return {
        "median_us": statistics.median(vals),
        "p99_us": vals[int(0.99 * len(vals)) - 1],
        "max_us": vals[-1],
    }


def burst_drain(burst: int, ticks: int = 4) -> tuple[list[float], int]:
    """Store ``burst`` entries, then time each of the next ``ticks`` ticks (ms)."""
    agent = build(burst)
    out = []
    for _ in range(ticks):
        t0 = time.perf_counter()
        agent.tick()
        out.append((time.perf_counter() - t0) * 1e3)
    return out, agent._mneme.mneme.stats["episodic_memories"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticks", type=int, default=300)
    ap.add_argument("--sizes", type=int, nargs="+", default=[0, 100, 1000, 5000])
    ap.add_argument("--bursts", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    args = ap.parse_args()

    print(f"== (a) tick phase decomposition, 1,000 entries, {args.ticks} ticks ==")
    for name, (med, p99) in phase_decomposition(build(1000), args.ticks).items():
        print(f"  {name:22s} median {med:8.1f} us   p99 {p99:9.1f} us")

    print("\n== (b) tick latency vs Mneme store size ==")
    for n in args.sizes:
        latency = tick_latency(build(n), args.ticks)
        print(
            f"  entries={n:5d}  median {latency['median_us']:8.1f} us   "
            f"p99 {latency['p99_us']:9.1f} us   max {latency['max_us']:10.1f} us"
        )

    print("\n== (c) burst drain: store N, then time the next ticks (ms) ==")
    for burst in args.bursts:
        times, episodic = burst_drain(burst)
        shown = "  ".join(f"{t:9.2f}" for t in times)
        print(f"  burst={burst:5d}  ticks: {shown}   episodic={episodic}")


if __name__ == "__main__":
    main()
