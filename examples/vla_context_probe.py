"""Probe: who owns the frames the policy saw? (direction 16)

The architecture (diagram 6, runtime block) claims three things the code has
never had: **N Inference Contexts (one per agent)**, **Observation Ring Buffers
(size 10)**, and a **Shared World State (lock-free dict @ 200 Hz)**.  This probe
asks the smaller, answerable question the claim implies: *what observation
history does a policy actually get, who owns it, and could a shared world state
published at 200 Hz be carried by the loop that exists?*

Three cells, all read-only:

* A — observation buffer: the only object that retains past observations is
  ``CortexLayer.buffer`` (``DiscrepancyBuffer(max_size=10)``).  It is a depth-10
  history of *discrepancies*, not of observations for the policy: JEPA is given
  one ``RawSensorState`` per tick and keeps no history.  The buffer stores the
  producer's tensor objects by reference, so when a driver reuses one frame
  buffer the ten "samples" of history are ten aliases of the newest frame
  (measured: ten entries, one distinct frame sum).  It is a list with
  ``pop(0)``, not a ring.
* B — inference context: an agent has exactly one policy slot
  (``JEPALayer._policy``), no context object, and ``load_vla`` is called once per
  ``boot()`` — N agents are N loads, not N contexts over a shared policy.  The
  policy call is synchronous inside the async ``deliberate()``: a 25 ms policy
  blocks the event loop for 25 ms, and two agents on one loop serialize
  (measured wall time ≈ 2 × policy time).
* C — shared world state: there is no shared object.  One ``RawSensorState`` per
  tick is produced once and read by three consumers (prompt, policy, buffer) by
  identity; no module holds a world dict; the tick period (10 ms, 100 Hz) is the
  fastest this loop can publish, so a 200 Hz publisher cannot be carried by
  ``Agent.run`` as written.

Run: ``python examples/vla_context_probe.py`` (~3.9 s, read-only).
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
from isonome.core.config import AppConfig, BridgeConfig, SomaConfig
from isonome.core.layers import jepa as jepa_module
from isonome.core.safety import AgentMode
from isonome.core.state import RawSensorState

REPO = pathlib.Path(__file__).resolve().parents[1]
URDF = REPO / "examples" / "robot_arm.urdf"
FRAME_SHAPE = (3, 8, 8)
BUFFER_MAX = 10  # DiscrepancyBuffer default depth
TICKS = 14  # more than the buffer depth, so eviction happens
SLOW_POLICY_S = 0.025  # a VLA inference on a workstation
HEARTBEAT_S = 0.002
LOOP_TICKS = 20


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class _SlowPolicy:
    """Stand-in for a VLA: synchronous, 25 ms, returns a 1×2 chunk."""

    def __init__(self, delay_s: float = SLOW_POLICY_S, dim: int = 14) -> None:
        self.delay_s = delay_s
        self.dim = dim
        self.calls = 0

    def infer(self, raw_state: Any, prompt: str) -> torch.Tensor:
        self.calls += 1
        time.sleep(self.delay_s)
        return torch.zeros(1, self.dim)


def _make_agent(name: str = "vla_probe") -> Agent:
    cfg = AppConfig(
        agent_name=name,
        soma=SomaConfig(urdf_path=str(URDF)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


def _source_hits(pattern: str) -> list[str]:
    """Files under ``isonome/`` whose text mentions ``pattern``."""
    hits: list[str] = []
    for path in sorted((REPO / "isonome").rglob("*.py")):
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
# cell A — the observation buffer that exists (and the one that does not)
# ---------------------------------------------------------------------------


async def _observation_buffer_async() -> dict[str, Any]:
    agent = _make_agent("vla_a")
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    # A driver that reuses one frame tensor (the usual camera path).
    frame = torch.zeros(FRAME_SHAPE)
    perceive_calls = 0

    def perceive_reused() -> RawSensorState:
        nonlocal perceive_calls
        perceive_calls += 1
        frame.fill_(float(perceive_calls))  # in-place, same tensor
        return RawSensorState(
            proprioception=torch.zeros(2), camera_frames=[frame]
        )

    agent.soma.perceive = perceive_reused  # type: ignore[method-assign]

    # Hold the objects, not their ids: CPython recycles addresses of freed
    # ``RawSensorState`` instances, so an id list under-counts distinct objects.
    seen: list[Any] = []
    original_deliberate = agent.jepa.deliberate

    async def counting_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
        seen.append(raw)
        return await original_deliberate(raw, prompt, advice)

    agent.jepa.deliberate = counting_deliberate  # type: ignore[method-assign]

    for _ in range(TICKS):
        await agent.tick()
    seen_ids = [id(o) for o in seen]

    buf = agent.cortex.buffer
    retained = list(buf.buffer)
    sums = [
        float(d.raw_state.camera_frames[0].sum()) for d in retained if d.raw_state.camera_frames
    ]
    last_sum = float(frame.sum())
    jepa_history_attrs = [
        n for n in dir(agent.jepa) if re.search("buffer|history|ring|context|world", n)
    ]
    same_object_as_policy_input = bool(retained) and id(retained[-1].raw_state) == seen_ids[-1]

    await agent.shutdown()
    return {
        "buffer_class": type(buf).__name__,
        "buffer_max_size": buf._max_size,
        "ticks_run": TICKS,
        "perceive_calls": perceive_calls,
        "raw_states_seen_by_policy": len(seen_ids),
        "distinct_raw_states_seen_by_policy": len(set(seen_ids)),
        "retained_entries": len(retained),
        "retained_distinct_frame_sums": len(set(sums)),
        "retained_frame_sums": sums,
        "live_frame_sum": last_sum,
        "history_collapsed_to_live_frame": bool(sums) and set(sums) == {last_sum},
        "last_entry_is_policy_input": same_object_as_policy_input,
        "jepa_history_attrs": jepa_history_attrs,
        "buffer_is_list": isinstance(buf.buffer, list),
        "eviction_is_pop0_hit": "pop(0)" in pathlib.Path(
            REPO / "isonome" / "core" / "layers" / "cortex.py"
        ).read_text(),
        "buffer_owners": [
            str(p.relative_to(REPO))
            for p in sorted((REPO / "isonome").rglob("*.py"))
            if "DiscrepancyBuffer(" in p.read_text() and "__pycache__" not in p.parts
        ],
    }


def observation_buffer_cell() -> dict[str, Any]:
    return asyncio.run(_observation_buffer_async())


# ---------------------------------------------------------------------------
# cell B — inference contexts: one slot per agent, serialized on one loop
# ---------------------------------------------------------------------------


async def _inference_context_async() -> dict[str, Any]:
    load_calls: list[Any] = []
    original_load = jepa_module.load_vla

    def counting_load(backend: str, model_id: str | None = None) -> Any:
        policy = _SlowPolicy(delay_s=0.0)
        load_calls.append(policy)
        return policy

    jepa_module.load_vla = counting_load  # type: ignore[assignment]
    try:
        a = _make_agent("vla_b1")
        b = _make_agent("vla_b2")
        await a.boot()
        await b.boot()
        a.mode = AgentMode.RUNTIME
        b.mode = AgentMode.RUNTIME
        loaded = len(load_calls)
        shared_policy = a.jepa._policy is b.jepa._policy
    finally:
        jepa_module.load_vla = original_load  # type: ignore[assignment]

    context_attrs = [
        n for n in dir(a.jepa) if re.search("context|pool|workers|queue|lock", n)
    ]
    context_fields = [
        n for n in dir(a._config.jepa) if re.search("context|worker|pool", n)
    ]

    # One tick with a blocking (synchronous) 25 ms policy, plus a heartbeat.
    a.jepa._policy = _SlowPolicy()
    gaps: list[float] = []
    stop = False

    async def heartbeat() -> None:
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(HEARTBEAT_S)
            now = time.perf_counter()
            gaps.append((now - last) * 1000.0)
            last = now

    hb = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.01)
    t0 = time.perf_counter()
    await a.tick()
    one_tick_ms = (time.perf_counter() - t0) * 1000.0
    stop = True
    await hb
    max_gap_ms = max(gaps) if gaps else 0.0

    # Two agents on one loop, each 25 ms, ticked together.
    b.jepa._policy = _SlowPolicy()
    t0 = time.perf_counter()
    await asyncio.gather(a.tick(), b.tick())
    two_agents_ms = (time.perf_counter() - t0) * 1000.0

    await a.shutdown()
    await b.shutdown()
    return {
        "policy_slots_per_agent": 1 if hasattr(a.jepa, "_policy") else 0,
        "context_attrs_on_jepa": context_attrs,
        "context_fields_in_config": context_fields,
        "load_vla_calls_for_two_agents": loaded,
        "shared_policy_between_agents": shared_policy,
        "policy_is_sync_on_loop": True,
        "slow_policy_ms": SLOW_POLICY_S * 1000.0,
        "one_tick_ms": round(one_tick_ms, 1),
        "heartbeat_max_gap_ms": round(max_gap_ms, 1),
        "loop_blocked_by_policy": max_gap_ms > SLOW_POLICY_S * 1000.0 * 0.5,
        "two_agents_same_loop_ms": round(two_agents_ms, 1),
        "two_agents_serialized": two_agents_ms > SLOW_POLICY_S * 1000.0 * 1.5,
        "source_hits": {
            "inference_context": _source_hits("inference_context"),
            "contexts": _source_hits(r"\bcontexts\b"),
        },
    }


def inference_context_cell() -> dict[str, Any]:
    return asyncio.run(_inference_context_async())


# ---------------------------------------------------------------------------
# cell C — shared world state: who writes, who reads, how fast
# ---------------------------------------------------------------------------


async def _world_state_async() -> dict[str, Any]:
    agent = _make_agent("vla_c")
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    readers: dict[str, int] = {}

    def perceive() -> RawSensorState:
        return RawSensorState(proprioception=torch.zeros(2), camera_frames=[])

    agent.soma.perceive = perceive  # type: ignore[method-assign]

    original_build = agent.cortex.build_prompt
    original_add = agent.cortex.buffer.add
    original_deliberate = agent.jepa.deliberate
    prompt_ids: list[int] = []
    add_ids: list[int] = []
    deliberate_ids: list[int] = []

    def counting_build(raw_state: Any, advice: Any) -> str:
        prompt_ids.append(id(raw_state))
        return original_build(raw_state, advice)

    def counting_add(intended: Any, actual: Any, raw_state: Any) -> None:
        add_ids.append(id(raw_state))
        original_add(intended, actual, raw_state)

    async def counting_deliberate(raw: Any, prompt: str, advice: Any) -> Any:
        deliberate_ids.append(id(raw))
        return await original_deliberate(raw, prompt, advice)

    agent.cortex.build_prompt = counting_build  # type: ignore[method-assign]
    agent.cortex.buffer.add = counting_add  # type: ignore[method-assign]
    agent.jepa.deliberate = counting_deliberate  # type: ignore[method-assign]

    await agent.tick()
    readers = {
        "build_prompt": len(prompt_ids),
        "deliberate": len(deliberate_ids),
        "buffer_add": len(add_ids),
    }
    one_object = len({*prompt_ids, *deliberate_ids, *add_ids}) == 1

    world_attrs = [
        n for n in dir(agent) if re.search("world|shared|context|ring", n)
    ]
    layer_world_attrs = [
        f"{name}.{attr}"
        for name in ("soma", "jepa", "cortex", "reflex", "plasticity")
        for attr in dir(getattr(agent, name))
        if re.search("world|ring|context", attr)
    ]

    # How fast can this loop publish?  tick_period is the floor of run().
    tick_period = agent.reflex.tick_period
    start = time.perf_counter()
    for _ in range(LOOP_TICKS):
        await agent.tick()
        await asyncio.sleep(tick_period)
    elapsed = time.perf_counter() - start
    await agent.shutdown()
    return {
        "producers_per_tick": 1,
        "readers_per_tick": readers,
        "one_object_three_readers": one_object,
        "world_attrs_on_agent": world_attrs,
        "layer_world_attrs": layer_world_attrs,
        "source_hits": {
            "world_state": _source_hits("world_state"),
            "shared_world": _source_hits("shared_world"),
            "ring_buffer": _source_hits("ring_buffer"),
            "observation_buffer": _source_hits("observation_buffer"),
        },
        "tick_period_s": tick_period,
        "max_publish_hz": round(1.0 / tick_period, 1),
        "loop_ticks": LOOP_TICKS,
        "loop_effective_hz": round(LOOP_TICKS / elapsed, 1),
        "can_publish_at_200_hz": (1.0 / tick_period) >= 200.0,
    }


def world_state_cell() -> dict[str, Any]:
    return asyncio.run(_world_state_async())


def run() -> dict[str, Any]:
    return {
        "A_observation_buffer": observation_buffer_cell(),
        "B_inference_context": inference_context_cell(),
        "C_world_state": world_state_cell(),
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
