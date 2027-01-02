"""Policy context · the frames the policy saw — the dashboard's read of DEP-077..079.

Direction 16 asked what observation history a policy actually gets, who owns
it, and whether a shared world state published at 200 Hz could be carried by
the loop that exists.  Three architecture claims (diagram 6, runtime block)
turned into three measured defects:

  DEP-077  no observation history owned by the policy — the only retention is
           ``CortexLayer.buffer`` (a ``DiscrepancyBuffer(max_size=10)``), a
           list with ``pop(0)`` that stores the producer's frame by reference:
           a driver that reuses one frame leaves ten entries aliasing the
           newest frame (ten entries, one distinct frame sum).  ``JEPALayer``
           keeps no history, and ``Discrepancy.raw_state`` is written and
           never read.
  DEP-078  no inference-context abstraction — one ``_policy`` slot per agent,
           no context/pool/queue attribute on the layer or the config, two
           agents boot two ``load_vla`` calls with no sharing, and
           ``deliberate()`` calls the policy synchronously on the event loop
           (a 25 ms policy blocks a heartbeat for 25 ms; two agents serialize).
  DEP-079  no shared world state and no publication point — no world/ring
           object anywhere, one ``RawSensorState`` per tick read by three
           consumers by identity, and the loop's publish ceiling is its tick
           period: 100 Hz, measured below it, so 200 Hz is not reachable from
           ``Agent.run``.

All three are open; the panel reports them as flags, not failures, and the
contract statements describe the measurement — a fix will flip a flag and fail
the statement that names the defect, which is the point: the panel is the
observation a fix is read against.

This module is the dashboard's static + measured twin of
``examples/vla_context_probe.py`` cells A–C, re-derived rather than imported:
cell A boots a real ``Agent``, swaps in a perceive() that reuses one frame
tensor and runs 14 ticks; cell B counts ``load_vla`` calls across two agents,
swaps in a synchronous 25 ms policy and measures one tick, a heartbeat gap and
two agents on one loop; cell C wraps the three readers of one observation and
times 20 ticks of the ``run()`` schedule.  The static side reads the source:
the ``DiscrepancyBuffer`` default depth, the ``JEPALayer`` ``_policy`` slot and
its context-like attributes, ``JEPAConfig``'s fields, ``load_vla`` call sites,
whether ``deliberate()`` offloads to a thread, and whether anything reads
``.raw_state``.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import pathlib
import re
import time
from typing import Any

FRAME_SHAPE = (3, 8, 8)
BUFFER_MAX = 10  # DiscrepancyBuffer default depth
TICKS = 14  # more than the buffer depth, so eviction happens
SLOW_POLICY_S = 0.025  # a VLA inference on a workstation
HEARTBEAT_S = 0.002
LOOP_TICKS = 20
SLOW_POLICY_MS = SLOW_POLICY_S * 1000.0

JEPA_MODULE = "isonome/core/layers/jepa.py"
CORTEX_MODULE = "isonome/core/layers/cortex.py"
STATE_MODULE = "isonome/core/state.py"
AGENT_MODULE = "isonome/core/agent.py"
CONFIG_MODULE = "isonome/core/config.py"
URDF_REL = "examples/robot_arm.urdf"

SOURCE_PATTERNS = (
    "inference_context",
    "contexts",
    "world_state",
    "shared_world",
    "ring_buffer",
    "observation_buffer",
)

#: attributes that would mean a context/pool/queue abstraction exists somewhere
CONTEXT_ATTR_TOKENS = re.compile(r"context|pool|workers|queue|lock")
#: tokens that would mean ``deliberate()`` hands the policy call to a thread
THREAD_TOKENS = re.compile(r"to_thread|run_in_executor|ThreadPoolExecutor")

OPEN_ITEMS = ("DEP-077", "DEP-078", "DEP-079")


# ---------------------------------------------------------------------------
# source helpers
# ---------------------------------------------------------------------------


def _source(root: pathlib.Path, rel: str) -> str:
    try:
        return (root / rel).read_text()
    except OSError:
        return ""


def _source_hits(root: pathlib.Path, pattern: str, subdir: str = "isonome") -> list[str]:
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


def _class_node(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _class_fields(tree: ast.Module, name: str) -> list[str]:
    """Annotated field names of a pydantic-style class body."""
    cls = _class_node(tree, name)
    if cls is None:
        return []
    out: list[str] = []
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            out.append(stmt.target.id)
    return out


def _init_keyword_default(tree: ast.Module, cls_name: str, kw: str) -> Any:
    """Literal default of a keyword argument on ``cls_name.__init__``."""
    cls = _class_node(tree, cls_name)
    if cls is None:
        return None
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            args = stmt.args
            for arg, default in zip(
                args.args[len(args.args) - len(args.defaults):], args.defaults, strict=True
            ):
                if arg.arg == kw:
                    try:
                        return ast.literal_eval(default)
                    except (ValueError, SyntaxError):
                        return None
    return None


def _method_source(text: str, cls_name: str, method: str) -> str:
    """Source slice for ``method`` inside ``class cls_name`` (AST lines)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""
    cls = _class_node(tree, cls_name)
    if cls is None:
        return ""
    lines = text.splitlines()
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == method:
            return "\n".join(lines[stmt.lineno - 1 : stmt.end_lineno])
    return ""


def _self_attrs_matching(text: str, pattern: re.Pattern[str]) -> list[str]:
    """``self.<name>`` assignments in the source matching ``pattern``."""
    found = set()
    for match in re.finditer(r"self\.(_?[A-Za-z_][A-Za-z0-9_]*)\s*[:=]", text):
        attr = match.group(1)
        if pattern.search(attr):
            found.add(f"self.{attr}")
    return sorted(found)


def _load_vla_call_sites(root: pathlib.Path) -> list[str]:
    """Files under ``isonome/`` that call ``load_vla(...)`` (AST Call)."""
    hits: list[str] = []
    base = root / "isonome"
    if not base.exists():
        return hits
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "load_vla"
            ):
                hits.append(str(path.relative_to(root)))
                break
    return hits


def _static(root: pathlib.Path) -> dict[str, Any]:
    """Source facts the measured cells are read against."""
    jepa_src = _source(root, JEPA_MODULE)
    cortex_src = _source(root, CORTEX_MODULE)
    state_src = _source(root, STATE_MODULE)
    config_src = _source(root, CONFIG_MODULE)

    cortex_tree = (
        ast.parse(cortex_src) if cortex_src else ast.Module(body=[], type_ignores=[])
    )
    state_tree = ast.parse(state_src) if state_src else ast.Module(body=[], type_ignores=[])
    config_tree = (
        ast.parse(config_src) if config_src else ast.Module(body=[], type_ignores=[])
    )

    jepa_init = _method_source(jepa_src, "JEPALayer", "__init__")
    deliberate_src = _method_source(jepa_src, "JEPALayer", "deliberate")
    context_attrs = _self_attrs_matching(jepa_init, CONTEXT_ATTR_TOKENS)
    context_fields = [
        f for f in _class_fields(config_tree, "JEPAConfig") if CONTEXT_ATTR_TOKENS.search(f)
    ]

    return {
        "buffer_class_name": "DiscrepancyBuffer"
        if _class_node(cortex_tree, "DiscrepancyBuffer") is not None
        else None,
        "buffer_default_max_size": _init_keyword_default(
            cortex_tree, "DiscrepancyBuffer", "max_size"
        ),
        "buffer_owners": [
            str(p.relative_to(root))
            for p in sorted((root / "isonome").rglob("*.py"))
            if "DiscrepancyBuffer(" in p.read_text() and "__pycache__" not in p.parts
        ],
        "buffer_is_list_source": "List[Discrepancy] = []" in cortex_src
        or "list[Discrepancy] = []" in cortex_src,
        "eviction_is_pop0_source": "pop(0)" in cortex_src,
        "jepa_has_policy_slot": "self._policy" in jepa_init,
        "jepa_context_attrs": context_attrs,
        "config_context_fields": context_fields,
        "policy_load_call_sites": _load_vla_call_sites(root),
        "deliberate_uses_thread": bool(THREAD_TOKENS.search(deliberate_src)),
        "discrepancy_fields": _class_fields(state_tree, "Discrepancy"),
        "discrepancy_raw_state_field": "raw_state"
        in _class_fields(state_tree, "Discrepancy"),
        "raw_state_attribute_readers": _source_hits(root, r"\.raw_state\b"),
        "source_hits": {
            name: _source_hits(
                root, r"\bcontexts\b" if name == "contexts" else name
            )
            for name in SOURCE_PATTERNS
        },
        "config_module_present": bool(config_src),
        "agent_module_present": bool(_source(root, AGENT_MODULE)),
    }


# ---------------------------------------------------------------------------
# cell A — the observation buffer that exists (and the one that does not)
# ---------------------------------------------------------------------------


class _SlowPolicy:
    """Stand-in for a VLA: synchronous, 25 ms, returns a 1×14 chunk."""

    def __init__(self, delay_s: float = SLOW_POLICY_S, dim: int = 14) -> None:
        self.delay_s = delay_s
        self.dim = dim
        self.calls = 0

    def infer(self, raw_state: Any, prompt: str) -> Any:
        self.calls += 1
        time.sleep(self.delay_s)
        import torch

        return torch.zeros(1, self.dim)


def _make_agent(root: pathlib.Path, name: str) -> Any:
    from isonome.core.agent import Agent
    from isonome.core.config import AppConfig, BridgeConfig, SomaConfig

    cfg = AppConfig(
        agent_name=name,
        soma=SomaConfig(urdf_path=str(root / URDF_REL)),
        bridge=BridgeConfig(engine="none"),
    )
    return Agent(cfg)


async def _observation_buffer_async(root: pathlib.Path) -> dict[str, Any]:
    import torch

    from isonome.core.safety import AgentMode
    from isonome.core.state import RawSensorState

    agent = _make_agent(root, "vla_pc_a")
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    # A driver that reuses one frame tensor (the usual camera path).
    frame = torch.zeros(FRAME_SHAPE)
    perceive_calls = 0

    def perceive_reused() -> Any:
        nonlocal perceive_calls
        perceive_calls += 1
        frame.fill_(float(perceive_calls))  # in-place, same tensor
        return RawSensorState(proprioception=torch.zeros(2), camera_frames=[frame])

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
        float(d.raw_state.camera_frames[0].sum())
        for d in retained
        if d.raw_state.camera_frames
    ]
    entries_with_raw_state = sum(
        1 for d in retained if getattr(d, "raw_state", None) is not None
    )
    last_sum = float(frame.sum())
    jepa_history_attrs = [
        n for n in dir(agent.jepa) if re.search("buffer|history|ring|context|world", n)
    ]
    same_object_as_policy_input = bool(retained) and id(retained[-1].raw_state) == seen_ids[-1]
    buffer_is_list = isinstance(buf.buffer, list)
    max_size = buf._max_size
    buffer_class = type(buf).__name__
    eviction_is_pop0 = "pop(0)" in _source(root, CORTEX_MODULE)
    owners = [
        str(p.relative_to(root))
        for p in sorted((root / "isonome").rglob("*.py"))
        if "DiscrepancyBuffer(" in p.read_text() and "__pycache__" not in p.parts
    ]

    await agent.shutdown()
    return {
        "buffer_class": buffer_class,
        "buffer_max_size": max_size,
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
        "entries_with_raw_state": entries_with_raw_state,
        "jepa_history_attrs": jepa_history_attrs,
        "buffer_is_list": buffer_is_list,
        "eviction_is_pop0_hit": eviction_is_pop0,
        "buffer_owners": owners,
    }


# ---------------------------------------------------------------------------
# cell B — inference contexts: one slot per agent, serialized on one loop
# ---------------------------------------------------------------------------


async def _inference_context_async(root: pathlib.Path) -> dict[str, Any]:
    from isonome.core.layers import jepa as jepa_module
    from isonome.core.safety import AgentMode

    load_calls: list[Any] = []
    original_load = jepa_module.load_vla

    def counting_load(backend: str, model_id: str | None = None) -> Any:
        policy = _SlowPolicy(delay_s=0.0)
        load_calls.append(policy)
        return policy

    jepa_module.load_vla = counting_load  # type: ignore[assignment]
    try:
        a = _make_agent(root, "vla_pc_b1")
        b = _make_agent(root, "vla_pc_b2")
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
    policy_slots = 1 if hasattr(a.jepa, "_policy") else 0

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
        "policy_slots_per_agent": policy_slots,
        "context_attrs_on_jepa": context_attrs,
        "context_fields_in_config": context_fields,
        "load_vla_calls_for_two_agents": loaded,
        "shared_policy_between_agents": shared_policy,
        "policy_is_sync_on_loop": True,
        "slow_policy_ms": SLOW_POLICY_MS,
        "one_tick_ms": round(one_tick_ms, 1),
        "heartbeat_max_gap_ms": round(max_gap_ms, 1),
        "loop_blocked_by_policy": max_gap_ms > SLOW_POLICY_MS * 0.5,
        "two_agents_same_loop_ms": round(two_agents_ms, 1),
        "two_agents_serialized": two_agents_ms > SLOW_POLICY_MS * 1.5,
        "source_hits": {
            "inference_context": _source_hits(root, "inference_context"),
            "contexts": _source_hits(root, r"\bcontexts\b"),
        },
    }


# ---------------------------------------------------------------------------
# cell C — shared world state: who writes, who reads, how fast
# ---------------------------------------------------------------------------


async def _world_state_async(root: pathlib.Path) -> dict[str, Any]:
    import torch

    from isonome.core.safety import AgentMode
    from isonome.core.state import RawSensorState

    agent = _make_agent(root, "vla_pc_c")
    await agent.boot()
    agent.mode = AgentMode.RUNTIME

    def perceive() -> Any:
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
            "world_state": _source_hits(root, "world_state"),
            "shared_world": _source_hits(root, "shared_world"),
            "ring_buffer": _source_hits(root, "ring_buffer"),
            "observation_buffer": _source_hits(root, "observation_buffer"),
        },
        "tick_period_s": tick_period,
        "max_publish_hz": round(1.0 / tick_period, 1),
        "loop_ticks": LOOP_TICKS,
        "loop_effective_hz": round(LOOP_TICKS / elapsed, 1),
        "can_publish_at_200_hz": (1.0 / tick_period) >= 200.0,
    }


# ---------------------------------------------------------------------------
# contract · flags · open items
# ---------------------------------------------------------------------------


def _contract(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    obs = measured["observation_buffer"]
    inf = measured["inference_context"]
    world = measured["world_state"]

    sums = obs.get("retained_frame_sums") or []
    collapsed = (
        obs.get("retained_distinct_frame_sums") == 1
        and bool(obs.get("history_collapsed_to_live_frame"))
        and bool(sums)
        and all(s == obs.get("live_frame_sum") for s in sums)
        and bool(obs.get("last_entry_is_policy_input"))
    )
    readers = world.get("readers_per_tick") or {}
    source_hits = static.get("source_hits") or {}
    no_context_hits = not any(
        source_hits.get(k) for k in ("inference_context", "contexts")
    )
    no_world_hits = not any(
        source_hits.get(k)
        for k in ("world_state", "shared_world", "ring_buffer", "observation_buffer")
    )
    return {
        "the_only_retention_is_the_cortex_buffer": (
            obs.get("buffer_class") == "DiscrepancyBuffer"
            and obs.get("buffer_max_size") == BUFFER_MAX
            and obs.get("retained_entries") == BUFFER_MAX
            and obs.get("buffer_is_list") is True
            and obs.get("eviction_is_pop0_hit") is True
            and obs.get("jepa_history_attrs") == []
            and obs.get("buffer_owners") == [CORTEX_MODULE]
        ),
        "a_reused_frame_collapses_the_history": (
            collapsed
            and obs.get("raw_states_seen_by_policy") == TICKS
            and obs.get("distinct_raw_states_seen_by_policy") == TICKS
        ),
        "raw_state_is_written_but_never_read": (
            bool(static.get("discrepancy_raw_state_field"))
            and static.get("raw_state_attribute_readers") == []
            and obs.get("entries_with_raw_state") == obs.get("retained_entries")
        ),
        "no_inference_context_object_exists": (
            inf.get("policy_slots_per_agent") == 1
            and inf.get("context_attrs_on_jepa") == []
            and inf.get("context_fields_in_config") == []
            and static.get("jepa_has_policy_slot") is True
            and static.get("jepa_context_attrs") == []
            and static.get("config_context_fields") == []
            and no_context_hits
        ),
        "two_agents_are_two_loads_not_two_contexts": (
            inf.get("load_vla_calls_for_two_agents") == 2
            and inf.get("shared_policy_between_agents") is False
            and static.get("policy_load_call_sites") == [JEPA_MODULE]
        ),
        "policy_runs_synchronously_on_the_loop": (
            inf.get("policy_is_sync_on_loop") is True
            and inf.get("loop_blocked_by_policy") is True
            and float(inf.get("one_tick_ms", 0.0)) >= SLOW_POLICY_MS
            and float(inf.get("heartbeat_max_gap_ms", 0.0)) >= SLOW_POLICY_MS * 0.5
            and static.get("deliberate_uses_thread") is False
        ),
        "two_agents_on_one_loop_serialize": (
            inf.get("two_agents_serialized") is True
            and float(inf.get("two_agents_same_loop_ms", 0.0)) >= SLOW_POLICY_MS * 1.5
        ),
        "one_observation_read_by_three_consumers_by_identity": (
            readers == {"build_prompt": 1, "deliberate": 1, "buffer_add": 1}
            and world.get("one_object_three_readers") is True
            and world.get("producers_per_tick") == 1
        ),
        "no_world_object_and_the_ceiling_is_the_tick": (
            world.get("world_attrs_on_agent") == []
            and world.get("layer_world_attrs") == []
            and no_world_hits
            and world.get("tick_period_s") == 0.01
            and world.get("max_publish_hz") == 100.0
            and world.get("can_publish_at_200_hz") is False
            and float(world.get("loop_effective_hz", 0.0)) < 100.0
        ),
    }


def _flags(static: dict[str, Any], measured: dict[str, Any]) -> dict[str, bool]:
    obs = measured["observation_buffer"]
    inf = measured["inference_context"]
    world = measured["world_state"]
    source_hits = static.get("source_hits") or {}
    return {
        "dep077": bool(obs.get("history_collapsed_to_live_frame"))
        and obs.get("jepa_history_attrs") == [],
        "dep078": (
            inf.get("load_vla_calls_for_two_agents") == 2
            and not inf.get("shared_policy_between_agents")
            and bool(inf.get("loop_blocked_by_policy"))
        ),
        "dep079": not any(
            source_hits.get(k)
            for k in (
                "world_state",
                "shared_world",
                "ring_buffer",
                "observation_buffer",
            )
        )
        and world.get("world_attrs_on_agent") == []
        and not bool(world.get("can_publish_at_200_hz")),
        # informational: what a fix would move first
        "history_collapsed": bool(obs.get("history_collapsed_to_live_frame")),
        "policy_shared_between_agents": bool(inf.get("shared_policy_between_agents")),
        "can_publish_at_200_hz": bool(world.get("can_publish_at_200_hz")),
        "raw_state_is_write_only": static.get("raw_state_attribute_readers") == [],
    }


def analyze(root: str | pathlib.Path) -> dict[str, Any]:
    """Static + measured twin of ``examples/vla_context_probe.py`` cells A–C."""
    root_path = pathlib.Path(root)
    required = (
        root_path / JEPA_MODULE,
        root_path / CORTEX_MODULE,
        root_path / STATE_MODULE,
        root_path / AGENT_MODULE,
    )
    if not all(p.exists() for p in required):
        return {
            "available": False,
            "error": (
                "isonome/core/layers/jepa.py, layers/cortex.py, state.py and "
                "core/agent.py must exist at this root."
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
            "observation_buffer": asyncio.run(_observation_buffer_async(root_path)),
            "inference_context": asyncio.run(_inference_context_async(root_path)),
            "world_state": asyncio.run(_world_state_async(root_path)),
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
    open_items = [
        dep
        for key, dep in zip(("dep077", "dep078", "dep079"), OPEN_ITEMS, strict=True)
        if flags.get(key)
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
