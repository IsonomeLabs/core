"""Probe: what does a resume silently reset?

Research direction 9 (resume fidelity).  ``IsonomeAgent.to_dict()`` /
``IsonomeAgent.from_dict()`` advertise "the agent can be resumed with
identical state — no learning lost".  This probe asks the narrower,
measurable question: *after a JSON round-trip, which parts of the agent's
working state are gone, and does the difference change what the agent does
on the next tick?*

Read-only.  Six cells:

  A registry  — the attention context window: chunks, tokens, utilization
                 and how many of the 26 ``attention.stats`` keys differ
                 across the round-trip; whether the payload carries the
                 token count it says the window holds.
  B surprisal — the token-frequency model the surprisal term is computed
                 from: the same string is scored before and after a resume.
  C trajectory — one live agent and one resumed agent fed the same chunks
                 for 12 ticks: first divergent tick, GC cycles, chunks
                 pruned, chunk count at the end.
  D reasoning — the reasoning ledger (sessions, nodes, branches, evidence,
                 mean confidence): the serializer exists and has no
                 production caller.
  E lifecycle — lifecycle and ``initialized`` after restore, and what
                 ``start()`` on the restored agent does to the restored
                 attention and calibrator.
  F inventory — every flat stat key that differs across a full round trip;
                 the delegation gate's mode before and after.

Usage:
    python examples/resume_probe.py --json
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar

#: Deterministic vocabulary so the frequency model is reproducible.
_WORDS = (
    "calibration tension equilibrium invariant damping threshold rehearsal "
    "memory attention surprise priority budget"
).split()


def _text(i: int, words: int = 40) -> str:
    """Deterministic ~40-token string tagged with ``i``."""
    body = " ".join(_WORDS[(i * 7 + j) % len(_WORDS)] for j in range(words))
    return f"{body} id{i}"


def _chunk(i: int, words: int = 40) -> str:
    return _text(i, words)


def _flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def _round_trip(agent: IsonomeAgent) -> tuple[dict, IsonomeAgent]:
    payload = json.loads(json.dumps(agent.to_dict()))
    return payload, IsonomeAgent.from_dict(payload)


def _cognition_agent(capacity: int = 512) -> IsonomeAgent:
    agent = IsonomeAgent(name="resume-probe", cognition=CognitionPillar(token_capacity=capacity))
    agent.start()
    return agent


# ── A: the context window ────────────────────────────────────────


def registry_cell(chunks: int = 9, capacity: int = 512) -> dict:
    """Chunks, tokens and utilization across a round-trip."""
    agent = _cognition_agent(capacity)
    cog = agent._cognition
    for i in range(chunks):
        cog.add_context(_chunk(i), mutual_info=0.2, task_relevance=0.5)
    agent.tick()

    pre_stats = _flat(cog.attention.stats)
    payload, restored = _round_trip(agent)
    post_stats = _flat(restored._cognition.attention.stats)
    diff = {k: [pre_stats.get(k), post_stats.get(k)] for k in pre_stats if pre_stats.get(k) != post_stats.get(k)}
    att_payload = payload["cognition"]["attention"]

    return {
        "chunks": chunks,
        "capacity": capacity,
        "payload_chunks_active": att_payload.get("chunks_active"),
        "payload_has_tokens_used": "tokens_used" in att_payload,
        "payload_attention_keys": sorted(att_payload.keys()),
        "before": {
            "chunk_count": cog.attention.chunk_count,
            "tokens_used": cog.attention.budget.tokens_used,
            "utilization": round(cog.attention.budget.utilization, 6),
            "entropy_estimate": round(cog.attention._estimate_entropy(), 6),
        },
        "after": {
            "chunk_count": restored._cognition.attention.chunk_count,
            "tokens_used": restored._cognition.attention.budget.tokens_used,
            "utilization": round(restored._cognition.attention.budget.utilization, 6),
            "entropy_estimate": round(restored._cognition.attention._estimate_entropy(), 6),
        },
        "stats_keys": len(pre_stats),
        "stats_keys_differing": len(diff),
        "stats_diff": diff,
    }


# ── B: the surprisal model ───────────────────────────────────────


def surprisal_cell(chunks: int = 30, capacity: int = 128_000) -> dict:
    """Surprisal of an identical string before and after a resume."""
    agent = _cognition_agent(capacity)
    cog = agent._cognition
    for i in range(chunks):
        cog.add_context(_chunk(i), mutual_info=0.3, task_relevance=0.6)

    probe = _chunk(7)
    pre_surprisal = cog.attention._compute_surprisal(probe)
    pre_tf = len(cog.attention._token_frequencies)
    pre_seen = cog.attention._total_tokens_seen
    pre_entropy = cog.attention._estimate_entropy()

    _, restored = _round_trip(agent)
    post = restored._cognition.attention
    post_surprisal = post._compute_surprisal(probe)

    return {
        "chunks": chunks,
        "token_frequencies_before": pre_tf,
        "token_frequencies_after": len(post._token_frequencies),
        "tokens_seen_before": pre_seen,
        "tokens_seen_after": post._total_tokens_seen,
        "entropy_before": round(pre_entropy, 6),
        "entropy_after": round(post._estimate_entropy(), 6),
        "surprisal_probe_before": round(pre_surprisal, 6),
        "surprisal_probe_after": round(post_surprisal, 6),
        "surprisal_ratio": round(post_surprisal / pre_surprisal, 4),
    }


# ── C: the trajectory ────────────────────────────────────────────


def _feed(agent: IsonomeAgent, start: int, ticks: int) -> list[dict]:
    rows = []
    for i in range(start, start + ticks):
        agent._cognition.add_context(_chunk(i, words=40), mutual_info=0.2, task_relevance=0.5)
        agent.tick()
        att = agent._cognition.attention
        rows.append(
            {
                "i": i,
                "chunks": att.chunk_count,
                "gc_cycles": att._gc_cycles,
                "pruned": att._total_pruned,
                "compressed": att._total_compressed,
                "utilization": round(att.budget.utilization, 6),
            }
        )
    return rows


def trajectory_cell(ticks: int = 12, capacity: int = 512, warm: int = 9) -> dict:
    """Live continuation vs resumed continuation on the same feed."""
    agent = _cognition_agent(capacity)
    for i in range(warm):
        agent._cognition.add_context(_chunk(i, words=40), mutual_info=0.2, task_relevance=0.5)
    agent.tick()
    checkpoint = {
        "chunks": agent._cognition.attention.chunk_count,
        "gc_cycles": agent._cognition.attention._gc_cycles,
    }
    _, restored = _round_trip(agent)
    resumed_at_checkpoint = {
        "chunks": restored._cognition.attention.chunk_count,
        "tokens_used": restored._cognition.attention.budget.tokens_used,
    }

    live = _feed(agent, warm, ticks)
    resumed = _feed(restored, warm, ticks)

    first_diff = None
    for a, b in zip(live, resumed):
        if a != b:
            first_diff = a["i"]
            break

    return {
        "capacity": capacity,
        "warm_ticks": warm,
        "ticks": ticks,
        "checkpoint": checkpoint,
        "resumed_at_checkpoint": resumed_at_checkpoint,
        "first_divergent_tick": first_diff,
        "live_end": live[-1],
        "resumed_end": resumed[-1],
        "live_pruned_total": live[-1]["pruned"],
        "resumed_pruned_total": resumed[-1]["pruned"],
        "live_gc_in_window": live[-1]["gc_cycles"] - checkpoint["gc_cycles"],
        "resumed_gc_in_window": resumed[-1]["gc_cycles"] - checkpoint["gc_cycles"],
        "live": live,
        "resumed": resumed,
    }


# ── D: the reasoning ledger ──────────────────────────────────────


def reasoning_cell() -> dict:
    """Reasoning-ledger counters across a round-trip.

    ``avg_duration_ms`` is wall-clock and is reported but excluded from the
    lost/kept comparison — it is the one field that legitimately differs
    between two processes.
    """
    agent = _cognition_agent()
    cog = agent._cognition
    cog.reason("decide whether to delegate the action")
    before = {k: v for k, v in cog.stats["reasoning"].items() if k not in ("calibration", "avg_duration_ms")}

    payload, restored = _round_trip(agent)
    after = {k: v for k, v in restored._cognition.stats["reasoning"].items() if k not in ("calibration", "avg_duration_ms")}

    lost = {
        k: [v, after.get(k)]
        for k, v in before.items()
        if k != "avg_duration_ms" and after.get(k) != v
    }

    return {
        "payload_reasoning_keys": sorted(payload["cognition"]["reasoning"].keys()),
        "engine_to_dict_keys": sorted(_round_trip(agent)[1]._cognition.reasoning.to_dict().keys()),
        "before": before,
        "after": after,
        "lost": lost,
        "lost_count": len(lost),
        "avg_duration_ms_before": cog.stats["reasoning"].get("avg_duration_ms"),
        "tasks_reasoned_before": cog._tasks_reasoned,
        "tasks_reasoned_after": restored._cognition._tasks_reasoned,
    }


# ── E: lifecycle and start() ─────────────────────────────────────


def lifecycle_cell() -> dict:
    """Lifecycle, ``initialized``, and what ``start()`` does after restore."""
    agent = _cognition_agent()
    cog = agent._cognition
    cal = cog.reasoning.calibrator
    for i in range(25):
        cal.record(0.6 + (i % 4) * 0.1, (i % 2) == 0)
    cog.attention._calibration_ece = 0.42
    cog.attention._calibration_active = True
    for i in range(5):
        cog.add_context(_chunk(i, words=50), mutual_info=0.2, task_relevance=0.5)
    cog.collect_garbage()

    state_at_checkpoint = {
        "lifecycle": agent.state.lifecycle.value,
        "gc_cycles": cog.attention._gc_cycles,
        "attention_ece": cog.attention._calibration_ece,
        "calibrator_predictions": cal.total_predictions,
        "initialized": cog.initialized,
    }

    payload, restored = _round_trip(agent)
    r = restored._cognition
    state_after_restore = {
        "lifecycle": restored.state.lifecycle.value,
        "gc_cycles": r.attention._gc_cycles,
        "attention_ece": r.attention._calibration_ece,
        "calibrator_predictions": r.reasoning.calibrator.total_predictions,
        "initialized": r.initialized,
    }

    restored.start()
    state_after_start = {
        "lifecycle": restored.state.lifecycle.value,
        "gc_cycles": r.attention._gc_cycles,
        "attention_ece": r.attention._calibration_ece,
        "calibrator_predictions": r.reasoning.calibrator.total_predictions,
        "initialized": r.initialized,
    }

    return {
        "payload_has_lifecycle": "lifecycle" in payload,
        "at_checkpoint": state_at_checkpoint,
        "after_restore": state_after_restore,
        "after_start_on_restored": state_after_start,
    }


# ── F: inventory and the delegation gate ─────────────────────────


def inventory_cell() -> dict:
    """Flat stat diff over the whole agent, plus the delegation gate mode."""
    agent = IsonomeAgent(
        name="inventory",
        cognition=CognitionPillar(token_capacity=2048),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    agent.start()
    for i in range(9):
        agent._cognition.add_context(_chunk(i), mutual_info=0.2, task_relevance=0.5)
    agent._cognition.reason("is the plan ready")
    agent._mneme.mneme.store("note about equilibrium and damping")
    for _ in range(3):
        agent.tick()

    def snapshot(a: IsonomeAgent) -> dict:
        return {
            "agent." + k: v for k, v in _flat(a.stats).items()
        } | {"cognition." + k: v for k, v in _flat(a._cognition.stats).items()}

    pre = snapshot(agent)
    _, restored = _round_trip(agent)
    post = snapshot(restored)
    diff = {
        k: [pre.get(k), post.get(k)]
        for k in pre
        if pre.get(k) != post.get(k) and not k.endswith("avg_duration_ms")
    }

    # Delegation gate: does its learned calibration mode survive a full agent
    # round-trip?  The calibrator is owned by Cognition; Praxis holds only a
    # reference, which cannot be serialized (DEP-036).  Measured at agent
    # level, where the calibrator has an owner.
    wired = IsonomeAgent(
        name="gate-wired",
        cognition=CognitionPillar(token_capacity=2048),
        praxis=PraxisPillar(),
    )
    wired.start()
    cal = wired._cognition.reasoning.calibrator
    for i in range(60):
        cal.record(0.8, (i % 5) == 0)
    wired._praxis.set_delegation_gate(calibrator=cal)
    wired._praxis.set_confidence_calibrator(cal)
    live_gate = wired._praxis.orchestrator._delegation_gate
    gate_payload = json.loads(json.dumps(wired.to_dict()))
    restored_wired = IsonomeAgent.from_dict(gate_payload)
    restored_gate = restored_wired._praxis.orchestrator._delegation_gate

    # Control: an agent that never wired a calibrator must not acquire one on
    # restore (no invented calibrator).
    unwired = IsonomeAgent(
        name="gate-unwired",
        cognition=CognitionPillar(token_capacity=512),
        praxis=PraxisPillar(),
    )
    unwired.start()
    unwired_payload = json.loads(json.dumps(unwired.to_dict()))
    restored_unwired = IsonomeAgent.from_dict(unwired_payload)

    return {
        "flat_stat_keys": len(pre),
        "differing_keys": len(diff),
        "diff": diff,
        "delegation_gate": {
            "payload_has_gate": "delegation_gate" in gate_payload["praxis"],
            "payload_has_calibrator_reference": gate_payload["praxis"][
                "_pillar_config"
            ].get("has_calibrator_reference"),
            "live_mode": live_gate.compute_mode().name,
            "restored_mode": restored_gate.compute_mode().name if restored_gate else None,
            "restored_calibrator": restored_gate._calibrator is not None if restored_gate else None,
            "restored_ece_threshold": restored_gate._ece_threshold if restored_gate else None,
            "unwired_payload_has_calibrator_reference": unwired_payload["praxis"][
                "_pillar_config"
            ].get("has_calibrator_reference"),
            "unwired_restored_orchestrator_calibrator": (
                restored_unwired._praxis.orchestrator._confidence_calibrator is not None
            ),
        },
    }


def run() -> dict:
    return {
        "A_registry": registry_cell(),
        "B_surprisal": surprisal_cell(),
        "C_trajectory": trajectory_cell(),
        "D_reasoning": reasoning_cell(),
        "E_lifecycle": lifecycle_cell(),
        "F_inventory": inventory_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    result = run()
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    a = result["A_registry"]
    print("A registry")
    print(f"  chunks {a['before']['chunk_count']} -> {a['after']['chunk_count']}"
          f"  tokens {a['before']['tokens_used']} -> {a['after']['tokens_used']}"
          f"  util {a['before']['utilization']} -> {a['after']['utilization']}")
    print(f"  payload chunks_active={a['payload_chunks_active']}"
          f"  payload_has_tokens_used={a['payload_has_tokens_used']}")
    print(f"  stats keys differing: {a['stats_keys_differing']}/{a['stats_keys']}")
    b = result["B_surprisal"]
    print("B surprisal")
    print(f"  surprisal of identical string: {b['surprisal_probe_before']} -> {b['surprisal_probe_after']}"
          f" (x{b['surprisal_ratio']})  entropy {b['entropy_before']} -> {b['entropy_after']}")
    c = result["C_trajectory"]
    print("C trajectory")
    print(f"  first divergent tick: {c['first_divergent_tick']}")
    print(f"  live    at end: {c['live_end']}")
    print(f"  resumed at end: {c['resumed_end']}")
    d = result["D_reasoning"]
    print("D reasoning")
    print(f"  payload reasoning keys: {d['payload_reasoning_keys']}")
    print(f"  lost: {d['lost']}")
    e = result["E_lifecycle"]
    print("E lifecycle")
    print(f"  {e['at_checkpoint']}")
    print(f"  after restore: {e['after_restore']}")
    print(f"  after start(): {e['after_start_on_restored']}")
    f = result["F_inventory"]
    print("F inventory")
    print(f"  stat keys differing: {f['differing_keys']}/{f['flat_stat_keys']}")
    print(f"  delegation gate: {f['delegation_gate']}")


if __name__ == "__main__":
    main()
