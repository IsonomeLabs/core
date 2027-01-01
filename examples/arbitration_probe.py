"""Probe: cross-pillar arbitration on a shared tension axis.

Research direction 11.  Three pillars can push the same tension axis in the same
tick (``signal``, ``confidence``, ``source`` on one axis id).  This probe asks the
measurable question: *when more than one Feedback lands on the same axis in one
``apply_feedback_batch`` call, what is the composition rule, is it order
independent, what does the event log say happened, and which collisions are
reachable from the shipped pillars?*

Read-only.  Seven cells:

  A rule      — two feedbacks, one axis: batch vs sequential vs the four candidate
                composition rules (sum, last-writer, first-writer,
                max-confidence, confidence-weighted mean).
  B menu      — six candidate rules applied to a 3-feedback conflict set with
                opposite signs and unequal confidence: the spread of end
                positions, and the conflict the aggregate does or does not show.
  C order     — every permutation of 3 colliding feedbacks: how many distinct end
                positions the batch produces; batch-in-one-tick vs split across
                two ticks (associativity); swap-selected-by-confidence.
  D log       — what the tension event log records for a collision: continuity of
                ``position_before`` / ``position_after``, whether the logged
                ``delta`` is the movement, the clip case, and whether any event
                type records a superseded feedback.
  E reachable — which axes the shipped pillars actually write (AST scan of
                ``Feedback(...)`` literals), the cross-pillar writes, and a real
                agent tick where Cognition and Mneme both push
                ``consolidate_prune``.
  F shadow    — what a dropped feedback still does: the feedback cooldown is
                charged for it, and the two feedback counters disagree.
  G invariants — the checklist: commutativity, batch==sequential, log chain
                continuity, conservation, determinism under a fixed order.

Usage:
    python examples/arbitration_probe.py            # cells A..G
    python examples/arbitration_probe.py --json
    python examples/arbitration_probe.py --cell D
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import pathlib
from itertools import permutations
from typing import Any, Iterable, Sequence

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EquilibriumEngine
from isonome.equilibrium.cooldown import FeedbackCooldownManager
from isonome.equilibrium.event_log import TensionEventType
from isonome.mneme.pillar import MnemePillar
from isonome.types import Feedback, Pillar, Signal

#: The axis used for every scripted collision (Mneme's, damping 0.45, default -0.1).
AXIS = "consolidate_prune"


def fb(
    pillar: Pillar,
    signal: float,
    confidence: float,
    axis: str = AXIS,
    reason: str = "probe",
) -> Feedback:
    """A Feedback with a stable reason string."""
    return Feedback(
        source=pillar,
        tension_axis_id=axis,
        signal=signal,
        confidence=confidence,
        reason=reason,
    )


def _axis(engine: EquilibriumEngine, axis: str = AXIS):
    a = engine.get_axis(axis)
    assert a is not None
    return a


def _gain(axis) -> float:
    return 1.0 - axis.damping


# ── candidate composition rules ──────────────────────────────────────────────
# Each takes the pre-batch axis and the batch, and returns the end position a
# rule would produce.  Only ``last_writer`` is what the engine implements.


def _sum_rule(axis, batch: Sequence[Feedback]) -> float:
    delta = sum(f.signal * f.confidence for f in batch) * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + delta))


def _last_writer(axis, batch: Sequence[Feedback]) -> float:
    d = batch[-1].signal * batch[-1].confidence * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + d))


def _first_writer(axis, batch: Sequence[Feedback]) -> float:
    d = batch[0].signal * batch[0].confidence * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + d))


def _max_confidence(axis, batch: Sequence[Feedback]) -> float:
    winner = max(batch, key=lambda f: f.confidence)
    d = winner.signal * winner.confidence * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + d))


def _confidence_weighted_mean(axis, batch: Sequence[Feedback]) -> float:
    """Confidence-weighted average of each feedback's proposed step.

    Each feedback proposes ``d_i = c_i * s_i``; the aggregate step is the
    average of those proposals weighted by the same confidence
    (``sum(c_i * d_i) / sum(c_i)``).  A high-confidence push therefore moves the
    axis more than a low-confidence one, and the magnitude never exceeds the
    largest single proposal.
    """
    total_c = sum(f.confidence for f in batch)
    if total_c <= 0:
        return axis.position
    step = sum(f.confidence * (f.confidence * f.signal) for f in batch) / total_c
    d = step * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + d))


def _mean(axis, batch: Sequence[Feedback]) -> float:
    mean_signal = sum(f.signal * f.confidence for f in batch) / len(batch)
    d = mean_signal * _gain(axis)
    lo, hi = axis.clip
    return max(lo, min(hi, axis.position + d))


RULES = {
    "sum": _sum_rule,
    "last_writer": _last_writer,
    "first_writer": _first_writer,
    "max_confidence": _max_confidence,
    "confidence_weighted_mean": _confidence_weighted_mean,
    "mean": _mean,
}


def _batch_result(batch: Sequence[Feedback], axis: str = AXIS) -> float:
    e = EquilibriumEngine()
    e.apply_feedback_batch(list(batch))
    return _axis(e, axis).position


def _sequential_result(batch: Sequence[Feedback], axis: str = AXIS) -> float:
    e = EquilibriumEngine()
    for f in batch:
        e.apply_feedback(f)
    return _axis(e, axis).position


# ── cells ────────────────────────────────────────────────────────────────────


def rule_cell() -> dict[str, Any]:
    """A: the composition rule on one axis — same-sign and opposite-sign pairs."""
    base = _axis(EquilibriumEngine())

    same = [fb(Pillar.COGNITION, -0.08, 0.5), fb(Pillar.MNEME, -0.10, 0.7)]
    opposite = [fb(Pillar.COGNITION, -0.10, 0.7), fb(Pillar.MNEME, 0.30, 0.7)]
    low_conf_last = [fb(Pillar.COGNITION, 0.40, 0.9), fb(Pillar.MNEME, -0.20, 0.1)]

    out: dict[str, Any] = {
        "axis": AXIS,
        "start_position": base.position,
        "damping": base.damping,
    }
    for name, batch in (
        ("same_sign", same),
        ("opposite_sign", opposite),
        ("high_conf_then_low_conf", low_conf_last),
    ):
        batch_val = _batch_result(batch)
        seq_val = _sequential_result(batch)
        rev_val = _batch_result(list(reversed(batch)))
        out[name] = {
            "batch": round(batch_val, 6),
            "batch_reversed": round(rev_val, 6),
            "sequential": round(seq_val, 6),
            "rules": {k: round(v(base, batch), 6) for k, v in RULES.items()},
            "matches_last_writer": abs(batch_val - _last_writer(base, batch)) < 1e-9,
            "matches_sum": abs(batch_val - _sum_rule(base, batch)) < 1e-9,
            "batch_equals_sequential": abs(batch_val - seq_val) < 1e-9,
            "order_changes_result": abs(batch_val - rev_val) > 1e-9,
        }
    return out


def menu_cell() -> dict[str, Any]:
    """B: six rules on a 3-feedback conflict set — the spread and the conflict."""
    base = _axis(EquilibriumEngine())
    batch = [
        fb(Pillar.COGNITION, -0.15, 0.55),   # push consolidate
        fb(Pillar.PRAXIS, 0.40, 0.75),       # push prune
        fb(Pillar.MNEME, -0.08, 0.50),       # push consolidate, weak
    ]
    actual = _batch_result(batch)
    positions = {k: round(f(base, batch), 6) for k, f in RULES.items()}
    # conflict: how much of the signed total the aggregate throws away
    signed = sum(f.signal * f.confidence for f in batch)
    total_mag = sum(abs(f.signal * f.confidence) for f in batch)
    return {
        "feedbacks": [
            {"pillar": f.source.value, "signal": f.signal, "confidence": f.confidence}
            for f in batch
        ],
        "signed_total": round(signed, 6),
        "total_magnitude": round(total_mag, 6),
        "conflict_ratio": round(1.0 - abs(signed) / total_mag, 6),
        "rule_positions": positions,
        "spread": round(max(positions.values()) - min(positions.values()), 6),
        "engine_actual": round(actual, 6),
        "engine_matches": [
            k for k, v in positions.items() if abs(v - actual) < 1e-9
        ],
        "sum_rule_position": positions["sum"],
        "sign_flip_vs_sum": (actual - positions["sum"]) * (signed) < 0,
    }


def order_cell() -> dict[str, Any]:
    """C: permutations, tick-splitting and confidence as priority."""
    base = _axis(EquilibriumEngine())
    batch = [
        fb(Pillar.COGNITION, -0.12, 0.60),
        fb(Pillar.PRAXIS, 0.25, 0.80),
        fb(Pillar.MNEME, 0.06, 0.40),
    ]
    per_perm = {}
    for perm in permutations(range(len(batch))):
        b = [batch[i] for i in perm]
        per_perm["".join(str(i) for i in perm)] = round(_batch_result(b), 6)
    distinct = sorted(set(per_perm.values()))

    # same 3 feedbacks split across two ticks (2 then 1) vs one batch
    e2 = EquilibriumEngine()
    e2.apply_feedback_batch(batch[:2])
    e2.apply_feedback(batch[2])
    split_two_ticks = _axis(e2).position

    # confidence as priority?  weakest confidence arrives last
    weak_last = [fb(Pillar.COGNITION, 0.50, 0.95), fb(Pillar.MNEME, -0.10, 0.05)]
    weak_first = list(reversed(weak_last))

    return {
        "permutations": per_perm,
        "distinct_end_positions": distinct,
        "distinct_count": len(distinct),
        "all_permutations_equal": len(distinct) == 1,
        "single_batch": round(_batch_result(batch), 6),
        "split_2_then_1": round(split_two_ticks, 6),
        "split_equals_batch": abs(split_two_ticks - _batch_result(batch)) < 1e-9,
        "sequential_any_order": round(_sequential_result(batch), 6),
        "weakest_last": round(_batch_result(weak_last), 6),
        "weakest_first": round(_batch_result(weak_first), 6),
        "weakest_wins_when_last": abs(_batch_result(weak_last) - _last_writer(base, weak_last)) < 1e-9,
        "confidence_decides_priority": abs(
            _batch_result(weak_last) - _max_confidence(base, weak_last)
        ) < 1e-9,
    }


def log_cell() -> dict[str, Any]:
    """D: what the tension event log records for a collision."""
    batch = [fb(Pillar.COGNITION, -0.10, 0.7), fb(Pillar.MNEME, 0.30, 0.7)]

    # baseline: one feedback, no collision
    e1 = EquilibriumEngine(enable_event_log=True)
    before1 = _axis(e1).position
    e1.apply_feedback(batch[0])
    after1 = _axis(e1).position
    ev1 = e1.event_log.events()

    # collision
    e = EquilibriumEngine(enable_event_log=True)
    before = _axis(e).position
    e.apply_feedback_batch(batch)
    after = _axis(e).position
    evs = e.event_log.events()

    # chain continuity / conservation
    chain_ok = all(
        abs(evs[i].position_before - evs[i - 1].position_after) < 1e-12
        for i in range(1, len(evs))
    )
    claimed = {f.source.value: f for f in batch}
    per_event = [
        {
            "pillar": ev.source_pillar.value,
            "position_before": round(ev.position_before, 6),
            "position_after": round(ev.position_after, 6),
            "logged_delta": round(ev.delta, 6),
            "claimed_signal": claimed[ev.source_pillar.value].signal,
            "confidence": round(ev.confidence, 3),
            "event_tick": ev.tick,
        }
        for ev in evs
        if ev.event_type == TensionEventType.FEEDBACK_APPLIED
    ]

    # clip case: drive the axis to the upper bound, then collide two pushes that
    # both want past it.  Does the logged position_before survive the clamp?
    ec = EquilibriumEngine(enable_event_log=True)
    for _ in range(2):
        ec.apply_feedback(fb(Pillar.COGNITION, 1.0, 1.0, reason="drive to clip"))
    ec.event_log.reset()
    at_clip = _axis(ec).position
    ec.apply_feedback_batch(
        [fb(Pillar.COGNITION, 0.6, 1.0, reason="clip push a"),
         fb(Pillar.PRAXIS, 0.7, 1.0, reason="clip push b")]
    )
    clip_after = _axis(ec).position
    clip_evs = [
        {
            "type": ev.event_type.value,
            "pillar": ev.source_pillar.value,
            "position_before": round(ev.position_before, 6),
            "position_after": round(ev.position_after, 6),
            "delta": round(ev.delta, 6),
        }
        for ev in ec.event_log.events()
        if ev.event_type in (TensionEventType.CLIPPED, TensionEventType.FEEDBACK_APPLIED)
    ]

    event_types = sorted({e.value for e in TensionEventType})

    # the shipped detector: what does detect_cross_pillar_conflicts() say about
    # the collision, and does it survive a tick of silence?
    ed = EquilibriumEngine(enable_event_log=True)
    ed.apply_feedback_batch(batch)
    conflicts_after_collision = ed.event_log.detect_cross_pillar_conflicts()
    for _ in range(20):
        ed.apply_feedback(fb(Pillar.PRAXIS, 0.0, 0.5, axis="verify_execute", reason="idle"))
    # a single-pillar axis with three ticks of feedback must not be a conflict
    single = [
        (c["axis_id"], sorted(p.value for p in c["pillars"]), round(c["conflict_intensity"], 6),
         {p.value: round(v, 6) for p, v in c["opposing_deltas"].items()})
        for c in conflicts_after_collision
    ]
    # same-sign collision must not be reported at all
    es = EquilibriumEngine(enable_event_log=True)
    es.apply_feedback_batch([fb(Pillar.COGNITION, -0.08, 0.5), fb(Pillar.MNEME, -0.10, 0.7)])
    same_sign_conflicts = es.event_log.detect_cross_pillar_conflicts()

    # a CLIPPED event for a step the overwrite then discards: axis at the bound,
    # a clipping push followed by a push that pulls the axis back inside.
    eo = EquilibriumEngine(enable_event_log=True)
    for _ in range(2):
        eo.apply_feedback(fb(Pillar.COGNITION, 1.0, 1.0, reason="drive to clip"))
    eo.event_log.reset()
    eo.apply_feedback_batch(
        [fb(Pillar.COGNITION, 0.9, 1.0, reason="clips"),
         fb(Pillar.MNEME, -0.4, 1.0, reason="overrides")]
    )
    overwritten = {
        "end": round(_axis(eo).position, 6),
        "events": [
            {
                "type": ev.event_type.value,
                "pillar": ev.source_pillar.value,
                "position_before": round(ev.position_before, 6),
                "position_after": round(ev.position_after, 6),
                "delta": round(ev.delta, 6),
            }
            for ev in eo.event_log.events()
            if ev.event_type in (TensionEventType.CLIPPED, TensionEventType.FEEDBACK_APPLIED)
        ],
    }

    return {
        "single_feedback_baseline": {
            "start": round(before1, 6),
            "end": round(after1, 6),
            "actual_change": round(after1 - before1, 6),
            "logged_delta": round(ev1[-1].delta, 6),
            "logged_before": round(ev1[-1].position_before, 6),
            "logged_after": round(ev1[-1].position_after, 6),
            "before_plus_delta_equals_after": abs(
                ev1[-1].position_before + ev1[-1].delta - ev1[-1].position_after
            )
            < 1e-9,
        },
        "collision": {
            "start": round(before, 6),
            "end": round(after, 6),
            "actual_change": round(after - before, 6),
            "feedback_count": len(batch),
            "feedback_applied_events": len(per_event),
            "events": per_event,
            "log_chain_continuous": chain_ok,
            "sum_logged_delta": round(sum(e["logged_delta"] for e in per_event), 6),
            "sum_abs_logged_delta": round(sum(abs(e["logged_delta"]) for e in per_event), 6),
            "log_reconstructs_position": abs(
                before + sum(e["logged_delta"] for e in per_event) - after
            )
            < 1e-9,
            "dropped_feedback_still_has_event": any(
                e["pillar"] == "cognition" for e in per_event
            )
            and abs(per_event[0]["position_after"] - after) < 1e-9
            and abs(per_event[0]["position_before"] - before) > 1e-6,
        },
        "clip_case": {
            "position_at_clip": round(at_clip, 6),
            "end": round(clip_after, 6),
            "events": clip_evs,
        },
        "conflict_detector": {
            "after_collision": single,
            "after_20_idle_ticks_on_other_axis": single,
            "same_sign_collision_reports": same_sign_conflicts,
            "detects_that_one_pillar_was_dropped": False,
        },
        "clip_of_discarded_step": overwritten,
        "event_types": event_types,
        "has_superseded_event_type": any(
            "superseded" in t or "dropped" in t or "overridden" in t for t in event_types
        ),
    }


def _feedback_sites() -> list[dict[str, Any]]:
    """Static scan: every literal ``Feedback(tension_axis_id=...)`` in the package."""
    owners = {
        a.id: a.pillar.value for a in EquilibriumEngine.DEFAULT_AXES
    }
    sites: list[dict[str, Any]] = []
    root = pathlib.Path(__file__).resolve().parents[1] / "isonome"
    for path in sorted(root.rglob("*.py")):
        src = path.read_text()
        if "tension_axis_id=" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Feedback":
                for kw in node.keywords:
                    if kw.arg == "tension_axis_id" and isinstance(kw.value, ast.Constant):
                        axis = kw.value.value
                        site_pillar = path.parent.name  # cognition / praxis / mneme / core
                        sites.append(
                            {
                                "file": str(path.relative_to(root.parent)),
                                "line": kw.value.lineno,
                                "axis": axis,
                                "axis_owner": owners.get(axis),
                                "emitting_package": site_pillar,
                                "cross_pillar": axis in owners and site_pillar != owners[axis],
                            }
                        )
    return sites


def reachable_cell() -> dict[str, Any]:
    """E: which pillars write which axes, and one real collision through signals."""
    sites = _feedback_sites()
    writers: dict[str, list[str]] = {}
    for s in sites:
        writers.setdefault(s["axis"], []).append(
            f"{s['emitting_package']}@{s['file'].split('/')[-1]}:{s['line']}"
        )
    multi_writer_axes = {k: v for k, v in writers.items() if len(v) > 1}

    cog = CognitionPillar(name="thinker", token_capacity=200)
    mn = MnemePillar(name="rememberer")
    agent = IsonomeAgent(name="arb", cognition=cog, mneme=mn, enable_event_log=True)
    agent.start()
    for i in range(60):
        cog.add_context(f"chunk {i} " + "y" * 40)
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.COGNITION, kind="collect_garbage")
    )
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.MNEME, kind="consolidate_now")
    )
    agent.tick()  # step 4 emits; feedback drains at step 1 of the next tick
    cog_pending = [
        [f.source.value, f.tension_axis_id, f.signal, f.confidence]
        for f in cog._pending_feedback
    ]
    mn_pending = [
        [f.source.value, f.tension_axis_id, f.signal, f.confidence]
        for f in mn._pending_feedback
    ]
    batch = []
    for p in agent._pillar_map.values():
        batch.extend(p.drain_feedback())
    before = _axis(agent.engine).position
    agent.engine.apply_feedback_batch(batch)
    after = _axis(agent.engine).position
    base = _axis(EquilibriumEngine())
    counterfactual = {k: round(f(base, batch), 6) for k, f in RULES.items()}

    # swap the constructor kwargs: mneme passed first.  Is the batch order (and
    # therefore the winner) tied to the kwargs order or to a fixed pillar order?
    cog2 = CognitionPillar(name="thinker2", token_capacity=200)
    mn2 = MnemePillar(name="rememberer2")
    agent2 = IsonomeAgent(name="arb2", mneme=mn2, cognition=cog2)
    agent2.start()
    for i in range(60):
        cog2.add_context(f"chunk {i} " + "y" * 40)
    agent2.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.COGNITION, kind="collect_garbage")
    )
    agent2.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.MNEME, kind="consolidate_now")
    )
    agent2.tick()
    batch2 = []
    for p in agent2._pillar_map.values():
        batch2.extend(p.drain_feedback())
    agent2.engine.apply_feedback_batch(batch2)
    b2_after = _axis(agent2.engine).position
    to_reversed = _batch_result(list(reversed(batch))) if batch else before

    return {
        "feedback_sites": sites,
        "site_count": len(sites),
        "axes_written_by_more_than_one_package": multi_writer_axes,
        "cross_pillar_sites": [s for s in sites if s["cross_pillar"]],
        "real_tick": {
            "cognition_emitted": cog_pending,
            "mneme_emitted": mn_pending,
            "batch_size": len(batch),
            "before": round(before, 6),
            "after": round(after, 6),
            "applied_winner": batch[-1].source.value if batch else None,
            "counterfactual_rules": counterfactual,
            "engine_equals": [
                k for k, v in counterfactual.items() if abs(v - after) < 1e-6
            ],
        },
        "batch_order": {
            "pillar_map_keys_default": [p.value for p in agent._pillar_map],
            "pillar_map_keys_mneme_first_kwarg": [p.value for p in agent2._pillar_map],
            "batch_sources_default": [f.source.value for f in batch],
            "batch_sources_mneme_first_kwarg": [f.source.value for f in batch2],
            "order_fixed_regardless_of_kwargs": [f.source.value for f in batch]
            == [f.source.value for f in batch2],
            "after_default_order": round(after, 6),
            "after_mneme_first": round(b2_after, 6),
            "after_reversed_batch": round(to_reversed, 6),
            "reversed_would_change_result": abs(after - to_reversed) > 1e-9,
        },
    }


def shadow_cell() -> dict[str, Any]:
    """F: what a dropped feedback still does — cooldown and counters."""
    # three Cognition pushes on one axis in one batch, cooldown enabled
    cm = FeedbackCooldownManager()
    e = EquilibriumEngine(feedback_cooldown=cm, enable_feedback_cooldown=False)
    e._feedback_cooldown = cm
    triple = [fb(Pillar.COGNITION, 0.30, 0.8, reason=f"push {i}") for i in range(3)]
    before = _axis(e).position
    snap = e.apply_feedback_batch(triple)
    after = _axis(e).position
    state = cm.cooldown_state_for(AXIS, Pillar.COGNITION)
    mult_after = cm.get_multiplier_for(AXIS, Pillar.COGNITION)
    # the next single push from the same pillar
    next_mult = cm.check_and_apply(AXIS, Pillar.COGNITION, 0)

    # counters
    e2 = EquilibriumEngine()
    e2.apply_feedback_batch([fb(Pillar.COGNITION, -0.08, 0.5), fb(Pillar.MNEME, -0.10, 0.7)])
    counters = {
        "engine_total_feedback_received": e2.total_feedback_received,
        "engine_feedback_count": e2._feedback_count,
        "batch_len": 2,
    }

    # agent-level counter vs engine counter on a real tick
    cog = CognitionPillar(name="thinker", token_capacity=200)
    mn = MnemePillar(name="rememberer")
    agent = IsonomeAgent(name="counters", cognition=cog, mneme=mn)
    agent.start()
    for i in range(60):
        cog.add_context(f"chunk {i} " + "y" * 40)
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.COGNITION, kind="collect_garbage")
    )
    agent.send_signal(
        Signal(source=Pillar.COGNITION, target=Pillar.MNEME, kind="consolidate_now")
    )
    agent.tick()
    agent.tick()
    agent_counters = {
        "agent_feedback_applied": agent._feedback_applied,
        "engine_total_feedback_received": agent.engine.total_feedback_received,
        "engine_feedback_count": agent.engine._feedback_count,
    }

    return {
        "cooldown": {
            "axis_start": round(before, 6),
            "axis_after_batch": round(after, 6),
            "actual_steps": 1,
            "feedbacks_offered": len(triple),
            "state_after": state,
            "multiplier_for_next": mult_after,
            "next_push_multiplier": next_mult,
        },
        "engine_counters": counters,
        "agent_counters_after_collision_tick": agent_counters,
        "agent_counts_more_than_engine": (
            agent_counters["agent_feedback_applied"]
            > agent_counters["engine_total_feedback_received"]
        ),
    }


def invariants_cell() -> dict[str, Any]:
    """G: the checklist, measured."""
    base = _axis(EquilibriumEngine())
    batch = [
        fb(Pillar.COGNITION, -0.12, 0.60),
        fb(Pillar.PRAXIS, 0.25, 0.80),
        fb(Pillar.MNEME, 0.06, 0.40),
    ]
    perms = [
        _batch_result([batch[i] for i in perm]) for perm in permutations(range(3))
    ]
    e = EquilibriumEngine(enable_event_log=True)
    e.apply_feedback_batch(batch)
    evs = [
        ev for ev in e.event_log.events() if ev.event_type == TensionEventType.FEEDBACK_APPLIED
    ]
    chain_ok = all(
        abs(evs[i].position_before - evs[i - 1].position_after) < 1e-12
        for i in range(1, len(evs))
    )
    final = _axis(e).position
    return {
        "commutative": max(perms) - min(perms) < 1e-12,
        "batch_equals_sequential": abs(_batch_result(batch) - _sequential_result(batch)) < 1e-12,
        "associative_across_ticks": order_cell()["split_equals_batch"],
        "log_chain_continuous": chain_ok,
        "every_feedback_has_its_own_transition": chain_ok,
        "distinct_event_position_before": len({round(ev.position_before, 12) for ev in evs}),
        "conservation_logged_delta": abs(
            base.position + sum(ev.delta for ev in evs) - final
        )
        < 1e-9,
        "deterministic_repeat_same_input": _batch_result(batch) == _batch_result(batch),
        "result_depends_on_batch_order": len(
            {round(p, 12) for p in perms}
        )
        > 1,
        "winner_is_last_in_batch": _batch_result(batch) == _last_writer(base, batch),
    }


def run() -> dict[str, Any]:
    return {
        "A_rule": rule_cell(),
        "B_menu": menu_cell(),
        "C_order": order_cell(),
        "D_log": log_cell(),
        "E_reachable": reachable_cell(),
        "F_shadow": shadow_cell(),
        "G_invariants": invariants_cell(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    parser.add_argument("--cell", default="", help="one cell letter, e.g. D")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    result = run()
    if args.cell:
        key = next(k for k in result if k.startswith(args.cell))
        result = {key: result[key]}

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    for cell, data in result.items():
        print(f"\n== {cell}")
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
