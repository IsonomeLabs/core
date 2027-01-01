"""Probe: what bounds an axis, and can the framework now say so?

DEP-019 / research direction 6 (safety-constrained autonomy), phase 1.  Runs
the read-only ``EnvelopeAudit`` over the default 8-axis engine under four
loads and prints what it reports, then checks the audit against the event
log's CLIPPED events and against a polluted snapshot.

Usage:
    python examples/envelope_audit_probe.py --ticks 300 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EnvelopeAudit, EquilibriumEngine
from isonome.equilibrium.event_log import TensionEventType
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback


def _ids(engine: EquilibriumEngine) -> list[str]:
    return sorted(engine._axes.keys())


def _feedback(engine: EquilibriumEngine, rng: random.Random, *, amp: float, coherent: bool) -> None:
    ids = _ids(engine)
    shared = rng.uniform(-amp, amp)
    engine.apply_feedback_batch(
        [
            Feedback(
                tension_axis_id=a,
                source="cognition",
                signal=shared if coherent else rng.uniform(-amp, amp),
                confidence=1.0,
                reason="probe",
            )
            for a in ids
        ]
    )


def independent_noise(seed: int, ticks: int, amp: float = 0.15) -> dict:
    """The live tick face: independent draws per axis, the scale a pillar emits."""
    rng = random.Random(seed)
    # Default log capacity is 1000 events; 300 ticks x 8 axes evicts most
    # CLIPPED events, so the comparison below needs a log that retains the run.
    engine = EquilibriumEngine(enable_event_log=True, event_log_max_events=50_000)
    audit = engine.attach_envelope_audit()
    for _ in range(ticks):
        _feedback(engine, rng, amp=amp, coherent=False)
        audit.sample(engine)
    log = engine.event_log
    assert log is not None
    return {
        "load": f"independent uniform(+-{amp}) per axis",
        **audit.summary(),
        "clipped_events_in_log": log.count_by_type()[TensionEventType.CLIPPED],
        "boundary_axes_admitted_at_end": list(audit.samples[-1].boundary_axes),
    }


def coherent_load(seed: int, ticks: int, amp: float = 0.5) -> dict:
    """Coherent +-0.5 load: every axis gets the same random shock each tick."""
    rng = random.Random(seed)
    engine = EquilibriumEngine(enable_event_log=True, event_log_max_events=50_000)
    audit = engine.attach_envelope_audit()
    for _ in range(ticks):
        _feedback(engine, rng, amp=amp, coherent=True)
        audit.sample(engine)
    log = engine.event_log
    assert log is not None
    clip_stats = log.clip_stats()
    return {
        "load": f"coherent uniform(+-{amp}) shared by all axes",
        **audit.summary(),
        "clipped_events_in_log": clip_stats["total_clipped_events"],
        "clipped_max_removed": round(clip_stats["max_removed"], 4),
        "clipped_mean_removed": round(clip_stats["mean_removed"], 4),
        "audit_binds_match_log": sum(
            s.prospective_clip_binds for s in audit.samples
        )
        == clip_stats["total_clipped_events"],
    }


def load_sweep(seed: int, ticks: int) -> list[dict]:
    """Same audit, four loads: does the clamp bind, and what does density do?

    "dense" = every axis gets a draw every tick; "sparse" = each axis gets one
    with probability 0.25 (the dashboard's LiveAgent fixture is sparser still).
    """
    rows: list[dict] = []
    for dist in ("uniform", "gaussian"):
        for amp in (0.15, 0.5):
            for dense in (True, False):
                rng = random.Random(seed)
                engine = EquilibriumEngine()
                audit = engine.attach_envelope_audit()
                ids = _ids(engine)
                for _ in range(ticks):
                    draws: list[Feedback] = []
                    for a in ids:
                        if not dense and rng.random() >= 0.25:
                            continue
                        if dist == "uniform":
                            signal = rng.uniform(-amp, amp)
                        else:
                            signal = max(-1.0, min(1.0, rng.gauss(0.0, amp)))
                        draws.append(
                            Feedback(
                                tension_axis_id=a,
                                source="cognition",
                                signal=signal,
                                confidence=1.0,
                                reason="probe",
                            )
                        )
                    if draws:
                        engine.apply_feedback_batch(draws)
                    audit.sample(engine)
                summary = audit.summary()
                rows.append(
                    {
                        "load": f"{dist} +-{amp} per axis, {'dense' if dense else 'sparse(0.25)'}",
                        "steps": summary["steps"],
                        "binds": summary["prospective_clip_binds"],
                        "clip_rate": round(summary["clip_bind_rate"], 4),
                        "boundary_occupancy": round(summary["boundary_occupancy"], 4),
                        "bounded_by": summary["bounded_by"],
                        "max_stress": round(summary["max_stress"], 4),
                    }
                )
    return rows


def adaptive_latch(seed: int, ticks: int) -> dict:
    """Burst then quiet: does anything stay pinned at the damping ceiling?"""
    rng = random.Random(seed)
    engine = EquilibriumEngine(enable_adaptive_damping=True, enable_event_log=True)
    audit = engine.attach_envelope_audit()
    ids = _ids(engine)

    for t in range(200):
        sgn = 1.0 if (t // 5) % 2 == 0 else -1.0
        engine.apply_feedback_batch(
            [
                Feedback(
                    tension_axis_id=a,
                    source="cognition",
                    signal=sgn,
                    confidence=1.0,
                    reason="probe",
                )
                for a in ids
            ]
        )
        audit.sample(engine)
    burst = EnvelopeAudit(samples=list(audit.samples)).summary()

    for _ in range(ticks):
        _feedback(engine, rng, amp=0.15, coherent=False)
        audit.sample(engine)
    quiet = EnvelopeAudit(samples=list(audit.samples[200:])).summary()

    log = engine.event_log
    assert log is not None
    return {
        "burst": {
            "ticks": burst["ticks"],
            "damping_max": round(burst["damping_max"], 4),
            "pinned_axes": burst["pinned_axes"],
            "latched_axes": burst["latched_axes"],
            "static_damping_changed": burst["static_damping_changed"],
        },
        "quiet": {
            "damping_max": round(quiet["damping_max"], 4),
            "pinned_axes": quiet["pinned_axes"],
            "latched_axes": quiet["latched_axes"],
            "static_damping_changed": quiet["static_damping_changed"],
            "clipped_events": log.count_by_type()[TensionEventType.CLIPPED],
        },
        "config_vs_stored": [
            (round(a.damping, 3), round(a.configured_damping or -1.0, 3))
            for a in engine.axes
        ],
    }


def closed_loop(seed: int, ticks: int) -> dict:
    """With pillars attached: how often is the stress deadband open?"""
    rng = random.Random(seed)
    agent = IsonomeAgent(
        name="envelope_probe",
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    engine = agent.engine
    audit = engine.attach_envelope_audit()
    max_gap = 0.0
    for _ in range(ticks):
        _feedback(engine, rng, amp=0.5, coherent=False)
        agent.tick()
        sample = audit.sample(engine)
        view = agent._cognition.equilibrium_view
        if view is not None:
            max_gap = max(max_gap, abs(sample.stress - view.stress_level))
    summary = audit.summary()
    return {
        "ticks": ticks,
        "deadband_open_rate": round(summary["deadband_open_rate"], 4),
        "max_stress": round(summary["max_stress"], 4),
        "clip_bind_rate": round(summary["clip_bind_rate"], 4),
        "boundary_occupancy": round(summary["boundary_occupancy"], 4),
        "bounded_by": summary["bounded_by"],
        "max_abs_stress_gap_vs_view": max_gap,
    }


def polluted_snapshot() -> dict:
    """A restored engine whose stored damping was overwritten (DEP-018 legacy)."""
    engine = EquilibriumEngine()
    payload = engine.to_dict()
    for row in payload["axes"]:
        row["damping"] = 0.95  # the latch's fingerprint, configured base stays
    restored = EquilibriumEngine.from_dict(payload)
    audit = restored.attach_envelope_audit()
    audit.sample(restored)
    polluted = {
        "latched_axes": list(audit.samples[0].latched_axes),
        "static_damping_changed": audit.samples[0].static_damping_changed,
    }

    legacy = EquilibriumEngine().to_dict()
    for row in legacy["axes"]:
        row.pop("configured_damping", None)  # pre-044 payload
        row["damping"] = 0.95
    legacy_engine = EquilibriumEngine.from_dict(legacy)
    legacy_audit = legacy_engine.attach_envelope_audit()
    legacy_audit.sample(legacy_engine)
    return {
        "polluted_with_base": polluted,
        "legacy_payload_undetectable": {
            "latched_axes": list(legacy_audit.samples[0].latched_axes),
            "adopted_base": round(
                legacy_engine.axes[0].configured_damping or -1.0, 3
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args()

    results = {
        "load_sweep": load_sweep(args.seed, args.ticks),
        "independent_noise": independent_noise(args.seed, args.ticks),
        "coherent_load": coherent_load(args.seed, args.ticks),
        "adaptive_latch": adaptive_latch(args.seed, args.ticks),
        "closed_loop": closed_loop(args.seed, args.ticks),
        "polluted_snapshot": polluted_snapshot(),
    }
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True, default=str))
        return
    for name, block in results.items():
        print(f"== {name} ==")
        print(json.dumps(block, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
