"""Probe: is the equilibrium engine a controller, or a clamp?

Research direction 6 (safety-constrained autonomy) asks whether a tension-based
controller's boundedness is a property of its dynamics.  This probe measures,
read-only, what actually bounds an axis in the default engine:

  1. diffusion — exogenous zero-mean feedback, no pillars: does RMS deviation
     from default grow like a random walk (RMS ~ sqrt(t)) or saturate
     (restoring dynamics)?  Fit the log-log slope.
  2. separation — two engines, same feedback sequence, initial positions
     offset by delta: does |p1 - p2| contract (contraction certificate) or stay
     constant until a clip binds?
  3. clip binding — how often does the hard clip at +/-1 change the step
     (unclipped target outside the interval), and how often is any axis
     sitting on the boundary at tick end?
  4. closed loop — with pillars attached and ticking, how often does the
     stress deadband (stress > 0.3) fire, and on how many axes per tick?

Usage:
    python examples/safety_envelope_probe.py --ticks 400 --seed 0
"""

from __future__ import annotations

import argparse
import math
import random

from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium import EquilibriumEngine
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback, TensionID


def _axes(engine: EquilibriumEngine) -> list[TensionID]:
    return sorted(engine._axes.keys())


def diffusion(seed: int, ticks: int, amplitude: float = 0.5) -> dict:
    rng = random.Random(seed)
    engine = EquilibriumEngine()
    ids = _axes(engine)
    defaults = {a: engine._axes[a].default_position for a in ids}
    trace: list[dict[TensionID, float]] = []
    for _ in range(ticks):
        fbs = [
            Feedback(
                tension_axis_id=a,
                source="cognition",
                signal=rng.uniform(-amplitude, amplitude),
                confidence=1.0,
                reason="probe",
            )
            for a in ids
        ]
        engine.apply_feedback_batch(fbs)
        trace.append({a: engine._axes[a].position for a in ids})

    def rms(at: int) -> float:
        return math.sqrt(
            sum((trace[at][a] - defaults[a]) ** 2 for a in ids) / len(ids)
        )

    marks = [t for t in (1, 5, 10, 20, 50, 100, 200) if t - 1 < ticks]
    vals = {t: rms(t - 1) for t in marks}
    slope = None
    if 10 in vals and 100 in vals:
        slope = math.log(vals[100] / vals[10]) / math.log(100 / 10)
    return {"rms": vals, "loglog_slope_10_100": slope, "uniform_rms": 1 / math.sqrt(3)}


def separation(seed: int, ticks: int, offset: float = 0.25) -> dict:
    rng = random.Random(seed)
    a = EquilibriumEngine()
    b = EquilibriumEngine()
    ids = _axes(a)
    for axis in ids:
        b._axes[axis] = b._axes[axis].model_copy(
            update={"position": b._axes[axis].position + offset}
        )
    gaps = []
    any_clipped_before = []
    saw_clip = False
    for _ in range(ticks):
        fbs = [
            Feedback(
                tension_axis_id=ax,
                source="cognition",
                signal=rng.uniform(-0.5, 0.5),
                confidence=1.0,
                reason="probe",
            )
            for ax in ids
        ]
        a.apply_feedback_batch(fbs)
        b.apply_feedback_batch([
            f.model_copy() for f in fbs
        ])
        gaps.append(
            max(abs(a._axes[ax].position - b._axes[ax].position) for ax in ids)
        )
        any_clipped_before.append(saw_clip)
        if not saw_clip and any(
            abs(eng._axes[ax].position) >= 1.0 - 1e-12 for eng in (a, b) for ax in ids
        ):
            saw_clip = True
    decayed = [i for i, g in enumerate(gaps) if g < offset - 1e-12]
    first = decayed[0] if decayed else None
    return {
        "start_gap": gaps[0],
        "max_gap": max(gaps),
        "min_gap": min(gaps),
        "ticks_gap_decayed": len(decayed),
        "first_decay_tick": first,
        "tick_of_first_clip": any_clipped_before.index(True) if True in any_clipped_before else None,
        "decayed_before_any_clip": bool(first is not None and not any_clipped_before[first]),
    }


def clip_binding(seed: int, ticks: int) -> dict:
    rng = random.Random(seed)
    engine = EquilibriumEngine()
    ids = _axes(engine)
    binds = 0
    applied = 0
    on_boundary = 0
    boundary_ticks = 0
    for _ in range(ticks):
        for ax in ids:
            axis = engine._axes[ax]
            delta = rng.uniform(-0.5, 0.5) * (1.0 - axis.damping)
            unclipped = axis.position + delta
            clipped = max(-1.0, min(1.0, unclipped))
            if abs(clipped - unclipped) > 1e-12:
                binds += 1
            applied += 1
            engine.apply_feedback_batch(
                [Feedback(tension_axis_id=ax, source="cognition", signal=rng.uniform(-0.5, 0.5), confidence=1.0, reason="probe")]
            )
        # note: bind accounting above is prospective; count boundary occupancy
        if any(abs(engine._axes[ax].position) >= 1.0 - 1e-12 for ax in ids):
            boundary_ticks += 1
            on_boundary += sum(
                abs(engine._axes[ax].position) >= 1.0 - 1e-12 for ax in ids
            )
    return {
        "prospective_clip_binds": binds,
        "feedback_applications": applied,
        "frac_steps_clipped": binds / applied if applied else 0.0,
        "ticks_with_axis_on_boundary": boundary_ticks,
        "frac_ticks_boundary": boundary_ticks / ticks,
        "mean_axes_on_boundary_per_boundary_tick": on_boundary / boundary_ticks
        if boundary_ticks
        else 0.0,
    }


def closed_loop(seed: int, ticks: int) -> dict:
    rng = random.Random(seed)
    agent = IsonomeAgent(
        name="safety_probe",
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    engine = agent.engine
    ids = _axes(engine)
    stress_seen = 0
    stress_max = 0.0
    boundary_ticks = 0
    for _ in range(ticks):
        for ax in ids:
            if rng.random() < 0.5:
                engine.apply_feedback_batch(
                    [Feedback(tension_axis_id=ax, source="cognition", signal=rng.uniform(-0.6, 0.6), confidence=rng.uniform(0.5, 1.0), reason="probe")]
                )
        agent.tick()
        view = agent._cognition.equilibrium_view
        if view is not None:
            s = view.stress_level
            stress_max = max(stress_max, s)
            if s > 0.3:
                stress_seen += 1
        if any(abs(engine._axes[ax].position) >= 1.0 - 1e-12 for ax in ids):
            boundary_ticks += 1
    return {
        "ticks": ticks,
        "ticks_stress_deadband_open": stress_seen,
        "frac_stress_deadband_open": stress_seen / ticks,
        "max_stress": stress_max,
        "ticks_with_axis_on_boundary": boundary_ticks,
        "frac_ticks_boundary": boundary_ticks / ticks,
    }


def adaptive_damping_run(seed: int, ticks: int) -> dict:
    """Does the adaptive gain scheduler engage, and does it recover?

    Three phases on one engine: (a) iid noise +-0.5 (does the 0.6 windowed-std
    monitor fire at all?), (b) coherent sign-flipping bursts of amplitude 1.0
    every 5 ticks (an oscillation episode), (c) 500 ticks of iid noise.
    Also reports whether the static ``axis.damping`` field is mutated.
    """
    ids_of = lambda eng: sorted(eng._axes.keys())

    # phase (a): iid noise
    rng = random.Random(seed)
    e = EquilibriumEngine(enable_adaptive_damping=True)
    ids = ids_of(e)
    base = {a: e._axes[a].damping for a in ids}
    for _ in range(ticks):
        e.apply_feedback_batch([
            Feedback(tension_axis_id=a, source="cognition",
                     signal=rng.uniform(-0.5, 0.5), confidence=1.0, reason="probe")
            for a in ids
        ])
    ctrl = e._adaptive_damping
    assert ctrl is not None
    changed_noise = sum(abs(ctrl.effective_damping(a) - base[a]) > 1e-12 for a in ids)
    max_sev_noise = max(ctrl._oscillation_severity.values())

    # phase (b): coherent bursts
    for t in range(200):
        sgn = 1.0 if (t // 5) % 2 == 0 else -1.0
        e.apply_feedback_batch([
            Feedback(tension_axis_id=a, source="cognition", signal=sgn,
                     confidence=1.0, reason="probe")
            for a in ids
        ])
    after_burst = {str(a): round(ctrl.effective_damping(a), 3) for a in ids}
    damping_field_after_burst = {str(a): round(e._axes[a].damping, 3) for a in ids}

    # phase (c): recovery under 500 quiet ticks
    for _ in range(500):
        e.apply_feedback_batch([
            Feedback(tension_axis_id=a, source="cognition",
                     signal=rng.uniform(-0.5, 0.5), confidence=1.0, reason="probe")
            for a in ids
        ])
    after_quiet = {str(a): round(ctrl.effective_damping(a), 3) for a in ids}

    return {
        "phase_a_noise": {
            "axes_changed_from_base": changed_noise,
            "max_severity": round(max_sev_noise, 3),
        },
        "phase_b_burst": {
            "effective_damping": after_burst,
            "static_damping_field": damping_field_after_burst,
            "oscillation_events": e._oscillation_events,
        },
        "phase_c_after_500_quiet": {"effective_damping": after_quiet},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("== 1. diffusion (engine alone, zero-mean feedback) ==")
    for amp in (0.05, 0.5):
        d = diffusion(args.seed, args.ticks, amplitude=amp)
        print(f"  amp={amp} rms(t):", {k: round(v, 4) for k, v in d["rms"].items()})
        print("    log-log slope 10->100 (0.5 = random walk, 0 = restoring):",
              round(d["loglog_slope_10_100"], 3) if d["loglog_slope_10_100"] else None,
              "| uniform-on-clip rms:", round(d["uniform_rms"], 4))

    print("== 2. separation (same input, offset start) ==")
    print(" ", separation(args.seed, args.ticks))

    print("== 3. clip binding (prospective) ==")
    print(" ", clip_binding(args.seed, args.ticks))

    print("== 4. closed loop with pillars ==")
    print(" ", closed_loop(args.seed, args.ticks))

    print("== 5. adaptive damping under noise ==")
    print(" ", adaptive_damping_run(args.seed, args.ticks))


if __name__ == "__main__":
    main()