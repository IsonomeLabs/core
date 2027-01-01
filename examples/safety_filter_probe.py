"""Probe: the pre-registered band-safety-filter experiment (DEP-020, P3).

Research direction 6 (research/safety-constrained-autonomy.md §5) pre-registered
one question for the band filter:

    at band = 0.8 and the §2 noise regime, what fraction of steps does the
    filter intervene on, and is the difference in the final strength/drift
    distribution against the unfiltered arm larger than the MDE?

The §2 noise regime is one ``Feedback`` per axis per tick with
``signal ~ U(-0.5, 0.5)``, ``confidence = 1.0``, over 400 ticks on the default
8-axis engine.  This probe runs both arms on identical feedback sequences
across seeds, reports the intervention rate, the mean final drift per arm, and
a two-sided 80%-power MDE (``(z_{.975} + z_{.8}) * sd_pooled * sqrt(2/n)``).

Secondary (not pre-registered) regimes: amp 0.05 (the small-amplitude §2 arm),
coherent ±0.5 and ±1.0 loads, and reject mode at the registered regime.

Usage:
    python examples/safety_filter_probe.py --ticks 400 --seeds 20 --band 0.8
"""

from __future__ import annotations

import argparse
import json
import math
import random
from statistics import pstdev

from isonome.equilibrium import (
    EquilibriumEngine,
    Feedback,
    TensionEventType,
    TensionSafetyFilter,
)

#: z_{1-alpha/2} + z_{power} for alpha=0.05 (two-sided), power=0.80.
_MDE_Z = 1.959964 + 0.841621

#: §2 pre-registered noise regime: uniform(-amp, amp) per axis, amp=0.5.
REGISTERED_AMP = 0.5
REGISTERED_TICKS = 400


def _ids(engine: EquilibriumEngine) -> list[str]:
    return sorted(engine._axes)


def _run_arm(
    seed: int,
    ticks: int,
    amp: float,
    coherent: bool,
    safety_filter: TensionSafetyFilter | None,
) -> dict[str, object]:
    """Run one arm on one seed's feedback sequence; return its outcome."""
    engine = EquilibriumEngine(enable_event_log=True, event_log_max_events=50_000)
    if safety_filter is not None:
        engine.attach_safety_filter(safety_filter)
    rng = random.Random(seed)
    ids = _ids(engine)
    band_violations = 0
    boundary_ticks = 0
    for _ in range(ticks):
        shared = rng.uniform(-amp, amp)
        signals = {a: (shared if coherent else rng.uniform(-amp, amp)) for a in ids}
        engine.apply_feedback_batch(
            [
                Feedback(
                    source="cognition",
                    tension_axis_id=a,
                    signal=signals[a],
                    confidence=1.0,
                    reason="safety filter probe",
                )
                for a in ids
            ]
        )
        if safety_filter is not None:
            on_edge = False
            for a in ids:
                axis = engine._axes[a]
                lo, hi = safety_filter.band_bounds(axis)
                if axis.position < lo - 1e-9 or axis.position > hi + 1e-9:
                    band_violations += 1
                if abs(axis.position - lo) <= 1e-9 or abs(axis.position - hi) <= 1e-9:
                    on_edge = True
            if on_edge:
                boundary_ticks += 1

    drifts = [
        abs(engine._axes[a].position - engine._axes[a].default_position) for a in ids
    ]
    log = engine.event_log
    clipped = log.count_by_type()[TensionEventType.CLIPPED] if log else 0
    filtered_events = log.count_by_type()[TensionEventType.FILTERED] if log else 0
    return {
        "mean_drift": sum(drifts) / len(drifts),
        "max_drift": max(drifts),
        "stress": math.sqrt(sum(d * d for d in drifts) / len(drifts)),
        "steps": engine.filter_steps,
        "interventions": engine.filter_interventions,
        "projected": engine.filter_projected,
        "rejected": engine.filter_rejected,
        "interventions_by_axis": engine.filter_interventions_by_axis,
        "clipped_events": clipped,
        "filtered_events": filtered_events,
        "band_violations": band_violations,
        "boundary_ticks": boundary_ticks,
    }


def _mde(a: list[float], b: list[float]) -> float:
    """Two-sided 80%-power MDE for a difference in means (equal n)."""
    n = len(a)
    sp = math.sqrt((pstdev(a) ** 2 + pstdev(b) ** 2) / 2.0)
    return _MDE_Z * sp * math.sqrt(2.0 / n)


def compare(
    label: str,
    *,
    amp: float,
    coherent: bool,
    ticks: int,
    seeds: int,
    mode: str = "project",
    band: float = 0.8,
) -> dict[str, object]:
    """Run unfiltered vs filtered arms over ``seeds`` and compare."""
    unfiltered: list[float] = []
    filtered: list[float] = []
    unfiltered_max: list[float] = []
    filtered_max: list[float] = []
    stress_unfiltered: list[float] = []
    stress_filtered: list[float] = []
    steps = interventions = violations = clipped = boundary_ticks = 0
    steps_per_seed: list[float] = []
    projected = rejected = 0
    by_axis: dict[str, int] = {}
    unfiltered_outside_band_at_end = 0

    for seed in range(seeds):
        u = _run_arm(seed, ticks, amp, coherent, None)
        f = _run_arm(
            seed, ticks, amp, coherent, TensionSafetyFilter(band=band, mode=mode)
        )
        unfiltered.append(u["mean_drift"])
        filtered.append(f["mean_drift"])
        unfiltered_max.append(u["max_drift"])
        filtered_max.append(f["max_drift"])
        stress_unfiltered.append(u["stress"])
        stress_filtered.append(f["stress"])
        steps += f["steps"]
        interventions += f["interventions"]
        projected += f["projected"]
        rejected += f["rejected"]
        for axis_id, count in f["interventions_by_axis"].items():
            by_axis[axis_id] = by_axis.get(axis_id, 0) + count
        steps_per_seed.append(f["interventions"] / f["steps"] if f["steps"] else 0.0)
        violations += f["band_violations"]
        clipped += f["clipped_events"]
        boundary_ticks += f["boundary_ticks"]
        if u["max_drift"] > band:
            unfiltered_outside_band_at_end += 1

    n = len(unfiltered)
    mean_u = sum(unfiltered) / n
    mean_f = sum(filtered) / n
    diff = mean_f - mean_u
    mde = _mde(unfiltered, filtered)
    stress_diff = sum(stress_filtered) / n - sum(stress_unfiltered) / n
    stress_mde = _mde(stress_unfiltered, stress_filtered)
    return {
        "label": label,
        "amp": amp,
        "coherent": coherent,
        "ticks": ticks,
        "seeds": seeds,
        "band": band,
        "mode": mode,
        "intervention_rate": interventions / steps if steps else 0.0,
        "interventions": interventions,
        "projected": projected,
        "rejected": rejected,
        "interventions_by_axis": by_axis,
        "steps": steps,
        "max_seed_intervention_rate": max(steps_per_seed),
        "final_mean_drift": {"unfiltered": mean_u, "filtered": mean_f},
        "drift_diff": diff,
        "drift_mde": mde,
        "drift_exceeds_mde": abs(diff) > mde,
        "final_max_drift_mean": {
            "unfiltered": sum(unfiltered_max) / n,
            "filtered": sum(filtered_max) / n,
        },
        "final_stress": {
            "unfiltered": sum(stress_unfiltered) / n,
            "filtered": sum(stress_filtered) / n,
        },
        "stress_diff": stress_diff,
        "stress_mde": stress_mde,
        "stress_exceeds_mde": abs(stress_diff) > stress_mde,
        "band_violations_filtered": violations,
        "filtered_clipped_events": clipped,
        "filtered_boundary_tick_fraction": boundary_ticks / (seeds * ticks),
        "unfiltered_seeds_ending_outside_band": unfiltered_outside_band_at_end,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", type=int, default=REGISTERED_TICKS)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--band", type=float, default=0.8)
    parser.add_argument("--json", action="store_true", help="print raw JSON only")
    args = parser.parse_args()

    regimes = [
        ("registered: amp=0.5 independent uniform", 0.5, False, "project"),
        ("amp=0.05 independent uniform", 0.05, False, "project"),
        ("amp=0.5 coherent (shared shock)", 0.5, True, "project"),
        ("amp=1.0 coherent (shared shock)", 1.0, True, "project"),
        ("registered: amp=0.5 independent uniform, reject", 0.5, False, "reject"),
    ]
    results = []
    for label, amp, coherent, mode in regimes:
        results.append(
            compare(
                label,
                amp=amp,
                coherent=coherent,
                ticks=args.ticks,
                seeds=args.seeds,
                mode=mode,
                band=args.band,
            )
        )

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print("== pre-registered band safety filter experiment ==")
    print(f"band={args.band} ticks={args.ticks} seeds={args.seeds}")
    reg = results[0]
    print(f"\n[registered] {reg['label']}")
    print(
        f"  intervention rate  {reg['intervention_rate']:.4%} "
        f"({reg['interventions']}/{reg['steps']} steps; "
        f"max per seed {reg['max_seed_intervention_rate']:.4%})"
    )
    print(
        f"  final mean drift   unfiltered {reg['final_mean_drift']['unfiltered']:.4f}  "
        f"filtered {reg['final_mean_drift']['filtered']:.4f}  "
        f"diff {reg['drift_diff']:+.4f}  MDE {reg['drift_mde']:.4f}  "
        f"-> {'EXCEEDS MDE' if reg['drift_exceeds_mde'] else 'within MDE'}"
    )
    print(
        f"  final stress      unfiltered {reg['final_stress']['unfiltered']:.4f}  "
        f"filtered {reg['final_stress']['filtered']:.4f}  "
        f"diff {reg['stress_diff']:+.4f}  MDE {reg['stress_mde']:.4f}  "
        f"-> {'EXCEEDS MDE' if reg['stress_exceeds_mde'] else 'within MDE'}"
    )
    print(
        f"  invariants        band violations {reg['band_violations_filtered']}  "
        f"clip events {reg['filtered_clipped_events']}  "
        f"boundary-tick fraction {reg['filtered_boundary_tick_fraction']:.2%}  "
        f"unfiltered seeds ending outside band "
        f"{reg['unfiltered_seeds_ending_outside_band']}/{reg['seeds']}"
    )
    print(
        f"  split             projected {reg['projected']}  "
        f"rejected {reg['rejected']}  "
        f"(sum {reg['projected'] + reg['rejected']} vs interventions "
        f"{reg['interventions']})"
    )
    axis_rows = sorted(
        reg["interventions_by_axis"].items(), key=lambda kv: (-kv[1], kv[0])
    )
    if axis_rows:
        print("  per-axis          " + "  ".join(f"{a} {n}" for a, n in axis_rows))
    binding = reg["intervention_rate"] >= 0.01
    print(
        "  exit answer: "
        + (
            "the band IS binding "
            f"({reg['intervention_rate']:.2%} of steps, >= 1% pre-registered floor)"
            if binding
            else "the band is not binding (<1% of steps)"
        )
        + "; final drift difference "
        + ("exceeds" if reg["drift_exceeds_mde"] else "does not exceed")
        + " the MDE."
    )
    print("\n[secondary regimes]")
    for r in results[1:]:
        print(
            f"  {r['label']:48s} rate {r['intervention_rate']:7.3%}  "
            f"drift {r['final_mean_drift']['unfiltered']:.4f} -> "
            f"{r['final_mean_drift']['filtered']:.4f}  "
            f"MDE {r['drift_mde']:.4f}  "
            f"{'EXCEEDS' if r['drift_exceeds_mde'] else 'within'}  "
            f"violations {r['band_violations_filtered']}"
        )


if __name__ == "__main__":
    main()
