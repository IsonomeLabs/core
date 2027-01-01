"""Probe: does any adaptive component report what it has given up?

Research direction 8 (liveness monitors for adaptive components).  Every
adaptive component in isonome trades *action* for a *safety statistic*: the
damping controller stiffens an axis when it oscillates, the attention
threshold lowers when GC is ineffective, the delegation gate widens its
delegation set when the agent looks metagnitively blind, the rehearsal
scheduler shortens or lengthens the next rehearsal, the feedback cooldown
dampens a source that repeats.  The question this probe measures is not "is
it safe" (direction 6) but "is it still acting".

Read-only.  Six cells:

  A damping    — what fraction of its feedback gain an axis gives up under a
                 coherent oscillation burst, whether the *cause* the
                 controller uses is still binding at that moment, how long
                 the spend outlives the burst, and what i.i.d. noise costs.
  B attention  — the adapted enforcement threshold after one bad and one good
                 GC, the one-observation swing, and which way the (unwired)
                 decay path points in silence.
  C delegation — the mode a weak metacognitive dimension produces, the
                 decision it forces, the number of trials until the weak
                 dimension clears, and which knob the accuracy feedback moves
                 (after DEP-030: the risk cutoff, not the ECE boundary).
  D rehearsal  — where the interval clamp binds across (significance,
                 rehearsal count), and how far the effective half-life
                 outruns the 24 h ceiling.
  E cooldown   — a source at the normal 1-per-tick cadence: the multiplier
                 trajectory, hits to the 0.01 floor, ticks of silence needed
                 to reset, and the mean authority over 50 ticks.
  F inventory  — which of the five components expose any liveness quantity
                 (authority, age-since-cause, deadline) on their public
                 surface, and how many are on in a default IsonomeAgent.

Usage:
    python examples/liveness_probe.py --json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace

from isonome.cognition.attention import (
    AdaptiveThresholdController,
    GarbageCollectionReport,
)
from isonome.cognition.metacognition import MetacognitiveProbe
from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.equilibrium import EquilibriumEngine, Feedback
from isonome.equilibrium.cooldown import FeedbackCooldownManager
from isonome.mneme.hierarchical import MemoryEntry, RehearsalScheduler
from isonome.praxis.delegation import DelegationGate
from isonome.types import Pillar

#: Public names that would carry a liveness quantity if a component had one.
_LIVENESS_VOCAB = (
    "authority",
    "liveness",
    "pinned",
    "deadline",
    "since",
    "age",
    "overhang",
    "throttle",
    "recover",
)


# ── helpers ──────────────────────────────────────────────────────


def _fb(axis_id: str, signal: float) -> Feedback:
    return Feedback(
        source=Pillar.COGNITION,
        tension_axis_id=axis_id,
        signal=signal,
        confidence=1.0,
        reason="liveness probe",
    )


def _gc_report(tokens_freed: int) -> GarbageCollectionReport:
    return GarbageCollectionReport(
        gc_cycle=1,
        chunks_before=10,
        chunks_after=8,
        kept_count=8,
        compressed_count=0,
        pruned_count=2,
        tokens_freed=tokens_freed,
        budget_utilization_before=0.9,
        budget_utilization_after=0.9,
        keep_threshold=0.65,
        prune_threshold=0.25,
        tension_profile={},
        alpha=0.5,
        beta=0.5,
        gamma=0.0,
        delta=0.0,
    )


# ── cell A: damping ──────────────────────────────────────────────


def damping_cell(burst_ticks: int = 200, quiet_cap: int = 400, seed: int = 0) -> dict:
    engine = EquilibriumEngine(enable_adaptive_damping=True)
    base = {a.id: a.damping for a in EquilibriumEngine.DEFAULT_AXES}
    ids = sorted(base)

    def authority() -> dict[str, float]:
        """Gain left, relative to the configured gain g0 = 1 - d_base."""
        return {
            a: (1.0 - engine.adaptive_damping.effective_damping(a)) / (1.0 - base[a])
            for a in ids
        }

    def severity() -> dict[str, float]:
        return {
            a: engine.adaptive_damping.get_oscillation_severity(a) for a in ids
        }

    last_trigger = -1
    for t in range(burst_ticks):
        sign = 1.0 if (t // 5) % 2 == 0 else -1.0
        engine.apply_feedback_batch([_fb(a, sign) for a in ids])
        if max(severity().values()) > 1.0:
            last_trigger = t

    au = authority()
    sev = severity()
    worst = min(au, key=au.get)
    peak = {
        "worst_axis": worst,
        "worst_authority": round(au[worst], 4),
        "worst_base_damping": base[worst],
        "worst_effective_damping": round(
            engine.adaptive_damping.effective_damping(worst), 4
        ),
        "axes_below_0_9": sum(1 for v in au.values() if v < 0.9),
        "max_severity_at_end": round(max(sev.values()), 4),
        "cause_binding_at_end": max(sev.values()) > 1.0,
        "last_trigger_tick": last_trigger,
    }

    recovered = None
    for t in range(1, quiet_cap + 1):
        engine.apply_feedback_batch([_fb(a, 0.01) for a in ids])
        if min(authority().values()) >= 0.999:
            recovered = t
            break
    overhang = None if recovered is None else recovered + (burst_ticks - 1 - last_trigger)

    # i.i.d. noise: what does the ordinary regime cost?
    rng = random.Random(seed)
    noisy = EquilibriumEngine(enable_adaptive_damping=True)
    floor = []
    for t in range(400):
        noisy.apply_feedback_batch(
            [_fb(a, rng.uniform(-0.5, 0.5)) for a in ids]
        )
        if t >= 100:
            floor.append(
                min(
                    (1.0 - noisy.adaptive_damping.effective_damping(a)) / (1.0 - base[a])
                    for a in ids
                )
            )

    return {
        "peak": peak,
        "quiet_ticks_to_full_authority": recovered,
        "ticks_from_last_trigger_to_full_authority": overhang,
        "iid_noise_min_authority_mean": round(sum(floor) / len(floor), 4),
        "iid_noise_min_authority": round(min(floor), 4),
    }


# ── cell B: attention threshold ──────────────────────────────────


def attention_cell(capacity: int = 1000) -> dict:
    base = 0.85

    ctrl = AdaptiveThresholdController(base_threshold=base)
    ctrl.observe_gc(_gc_report(0), capacity)
    after_bad = ctrl.threshold

    ctrl2 = AdaptiveThresholdController(base_threshold=base)
    good_tokens = int(capacity * base * 0.5)
    ctrl2.observe_gc(_gc_report(good_tokens), capacity)
    after_good = ctrl2.threshold

    # one observation at a time: alternating bad / good GCs
    ctrl3 = AdaptiveThresholdController(base_threshold=base)
    trace = []
    for i in range(6):
        ctrl3.observe_gc(
            _gc_report(0 if i % 2 == 0 else good_tokens), capacity
        )
        trace.append(round(ctrl3.threshold, 4))

    # the reachable top: a GC that frees the whole zone (effectiveness = 1.0)
    ctrl_top = AdaptiveThresholdController(base_threshold=base)
    ctrl_top.observe_gc(_gc_report(int(capacity * base)), capacity)

    # the decay path, in silence after one good GC
    ctrl4 = AdaptiveThresholdController(base_threshold=base)
    ctrl4.observe_gc(_gc_report(good_tokens), capacity)
    before_decay = ctrl4.threshold
    for _ in range(50):
        ctrl4.tick()
    after_decay = ctrl4.threshold

    return {
        "base_threshold": base,
        "after_one_ineffective_gc": round(after_bad, 4),
        "after_one_effective_gc": round(after_good, 4),
        "after_one_fully_effective_gc": round(ctrl_top.threshold, 4),
        "swing_per_observation": round(after_good - after_bad, 4),
        "alternating_trace": trace,
        "min_threshold": ctrl._min_threshold,
        "max_threshold": ctrl._max_threshold,
        "silence_before_tick": round(before_decay, 4),
        "silence_after_50_ticks_of_decay": round(after_decay, 4),
        "evidence_samples_required": 1,
    }


# ── cell C: delegation ───────────────────────────────────────────


class _Action:
    def __init__(self, i: int) -> None:
        self.id = f"action-{i}"
        self.description = "risk-2 action"


def delegation_cell(bad_trials: int = 200, good_trial_cap: int = 500) -> dict:
    cal = ConfidenceCalibrator()
    for _ in range(60):
        cal.record(0.9, True)

    probe = MetacognitiveProbe(window_size=200)
    rng = random.Random(1)
    for _ in range(bad_trials):
        probe.record_trial(rng.random(), rng.random() < 0.5)

    profile = probe.profile()
    gate = DelegationGate(calibrator=cal, metacognitive_profile=profile)
    blind_mode = gate.compute_mode().name
    calibration_mode = gate.compute_calibration_mode().name
    weak = gate.weak_metacognitive_dimensions()
    severity = gate.metacognitive_severity
    decision = gate.check(_Action(0), risk_value=2).name
    decision_low = gate.check(_Action(1), risk_value=1).name
    risk_threshold = gate.effective_metacognitive_risk_threshold

    recovery = None
    for t in range(1, good_trial_cap + 1):
        high = rng.random() < 0.5
        probe.record_trial(0.9 if high else 0.1, high)
        gate.set_metacognitive_profile(probe.profile())
        if not gate.weak_metacognitive_dimensions():
            recovery = t
            break

    # Decision-knob walk: perfect delegation accuracy, no calibrator feedback.
    # DEP-030 / iter-053: the walk moves overconfident_risk_threshold to its
    # ceiling (CRITICAL = 4.0); ece_threshold never moves.
    cal2 = ConfidenceCalibrator()
    for _ in range(60):
        cal2.record(0.9, True)
    gate2 = DelegationGate(calibrator=cal2)
    ece_start = gate2.ece_threshold
    risk_start = gate2.overconfident_risk_threshold
    steps_to_ceiling = None
    for i in range(1, 300):
        gate2.record_outcome(
            DelegationOutcomeFactory.success(i, gate2)
        )
        if (
            gate2.overconfident_risk_threshold >= 4.0 - 1e-9
            and steps_to_ceiling is None
        ):
            steps_to_ceiling = i
            break

    return {
        "calibration_mode": calibration_mode,
        "mode_with_weak_dimension": blind_mode,
        "weak_dimensions": list(weak),
        "severity": severity,
        "decision_on_risk_2": decision,
        "decision_on_risk_1": decision_low,
        "effective_risk_threshold": risk_threshold,
        "weak_dimension_evidence_window": 200,
        "trials_to_clear_weak_dimension": recovery,
        "ece_threshold_start": round(ece_start, 4),
        "ece_threshold_after_walk": round(gate2.ece_threshold, 4),
        "risk_threshold_start": round(risk_start, 4),
        "risk_threshold_after_walk": round(gate2.overconfident_risk_threshold, 4),
        "outcomes_to_risk_ceiling": steps_to_ceiling,
        "adapt_direction": delegation_adapt_direction(),
    }


class DelegationOutcomeFactory:
    """minimal DelegationOutcome builder (no calibrator feedback)."""

    @staticmethod
    def success(i: int, gate: DelegationGate):
        return DelegationOutcomeFactory.make(i, gate, actual_success=True)

    @staticmethod
    def failure(i: int, gate: DelegationGate):
        return DelegationOutcomeFactory.make(i, gate, actual_success=False)

    @staticmethod
    def make(i: int, gate: DelegationGate, *, actual_success: bool):
        from isonome.praxis.delegation import DelegationOutcome

        return DelegationOutcome(
            action_id=f"action-{i}",
            action_description="ok",
            action_risk=2,
            predicted_confidence=0.8,
            actual_success=actual_success,
            delegated_mode=gate.compute_mode(),
            ece_at_delegation=gate.ece_threshold,
            feedback_to_calibrator=False,
        )


def delegation_adapt_direction() -> dict:
    """Which way does ``_adapt_threshold`` move the gate?

    After DEP-030 (iter-053) the adapted knob is
    ``overconfident_risk_threshold`` — the decision knob, compared as
    ``risk_value >= threshold`` — and not ``ece_threshold`` (the MODERATE /
    OVERCONFIDENT regime boundary).  Three cells:

      (a) boundary: a calibrator whose ECE sits exactly on the threshold
          (0.15).  The old rule flipped MODERATE -> OVERCONFIDENT -> DELEGATE
          on 3 successful outcomes.  Now the mode should never move.
      (b) high accuracy: an OVERCONFIDENT gate (ece_threshold 0.10) after 3
          successes — a risk-2 action should stop being delegated (the risk
          cutoff rose), i.e. the direction the docstring claims.
      (c) low accuracy: the same gate after failed delegation — the cutoff
          falls, so eventually a LOW-risk action is delegated too.
    """
    cal = ConfidenceCalibrator()
    for _ in range(40):
        cal.record(0.9, True)
    for _ in range(10):
        cal.record(0.9, False)

    # (a) the regime boundary does not move
    gate = DelegationGate(calibrator=cal)
    before = {
        "ece": round(cal.compute_ece(), 4),
        "ece_threshold": round(gate.ece_threshold, 4),
        "risk_threshold": round(gate.overconfident_risk_threshold, 4),
        "mode": gate.compute_mode().name,
        "decision": gate.check(_Action(99), risk_value=2).name,
    }
    flip = None
    probed = 0
    for i in range(1, 50):
        gate.record_outcome(DelegationOutcomeFactory.success(i, gate))
        probed = i
        if gate.compute_mode().name != before["mode"] and flip is None:
            flip = i
            break
    after = {
        "ece_threshold": round(gate.ece_threshold, 4),
        "risk_threshold": round(gate.overconfident_risk_threshold, 4),
        "mode": gate.compute_mode().name,
        "decision": gate.check(_Action(100), risk_value=2).name,
    }

    # (b) high accuracy on an overconfident gate
    high = DelegationGate(calibrator=cal, ece_threshold=0.10)
    high_before = {
        "mode": high.compute_mode().name,
        "risk_threshold": round(high.overconfident_risk_threshold, 4),
        "decision_on_risk_2": high.check(_Action(1), risk_value=2).name,
        "decision_on_risk_3": high.check(_Action(2), risk_value=3).name,
    }
    high_flip = None
    for i in range(1, 20):
        high.record_outcome(DelegationOutcomeFactory.success(i, high))
        if (
            high.check(_Action(10 + i), risk_value=2).name == "EXECUTE"
            and high_flip is None
        ):
            high_flip = i
            break
    high_after = {
        "mode": high.compute_mode().name,
        "risk_threshold": round(high.overconfident_risk_threshold, 4),
        "decision_on_risk_2": high.check(_Action(3), risk_value=2).name,
        "decision_on_risk_3": high.check(_Action(4), risk_value=3).name,
    }

    # (c) low accuracy on an overconfident gate
    low = DelegationGate(calibrator=cal, ece_threshold=0.10)
    low_before = {
        "risk_threshold": round(low.overconfident_risk_threshold, 4),
        "decision_on_risk_1": low.check(_Action(5), risk_value=1).name,
    }
    low_flip = None
    for i in range(1, 60):
        low.record_outcome(DelegationOutcomeFactory.failure(i, low))
        if (
            low.check(_Action(20 + i), risk_value=1).name == "DELEGATE"
            and low_flip is None
        ):
            low_flip = i
            break
    low_after = {
        "risk_threshold": round(low.overconfident_risk_threshold, 4),
        "decision_on_risk_1": low.check(_Action(6), risk_value=1).name,
    }

    return {
        "before": before,
        "outcomes_to_flip": flip,
        "probed_outcomes": probed,
        "after": after,
        "adapt_rule_guard_outcomes": 3,
        "high_accuracy": {
            "before": high_before,
            "after": high_after,
            "outcomes_to_narrow": high_flip,
        },
        "low_accuracy": {
            "before": low_before,
            "after": low_after,
            "outcomes_to_delegate_low": low_flip,
        },
    }


# ── cell D: rehearsal scheduler ──────────────────────────────────


def rehearsal_cell() -> dict:
    scheduler = RehearsalScheduler()
    grid = []
    for sig in (0.0, 0.25, 0.5, 0.75, 1.0):
        for rc in (0, 3, 8, 12, 20):
            entry = replace(
                MemoryEntry(content="x", significance=sig), rehearsal_count=rc
            )
            interval = scheduler.compute_next_rehearsal_interval(entry)
            grid.append(
                {
                    "significance": sig,
                    "rehearsal_count": rc,
                    "interval": round(interval, 1),
                    "clamped": interval >= scheduler.MAX_INTERVAL,
                }
            )

    at_max = sum(1 for g in grid if g["clamped"])
    at_min = sum(1 for g in grid if g["interval"] <= scheduler.MIN_INTERVAL)
    first_clamp = {}
    for sig in (0.0, 0.5, 1.0):
        for rc in range(0, 21):
            entry = replace(
                MemoryEntry(content="x", significance=sig), rehearsal_count=rc
            )
            if scheduler.compute_next_rehearsal_interval(entry) >= scheduler.MAX_INTERVAL:
                first_clamp[str(sig)] = rc
                break

    hl20 = replace(MemoryEntry(content="x", significance=0.5), rehearsal_count=20)
    return {
        "min_interval": scheduler.MIN_INTERVAL,
        "max_interval": scheduler.MAX_INTERVAL,
        "grid_points": len(grid),
        "grid_clamped_at_max": at_max,
        "grid_clamped_at_min": at_min,
        "first_rehearsal_count_at_ceiling": first_clamp,
        "effective_half_life_at_rc20": round(hl20._effective_half_life(), 1),
        "half_life_over_ceiling_at_rc20": round(
            hl20._effective_half_life() / scheduler.MAX_INTERVAL, 1
        ),
    }


# ── cell E: cooldown ─────────────────────────────────────────────


def cooldown_cell(hits: int = 50) -> dict:
    mgr = FeedbackCooldownManager(cooldown_window=5, decay_factor=0.5)
    mults = [
        mgr.check_and_apply("explore_exploit", Pillar.COGNITION, tick=i)
        for i in range(hits)
    ]
    floor_hit = next(i for i, m in enumerate(mults) if m <= 0.0100001)
    after_floor = sum(1 for m in mults if m <= 0.0100001)
    # silence exit: 6 ticks with no feedback (window = 5)
    reset = mgr.check_and_apply(
        "explore_exploit", Pillar.COGNITION, tick=(hits - 1) + 6
    )
    return {
        "cooldown_window": mgr.cooldown_window,
        "decay_factor": mgr.decay_factor,
        "first_ten_multipliers": [round(m, 4) for m in mults[:10]],
        "floor_hit_index": floor_hit,
        "hits_at_floor": after_floor,
        "mean_authority_over_run": round(sum(mults) / len(mults), 4),
        "mean_authority_after_floor": round(
            sum(mults[floor_hit:]) / len(mults[floor_hit:]), 4
        ),
        "multiplier_after_6_silent_ticks": reset,
        "silent_ticks_needed_to_reset": mgr.cooldown_window + 1,
    }


# ── cell F: inventory ────────────────────────────────────────────


def inventory_cell() -> dict:
    engine = EquilibriumEngine(enable_adaptive_damping=True)
    components = {
        "AdaptiveDampingController": engine.adaptive_damping,
        "AdaptiveThresholdController": AdaptiveThresholdController(),
        "DelegationGate": DelegationGate(calibrator=None),
        "RehearsalScheduler": RehearsalScheduler(),
        "FeedbackCooldownManager": FeedbackCooldownManager(),
    }
    surface = {}
    for name, obj in components.items():
        public = [a for a in dir(obj) if not a.startswith("_")]
        hits = sorted(
            {
                a
                for a in public
                if any(v in a.lower().split("_") for v in _LIVENESS_VOCAB)
            }
        )
        surface[name] = {
            "liveness_names": hits,
            "has_reset": hasattr(obj, "reset") or hasattr(obj, "reset_threshold"),
        }

    default = EquilibriumEngine()
    enabled = {
        "adaptive_damping": getattr(default, "_adaptive_damping", None) is not None,
        "feedback_cooldown": getattr(default, "_feedback_cooldown", None) is not None,
        "safety_filter": getattr(default, "_safety_filter", None) is not None,
    }
    return {
        "components": surface,
        "any_liveness_name": any(s["liveness_names"] for s in surface.values()),
        "default_engine_enabled": enabled,
    }


# ── report ───────────────────────────────────────────────────────


def run() -> dict:
    return {
        "A_damping": damping_cell(),
        "B_attention": attention_cell(),
        "C_delegation": delegation_cell(),
        "D_rehearsal": rehearsal_cell(),
        "E_cooldown": cooldown_cell(),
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

    print("A damping")
    for k, v in result["A_damping"]["peak"].items():
        print(f"  {k}: {v}")
    for k in (
        "quiet_ticks_to_full_authority",
        "ticks_from_last_trigger_to_full_authority",
        "iid_noise_min_authority_mean",
        "iid_noise_min_authority",
    ):
        print(f"  {k}: {result['A_damping'][k]}")
    print("B attention")
    for k, v in result["B_attention"].items():
        print(f"  {k}: {v}")
    print("C delegation")
    for k, v in result["C_delegation"].items():
        print(f"  {k}: {v}")
    print("D rehearsal")
    for k, v in result["D_rehearsal"].items():
        print(f"  {k}: {v}")
    print("E cooldown")
    for k, v in result["E_cooldown"].items():
        print(f"  {k}: {v}")
    print("F inventory")
    for k, v in result["F_inventory"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
