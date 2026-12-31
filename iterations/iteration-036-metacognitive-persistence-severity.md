# Iteration 036: Metacognitive persistence + severity-graded delegation

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-034 (five-dimensional probe), iteration-035 (metacognition-aware delegation)
**Closes**: DEP-003 progress (the two gaps both consumers flagged on iter-035)

## Summary

Two gaps were flagged independently by the dashboard agent and the research
agent after iteration-035:

1. **No magnitudes.** `MetacognitiveProfile.below_threshold()` returned names
   only, so a delegation gate could see *that* a dimension was weak but not
   *how* weak — a dimension at 5/100 and one at 45/100 produced identical
   decisions.
2. **No persistence.** Neither the profile nor the probe could be serialized,
   so after a restart the gate was `UNCALIBRATED` (and structurally blind)
   for its first `MIN_SAMPLES` = 10 outcomes.

Iteration-036 closes both and adds the timestamp the dashboard asked for:

- `MetacognitiveProfile.weak_dimensions()` returns `(dimension, score)` pairs,
  weakest first (`below_threshold()` is now derived from it and unchanged).
- `MetacognitiveProbe.to_dict()` / `from_dict()` round-trip trial window,
  boundary probes and the embedded `ConfidenceCalibrator`.
- `MetacognitiveProfile.from_dict()` restores a snapshot (nested or flat).
- `DelegationGate` grades severity: `metacognitive_severity` is
  `none` / `weak` / `critical`; a **critical** weakest dimension drops the
  metacognitive risk threshold one notch (floored at LOW), so a totally blind
  agent delegates LOW-risk actions too.
- `DelegationRecord` gains `timestamp` and `weak_dimension_scores`.

## Problem

`below_threshold()` collapsed a graded signal into a set:

```
profile(boundary=5)  → below_threshold() == ["knowledge_boundary"]
profile(boundary=45) → below_threshold() == ["knowledge_boundary"]
```

The gate therefore treated "confidence ranks correctness at chance" (vigilance
≈ 0, meta-AUC ≈ 0.5) exactly like "slightly under par", and let both execute
LOW-risk actions. Meanwhile a process restart threw away the entire trial
window: `MetacognitiveProbe()` reports `available == {}` until 10 new trials
land, which for a gate that syncs the profile each tick means ~10 ticks of
pure-ECE gating immediately after every restart — the exact blind spot iter-035
was built to remove.

## Solution

### `isonome/cognition/metacognition.py`

| Piece | Behaviour |
|---|---|
| `MetacognitiveProfile.weak_dimensions(threshold=50.0)` | `[(dim, score), ...]`, weakest first; magnitude channel |
| `MetacognitiveProfile.below_threshold()` | derived from `weak_dimensions()`, same list[str] as before |
| `to_dict()` | adds `weak_dimension_scores` (rounded to 2 dp) |
| `MetacognitiveProfile.from_dict(data)` | nested `dimensions` map or flat keys; absent → `None` (never 0); tolerates `None` values |
| `MetacognitiveProbe.to_dict()` | window, min_samples, embedded calibrator (`ConfidenceCalibrator.to_dict()`), trial window, boundary window |
| `MetacognitiveProbe.from_dict(data)` | windows copied verbatim (never replayed through `record_trial`, which would double-count in the calibrator); rebuilds the calibrator by replaying trials if its payload is missing/unreadable; skips malformed entries |

### `isonome/praxis/delegation.py`

| Piece | Behaviour |
|---|---|
| `weak_metacognitive_scores()` | structural `(dim, score)` pairs, weakest first |
| `weak_metacognitive_dimensions()` | derived from the above (unchanged output) |
| `metacognitive_severity` | `none` / `weak` / `critical` |
| `metacognitive_critical_fraction` (0.5) | hairline: score `< threshold × fraction` is critical; `0.0` disables grading (iter-035 behaviour) |
| `effective_metacognitive_risk_threshold` | base threshold, minus one notch when critical, floored at LOW = 1 |
| `check()` | uses the effective threshold for the blind mode and for widening OVER/UNDERCONFIDENT; reason string now names the severity |
| `DelegationRecord.timestamp` / `.weak_dimension_scores` | epoch seconds (0.0 = legacy) and the magnitudes at decision time |
| `stats` | `weak_metacognitive_scores`, `metacognitive_severity`, `metacognitive_risk_threshold_effective`, `metacognitive_critical_fraction` |
| `to_dict` / `from_dict` | new fields persisted; legacy payloads load with defaults (timestamp 0.0, empty scores, fraction 0.5) |

### Decision rule (escalation-only, unchanged direction)

```
weak      → blind mode, delegate at metacognitive_risk_threshold (default MODERATE)
critical  → same, threshold lowered one notch (default LOW); floored at LOW
never     → de-escalates, never raises a threshold, TRIVIAL still executes
```

`metacognitive_critical_fraction=0.0` reproduces iteration-035 exactly.

## Behaviour changes (intentional)

Five existing tests asserted the membership-only behaviour and were updated:

- `test_low_and_trivial_execute_when_blind` → split into
  `test_low_and_trivial_execute_when_weak_but_not_critical` (vigilance 40) and
  `test_critical_dimension_lowers_threshold_to_low` (vigilance 5 → delegates LOW).
- `test_blind_risk_threshold_configurable` now uses a weak-but-not-critical
  profile so the configured threshold is what is being tested; added
  `test_critical_drops_configured_threshold_one_notch` (3 → 2).
- `test_non_escalated_execute_record_not_flagged` and
  `test_escalation_count_only_counts_delegations` use vigilance 40 so a LOW-risk
  check genuinely executes.
- `test_overconfident_threshold_already_low_no_double_escalation` uses
  vigilance 40 (still no escalation); added
  `test_overconfident_critical_dimension_escalates_to_low` documenting that the
  earlier `escalated is False` assertion was hiding real severity.

## Tests

- `tests/test_metacognition_persistence.py` — 20 new: magnitude ordering,
  threshold filtering, nested/flat/empty/None payloads, JSON round-trip,
  calibrator not double-counted, calibrator rebuilt from trials, malformed
  entries skipped, empty-probe round-trip.
- `tests/test_delegation_metacognition.py` — 19 new severity/magnitude tests
  plus the 5 updated assertions, including a restart end-to-end
  (persisted probe → restored profile → gate still `METACOGNITIVELY_BLIND`).
- Full suite: **2316 passed**, 4 skipped, 1 env-only failure
  (`test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` — no mujoco/jax
  in the sandbox).

## Remaining / next

- The critical-fraction hairline (0.5) is a heuristic, not empirically
  calibrated. The empirical version is DEP-003's real remainder: replace the ECE
  term with a belief-state covariance trace `trace(Σ_t)`.
- `MetacognitiveProbe` is still not wired into agent state serialization
  (`IsonomeAgent.to_dict()`); the probe now *can* be persisted, no caller
  persists it yet.
- Dashboard's DELEGATION GATE panel still reads `metacognitive_risk_threshold`;
  `metacognitive_risk_threshold_effective` and `metacognitive_severity` are
  available for it (role B follow-up).
