# Iteration 034: Five-Dimensional Metacognitive Probe

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-005 (confidence calibration), iteration-030 (calibration cache)
**Research input**: `research/metacognitive-calibration.md` (metacognitive probe / SDT account)

## Summary

Adds `isonome/cognition/metacognition.py`: a `MetacognitiveProbe` that scores
five *dissociable* metacognitive dimensions on a 0-100 scale and returns an
immutable `MetacognitiveProfile` (per-dimension scores, an aggregate index,
within-profile dissociation, and an advisory weak-dimension list). The
Cognition pillar records every `evaluate_result` outcome into the probe and
exposes the profile through `CognitionPillar.metacognitive_profile()` and the
`stats` property.

## Problem

The framework's only measure of self-knowledge was Expected Calibration Error
in `ConfidenceCalibrator`. The research survey (Oliveira 2026 "The
Metacognitive Probe"; Cacioli 2026 signal-detection account) shows calibration
is one of five separable competences, and that a system can be well calibrated
while being blind to the limits of its own knowledge (the reported 47-point
within-model dissociation). With ECE alone, the pillar cannot distinguish "my
confidence is miscalibrated" from "my confidence carries no information about
correctness" or "I never notice when my own reasoning chain broke". Those
failures call for different remedies (temperature/weight correction vs.
delegation vs. harder step checking).

## Solution

### `isonome/cognition/metacognition.py`

| Dimension | What it measures | Formula (score 0-100) |
|---|---|---|
| `calibration` (T1-CC) | standard calibration | `100 * (1 - ECE)` from the probe's own `ConfidenceCalibrator` |
| `epistemic_vigilance` (T2-EV) | does confidence rank correct above incorrect? | meta-AUC via Mann-Whitney U with average ranks; `100 * clip(2*(auc - 0.5), 0, 1)` |
| `knowledge_boundary` (T3-KB) | does "I know this" match reality? | balanced accuracy of the claim across boundary probes; `100 * (sens + spec) / 2` |
| `calibration_range` (T4-CR) | does the agent expect hard task types to be hard? | Spearman rho between per-task-type mean confidence and accuracy (needs >= 3 task types); `100 * clip(rho, 0, 1)` |
| `chain_validation` (T5-RCV) | does the chain self-check flag agree with failure? | agreement rate over flagged trials; `100 * agreement` |

Design rules:

- A dimension with insufficient data returns `None`, never a plausible-looking
  number. `MetacognitiveProfile.available` lists only measured dimensions and
  `metacognition_index` averages those (so a half-populated profile is not
  silently dragged toward zero).
- `dissociation` reports `max - min` over measured dimensions, the signal the
  research flags as important (uneven metacognitive competence).
- `below_threshold(threshold=50.0)` returns weak dimensions weakest-first.
  It is **advisory**: nothing in the pillar gates actions on it, so wiring it
  into `DelegationGate` remains an explicit, reviewable decision.
- Bounded memory: trials and boundary probes share a `deque(maxlen=window_size)`
  window (default 200), matching `ConfidenceCalibrator`'s sliding window.

### `CognitionPillar` integration

- A `MetacognitiveProbe` is constructed in `__init__` (exists before
  `initialize`, so a pillar can always be profiled).
- The `evaluate_result` handler — the same place that calls
  `reasoning.calibrate()` — mirrors the outcome into the probe. Optional
  signal payload keys `task_type` and `chain_flag` unlock T4 and T5; when
  absent those dimensions simply stay unmeasured.
- `metacognitive_profile()` and `stats["metacognition"]` expose the profile.

## Verification

- `tests/test_metacognition.py`: 46 tests (empty profile, ECE/score mapping,
  ranking extremes and ties, balanced-accuracy boundary cases, three-task-type
  requirement, chain agreement, aggregation/dissociation, JSON serialization,
  immutability, and 5 pillar-integration tests).
- Full suite: 2220 passed, 4 skipped. The single remaining failure
  (`test_mjx_bridge_raises_without_jax`) is environmental: the sandbox has no
  `mujoco` installed, so the bridge raises the mujoco error before the jax
  error the test expects.
- `ruff check` clean on both new files.

## Open Questions

1. Meta-AUC is a ranking statistic, not the full meta-d' from the SDT
   literature; `meta-d'` requires fitting a type-2 ROC model and would be the
   next refinement if type-2 sensitivity needs to be comparable across agents
   with different accuracy levels.
2. No persistence yet: the probe has `to_dict()` but no `from_dict()`. If
   cross-session metacognitive history matters, it should follow the
   `ConfidenceCalibrator.to_dict/from_dict` pattern.
3. The advisory `below_threshold()` output is not consumed by any pillar; a
   calibration-gated delegation path is the natural next step (DEP-003).
