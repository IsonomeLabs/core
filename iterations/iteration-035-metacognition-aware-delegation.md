# Iteration 035: Metacognition-Aware Delegation (structural channel)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-019 (calibration-gated delegation), iteration-020 (delegation outcome tracking), iteration-034 (five-dimensional metacognitive probe)
**Closes**: DEP-003 progress (belief-state / calibration-deficit inputs for DelegationGate)

## Summary

`DelegationGate` now reads a second, *structural* channel of evidence. When a
`MetacognitiveProfile` (iter-034) is attached and any of `epistemic_vigilance`,
`knowledge_boundary` or `chain_validation` scores below threshold, the gate
escalates: a gate that ECE alone would have left open becomes
`DelegationMode.METACOGNITIVELY_BLIND` and delegates actions at
`MODERATE` risk and above. `IsonomeAgent.tick()` refreshes the profile from
the Cognition pillar's probe each cycle, closing Cognition → Praxis.

Also fixed a latent crash: `DelegationGate.check()` read `calibrator.bias`
as an attribute, but the real `ConfidenceCalibrator` only exposes
`compute_bias()`. With any real calibrator, the first check after 10
predictions raised `AttributeError`.

## Problem

ECE is a single scalar computed from the confidence stream. Three distinct
failures are invisible to it:

1. **Confidence carries no information** (meta-AUC = 0.5): a system that says
   "0.9" for everything and is right 90% of the time has ECE ≈ 0 and looks
   perfectly calibrated — yet its confidence cannot rank which answers are
   right, so ECE is measuring noise and any threshold tuned on it is
   meaningless.
2. **The agent cannot tell what it doesn't know** (knowledge boundary):
   its own risk assessment for an action is unreliable, so "risk = LOW" is
   not evidence.
3. **Chain self-checks disagree with outcomes** (chain validation): a
   "verified" reasoning chain is not actually verified.

Iteration-034 produced these scores and exposed them as advisory
`below_threshold()` output with no consumer. DEP-003 has been open since
2026-06-07 waiting for a calibration-deficit input to the delegation gate.

## Solution

### `isonome/praxis/delegation.py`

| Piece | Behaviour |
|---|---|
| `DelegationMode.METACOGNITIVELY_BLIND` | ECE-acceptable mode that still delegates |
| `STRUCTURAL_DIMENSIONS` | `epistemic_vigilance`, `knowledge_boundary`, `chain_validation` |
| `compute_calibration_mode()` | The iter-019 ECE-only mode, now explicit |
| `compute_mode()` | Effective mode: escalates to `METACOGNITIVELY_BLIND` when a structural dim is weak |
| `weak_metacognitive_dimensions()` | Weak structural dims, weakest first, `()` when none/unmeasured |
| `set_metacognitive_profile(profile)` | Attach/clear; duck-typed on `.available`, so praxis never imports cognition |
| `metacognitive_threshold` (50.0) | Score below which a dimension counts as weak |
| `metacognitive_risk_threshold` (2 = MODERATE) | Risk at which a blind agent delegates |
| `DelegationRecord.weak_dimensions` / `.escalated` | Audit trail per decision (defaults keep old construction valid) |
| `stats` | `calibration_mode`, `metacognitive_attached`, `weak_metacognitive_dimensions`, `metacognitive_escalations` |
| `to_dict` / `from_dict` | Thresholds, escalation count, per-record dims; legacy payloads load with defaults |

Escalation rules, in order:

1. `TRIVIAL` risk always executes — unchanged.
2. `UNCALIBRATED` (predictions < `min_predictions`) never escalates: absence of
   data is not a signal that the agent is blind.
3. `WELL_CALIBRATED` / `MODERATE` + any weak structural dim →
   `METACOGNITIVELY_BLIND`, delegate at
   `risk ≥ metacognitive_risk_threshold`.
4. `OVERCONFIDENT` / `UNDERCONFIDENT` → mode name kept, risk threshold becomes
   `min(mode_threshold, metacognitive_risk_threshold)` when a dim is weak.
5. `calibration` (the ECE channel) and `calibration_range` (difficulty ranking)
   are deliberately **not** escalating dimensions.

### `isonome/praxis/orchestrator.py`

`set_delegation_gate(..., metacognitive_profile=...)` forwards the profile to
a supplied or newly constructed gate.

### `isonome/agent.py`

`_sync_metacognitive_profile()` — new step 6 in `tick()` — reads
`cognition.metacognition.profile()` and pushes it to
`praxis.orchestrator._delegation_gate`. No-op when either side is missing, so
existing agents are unaffected.

### `_calibrator_bias()` bug fix

Reads `.bias` if present, else calls `compute_bias()`, else 0.0. Used in both
`check()` (record field) and `stats`.

## Verification

- `tests/test_delegation_metacognition.py`: 41 tests — no-profile
  back-compat, per-dimension escalation, non-escalating dimensions (calibration,
  calibration_range), UNCALIBRATED immunity, threshold widening for
  over/underconfident, configurable thresholds, ordering, duck-typed profile,
  record/stats/serialization round-trip and legacy payload, orchestrator +
  pillar + agent-tick wiring, and two end-to-end tests with the real
  `MetacognitiveProbe` (constant 0.9 confidence at 90% accuracy ⇒ ECE < 0.05
  but vigilance ≈ 0 ⇒ DELEGATE, while an ECE-only gate EXECUTEs the same action).
- Full suite: **2261 passed, 4 skipped** (baseline 2220 + 41 new). The single
  remaining failure, `test_mjx_bridge_raises_without_jax`, is environmental
  (no `mujoco` in the sandbox).
- `ruff check` / `ruff format` clean on the new test file; `delegation.py`
  introduces no new ruff findings.

## Open Questions

1. Thresholds (50/100, delegate at MODERATE) are heuristic — they have not been
   calibrated against outcome data the way ECE thresholds were.
2. The gate still treats delegation as binary; a "deliberate further" middle
   option (the probe's other advisory remedy) is not modelled.
3. `_sync_metacognitive_profile` recomputes the profile every tick (O(n) over a
   200-trial window); if tick rate grows, cache it behind the probe's
   revision count.
