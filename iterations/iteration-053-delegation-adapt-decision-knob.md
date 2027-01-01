# Iteration 053: the delegation gate's adapt rule moves the decision knob, not the regime boundary (DEP-030)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research direction 8 (`research/liveness-monitors-adaptive-components.md` §4.3, §5.5 Q3), DEP-030 (registered from that research), iteration-019 (`DelegationGate`), iteration-020 (outcome tracking)
**Advances**: DEP-030 — `DelegationGate._adapt_threshold` now adapts `overconfident_risk_threshold` (the decision knob) instead of `ece_threshold` (the MODERATE / OVERCONFIDENT regime boundary). The 3-outcome flip MODERATE → OVERCONFIDENT → DELEGATE is gone; high accuracy now delegates *fewer* actions, as the docstring claims.

## Summary

`DelegationGate._adapt_threshold` read the last `outcome_window` delegated
outcomes and, when delegation accuracy was above 0.8, **lowered**
`ece_threshold` by α = 0.02 "to delegate fewer actions". `ece_threshold` is
the MODERATE / OVERCONFIDENT boundary: an agent at ECE 0.15 exactly sits in
MODERATE (executes everything) and one at 0.147 sits in OVERCONFIDENT
(delegates MODERATE+ risk). Measured (probe cell C, before): a calibrator with
ECE 0.15, mode MODERATE, decision EXECUTE on a MODERATE-risk action; after
**3** successful delegated outcomes `ece_threshold` 0.147, mode OVERCONFIDENT,
decision **DELEGATE** — and a success stream walked the boundary to its 0.05
floor in 57 outcomes. A rule that pays out a wider delegation budget for
acting well is the sign its own docstring denies.

The knob that actually controls how much the gate delegates on the
OVERCONFIDENT side is `overconfident_risk_threshold` (default 2, MODERATE):
`check()` delegates when `risk_value >= threshold`, so *raising* it delegates
fewer actions and *lowering* it delegates more. The fix retargets the same
multiplicative rule (same α, same 50-outcome window, same `< 3` guard) at that
knob and flips the direction of the number so that "tighten" still means
"fewer delegations":

- accuracy > 0.8 → `threshold *= (1 + α)` → fewer delegations
- accuracy < 0.5 → `threshold *= (1 − α)` → more delegations
- 0.5 ≤ accuracy ≤ 0.8 → no change

`ece_threshold` is never written by the accuracy channel again; only the
calibrator's own ECE moves a gate between regimes.

**Exit question answered: yes.** With the rule acting on
`overconfident_risk_threshold`, the 3-success stream leaves a borderline gate in
MODERATE/EXECUTE with `ece_threshold` 0.15 (probe: `outcomes_to_flip None`,
probed 49 successful outcomes, the risk cutoff walks 2.0 → 4.0 and stops at the
CRITICAL ceiling). And the direction matches the docstring: on an
OVERCONFIDENT gate 3 successes raise the cutoff to 2.04, turning a MODERATE-risk
action from DELEGATE to EXECUTE while HIGH still delegates; conversely failed
delegation drops the cutoff to the LOW floor (1.0) at outcome 37, where a
LOW-risk action starts being delegated.

## What was built

`isonome/praxis/delegation.py`:

1. `RISK_THRESHOLD_FLOOR = 1.0` (LOW) and `RISK_THRESHOLD_CEILING = 4.0`
   (CRITICAL) module constants, with the reasoning: the floor is the lowest
   meaningful cutoff (TRIVIAL = 0 never delegates by rule); the ceiling keeps
   CRITICAL actions delegating, so a perfect stream narrows the gate without
   closing it (a closed gate records no outcomes and could never reopen).
2. `_adapt_threshold()` retargeted (see above). `self._overconfident_risk_threshold`
   is now a float (`overconfident_risk_threshold: float = 2`); fractional values
   are meaningful (2.04 = MODERATE-plus-4%: risk 2 is below the cutoff, risk 3
   delegates).
3. `_overconfident_risk_threshold_initial` recorded in `__init__` (so
   `reset_threshold()` has a baseline), serialized as
   `overconfident_risk_threshold_initial` in `to_dict()` and restored in
   `from_dict()`; a legacy payload without the key falls back to the restored
   current value (reset becomes a no-op, never a crash).
4. `reset_threshold()` restores both `_ece_threshold` and
   `_overconfident_risk_threshold`.
5. Read-only property `overconfident_risk_threshold` (same shape as
   `ece_threshold`), `stats["overconfident_risk_threshold_initial"]`, and the
   repr now prints `risk_threshold=`.
6. Docstrings corrected: the module-level "Dynamic threshold adaptation"
   block, `record_outcome()`'s adaptation description, and the class attribute
   list — all three stated the inverted rule ("lower threshold means fewer
   actions delegated").

`examples/liveness_probe.py` (cell C, read-only):

7. The outcome walk now measures the risk-threshold walk
   (`risk_threshold_start/after_walk`, `outcomes_to_risk_ceiling`) beside the
   unchanged `ece_threshold_start/after_walk`, and `delegation_adapt_direction()`
   replaces `delegation_adapt_inversion()` with three cells: (a) the regime
   boundary (no flip in 49 successes), (b) high accuracy on an OVERCONFIDENT
   gate (narrows at 3), (c) low accuracy (delegates LOW at 37).
   `DelegationOutcomeFactory.failure()` added.

## Measurements

`python examples/liveness_probe.py --json` (cell C):

| quantity | before DEP-030 | after |
|---|---|---|
| borderline gate, 3 successes | `ece_threshold 0.147`, mode OVERCONFIDENT, decision DELEGATE | `ece_threshold 0.15`, mode MODERATE, decision EXECUTE, `risk_threshold 2.04` |
| borderline gate, 49 successes | boundary at the 0.05 floor (57 outcomes) | `outcomes_to_flip None`, `ece_threshold 0.15`, `risk_threshold 4.0` |
| walk of 300 successes | `outcomes_to_ece_floor 57` | `outcomes_to_risk_ceiling 38`, `ece_threshold_after_walk 0.15` |
| OVERCONFIDENT gate, 3 successes | (not measured; same rule lowered ECE) | `risk_threshold 2.04`, risk-2 DELEGATE → EXECUTE, risk-3 DELEGATE |
| OVERCONFIDENT gate, failures | — | `risk_threshold 1.0` at 37 outcomes, risk-1 EXECUTE → DELEGATE |
| `compute_calibration_mode()` bands | ECE ≤ 0.05 / ≤ 0.15 / else | unchanged (pinned) |
| `decide()` risk→decision mapping | risk 0 always EXECUTE, ≥ threshold delegates | unchanged (pinned) |
| `len(recent) < 3` guard | 2 outcomes → no adaptation | unchanged (pinned) |

Test count: **3 070 → 3 093 passed**, 4 skipped, 1 env-only jax/mujoco failure
(`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`,
pre-existing, no jax/mujoco in the sandbox). New: `tests/test_delegation_adapt_knob.py`
(20 tests — the exit question, the direction, the bounds, the guard, the
window, reset, serialization, the untouched regime classification and decision
mapping). Rewritten: `TestThresholdAdaptation` in `tests/test_delegation_outcomes.py`
(10 tests, were 9, pinned the inverted rule), 3 pins in
`tests/test_cross_pillar_integration.py`
(`test_high_accuracy_tightens_threshold`, `test_low_accuracy_loosens_threshold`,
`test_full_delegation_loop_serialization`), and the 2 outcome pins in
`tests/test_liveness_probe.py` (now 4 tests).

## What was deliberately not done

- `ece_threshold`'s default (0.15), its clamp and the
  WELL_CALIBRATED / MODERATE / OVERCONFIDENT bands are untouched.
- `decide()`'s risk→decision mapping, the `len(recent) < 3` guard and the
  `outcome_window` mechanics are untouched.
- `underconfident_risk_threshold` is not adapted — the accuracy channel only
  expresses a statement about the overconfident side of the gate; widening the
  underconfident side is a separate decision.
- No liveness monitor (DEP-029) and no `AdaptiveThresholdController.tick()`
  wiring (DEP-032) in this change.
- No property setter for `overconfident_risk_threshold` — a clamped setter was
  not needed by any caller, and the constructor still accepts the configured
  initial value.
- No change to the dashboard: its delegation panel reads
  `ece_threshold` (still a real, still-0.15 field); it may want to print
  `overconfident_risk_threshold` next, which is a consumer note, not a fix.

## Files

- `isonome/praxis/delegation.py` — bounds constants, `_overconfident_risk_threshold_initial`,
  float risk threshold, retargeted `_adapt_threshold`, `reset_threshold` on both
  fields, read-only property, `stats`, `to_dict`/`from_dict`, repr, docstrings
- `examples/liveness_probe.py` — cell C: risk-threshold walk,
  `delegation_adapt_direction()` (three cells), `DelegationOutcomeFactory.failure`
- `tests/test_delegation_adapt_knob.py` (new, 20)
- `tests/test_delegation_outcomes.py` — `TestThresholdAdaptation` rewritten
- `tests/test_cross_pillar_integration.py` — three outcome-adaptation pins
- `tests/test_liveness_probe.py` — cell C pins rewritten

## Open

- DEP-031 (`FeedbackCooldownManager` re-stamps the window on suppressed hits) —
  next from direction 8; medium urgency, one write site, exit question known.
- DEP-032 (`AdaptiveThresholdController.tick()` unwired and points at silence)
  — needs the direction decision first.
- DEP-029 (`AuthorityLedger` + `LivenessMonitor`) — additive, low urgency.
- DEP-028 (`TensionSnapshot.model_dump()` TypeError, `frozenset[TensionAxis]`).
- Consumer note for role B: `stats["overconfident_risk_threshold"]` and
  `stats["overconfident_risk_threshold_initial"]` are the fields that now move
  on delegated outcomes; `ece_threshold` no longer moves.
