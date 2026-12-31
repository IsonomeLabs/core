# Iteration 040: Mneme decay is incremental, not call-counted (DEP-015)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research/memory-consolidation-theory.md (direction 5, audit finding O9)
**Closes**: DEP-015

## Summary

`MemoryEntry.forget()` multiplied the *current* strength by
`2^(-(t - last_rehearsed)/S)` and returned an entry with `last_rehearsed`
unchanged. Every call therefore re-applied the same interval from a fixed
anchor, so the total decay exponent scaled with the number of `consolidate()`
calls: `MnemePillar._on_equilibrium_sync()` calls `consolidate()` once per tick,
so decay was ~N/2 half-lives for N uniform ticks.

After the fix decay is charged **incrementally**: `forget(t)` decays by
`(t - last_decayed)` and stamps `last_decayed = t`. Decay is now a function of
elapsed wall time and is independent of tick rate.

| Measurement (1 h half-life) | before | after | correct |
|---|---|---|---|
| 6 `forget()` calls at t0+6 h | 1.46e-11 | 0.015625 | 0.015625 |
| 6 hourly calls | 4.77e-7 | 0.015625 | 0.015625 |
| 1 call at t0+6 h | 0.015625 | 0.015625 | 0.015625 |
| 141 ticks in 3.01 s on a bound agent | 0.9602 | 0.9994 | 0.9994 |
| WM entry (S = 1 h) evicted at | 176 s (1 s ticks) | 4.32 h | 4.32 h |

## Problem

```
def forget(self, current_time=None):
    t = current_time or time.time()
    elapsed = t - self.last_rehearsed      # fixed anchor
    decay = exp(-elapsed * ln2 / S)
    new_strength = self.strength * decay   # strength already decayed last call
    ...
    last_rehearsed=self.last_rehearsed     # anchor never moves
```

- `consolidate()` (called every tick from `_on_equilibrium_sync`) applies
  `entry.forget(current_time)` to every entry in all three tiers.
- All existing tests called `forget()` once with an explicit timestamp, so the
  compounding was invisible to the suite.
- Consequence: an entry's wall-clock lifetime was
  `sqrt(2·S·ln(1/θ)/ln2)` — a property of the tick rate, not of memory. With
  `FORGET_THRESHOLD = 0.05` and `S = 1 h`, a working-memory entry was pruned in
  about 3 minutes of wall time on a 1 s tick loop.

## Solution

### `isonome/mneme/hierarchical.py`

| Piece | Behaviour |
|---|---|
| `MemoryEntry.last_decayed: float \| None = None` | Wall-clock time at which `strength` was last brought up to date. `None` → fall back to `last_rehearsed` (a fresh entry, and any payload serialized before this field existed). |
| `decay_anchor()` | Returns `last_decayed` if set, else `last_rehearsed`. |
| `forget(t)` | `elapsed = t - decay_anchor()`; clamps a negative elapsed to no-op (out-of-order timestamps; `last_rehearsed` defaults to `time.time()` so `forget(created_at)` can be microseconds in the past); returns `last_decayed = max(anchor, t)` so the anchor never moves backwards. |
| `rehearse()` / `access()` | Boost is "as of t", so they restart the interval at `last_decayed = t`. The pre-boost gap is not charged a second time. |
| `promote()` | Preserves the anchor (tier change alone is not a decay event). |
| rescued entry (Phase 4 calibration rescue) | `last_decayed = current_time`, matching the freshly assigned strength. |
| `consolidate(now=None)` | Optional injected clock for deterministic tests; default behaviour unchanged (`time.time()`). |
| `_memory_entry_to_minimal()` / `from_dict()` | `last_decayed` round-trips; legacy payloads fall back to `last_rehearsed`. |

### Design notes

- **Incremental, not anchored-from-zero.** Storing an "anchor strength" would
  have made `rehearse()`/`access()` boosts indistinguishable from decay-state
  drift; charging only the elapsed interval keeps every existing mutation
  (boost, promotion, rescue) composable.
- **Ideal half-life is unchanged.** The per-interval law is still
  `R = 2^(-Δt/S)`; only the interval bookkeeping changed. `S` still grows as
  `base × 1.5ⁿ` across rehearsals.
- **No change to the plateau finding.** Strengths still obey
  `s → 2^-c·s + 0.15` at rehearsal; iter-040 does not touch DEP-014. The
  plateau at 0.30 is a property of `rehearse()`, not of the anchor.

## Verification

- `tests/test_decay_bookkeeping.py` — 21 tests: idempotent at a fixed t,
  N calls over T == one call at T (N = 1, 10, 100, 1000), monotone in t,
  out-of-order timestamp does not restore strength, half-life exact,
  rehearse/access restart the interval, promote preserves the anchor,
  `consolidate(now=…)`, 60 per-tick consolidations == one shot at 1 h,
  60 ticks do not prune what one half-life keeps, a `MnemePillar` tick loop
  matches wall clock (both 60×60 s and 141×1 s), serialization round-trip and
  legacy fallback.
- Full suite: **2484 passed, 4 skipped**, 1 pre-existing env-only mujoco
  failure (`test_mjx_bridge_raises_without_jax`, no `mujoco` installed).
- `ruff check` clean on the new test file.

## Files

- `isonome/mneme/hierarchical.py` — `last_decayed` field, `decay_anchor()`,
  incremental `forget()`, boost/restart in `rehearse()`/`access()`, anchor
  preserved in `promote()`, `consolidate(now=…)`, serialization round-trip.
- `tests/test_decay_bookkeeping.py` (new, 21 tests).

## What is NOT done

- DEP-014 (retention model, power-law forgetting, DSR separation,
  significance → retention target) is untouched: `forget()` is still
  exponential, `rehearse()` still adds a constant boost and multiplies the
  half-life ×1.5 regardless of timing.
- `RehearsalScheduler` still has no production caller.
- The pairwise "tick loop == one shot" property is stated for a fixed
  `rehearsal_count`; across a rehearsal the two paths differ by design
  (piecewise-constant half-life), which is what the wall-clock tests measure.
