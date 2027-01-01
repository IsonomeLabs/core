# Iteration 043: adaptive damping no longer latches at maximum (DEP-018)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-015 (AdaptiveDampingController), research/safety-constrained-autonomy.md §6 (DEP-018 measurement)
**Closes**: DEP-018

## Summary

`apply_feedback()` and `apply_feedback_batch()` stored the tension axis with
the controller's **effective** damping written into `TensionAxis.damping`.
That field is the *configured static value* and is the anchor the controller's
decay branch compares against (`new_damping > base_damping`). After the first
oscillation boost, `current - decay_rate < base_damping` was never true, the
`else` branch set `new_damping = base_damping = current`, and **damping could
never fall again**. Every axis that had been boosted once stayed at 0.95
(gain 0.05, a 5–20× cut in responsiveness) for the rest of the engine's life,
and the polluted value was persisted by `to_dict()`.

The fix makes the step use the effective damping on a scratch copy while the
stored axis keeps its configured damping. With the anchor intact the
documented boost → stabilize → decay cycle works: after a 200-tick coherent
oscillation episode followed by 500 quiet ticks, all 8 default axes return
exactly to their configured damping (3 seeds).

## Problem

```python
# before, apply_feedback() and apply_feedback_batch() phase 1
if self._adaptive_damping is not None:
    adaptive_d = self._adaptive_damping.effective_damping(fb.tension_axis_id)
    axis = axis.model_copy(update={"damping": adaptive_d})   # ← overwrites static field
updates[fb.tension_axis_id] = axis.adjust(effective_delta)
...
self._adaptive_damping.on_feedback(axis_id, self._history[axis_id],
                                   self._axes[axis_id].damping)   # ← anchor is now the effective value
```

Two side effects beyond the latch itself:

- `EquilibriumHealthScore._compute_oscillation()` counts axes with
  `effective_damping > base_damping * 1.1` and reads `base_damping` from
  `axis.damping`. With the field polluted, that component **could never leave
  1.0** — the health score was blind to exactly the condition it was written
  to detect.
- `register_axis(axis.id, axis.damping)` in `__init__` and in `from_dict()`
  used the polluted field as the base, so restoring a snapshot re-created
  the 0.95 anchor.

Detection (from DEP-018): `grep -n 'model_copy(update={"damping"' isonome/equilibrium/__init__.py`
→ 2 sites (`apply_feedback`, `apply_feedback_batch` phase 1).

## Solution

### `isonome/equilibrium/__init__.py`

New helper on `EquilibriumEngine`:

```python
def _step_axis(self, axis: TensionAxis, delta: float) -> TensionAxis:
    """Apply one feedback step at the effective damping, keeping static damping."""
    if self._adaptive_damping is None:
        return axis.adjust(delta)
    eff = self._adaptive_damping.effective_damping(axis.id)
    stepped = axis.model_copy(update={"damping": eff}).adjust(delta)
    return stepped.model_copy(update={"damping": axis.damping})
```

- `apply_feedback()`: the scratch-copy + `adjust` pair is replaced by
  `new_axis = self._step_axis(axis, effective_delta)`. The subsequent
  `on_feedback(..., self._axes[id].damping)` call now passes the configured
  base, as its docstring always claimed.
- `apply_feedback_batch()`: phase 1 calls `_step_axis` per axis and records
  the effective damping it used in `step_damping: dict[TensionID, float]`.
  Phase 4 passes the (now unpolluted) `self._axes[axis_id].damping`.
- `apply_feedback_batch()` phase 5: the event log reconstructed
  `position_before = pos_after - effective_delta * (1 - new_axis.damping)`.
  `new_axis.damping` is no longer the effective value, so the reconstruction
  reads `step_damping[axis_id]` (the gain actually used) — the log's
  `position_before` is byte-identical to before the fix in behavior, and a
  test pins it.

No boost/decay rate, threshold, window, or clamp was changed
(DEP-018's suggested scope).

### `tests/test_adaptive_damping_latch.py` (new, 10 tests)

| Class | Pin |
|---|---|
| `TestStaticDampingPreserved` | configured damping survives a 200-tick burst on both paths; the step still uses the effective gain (eff 0.9 on base 0.4 → Δ = 0.2·0.1) |
| `TestRecovery` | 400 quiet ticks decay every axis back to base; the base is a floor; the quiet-phase trajectory is monotone non-increasing |
| `TestPersistence` | `to_dict → json → from_dict` keeps configured damping and the base anchor, and the restored engine still recovers |
| `TestHealthAndAuditVisibility` | `components["oscillation"] < 1.0` after a burst (was pinned at 1.0); batch event log `position_before` uses the effective gain |

Red/green: against the pre-fix source the same file fails 8/10, after the fix
10/10 pass. Full suite: **2584 passed, 4 skipped**, 1 env-only failure
(`test_mjx_bridge_raises_without_jax`, no mujoco/jax in this container) —
unchanged from baseline.

## Measured

`examples/safety_envelope_probe.py --ticks 400 --seed 0`, experiment 5
(phase a: 400 iid ±0.5 ticks; phase b: 200-tick coherent ±1.0 sign-flip every
5 ticks; phase c: 500 iid ±0.5 ticks):

| | before | after |
|---|---|---|
| phase b `oscillation_events` | 33 | 267 (seeds 1/2: 268 / 267) |
| phase b `static_damping_field` | equals effective (0.843–0.95) | configured: 0.60, 0.45, 0.35, 0.40, 0.30, 0.50, 0.40, 0.40 |
| phase b effective damping | 0.843–0.95 on 8/8 | 0.43–0.95 on 8/8, all > base |
| phase c effective damping | **unchanged** (latch) | exactly base on 8/8 (3 seeds) |
| phase a `axes_changed_from_base` / max severity | 0 / 0.445 | 0 / 0.445 (scheduler still inert under iid noise) |
| health `components["oscillation"]` after burst | 1.0 | 0.125 |

The 33 → 267 oscillation events is not a regression: with the latch the axes
were frozen at gain 0.05, so the windowed-std monitor had almost nothing to
see. The boost/decay loop now runs, and the monitor's own event count rose by
8× — i.e. the earlier reading of the scheduler ("33 events, then rigid") was
measured on an axis that had already stopped moving.

(400 quiet ticks of `+0.01` per axis are enough for every default axis to
return to base; the probe's 500 iid ticks also return all 8 in all 3 seeds.)

## What this does not fix

- **Legacy payloads stay latched.** A snapshot written before this change
  carries the polluted `damping` in its axes and `effective_damping = 0.95` in
  the controller. Since a legitimately configured axis can have damping 0.95,
  `from_dict()` cannot tell them apart; such a payload restores with the old
  anchor. Fresh engines are fixed.
- **DEP-019 is untouched**: no `CLIPPED` event, no `EnvelopeAudit`, no
  damping-while-max liveness flag. The research note's suggestion ("a liveness
  flag: damping at max while windowed std stable") is still the right monitor;
  the latch can no longer produce that state without a driver, but a driver
  (coherent input) can.
- **The closed loop is still a deadband relay with no proven Lyapunov
  function** (research/safety-constrained-autonomy.md §1, §4) — this change
  repairs liveness, not the stability argument.
- `_compute_oscillation` still hardcodes the 1.1× heuristic; it now works, but
  it remains a heuristic.
