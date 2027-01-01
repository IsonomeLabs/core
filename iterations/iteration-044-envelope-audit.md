# Iteration 044: envelope audit, CLIPPED event, observable configured damping (DEP-019, P1)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-043 (`_step_axis` choke point, DEP-018), research/safety-constrained-autonomy.md §7 / design sketch / roadmap P1
**Closes**: DEP-019 phase 1 (read-only). Band filter (P3) and certificate (P4) remain open.

## Summary

The tension event log could not tell "the axis returned to its default" from
"the axis was held at the clip": `TensionEventType` had no `CLIPPED` member
and nothing on the engine exposed whether the clamp or the dynamics bounded a
step. This iteration adds the read-only observation surface the research
sketched:

1. `TensionEventType.CLIPPED` — recorded once per feedback step whose
   unclipped target `p + (1−d_eff)·delta` fell outside `axis.clip`, on **both**
   feedback paths. `delta` is the signed amount the clamp removed.
2. `TensionAxis.configured_damping` — the damping the axis was configured
   with, stamped at engine construction, persisted by `to_dict()`. An
   overwritten static `damping` field is now detectable from the axis alone
   (closes the "legacy snapshot is indistinguishable" residual of DEP-018 for
   payloads written from now on).
3. `isonome/equilibrium/envelope.py` — `EnvelopeAudit` + `EnvelopeSample`:
   per-tick `boundary_axes`, `prospective_clip_binds`, `steps`, `stress`,
   `deadband_open`, `damping_min/max`, `static_damping_changed`,
   `latched_axes`, `pinned_axes`, plus `clip_bind_rate()`,
   `boundary_occupancy()`, `bounded_by() ∈ {DYNAMICS, CLAMP}`,
   `saturated_axes()`, `pinned_axes()`, `deadband_open_rate()`, `summary()`.
4. `TensionEventLog.clip_stats()` — CLIPPED summary over the retained log.
5. `equilibrium._step_gain()` / `_prospective_target()` — one place for the
   step arithmetic; `_step_axis` counts steps/binds into an attached audit.

Nothing on the control path changed: positions, history, adaptive damping and
the rest of the event log are identical with and without an audit attached
(pinned by `TestReadOnlyGuarantee`).

## Problem

```python
# before: TensionAxis.adjust — the clip is applied, then forgotten
effective_delta = delta * (1.0 - self.damping)
new_pos = self.position + effective_delta
if clip:
    new_pos = max(self.clip[0], min(self.clip[1], new_pos))
return self.model_copy(update={"position": new_pos})
```

No event, no counter, no field. Consequences measured this iteration:

- On a dense ±0.15 load (every axis, every tick) the default engine binds the
  clamp on **2.9% of steps** and holds an axis on ±1 on **19.3% of ticks** —
  and the log showed nothing. The dashboard's SAFETY ENVELOPE panel had to
  re-derive this by wrapping `_step_axis` itself.
- `axis.damping` was the only record of the configured value, so a snapshot
  whose static field had been polluted (DEP-018's latch) was
  indistinguishable from a deliberately configured 0.95.

## Solution

### `isonome/types/__init__.py`

`TensionAxis.configured_damping: float | None = None` (ge/le 0..1). Stamped to
`a.damping` by `EquilibriumEngine.__init__` when `None`; preserved by
`adjust`/`model_copy`; `to_dict()` writes it and `from_dict()` reads it.

### `isonome/equilibrium/event_log.py`

- `TensionEventType.CLIPPED = "clipped"` (docstring convention: `delta` is the
  signed amount removed, `position_after` the clipped target).
- `TensionEventLog.clip_stats()`: `total_clipped_events`, `affected_axes`,
  `affected_pillars`, `per_axis`, `max_removed`, `mean_removed`.

### `isonome/equilibrium/__init__.py`

```python
def _step_gain(self, axis):            # effective damping when a controller is bound
    if self._adaptive_damping is None:
        return axis.damping
    return self._adaptive_damping.effective_damping(axis.id)

def _prospective_target(self, axis, delta) -> tuple[float, bool]:
    candidate = axis.position + delta * (1.0 - self._step_gain(axis))
    lo, hi = axis.clip
    return candidate, (candidate < lo or candidate > hi)
```

- `_step_axis` now steps on a scratch copy at `_step_gain(axis)` and, when an
  audit is attached, calls `audit.note_step(binds=...)` — two integer
  increments, nothing else.
- `apply_feedback`: after the step, if the clip bound, records a CLIPPED event
  (`position_before` pre-step, `position_after` the clipped result,
  `delta = clipped - candidate`). It precedes that step's FEEDBACK_APPLIED
  event and gets its own tick, as COOLDOWN_APPLIED already does.
- `apply_feedback_batch`: phase 1 collects `clip_info` per feedback (position
  before, clipped position, amount removed); phase 5 records CLIPPED next to
  each FEEDBACK_APPLIED.
- `attach_envelope_audit(audit=None)` / `detach_envelope_audit()` /
  `envelope_audit` property.

### `isonome/equilibrium/envelope.py` (new, 330 lines)

`EnvelopeSample` is a frozen dataclass; `EnvelopeAudit` holds the samples and
the two step counters between samples. `EnvelopeAudit.from_engine(engine,
ticks, driver=...)` attaches, runs the driver per tick, samples, and leaves
the audit attached.

Definitions kept explicit so a zero cannot be misread:

- `boundary_axes` — `|p − clip bound| ≤ 1e-12` at sample time.
- `prospective_clip_binds` — binds since the previous sample (the clamp
  *would have* changed the step; counted at `_step_axis`, so it is exact even
  with no event log).
- `stress` — RMS drift from homeostasis, the same formula as
  `PillarEquilibriumView.stress_level` (tested equal to 0.0 gap on a live
  agent); `deadband_open = stress > 0.3`.
- `damping_min/max` — effective damping when a controller is bound, else the
  static damping.
- `static_damping_changed` / `latched_axes` — `axis.damping !=
  axis.configured_damping`.
- `pinned_axes` — effective damping at the controller ceiling **and** the
  axis's oscillation window (≥ 4 samples) quiet (`stddev ≤ threshold`): the
  "damping pinned at max with nothing to explain it" liveness flag from the
  research (roadmap P2's second half).
- `bounded_by()` — `CLAMP` if `clip_bind_rate() > 0` or
  `boundary_occupancy() > 0`, else `DYNAMICS`; the docstring says explicitly
  that `DYNAMICS` means "no bind observed on this load", not a certificate.

### Dashboard (consequence, minimal)

`tests/dashboard/test_safety_envelope_viz.py` pinned "the event log has no
CLIPPED type" as a fact; the panel's runtime check (`any("CLIP" in member.name
for member in TensionEventType)`) now flips to `PRESENT`. Two assertions and
the stale note/warning/docstring text were updated. The panel's own bind
count is unchanged and still independent of framework telemetry.

## Measured

`examples/envelope_audit_probe.py --ticks 300 --seed 0`.

Load sweep — same engine, same audit, only the load differs:

| load (per axis) | steps | binds | clip rate | boundary occ. | bounded_by |
|---|---|---|---|---|---|
| uniform ±0.15, dense (every axis every tick) | 2400 | 70 | 2.92% | 19.3% | CLAMP |
| uniform ±0.15, sparse (p=0.25) | 579 | 0 | 0% | 0% | DYNAMICS |
| uniform ±0.5, dense | 2400 | 299 | 12.46% | 65.3% | CLAMP |
| uniform ±0.5, sparse (p=0.25) | 579 | 55 | 9.50% | 56.3% | CLAMP |
| gaussian σ0.15, dense | 2400 | 105 | 4.37% | 30.0% | CLAMP |
| gaussian σ0.15, sparse (p=0.25) | 583 | 0 | 0% | 0% | DYNAMICS |
| gaussian σ0.5, dense | 2400 | 367 | 15.29% | 72.3% | CLAMP |
| gaussian σ0.5, sparse (p=0.25) | 583 | 64 | 10.98% | 59.7% | CLAMP |

**The clamp's activity is a property of load density × amplitude, not of the
amplitude alone.** A sparse ±0.15 load (the dashboard LiveAgent fixture's
shape) reads 0 binds; the *same* ±0.15 amplitude applied to all 8 axes every
tick binds 2.9% (uniform) / 4.4% (gaussian) and holds an axis on ±1 on 19% /
30% of ticks. The earlier "live ±0.15 fixture reads zero bindings" note is
therefore a statement about sparsity, not about the scale.

Audit vs log, coherent ±0.5 dense: `prospective_clip_binds = 384`,
`CLIPPED` events retained = 384, `audit_binds_match_log = True`;
`max_removed 0.3474`, `mean_removed 0.1242`; boundary occupancy 0.177,
clip rate 0.16 (research's 10.2% / 54% is the same regime at a different seed
and stride). Note on capacity: with the default `event_log_max_events=1000`
the same run retained only **72 of 384** CLIPPED events (the log is a FIFO
window; the audit is exact). Consumers wanting the log's count need a larger
capacity or the audit.

Adaptive damping, 200-tick coherent ±1.0 sign-flip burst then 300 ticks of
±0.15 noise: `damping_max 0.95` in the burst, `pinned_axes` = all 8 axes on
40/200 burst ticks (first at tick 12: eff 0.95, position −1.0, window
`[0.4, −0.2, −0.8, −1.0, −1.0, −0.95, −0.9, −0.85]`), `latched_axes = ∅`,
`static_damping_changed = False`, and in the quiet phase damping decays back
to the configured base (0.59 → 0.40 within 50 ticks). This is the pinned flag
doing its job on the *pre-adjustment* state: it fires for the 5 ticks an axis
is pinned at 0.95 with a quiet window, then the decay branch moves it off.

Closed loop (pillars ticking, ±0.5 noise per tick): `max_abs_stress_gap_vs_view
= 0.0`, deadband open 96.7% of ticks, clip rate 5.03%, boundary occupancy
16.3%, `bounded_by = CLAMP`.

Polluted snapshot: a payload whose `damping` was overwritten to 0.95 while
`configured_damping` stays the base → `static_damping_changed True` on all 8
axes. A pre-044 payload (no `configured_damping`) adopts 0.95 as base and
reads clean — the documented legacy ambiguity, now visible in one field.

## Tests

`tests/test_envelope_audit.py` — **49 new tests**:

| Class | Pins |
|---|---|
| `TestConfiguredDamping` | stamped at construction, explicit value kept, step preserves both fields under adaptive damping, `to_dict`/`from_dict` round-trip, legacy payload adopts stored damping, polluted payload flagged |
| `TestClippedEventSinglePath` | only-on-bind, signed `delta`, upper/lower bounds, custom clip, ordering (CLIPPED then FEEDBACK_APPLIED), log serialization round-trip, works with no event log |
| `TestClippedEventBatchPath` | one event per bound feedback, none without a bind, delta matches reconstruction, batch == single count |
| `TestClipStats` | empty log, per-axis counts, `max_removed ≥ mean_removed > 0` |
| `TestEnvelopeSampleFields` | tick numbering, stress == `tension_distance()` == view `stress_level`, deadband threshold and validation, boundary axes / occupancy / saturated axes arithmetic on synthetic samples, `bounded_by` both ways, counter reset per sample, clip_rate property |
| `TestDampingFields` | static vs effective range, pinned flag on/off, needs ≥4 history samples, empty without a controller, per-axis static drift |
| `TestAuditWiring` | attach/detach, attach existing, `from_engine` with/without driver, `summary`/`to_dict` JSON-safe with every documented key, audit bind count == CLIPPED events |
| `TestReadOnlyGuarantee` | 40-tick trajectory with adaptive damping + velocity tracking: positions, damping, configured damping and the whole event-type sequence identical with and without an audit; step-by-step position equality |

Dashboard: 2 tests flipped from "CLIPPED absent" to "CLIPPED present"
(`tests/dashboard/test_safety_envelope_viz.py`), 185 passed.

Full suite: **2656 passed, 4 skipped**, 1 env-only failure
(`test_mjx_bridge_raises_without_jax`, no mujoco/jax in this container) —
same single failure as baseline, +49 tests.

## What this does not do

- **No band safety filter (P3).** Nothing projects or rejects a target outside
  a declared band; `deadband_open` only reports. The research pre-registered
  experiment (intervention rate at band 0.8) is still unrun.
- **No certificate (P4).** `bounded_by() == "DYNAMICS"` is an observation
  about one run's load, not a proof; the deadband relay still has no
  Lyapunov/stability certificate (research §1, §4).
- **Legacy polluted snapshots remain undetectable** (no `configured_damping`
  in a pre-044 payload → the stored damping is adopted as base).
- `EnvelopeAudit` reads engine internals (`_axes`, `_history`,
  `_oscillation_threshold`, `_adaptive_damping`) rather than a snapshot; it is
  in the same package and never writes, but it is not a public-API-only
  consumer.
- The audit is opt-in and per-engine; no agent-level wiring (an agent tick
  does not sample automatically). `from_engine(..., driver=...)` or a manual
  `sample()` per tick is the current usage.
- `stress_timeline()` in the event log gains single-axis ticks when CLIPPED
  events fire (each recorded event gets its own tick, as COOLDOWN_APPLIED
  already did); not changed here.

## Files

- `isonome/types/__init__.py` — `configured_damping` field
- `isonome/equilibrium/event_log.py` — `TensionEventType.CLIPPED`, `clip_stats()`
- `isonome/equilibrium/__init__.py` — `_step_gain`, `_prospective_target`,
  `_step_axis` audit counting, CLIPPED recording (both paths),
  `attach/detach_envelope_audit`, `configured_damping` persistence
- `isonome/equilibrium/envelope.py` — new module (EnvelopeSample, EnvelopeAudit)
- `examples/envelope_audit_probe.py` — new probe
- `tests/test_envelope_audit.py` — new (49 tests)
- `tests/dashboard/test_safety_envelope_viz.py`, `dashboard/server.py`,
  `dashboard/index.html` — CLIPPED-presence consequence
