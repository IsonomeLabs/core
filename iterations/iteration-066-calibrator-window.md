# Iteration 066: THE AUTHORITY CHANNEL READS THE WINDOW — the calibrator's 200-outcome window is a real estimator and the gate's delay no longer grows with lifetime (DEP-060)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: direction 13 (`research/retention-regimes-calibrator.md` §3.3–3.5,
rules R1/R2/R4, roadmap P1)
**Advances**: DEP-060 → RESOLVED (P1). `ConfidenceCalibrator` grows
`compute_ece(window=…)` / `compute_bias(window=…)` over the existing
`_predictions` deque, `n_eff` (= `len(_predictions)`), `window_size`,
`drift_threshold` and `calibration_state(window=…)`. `DelegationGate` guards on
`n_eff` and reads the windowed ECE + bias from that one store.

## Summary

Direction 13 measured that the calibrator's 200-outcome window was written by
`record()`, serialized by `to_dict()`, restored by `from_dict()` and read by
**no** metric: every gate-facing number came from the unbounded, never-decayed
`_bins` histogram, so the gate's detection delay after a 0.9 → 0.2 accuracy drop
grew as `N/8` with lifetime (7 / 26 / 126 / **626** outcomes at N = 50 / 200 /
1000 / 5000), and the UNCALIBRATED guard counted lifetime predictions (a
calibrator with a full history and an empty window was `WELL_CALIBRATED`).

This iteration implements roadmap P1 only — the retention change, not the
estimator change (DEP-061) and not the drift alarm (P3):

| quantity | before | after |
|---|---|---|
| `compute_ece(window=True)` | did not exist | 200-window ECE, same midpoint convention |
| `compute_bias(window=True)` | did not exist | 200-window bias |
| `n_eff` | did not exist | `len(_predictions)`, capped at `window_size` |
| `calibration_state(window=True)` | did not exist | `{window, n_eff, ece, bias, overconfident, underconfident}` from one store |
| gate guard | `total_predictions < min_predictions` | `n_eff < min_predictions` |
| gate ECE / bias / direction | lifetime `compute_ece()`, `compute_bias()`, `is_overconfident` | `compute_ece(window=True)`, `compute_bias(window=True)`, window bias vs `drift_threshold` |
| mode flip at N=1000 after 0.9→0.2 | 126 outcomes | **23** outcomes |
| mode flip at N=200 / 1000 / 5000 | 26 / 126 / 626 (grew 24×) | **23 / 23 / 23** (flat) |
| 500-prediction calibrator, empty window | `WELL_CALIBRATED` | `UNCALIBRATED` |

Measured (`examples/calibrator_retention_probe.py --cell D`, production arm =
`ConfidenceCalibrator`, control arm = new `LifetimeCalibrator` twin that keeps
the pre-fix estimator): `production_gate.outcomes_to_mode_flip 23`,
`outcomes_to_decision_flip 23`, legacy twin `126`, `decision_flip_ratio 5.5`,
`outcomes_to_mode_flip_by_lifetime {N200: 23, N1000: 23, N5000: 23}`;
`lifetime_guard_ignores_window {window_len 0, production_mode UNCALIBRATED,
production_passes_guard false, legacy_mode WELL_CALIBRATED}`.

Exit question answered: at N=1000 the mode flip drops from 126 to 23 outcomes
and stops growing with lifetime (23 at N=200, 1000 and 5000); no mode changes
for a stream shorter than one window (the two paths are bit-equal for n ≤ 200,
pinned for n = 1, 9, 10, 55, 199, 200 and for confidence exactly 1.0).

## What changed

- `isonome/cognition/reasoning.py` (+~150):
  - `n_eff` property (`len(_predictions)`), `window_size`, `drift_threshold`
    (read-only views).
  - `_window_bins(window)` — per-bin (count, correct) over the last `window`
    outcomes; `window=True` the stored window, `window=k` the last k; same bin
    edges and the same 1.0-goes-in-the-last-bin rule as `record()`; invalid
    values raise `ValueError`.
  - `compute_ece(window=None|True|k)` and `compute_bias(window=…)`: default
    still the lifetime histogram (bit-identical to before); the windowed path
    uses `CalibrationBin.avg_confidence` (midpoint) — convention unchanged.
  - `calibration_state(window=…)`: ece, bias, n_eff (+ over/underconfident)
    from **one** store; `window=None` reports the lifetime clock for audit.
  - `summary()` gains `n_eff`, `window_size`, `window_ece`, `window_bias`,
    `window_overconfident` beside the existing lifetime fields (exposed in
    `cognition.stats` as `reasoning.calibration.*`).
  - Class docstring now states the two stores / two consumers (R7).
- `isonome/praxis/delegation.py` (+~95):
  - `_calibrator_n_eff` (falls back to `total_predictions` for doubles),
    `_calibrator_ece(window=True)` (falls back to `compute_ece()` on
    `TypeError`), `_calibrator_bias(window=True)` (same), `_calibrator_overconfident`
    (windowed bias vs the calibrator's `drift_threshold`).
  - `compute_calibration_mode` guards on `n_eff`, reads the windowed pair, and
    takes direction from the windowed bias (rule R4: magnitude and direction
    from the same clock).
  - the UNCALIBRATED reason, the audit record's `ece`/`bias` and `stats()`
    report the windowed values; `stats()` gains `calibrator_n_eff`
    (`calibrator_predictions` remains the lifetime counter).
- `examples/calibrator_retention_probe.py`: cell A records
  `calls_window_helper` and `window_is_read_by_any_metric` (now True); new cell
  `A_window` (windowed metrics, bit-equality with the probe's own
  `WindowEstimator`, `n_eff` cap, `calibration_state`); cell D split into
  `legacy_estimator_gate` (new `LifetimeCalibrator` twin) and
  `production_gate` plus `outcomes_to_mode_flip_by_lifetime` and a two-arm
  guard measurement; cell F adds `n_eff` / windowed-ECE restart pins.
- Tests: `tests/test_calibrator_window.py` (new, **~30 tests**) — the six
  DEP-060 P1 statements: windowed metrics exist, below-one-window equality,
  gate guard on n_eff (empty window → UNCALIBRATED; window_size < min_predictions
  → UNCALIBRATED), one clean window heals a poisoned lifetime, direction from the
  window when the lifetime flag disagrees, flip flat at 23, restart keeps
  `n_eff` and the mode, a legacy payload without `predictions` is
  UNCALIBRATED, the gate tolerates an old-style double, and the scope boundary
  (`is_overconfident`, `adjust_weights` stay lifetime).
  Pins flipped where the defect was pinned as measured:
  `tests/test_calibrator_retention_probe.py` (surface: window is now read;
  gate: legacy 126 vs production 23; empty-window guard UNCALIBRATED) and
  `tests/test_resume_fidelity.py` (flat stat keys 77 → 82 — the five new
  `reasoning.calibration.*` summary keys; differing stays 9).

Full suite: **3,756 passed, 4 skipped, 1 failed** — the failure is the env-only
`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` (no
`mujoco` installed), present before this change. `ruff check` counts unchanged
on both source files (pre-existing findings only), `ruff format` clean on the
three touched/created test and probe files; `mypy` reports only the pre-existing
`Action` name error in `delegation.py::check`.

## Design notes

- **Default stays lifetime.** `compute_ece()` with no argument is untouched, so
  the reliability map (`reliability_diagram`), `calibrate_confidence`,
  `compute_mce`, `adjust_weights` and `is_overconfident` keep their lifetime
  semantics. Only the gate's authority read moved — a separate behavioural
  change (pillar/mneme consumers, DEP-061 estimator convention) would have its
  own exit question and is not smuggled in here.
- **Equal below one window is the safety property.** The windowed path builds
  its own counts from `_predictions` with the same edges and midpoint; for any
  stream shorter than `window_size` the counts equal `_bins`, so no mode
  changes for a short stream. It is pinned as bit-equality, not `approx`.
- **Guard = `n_eff`, never `total_predictions`.** The window is the evidence
  the statistic was computed from; a guard on the counter is what let an empty
  window score `0.0` → `WELL_CALIBRATED`. Doubles without `n_eff` fall back to
  `total_predictions` so the gate cannot crash on an old wrapper.
- **Direction on the same clock.** `is_overconfident` is a lifetime property
  (`bias > 0.05` on `_bins`); reading it next to a windowed ECE would let the
  two clocks disagree. The gate compares the windowed bias against the
  calibrator's `drift_threshold`; the lifetime flag is left alone for its
  existing consumers (pillar, mneme).
- **Ties to DEP-061, not fixed by it.** The windowed ECE still uses the bin
  midpoint, so a perfect conf-0.9 predictor reports `0.05` on the window path
  as `0.04999999999999993` (just inside `WELL_CALIBRATED`) and a window of all
  successes at conf 0.9 reports `0.050000000000000044` (just outside). The
  estimator / threshold decision is DEP-061 and unchanged; the fix's tests use
  the calibrated 0.9 stream deliberately and one test records the boundary.

## Not done (registered, not silently skipped)

- **DEP-061** — mean-confidence estimator, re-derived WELL/MODERATE boundaries,
  `is_overconfident` against a noise band. Deliberately untouched: the windowed
  path keeps the midpoint convention.
- **DEP-060 residual scope** — `is_overconfident`, `adjust_weights`,
  `calibrate_confidence`, `compute_mce` still read the lifetime histogram, and
  `cognition/pillar.py` (5 sites) and `mneme/hierarchical.py` still guard on
  `total_predictions`. Moving those to the window is a second change with its
  own exit question (their tests pin lifetime numbers).
- **P3** — CUSUM / anytime-valid drift alarm as an extra delegation exponent:
  needs a policy decision, not started.
- **P4** — shared retention-policy object with Mneme (DEP-014): not started.
