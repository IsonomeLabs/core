# Iteration 047: slow-mode axis selection moves into the framework (DEP-013)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-038 (`FleetTensionView`), iteration-042 (`AgentDescriptor`), DEP-013 in `TOPIC_RESEARCH/dependency-tracker.md`
**Advances**: DEP-013 — the framework now derives the slow-mode axis weights instead of only accepting them from a caller. The dashboard's re-implementation is deleted.

## Summary

`FleetTensionView.weighted_deviation` was only a slow-mode number if the caller
supplied `axis_weights`. The one implementation of the selection rule lived in
`dashboard/server.py::extract_fleet_state`, so every other caller (a probe, a
descriptor consumer, a test) silently degraded to a plain mean and reported
`plain_mean_equivalent=True` with no way to compute the selection itself.

This iteration moves the rule into `isonome/equilibrium/slow_mode.py`:

1. `slow_mode_weights(agents, *, axis_ids=None) -> SlowModeSelection` — per axis
   the mean reversal rate over the contributing agents, the standard median as
   the cut, `selected = rate <= median`, `1/(1+rate)` normalised over the
   selection, 0.0 elsewhere. Pure read: it never takes a snapshot and never
   touches a controller (`coupling_w` stays 0.0).
2. `FleetTensionView.from_agents(..., derive_weights=True)` — the view runs the
   derivation itself, keeps the frozen selection as `view.slow_mode`, and
   stamps `weights_source="derived_slow_mode"`. `axis_weights` and
   `derive_weights=True` are mutually exclusive (a caller decision and a
   derivation cannot both be the source).
3. `summary()` surfaces `weights_source: "derived_slow_mode"`, the selection's
   own `summary()` under `slow_mode`, and a corrected `plain_mean_equivalent`:
   **numerically** uniform weights over all axes are a plain mean, whatever the
   source, so a fresh fleet (all rates 0.0 → every axis ties → uniform 1/8
   weights) now honestly reports True. A caller map is still never
   `plain_mean_equivalent` (a map is a decision, not a default).
4. **The dashboard's rule was wrong and is now deleted.** It used the *upper*
   median (`sorted_rates[n // 2]`), which selects `n/2 + 1` axes on distinct
   rates and — in the one case where a slow subset actually exists, a clean
   4 fast / 4 slow split — selects **8 of 8** axes. Measured: 5/5 seeds on the
   control arm. It also labelled its weights `weights_source: "caller"`, which
   hid the degradation. `extract_fleet_state` now calls the helper, and
   `state["slow_mode"]` exposes the cut.
5. `EquilibriumEngine.velocity_tracker` gains a setter that registers axes the
   tracker does not already track (keeping existing history) — the fleet
   fixture and the probe needed to bind a tracker to an existing engine and
   were poking `_velocity_tracker` by hand.

## Problem

```python
# dashboard/server.py, pre-047 — the only slow-mode selection in the codebase
sorted_rates = sorted(per_axis[a]["mean_reversal_rate"] for a in axis_ids)
median_rate = sorted_rates[len(sorted_rates) // 2] if sorted_rates else 0.0
selected = [a for a in axis_ids if per_axis[a]["mean_reversal_rate"] <= median_rate]
# rates [0,0,0,0,1,1,1,1] -> index 4 = 1.0 -> every axis passes -> 8/8 selected
```

Consequences:

- Any caller without a slow-mode implementation got a plain mean that *said*
  `plain_mean_equivalent=False` (because the dashboard passed
  `weights_source="caller"`) — the flag could not be trusted.
- On a clean bimodal fleet the selection collapsed to all axes, so the "slow
  half" was the whole fleet and `weighted_deviation` was a plain mean while
  claiming to be a slow-mode aggregate.
- The rule was untested outside the dashboard's fixture and duplicated
  (dashboard + any future consumer).

## Solution

### `isonome/equilibrium/slow_mode.py`

- `SlowModeSelection` (frozen): `rates`, `counts`, `median_rate`, `selected`,
  `weights`, `n_agents`, `skipped_agents`; properties `n_axes`, `n_selected`,
  `fast_axes`, `boundary_rate`, `ties_at_boundary`, `rate_spread`,
  `clean_split`, `uniform_weights`, plus `as_weights()` and `summary()`.
- `slow_mode_weights(agents, *, axis_ids=None)`: a non-contributing agent
  (no `engine`, or no `engine.snapshot` — the `from_agents` skip rule) is
  counted in `skipped_agents` rather than raising. An agent with no velocity
  tracker contributes rate 0.0. `axis_ids` can only restrict to axes some
  engine actually has, so it cannot introduce a phantom 0.0-rate axis that
  would win the cut by default.
- Honest flags: `uniform_weights` (all axes selected, all weights equal),
  `ties_at_boundary` (how many axes share the boundary rate; 1 == unambiguous),
  `clean_split` (`ties_at_boundary == 1` and `n_selected == ceil(n/2)`).

### `FleetTensionView`

- `weights_source: str | None` and `slow_mode: SlowModeSelection | None` fields,
  carried through `aged()`.
- `from_agents(..., derive_weights=True)`; ValueError when combined with an
  explicit `axis_weights`.
- `summary()` gains `slow_mode`; `plain_mean_equivalent` is now
  `uniform_effective and weights_source != "caller"`.

### Dashboard

- `extract_fleet_state` builds the view with `derive_weights=True` and reads
  `view.slow_mode` for `selected_axes`, `median_rate`, and the per-axis
  `selected` / `slow_weight` columns. `state["slow_mode"]` is the selection's
  summary; `state["thresholds"]["median_reversal_rate"]` matches it.

## Measured — `examples/slow_mode_probe.py`

Pre-registered (declared in the probe docstring before the run): under the §2
i.i.d. noise regime (3 agents × 400 ticks × 8 axes, 20 seeds, `signal ~
U(-0.5, 0.5)`), is the per-axis selection frequency distinguishable from the
binomial null `p = mean(n_selected)/8`? χ² on df=7, α=0.05 → 14.07.

```
selection frequency: autonomy_safety .70  sequential_parallel .65
  consolidate_prune .60  divergent_convergent .55  explore_exploit .55
  shallow_deep .55  specific_general .45  verify_execute .35
n_selected distribution: {4: 14, 5: 4, 6: 2}
legacy (upper-median) n_selected: {5: 9, 6: 10, 7: 1}
ties_at_boundary: {1: 11, 2: 6, 3: 3}   clean_split: 11/20
chi2 = 3.091 (df=7, crit 14.07)  ->  NOT DISTINGUISHABLE FROM NOISE
|weighted_deviation - plain mean|: mean 0.0524  max 0.2280

Control (4 alternating ±0.5 axes vs 4 constant +0.5):
  slow axes selected 5/5; fast axes 0/5; n_selected {4: 5}
  legacy (upper-median) n_selected {8: 5}   <-- the defect
```

Readings:

- **On an unstructured fleet the slow half is sampling noise.** χ² 3.09 vs a
  critical 14.07; the selection frequency spread (0.35–0.70) is what 20 seeds
  at `p≈0.55` produce. A consumer must not read "selected" as "the slow axes"
  unless `clean_split` is true and `rate_spread` exceeds the window
  quantisation (~1/24).
- **The rule itself works.** The control separates the 4 slow from the 4 fast
  axes 5/5, 0/5 — so the null result is a finding about the fleet, not a
  broken selector.
- **The legacy cut was broken on the only structured case.** 8/8 selected on
  the control, 5–7 of 8 on noise — it could never produce a 4/4 split.
- **Even when selected, the weights barely move the aggregate** on noise
  (mean |weighted − plain| 0.052): the 1/(1+rate) weighting over rates in
  [0, 0.5] spans weights ~0.67×–1.0× of uniform, not an order of magnitude.

## Tests

30 new in `tests/test_slow_mode_weights.py`, 2 new (and 1 rewritten) in
`tests/dashboard/test_fleet_view.py`:

- `TestRule` (8) — even count selects exactly half, odd count the majority
  half, `1/(1+rate)` normalised (sums to 1.0), the clean 4/4 split selects
  exactly the 4 slow axes (the legacy defect returns 8/8), a tie across the
  middle widens the selection, all-zero rates are uniform + flagged, a single
  axis is uniform not a subset, no agents is empty not an error.
- `TestAgentAggregation` (5) — rate is the mean over contributors (not sum),
  an agent without an engine is skipped and counted, a missing tracker
  contributes 0.0, an axis missing on some agents averages over those that
  have it, `axis_ids` restricts and never introduces an axis.
- `TestRealAgents` (4) — real `IsonomeAgent` fleets: an oscillating axis is
  fast and excluded, a drifting axis is slow and selected; the public
  `velocity_tracker` setter registers missing axes only (history kept) and can
  be unbound; a feedback run produces a valid selection.
- `TestViewIntegration` (7) — `derive_weights=True` → `weights_source ==
  "derived_slow_mode"` and `view.slow_mode` set; `axis_weights` +
  `derive_weights` raises; the default path is still uniform/plain mean; a
  fresh fleet's derived weights report `plain_mean_equivalent=True`; a caller
  map stays `"caller"`; `aged()` keeps the selection and source;
  `weighted_deviation` matches the derived weights; `summary()` is
  JSON-serialisable with `slow_mode`.
- `TestSelectionSurface` (6) — `summary()` shape/JSON, `as_weights()` is a
  plain dict copy, the frozen selection rejects mutation, the helper is
  exported from the package, `fast_axes` / `boundary_rate` / `rate_spread` on
  a flat-then-split fleet.
- Dashboard: `test_dashboard_slow_weights_are_the_framework_selection` pins
  `state["per_axis"][a]["slow_weight"]` to `slow_mode_weights(...)`;
  `test_slow_mode_block_reports_the_cut` pins the block and the threshold;
  `test_framework_weighted_deviation_uses_slow_mode_weights` now asserts
  `weights_source == "derived_slow_mode"` and `plain_mean_equivalent is True`
  for the fresh (tied) fixture.

`tests/test_slow_mode_weights.py` 30 passed, `tests/dashboard/` 36 passed.
Full suite: **2793 passed, 4 skipped, 1 deselected** (the env-only
`test_mjx_bridge_raises_without_jax`: mujoco checked before jax).
`ruff check` / `ruff format --check` / `mypy` clean on `slow_mode.py`,
`tests/test_slow_mode_weights.py` and `examples/slow_mode_probe.py`.

## What this does not do

- **No relaxation-time estimate.** The research sketch ranks by relaxation
  time × perturbation frequency; what is implemented is the reversal-rate proxy
  the dashboard had, now corrected and shared. A real relaxation time would
  need a per-axis decay fit, not a sign-flip count.
- **No structural test in the framework.** The probe's χ² null is an
  `examples/` experiment, not a runtime guard; `clean_split` / `rate_spread`
  are the flags a consumer gets. Whether the view should refuse to call a
  noise-selected subset a "slow mode" is a policy decision left open.
- **No fleet controller.** `coupling_w` is still 0.0 — this is an observation
  selection, not a control input. DEP-013's design sketch mentions sharing a
  subset of axes; acting on it (coupling the fleet through the slow subset) is
  unstarted.
- **The dashboard panel does not render the new `slow_mode` block** (median,
  `clean_split`, `ties_at_boundary`, `rate_spread`) — role B can add a row next
  to `SLOW-WEIGHT DEV`, which now reads `weights_source: "derived_slow_mode"`.

## Files

- `isonome/equilibrium/slow_mode.py` — new: `SlowModeSelection`,
  `slow_mode_weights`.
- `isonome/equilibrium/fleet.py` — `weights_source`, `slow_mode`,
  `from_agents(derive_weights=True)`, corrected `plain_mean_equivalent`.
- `isonome/equilibrium/__init__.py` — exports; `velocity_tracker` setter on
  `EquilibriumEngine`.
- `dashboard/server.py` — derives weights through the framework; deletion of
  the upper-median cut; `state["slow_mode"]`.
- `dashboard/README.md` — framework surface section updated.
- `examples/slow_mode_probe.py` — new: pre-registered χ² probe + control.
- `tests/test_slow_mode_weights.py` — 30 new tests.
- `tests/dashboard/test_fleet_view.py` — 2 new, 1 rewritten.
