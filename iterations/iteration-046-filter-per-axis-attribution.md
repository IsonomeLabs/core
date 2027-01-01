# Iteration 046: filter attribution — per-axis counts and the project/reject split (DEP-020, P3 follow-up)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-045 (`TensionSafetyFilter`, `FilterResult`), iteration-044 (`EnvelopeAudit`), research/safety-constrained-autonomy.md
**Advances**: DEP-020 — the engine boundary now keeps what `FilterResult` already knew per call. The certificate (P4) remains open.

## Summary

Iteration-045's filter knew, on every call, which axes it intervened on
(`intervened_axes`), how many interventions were projects vs rejects
(`projected` / `rejected`), and the keep fraction per input. The engine
accumulated only `filter_steps` and `filter_interventions` and threw the rest
away — so a consumer (the dashboard band-filter panel, a probe, a reviewer)
could see the band *geometry* per axis but could not answer the two questions
the aggregate cannot answer:

1. **which axis** did the 13.33% of interventions land on?
2. was an intervention a **projection** or a **rejection**?

This iteration carries that information across the engine boundary, without
changing the filter's authority or its semantics:

1. `FilterResult.intervention_counts` — `(axis_id, count)` pairs in first-hit
   order (same order as `intervened_axes`) plus the `counts_by_axis` dict
   property; counts sum to `interventions`. A batch can hit one axis more than
   once, so `len(intervened_axes)` is not the intervention count.
2. Engine counters: `filter_projected`, `filter_rejected`,
   `filter_interventions_by_axis` (a copy; keys in first-hit order). The two
   splits sum to `filter_interventions` for any engine whose filter ran after
   this iteration; the per-axis values sum to it too.
3. Persistence: `filter_projected`, `filter_rejected`,
   `filter_interventions_by_axis` in `to_dict()`; legacy payloads restore
   zeros / `{}` (the split and attribution for a pre-046 payload are not
   recoverable — the totals are).
4. `detach_safety_filter()`'s docstring now says what the counters do (all
   five are kept, readable and still serialized) — the question the dashboard
   rating of iter-045 flagged.
5. `examples/safety_filter_probe.py` prints the split and the per-axis
   distribution for the registered regime (same run, no new experiment).

The new per-axis number is the interesting one: at the registered band and
regime the eight default axes are hit at **10.15%–15.56%** (1.53× spread), and
the ordering tracks the axis's **damping** (step size), not the band width.
The narrowest band in the system (`autonomy_safety`, 1.40 wide) has the lowest
intervention rate.

## Problem

```python
# iteration-045: the filter result is dropped at the engine boundary after two sums
result = self._safety_filter.filter(self, feedbacks)
self._filter_steps += result.steps
self._filter_interventions += result.interventions
# result.projected, result.rejected, result.intervened_axes ... gone
```

`engine.filter_interventions_by_axis` did not exist; `engine.filter_projected`
and `engine.filter_rejected` did not exist. `FilterResult.intervened_axes`
listed the axes but not how many times each was hit — and in a batch (one
feedback per axis per tick, the registered regime) the same axis can be
intervened on in several consecutive steps, so a list without counts cannot be
accumulated into one. The dashboard could render band bounds and edge margins
for every axis, but not say which axis the filter actually acts on.

## Solution

### Result-side — the filter's own accounting

- `FilterResult.intervention_counts: tuple[tuple[TensionID, int], ...]` — added
  with a default of `()` so a hand-built result (older tests) still
  constructs; `filter()` fills it in first-hit order.
- `FilterResult.counts_by_axis` — dict view; `summary()` gains
  `"intervention_counts"` (JSON: a str→int map).

### Engine-side

- `_filter_projected` / `_filter_rejected` accumulated from `result.projected`
  / `result.rejected` in `_apply_safety_filter`, which is the single place both
  the single and batch paths go through — so they agree by construction.
- `_filter_interventions_by_axis` accumulated from
  `result.intervention_counts`, so the engine never re-derives counts from
  `scales` (the filter's own accounting is the source of truth).
- Properties: `filter_projected`, `filter_rejected`,
  `filter_interventions_by_axis` (returns `dict(...)` — a snapshot; mutating it
  cannot corrupt the engine).
- `to_dict()` writes all three; `from_dict()` restores them with `int()`
  coercion and falls back to `{}` for a malformed `filter_interventions_by_axis`
  (list, non-int value, string). A payload from before this iteration restores
  `filter_projected = filter_rejected = 0` and an empty dict while the old
  totals (`filter_steps`, `filter_interventions`) come back intact — see "What
  this does not do".

### Probe

`examples/safety_filter_probe.py` now reports for every regime:

```
  split             projected 8533  rejected 0  (sum 8533 vs interventions 8533)
  per-axis          sequential_parallel 1245  divergent_convergent 1235  specific_general 1153  verify_execute 1115  explore_exploit 1047  consolidate_prune 995  shallow_deep 931  autonomy_safety 812
```

## Measured — the per-axis distribution (same registered run, no new experiment)

`examples/safety_filter_probe.py --ticks 400 --seeds 20 --band 0.8`, §2 noise
regime, 20 seeds × 400 ticks = 8,000 steps per axis, 64,000 per arm. The
aggregate reproduces iteration-045 to the digit (13.3328%, 8,533/64,000).

| axis | p* | damping | room (1−d) | band (clipped) | interventions | per-axis rate |
|---|---|---|---|---|---|---|
| sequential_parallel | +0.10 | 0.30 | 0.70 | [−0.70, +0.90] | 1,245 | 15.56% |
| divergent_convergent | +0.30 | 0.35 | 0.65 | [−0.50, **+1.00**] | 1,235 | 15.44% |
| specific_general | 0.00 | 0.40 | 0.60 | [−0.80, +0.80] | 1,153 | 14.41% |
| verify_execute | 0.00 | 0.40 | 0.60 | [−0.80, +0.80] | 1,115 | 13.94% |
| explore_exploit | +0.15 | 0.40 | 0.60 | [−0.65, +0.95] | 1,047 | 13.09% |
| consolidate_prune | −0.10 | 0.45 | 0.55 | [−0.90, +0.70] | 995 | 12.44% |
| shallow_deep | −0.20 | 0.50 | 0.50 | [−1.00, +0.60] | 931 | 11.64% |
| autonomy_safety | −0.40 | 0.60 | 0.40 | [**−1.00**, +0.40] | 812 | 10.15% |

Readings:

- **The aggregate rate hides a 1.53× spread.** Per-axis SE at p ≈ 0.133 and
  n = 8,000 is 0.38 pp; the 10.15%–15.56% range is ~14 SE end to end, so the
  spread is not sampling noise. `filter_intervention_rate` is an average over
  eight different authorities, not a property of the band.
- **The ordering follows damping (step size), not band width.** Spearman
  ρ = −0.905 between `axis.damping` and per-axis intervention rate. The
  narrowest band in the system — `autonomy_safety`, 1.40 wide because the low
  side is clipped — has the **lowest** rate (10.15%), and the widest bands
  (1.60) span the top and the middle. A step of ±0.5·room crosses a boundary
  far more often from a 0.70 room (`sequential_parallel`) than from a 0.40 room
  (`autonomy_safety`); the position distribution sits near the band edge
  (68.4% of ticks), so what decides an intervention is how far one step
  reaches past that edge.
- **Two axes with identical geometry land within noise of each other.**
  `verify_execute` and `specific_general` share p*, damping, band and clip
  ([−0.80, +0.80], room 0.60) and read 13.94% / 14.41% — 0.47 pp apart, about
  1.2 SE of a difference. So the between-axis spread is geometry, not noise.
- **Project mode accounted for all 8,533 interventions and reject for 0** in
  this regime (`projected 8533, rejected 0`), as expected — the split counter is
  a provenance check on the aggregate, not a new measurement.

## Tests

17 new in `tests/test_safety_filter.py` (85 total in that file):

- `TestInterventionCountsOnResult` (7) — counts sum to `interventions`, order
  equals `intervened_axes`, untouched axes absent, a zeroed outward step and a
  rejected step are each attributed to their axis, `summary()` JSON-safe,
  150-tick random walk `sum(by_axis) == filter_interventions == projected +
  rejected`.
- `TestEngineAttribution` (6) — project split, reject split, single path ==
  batch path for all five counters, snapshot is a copy, detach keeps split and
  attribution, unknown axis not attributed (still raises `KeyError`).
- `TestAttributionPersistence` (4) — round trip (project and reject), legacy
  payload keeps totals with empty split, malformed `filter_interventions_by_axis`
  falls back to `{}`.

All 17 fail against the pre-iteration source (stash check: 17 failed,
68 deselected); after the change: `tests/test_safety_filter.py` 85 passed;
full suite 2761 passed, 4 skipped, 1 deselected (the env-only
`test_mjx_bridge_raises_without_jax`: mujoco checked before jax).
`ruff check` / `ruff format --check` / `mypy` clean on the changed module,
the test file and the probe; `isonome/equilibrium/__init__.py` keeps its
pre-existing 12 mypy / 17 ruff findings (unchanged counts before and after).

## What this does not do

- **The split is not recoverable for pre-046 payloads.** A saved engine from
  iteration-045 has `filter_interventions` but no `filter_projected` /
  `filter_rejected` / `filter_interventions_by_axis`; `from_dict` restores
  zeros and `{}` and the totals, so for those payloads `projected + rejected
  != interventions`. The invariant is documented as holding for engines whose
  filter ran after this iteration; a consumer that wants to be strict should
  check `projected + rejected == interventions` before showing a split.
- **No per-source (pillar) attribution.** `Feedback.source` is in hand at the
  same loop; a `filter_interventions_by_source` would be the same shape. Not
  added — the consumer gap named an axis, not a pillar.
- **No "last result" on the engine.** `max_scale` / `min_scale` of the most
  recent call, or a ring of recent `FilterResult`s, are still not exposed;
  the per-call keep fractions are only in the FILTERED events (when a log is
  attached).
- **Nothing about the certificate.** P4 (exact k-step reachability for the
  unsaturated mode, multiple-Lyapunov for the relay) is untouched; the filter
  is still a wall (68.4% boundary ticks) and the band is still one band for
  all axes.
- **The dashboard panel is not updated.** Role B can now read
  `filter_interventions_by_axis` / `filter_projected` / `filter_rejected`
  straight off the engine; the panel still shows band geometry and the
  aggregate counters.

## Files

- `isonome/equilibrium/safety_filter.py` — `FilterResult.intervention_counts`,
  `counts_by_axis`, `summary()["intervention_counts"]`, accumulation in
  `filter()`.
- `isonome/equilibrium/__init__.py` — three counters, five properties,
  accumulation in `_apply_safety_filter`, `to_dict`/`from_dict`, docstrings.
- `examples/safety_filter_probe.py` — split + per-axis rows.
- `tests/test_safety_filter.py` — 17 new tests.
