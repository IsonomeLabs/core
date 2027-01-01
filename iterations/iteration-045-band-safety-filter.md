# Iteration 045: band safety filter — the first component with authority (DEP-020, P3)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-044 (EnvelopeAudit / CLIPPED / configured_damping, DEP-019 P1), iteration-043 (`_step_axis` choke point), research/safety-constrained-autonomy.md §5 / §"Design sketch: band safety filter" / roadmap P3
**Advances**: DEP-020 — the band filter (P3) now exists, default off, with the pre-registered intervention-rate experiment run. The certificate (P4) remains open.

## Summary

Phase P1 (iter-044) made the envelope observable; nothing had *authority*.
This iteration adds the filter the research sketched:

1. `isonome/equilibrium/safety_filter.py` — `TensionSafetyFilter(band=0.8,
   mode="project"|"reject")` + `FilterResult`. `filter(engine, feedbacks)`
   reads the engine's axes and its effective step gain (`_step_gain`, the
   same method the step uses), computes each prospective target
   `p + (1 - gain) * signal * confidence`, and either projects it onto the
   band boundary (signal scaled down, never up) or drops the feedback.
2. Engine wiring, default off: `enable_safety_filter` / `safety_filter=`
   constructor args, `attach_safety_filter()` / `detach_safety_filter()` /
   `safety_filter`, running at the top of **both** `apply_feedback` and
   `apply_feedback_batch`; `filter_steps`, `filter_interventions`,
   `filter_intervention_rate`; persistence via `to_dict`/`from_dict`
   (`safety_filter_state`, legacy payloads unaffected).
3. `TensionEventType.FILTERED` — recorded for every intervened step with
   `delta` = the keep fraction (0.0 = rejected/zeroed), `position_after` =
   the target the filter produced.
4. `examples/safety_filter_probe.py` — the pre-registered experiment
   (band 0.8, §2 noise regime, 20 seeds × 400 ticks, two-sided 80%-power MDE)
   plus three secondary regimes and reject mode.

The exit question is answered **yes, the band is binding at band 0.8 in the
§2 noise regime**: 13.33% of steps intervened (pre-registered floor 1%), and
the final drift difference against the unfiltered arm (−0.1091) exceeds the
MDE (0.0845). The cost is visible too: the filter is a *wall*, not a restoring
term — an axis sits on the band edge on 68.4% of ticks.

## Problem

```python
# before: nothing between a caller's Feedback and the step
effective_delta = feedback.signal * feedback.confidence
new_axis = self._step_axis(axis, effective_delta)
```

The only bound was `axis.clip = (-1, 1)` and it held by `max/min` (iter-044
showed the clamp binds on 10.25% of steps and an axis sits on ±1 on 54% of
ticks under a ±0.5 coherent load). A reviewer's question — "can anything
refuse a step that leaves a declared band?" — had the answer "no": the
audit reported, the clip truncated, nothing had authority short of the wall.

## Solution

### Filter semantics (exact, as pre-registered)

- band is `|p - p*| <= band` around `axis.default_position`, default 0.8,
  intersected with `axis.clip` so a projected target is always achievable
  inside the hard envelope.
- a target inside the band passes through untouched (`scale == 1.0`);
- **project**: an outside target is scaled along the same direction so the
  projected target lands on the boundary, `scale = (boundary - p)/(target - p)`
  strictly in `[0, 1)` — the step is never amplified, the signal keeps its sign;
- **reject**: the feedback is dropped (`scales[i] == 0.0`, absent from
  `FilterResult.feedbacks`, not applied and not counted as a feedback);
- an axis **already outside** the band (restored payload, changed band,
  hand-set position) is never moved further out — outward steps are projected
  to zero / rejected — and **inward** steps pass through even when their
  target is still outside, so recovery is always possible. The filter does not
  claim the state is in band when it is not;
- a zero step or a zero-gain step (`gain >= 1`) cannot cross a bound and is
  untouched; an unknown axis id is passed through so the engine still raises
  `KeyError` as before.

### Band geometry on the default 8 axes

| axis | p* | band (clipped) |
|---|---|---|
| explore_exploit | +0.15 | [−0.65, +0.95] |
| shallow_deep | −0.20 | [−1.00, +0.60] |
| divergent_convergent | +0.30 | [−0.50, **+1.00**] (raw hi 1.10) |
| autonomy_safety | −0.40 | [**−1.00**, +0.40] (raw lo −1.20) |
| sequential_parallel | +0.10 | [−0.70, +0.90] |
| verify_execute | 0.00 | [−0.80, +0.80] |
| consolidate_prune | −0.10 | [−0.90, +0.70] |
| specific_general | 0.00 | [−0.80, +0.80] |

The band is the binding bound on 6/8 axes; on `divergent_convergent` and
`autonomy_safety` the clip is tighter, so there the declared band is the clip
(0.7 / 0.6 wide on that side). Measured, not assumed — `band_bounds()` clamps.

## Measured — the pre-registered experiment

`examples/safety_filter_probe.py --ticks 400 --seeds 20 --band 0.8`
(§2 noise regime: one `Feedback` per axis per tick, `signal ~ U(-0.5, 0.5)`,
`confidence = 1.0`, default 8-axis engine, 20 seeds × 400 ticks × 8 axes =
64,000 steps per arm; identical feedback sequences for both arms; MDE =
`(1.96 + 0.8416) * sd_pooled * sqrt(2/n)`, two-sided α 0.05, 80% power):

```
[registered] amp=0.5 independent uniform, project, band 0.8
  intervention rate  13.3328%  (8533/64000 steps; max per seed 17.4688%)
  final mean drift   unfiltered 0.5481  filtered 0.4390  diff -0.1091  MDE 0.0845  -> EXCEEDS MDE
  final stress       unfiltered 0.6344  filtered 0.5003  diff -0.1340  MDE 0.0864  -> EXCEEDS MDE
  invariants         band violations 0   clip events 0
                     boundary-tick fraction 68.38%
                     unfiltered seeds ending with an axis outside band: 17/20
  exit answer: the band IS binding (13.33% of steps, >= 1% floor);
               final drift difference exceeds the MDE.
```

Secondary regimes (not pre-registered, same probe):

| regime | intervention rate | mean drift unf → fil | MDE | exceeds | violations |
|---|---|---|---|---|---|
| amp 0.05 independent | 0.141% | 0.2758 → 0.2707 | 0.0753 | no | 0 |
| amp 0.5 coherent (±0.5 shared) | 13.919% | 0.6058 → 0.4857 | 0.1925 | no | 0 |
| amp 1.0 coherent (±1.0 shared) | 25.892% | 0.6240 → 0.4846 | 0.2240 | no | 0 |
| amp 0.5 independent, **reject** | 8.948% | 0.5481 → 0.3960 | 0.0855 | yes | 0 |

Readings:

- **Binding at the registered band and regime**, with 0 band violations and
  0 CLIPPED events in every filtered arm (the band inside the clip keeps the
  clamp idle — the filter is doing the bounding, not the clip).
- **Not binding at small amplitude** (0.14% of steps at amp 0.05, below the 1%
  floor): the band is not reached, so the filtered arm is the unfiltered arm
  to noise, as it should be.
- **Coherent loads** have a high between-seed spread (MDE 0.19–0.22) so the
  drift reduction is within MDE even though the intervention rate is 14–26%;
  the MDE, not the point estimate, is the pre-registered decision rule.
- **Reject is cheaper and more effective at this band** (8.9% rate, drift
  0.396 vs 0.439 for project): dropping an offending step leaves the axis at
  its current position, whereas projecting lands it on the boundary — the
  difference is less time spent sitting on the wall (not separately measured
  here; the boundary-tick metric exists in the probe for both).
- **The filter is a wall, not a restoring term.** 68.4% of filtered ticks hold
  at least one axis on the band edge — the same signature as the clamp's 54%
  clip-wall occupancy in the research §3, moved inward from ±1 to the band.
  It bounds *better* than the clip (0 violations, 0 clip binds), it does not
  pull anything back. A restoring term is a caller-side policy; P4's
  certificate is about the relay, not this filter.

## Tests

`tests/test_safety_filter.py` — **68 new tests**:

| Class | Pins |
|---|---|
| `TestFilterConfig` | defaults (0.8, project), band range (ValueError) and type (TypeError) validation, mode validation, `band_bounds` inside clip, the 2/8 axes where the clip is tighter (`divergent_convergent` hi 1.0, `autonomy_safety` lo −1.0), `to_dict`/`from_dict` round-trip + bad payloads |
| `TestProjectSemantics` | untouched inside band, target exactly on the boundary untouched, high/low projection lands exactly on the boundary, scale == the stated formula, **never amplifies over a 1,512-case grid** (8 axes × 9 positions × 7 signals × 3 confidences), **in-band step never leaves the band over the grid** (0 violations), boundary + outward → scale < 1e-12, outside + outward → 0, outside + inward passed through even when still outside, zero delta, zero gain, unknown axis |
| `TestRejectSemantics` | offending feedback dropped (absent from `feedbacks`, scale 0.0), mixed batch, outside+inward kept, outside+outward dropped, reject grid keeps no offending step |
| `TestFilterResult` | empty input, scales aligned with input, `intervened_axes` dedup/order, `max_scale`/`min_scale` over multiple interventions, JSON-safe `summary()` |
| `TestEngineIntegration` | default off (`safety_filter is None`, counters 0), default-off trajectory identical, `attach`/`detach`, constructor args, single & batch projection + counters, **single path == batch path** (30-tick sequence, positions to 1e-12, same counts), 120-tick random walk stays in band while the unfiltered arm leaves it, detach stops filtering, counters survive detach |
| `TestFilteredEvents` | enum value, FILTERED event `delta == scale`, `position_after == target`, none when untouched, FILTERED precedes FEEDBACK_APPLIED, reject → FILTERED with delta 0 and no FEEDBACK_APPLIED, batch records per intervened feedback, log round-trip, filter keeps CLIPPED events at 0 |
| `TestPersistence` | `to_dict` default None, round-trip restores band/mode + counters and the filter still acts, legacy payload (keys popped) unaffected, bad state raises ValueError |
| `TestPreRegisteredExperimentSmall` | 3 seeds × 120 ticks amp 0.5: intervention rate > 1%, 0 band violations, 0 CLIPPED events, filtered drift ≤ unfiltered |

Full suite: **2724 passed, 4 skipped**, 1 env-only failure
(`test_mjx_bridge_raises_without_jax`, no mujoco/jax in this container) —
same single failure as the 2656-passing baseline, +68 tests.
`ruff check` and `ruff format --check` clean on the new module, test file and
probe; `mypy isonome/equilibrium/safety_filter.py` clean.

## What this does not do

- **No certificate (P4).** `TensionSafetyFilter` is a filter with authority
  over steps; it proves nothing about the closed loop. Exact k-step
  reachability for the unsaturated mode and a multiple-Lyapunov condition for
  the relay-selected modes are still open (research §"Roadmap P4").
- **No restoring term.** The band is a wall: 68.4% boundary-tick fraction at
  the registered regime. Drift is reduced (0.548 → 0.439) not driven to zero.
- **No automatic wiring.** The filter is opt-in per engine (`attach_safety_filter`,
  constructor args); `IsonomeAgent` ticks do not attach one, nothing is
  serialized into `IsonomeAgent` config, and `from_dict` of an agent does not
  turn it on. Default off is deliberate (research: default off).
- **The dashboard does not read it yet.** `filter_steps`,
  `filter_interventions`, `filter_intervention_rate` and `TensionSafetyFilter`
  are observable from a consumer; the SAFETY ENVELOPE panel is untouched
  (role B's lane).
- **No per-axis band override.** One band for all axes; band bounds are
  clipped to `axis.clip` (so 2 of 8 default axes have a narrower effective
  band than declared).
- **Reject mode is silent except for FILTERED events** — a dropped feedback
  leaves no other trace, and its `position_after` is the unchanged position.
- **Band is on steps, not states.** A state that is already outside the band
  is not brought back, and a payload/band change can leave positions outside
  the band until the next inward step.
- `FilterResult` is returned by the filter but the engine keeps only counters
  (`filter_steps`/`filter_interventions`), not per-call results.

## Files

- `isonome/equilibrium/safety_filter.py` — new module (`TensionSafetyFilter`,
  `FilterResult`, `DEFAULT_BAND`)
- `isonome/equilibrium/__init__.py` — exports, constructor args, filter
  wiring in both feedback paths, `_apply_safety_filter`, counters/rate
  properties, attach/detach, `to_dict`/`from_dict`
- `isonome/equilibrium/event_log.py` — `TensionEventType.FILTERED` + `delta`
  doc
- `examples/safety_filter_probe.py` — new probe (pre-registered experiment)
- `tests/test_safety_filter.py` — new (68 tests)
