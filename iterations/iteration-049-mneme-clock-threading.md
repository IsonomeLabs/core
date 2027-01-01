# Iteration 049: the injected clock reaches every Mneme mutator (DEP-023)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-040 (DEP-015 — incremental decay, `consolidate(now=...)`), DEP-023 (registered defect), DEP-022 (the interference probe whose cell E found it)
**Advances**: DEP-023 — `recall(now=...)` exists and the exit question is answered (no protection left once the clock is honest). Registers DEP-024 (no clock on `store()`).

## Summary

DEP-015 made `consolidate(now=...)` driveable, but `recall()` had no clock:
`entry.access()` fell through to `time.time()` and `forget()` then stamped
`last_decayed = max(anchor, t)`. On an injected clock t0 = 1000.0 the accessed
entry's `last_decayed` was **1798784822** (wall clock), not 11800, so the next
`consolidate(now = t0 + 4 h)` charged it **zero** elapsed time while its peers
were charged an hour: **0.973874 vs 0.925875**, a **+0.048** difference
manufactured by the harness. That is the exact signature reconsolidation
predicts (retrieval protects a trace) on a store that has no such mechanism.

Fixed: `recall(query, ..., now=...)` threads the clock into `entry.access(now)`.
The audit DEP-023 asked for (PITFALL: a fake clock only works if every entry
point that stamps time honours it) found the same defect class on the rehearsal
paths — `rehearse()` and `rehearse_by_tags()` had no clock at all, and
`rehearse_due_candidates(current_time=...)` accepted one and dropped it before
calling `rehearse()` — and those are fixed in the same change.

**Exit question answered: no.** On a fully driven clock the retrieval-practice
paradigm shows no protection that the framework's own rules do not predict.
Practice x6 lifts Rp+ by the documented +0.03/access (clipped at 1.0), Rp- and
Nrp stay **bit-identical**, the RIF signature stays **0.000000000000**, and the
gap between an accessed entry and a peer after one hour is *exactly*
`0.03 x decay` — the boost carried through the same decay as everyone else
(spurious component `0.000000000000`). The +0.048 was the artifact; removing it
reveals the same answer DEP-022 gave at the strength level: Mneme has no
interference term.

## Problem

DEP-023's evidence, restated on the probe (`examples/interference_probe.py`,
cell E, pre-fix):

| quantity | pre-fix |
|---|---|
| injected clock at recall | 11800 |
| accessed `last_decayed` | 1798784822 (wall) |
| accessed strength @ t0+4 h | 0.973874 (boost, never decayed) |
| peer strength @ t0+4 h | 0.925875 |
| gap | **+0.048** = 0.03 boost (undecayed) + 0.018 peer decay asymmetry |

The failure is silent and asymmetric: the one entry the probe touched stops
decaying relative to every other entry, so the probe's manipulated variable
becomes "which entries were accessed" and the artifact looks like a result.
Any fake-clock retrieval-practice probe written the way DEP-015's own tests
drive time would have "confirmed" reconsolidation on a store with no mechanism.

Second defect, found by the audit DEP-023's own PITFALL prescribes:
`rehearse_due_candidates(current_time=t)` computed due-ness at the injected
clock and then called `self.rehearse(entry.id)`, which stamped wall time — the
rehearsal landed in the future of the driven timeline, and the next
consolidation charged it nothing.

## What was built

`isonome/mneme/hierarchical.py` (no behaviour change when no clock is given):

1. `recall(query, *, max_results=10, tier_filter=None, now=None)` — passes
   `now` to `entry.access(now)`; `last_accessed` and `last_decayed` are
   stamped with it. Default `None` → wall clock, exactly as before.
2. `rehearse(entry_id, *, boost=None, now=None)` — `entry.rehearse(...,
   current_time=now)`.
3. `rehearse_by_tags(tags, *, boost=None, now=None)` — forwards `now` on all
   four calibration branches (overconfident / underconfident / well-calibrated
   / default).
4. `rehearse_due_candidates(*, current_time=None, boost=None)` — forwards
   `current_time` into `rehearse(now=...)`.

`recall_by_tags` was audited and *not* changed: it reads strength and ranks,
it never calls `access()`, so it stamps nothing. `store()` is the remaining
stamp (it is born on the wall clock) — registered as DEP-024 rather than
silently patched, because a naive anchor clamp there breaks the promotion path
(see "What this does not do").

`examples/interference_probe.py`:

- cell **E** is now two measurements: the default path (no `now`) still stamps
  wall time, and the threaded path stamps the injected clock; the gap is
  decomposed into `boost_explained_gap` and `spurious_protection`;
- cell **G** (new) runs the whole retrieval-practice paradigm on a driven
  clock (study at t0, practice at t0+3 h via `recall(now=...)`, test at
  t0+4 h) and reports Rp-/baseline residuals after the peer decay factor,
  the gap, and the spurious component.

## Measured

`python examples/interference_probe.py`:

| cell | field | value |
|---|---|---|
| E | accessed `last_decayed` | 11800 (= t0+3 h, `clock_honoured=True`) |
| E | default recall (no `now`) still wall-stamps | `True` |
| E | accessed 0.943874 → 0.955303 vs peer 0.925875 | gap **+0.029428** |
| E | boost-explainable gap | **+0.029428** |
| E | spurious protection | **+0.000000000000** |
| G | Rp- residual after decay | [0.0, 0.0, 0.0, 0.0] — bit-identical |
| G | baseline residual after decay | all 0.0 — bit-identical |
| G | gap vs boost | +0.055055 vs +0.055055 |
| G | spurious protection | **+0.000000000000** |
| B | RIF signature @ 0 h / 1 h / 24 h | **+0.000000000000** (unchanged, 7 d pruned) |
| A | Rp+ delta x6 | **+0.056126** (unchanged) |
| C | rival strength | 0.943874 → 0.943874 (unchanged) |

### Readings

- **The +0.048 was exactly two artifacts added: the undecayed boost and the
  peer's decay the accessed entry skipped.** Post-fix the accessed entry's
  decay ratio equals its peers' to 1e-12, and the remaining gap is the
  documented +0.03 access boost carried through that same decay. Nothing about
  the strength policy changed: `min(1.0, s + 0.03)` is untouched, and at
  strength 1.0 practice is still a no-op (cell D).
- **The exit question is answered NO, and the prediction held.** DEP-023
  predicted "no — the +0.048 gap goes to 0 and the truth is visible". Precisely:
  the *spurious* component goes to 0; the gap that remains is the boost the
  framework documents, not a protection effect. Combined with cell B's RIF
  signature being 0.0 at every delay, a fake-clock replication of a
  retrieval-induced-forgetting paradigm on Mneme still finds no interference.
- **A rehearsal under an injected clock was broken in two ways.** Beyond
  `rehearse_due_candidates` dropping its clock, `rehearse(entry_id)` with no
  clock stamped wall time into `last_rehearsed` *and* `last_decayed`, so a
  rehearsed entry became immortal relative to the timeline. The default is
  unchanged (wall clock) but a caller driving time can now stay on it.

## A defect found while fixing this (and why the clamp was not shipped)

The obvious defensive move — `last_decayed = max(t, anchor)` in
`access()`/`rehearse()` so an out-of-order clock can never move the anchor
backwards (the invariant `forget()` already enforces) — was implemented and
**reverted**, because with `store()` having no clock it breaks entries at
promotion: a freshly stored entry's `last_rehearsed` is wall time (~1.7e9), so
`max(t0, anchor)` pins a promoted entry's decay anchor to the wall clock
forever, and every cell of the probe read strength 1.0. The clamp is only safe
once an entry can be *born* on the injected clock. Registered as **DEP-024**:
`store()` takes no clock, so `created_at` / `last_accessed` / `last_rehearsed`
of a fresh entry are wall time and any fake-clock experiment must back-date
them (the probe's `_rewind`). Contract until then: an injected clock must be
monotone; `access(t)`/`rehearse(t)` stamp `t` as given, which the tests pin
explicitly (`TestClockContract`).

## Tests

23 new tests in `tests/test_mneme_clock_threading.py`:

- `TestRecallHonoursTheClock` (7): injected clock stamped into returned *and*
  stored entry; no wall clock leaks; default (`now=None`) still wall-stamps
  within 60 s of `time.time()`; the +0.03 boost unchanged and clipped at 1.0;
  five recalls at one timestamp anchor where one recall does; a recall then a
  consolidation at the same clock charges nothing.
- `TestRecalledEntryDecaysWithItsPeers` (3): the accessed entry's decay ratio
  equals a peer's to 1e-12; the gap is exactly `0.03 x decay`; a wall-clock
  recall on an injected store still reproduces the old artifact (the confound
  is now an explicit caller error, not a silent default).
- `TestClockContract` (2): a backwards clock moves the anchor (documented, no
  clamp — DEP-024); a fresh `store()` entry is born at wall time.
- `TestRehearsalPathsThreadTheClock` (8): `rehearse(now=)` stamps
  `last_rehearsed`/`last_decayed` and keeps the +0.15 boost; default wall;
  `rehearse_by_tags(now=)` stamps every matching entry and leaves others
  alone; the same for **all four** calibration branches; and
  `rehearse_due_candidates(current_time=t)` (count == entries whose
  `last_rehearsed == t`, none wall-stamped) plus its wall-clock default.
- `TestRetrievalPracticeSignatureUnchanged` (2): Rp- and baseline bit-identical
  after practice x6 on a driven clock; practice does not protect against decay.

Full suite: **2893 passed, 4 skipped, 1 failed** — the pre-existing env-only
`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` (mujoco
absent in this container). `ruff check` / `ruff format --check` / `mypy` clean
on the touched files (`isonome/mneme/hierarchical.py`,
`examples/interference_probe.py`, `tests/test_mneme_clock_threading.py`).

## What this does not do

- **No λ, no interference term, no change to `_relevance_score` weights or the
  x1.5 Specific multiplier** — DEP-022 phase 1 (`competition_report`) is still
  unstarted and untouched; the probe's cells A-D read the same numbers as
  before the fix.
- **No clock on `store()`** (DEP-024), and therefore **no anchor clamp**; a
  monotone injected clock remains the caller's contract.
- **`recall_by_tags` is unchanged** (it has no access path; audited, not
  patched). If it ever records access, it needs the same `now`.
- **Pillar paths unchanged**: `MnemePillar` calls `recall(...)` and
  `rehearse(...)` without a clock, so production behaviour is bit-identical.
- **DEP-020 P4 certificate, DEP-014 retention model, DEP-017 P2 maintenance
  budget** untouched.

## Files

- `isonome/mneme/hierarchical.py` — `recall(now=)`, `rehearse(now=)`,
  `rehearse_by_tags(now=)`, `rehearse_due_candidates` forwarding.
- `examples/interference_probe.py` — cell E rewritten (default + threaded),
  cell G added, docstring and printed output updated.
- `tests/test_mneme_clock_threading.py` — 23 tests (new).
