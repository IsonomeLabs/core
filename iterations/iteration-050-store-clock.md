# Iteration 050: the encoding path takes a clock (DEP-024)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-049 (DEP-023 — clock threaded through every mutator), DEP-024 (registered defect: `store()` has no clock)
**Advances**: DEP-024 — `store(now=…)` / `store_batch(now=…)` / `import_from_attention(now=…)`; the interference probe drops its private `_rewind`; exit question answered YES.

## Summary

Iteration-049 made every Mneme *mutator* clockable but left the encoder on the
wall: `store()` stamped `created_at` / `last_accessed` / `last_rehearsed` with
`time.time()`, so a fresh entry was born at ~1.7e9 no matter what clock the
caller drove. Every fake-clock experiment therefore started mid-lifetime and
had to back-date entries with a private rewrite of `_episodic` — the probe's
`_rewind`, copied into the dashboard self-test, and the reason DEP-023's anchor
clamp had been reverted (a wall-born anchor cannot be clamped to an injected
clock without pinning it to the wall).

Fixed: `store(..., now=...)` stamps the three birth anchors from the clock
(`last_decayed` stays `None`, so `decay_anchor()` is the injected clock).
`store_batch(now=…)` and `import_from_attention(now=…)` forward it. The default
is unchanged — `now=None` → `time.time()` — so production callers are
bit-identical.

**Exit question answered: yes.** A fake-clock experiment is bit-reproducible
with no private back-dating. `examples/interference_probe.py` no longer treats
`_episodic` as a public API: the study is placed on `T0 = 1000.0` through
`store(now=…)` / `consolidate(now=…)` / `recall(now=…)`, and **all seven cells
return exactly the values they returned on the wall-driven timeline** (A
`strength_before` 0.943874, Rp+ +0.056126; B RIF 0.0 at 0/1/24 h; C rival
0.943874 → 0.943874, max relative lift +5.9463 %; D 0.0; E gap +0.029428 =
boost; F 12 → 13 entries; G spurious 0.0). Two runs of the probe compare equal
field-for-field except the reported `wall_clock`.

## Problem

DEP-024's evidence, restated on the encoder (`store()` before this change):

| quantity | pre-fix |
|---|---|
| `store("x").created_at` | 1798791xxx (wall) |
| `store("x").last_rehearsed` | 1798791xxx (wall) |
| `store("x").last_decayed` | `None` → anchor = wall |
| `store(now=1000.0)` | `TypeError` — no such keyword |

Consequence measured in iteration-049: the naive clamp
`last_decayed = max(t, anchor)` in `access()`/`rehearse()` pinned a promoted
entry to the wall clock (every probe entry read strength 1.0), so the clamp had
to be reverted and the contract "an injected clock must be monotone" written
down. The remaining cost was harness debt: `examples/interference_probe.py::_rewind`,
and the same idiom copied into `dashboard/server.py::_clock_self_test`
(`dataclasses.replace` on `_working`).

## What was built

`isonome/mneme/hierarchical.py` (no behaviour change when no clock is given):

1. `store(content, *, significance=0.5, source=None, tags=(), metadata=None,
   now=None)` — `created_at = last_accessed = last_rehearsed = now or
   time.time()`; `last_decayed` remains `None` so `decay_anchor()` is `now`.
   `now` is keyword-only.
2. `store_batch(items, *, source=None, now=None)` — forwards `now` to each
   `store()`.
3. `import_from_attention(content, attention_score, *, tags=(), now=None)` —
   forwards `now` to `store()` (the significance gate is untouched).

No anchor guard was added: the clamp question is answered by measurement, not
by shipping it — a wall-born entry (the default path) is still reachable and
would still be pinned (see "What this does not do").

`examples/interference_probe.py`:

- `_rewind` deleted (and the `dataclasses.replace` import with it); `_study(items,
  now=T0)` stores **and** consolidates on the injected clock; `_practice(...,
  now=…)` passes the clock to every retrieval; cells A–D and F now run
  `consolidate(now=T0 + 3 h)` instead of rewind-then-`time.time()`. No private
  attribute is touched anywhere in the file.
- Cell E's default path (`recall` with no `now`) still stamps the wall and is
  reported as `default_recall_stamps_wall_clock`.

`dashboard/server.py` (consumer surface, DEP-024 note):

- `_clock_self_test` now births its probe entry with `store(now=t0)` instead of
  `dataclasses.replace` on `_working`; new cell `store_honoured`
  (`created_at`/`last_accessed`/`last_rehearsed == t0`, `last_decayed is None`);
  `store_born_wall` now measures the **default** path (a second store with no
  `now`); `passed` requires both.
- `clocked` includes `store` → `threaded_count / threaded_total = 6 / 6`,
  `store_wall_bound` flips to `False` from the `inspect.signature` read alone.
- `dashboard/index.html`: badge `STORE TAKES A CLOCK` (the `STORE WALL-BOUND
  (DEP-024)` badge is kept only for legacy payloads), title `DEP-023 + DEP-024
  resolved`, self-test `6/6 honoured`, cell `store(now=) honoured`.

## Measured

`python examples/interference_probe.py --json`, before (wall + `_rewind`) vs
after (injected clock only):

| cell | field | before | after |
|---|---|---|---|
| A | `strength_before` | 0.943874 | 0.943874 |
| A | Rp+ delta x6 | +0.056126 | +0.056126 |
| A | Rp− / baseline | bit-identical | bit-identical |
| B | RIF @ 0 h / 1 h / 24 h | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| B | 7 d | pruned (0 of 12 alive) | pruned (0 of 12 alive) |
| C | practiced rank | 11 → 0 | 11 → 0 |
| C | rival strength | 0.943874 → 0.943874 | 0.943874 → 0.943874 |
| D | `strength_at_practice` / delta | 1.0 / 0.0 | 1.0 / 0.0 |
| E | `clock_honoured` / spurious | `True` / 0.0 | `True` / 0.0 |
| F | entries / intrusions | 12 → 13 / 0 | 12 → 13 / 0 |
| G | spurious protection | 0.0 | 0.0 |

Two consecutive runs: equal field-for-field except `E.wall_clock`.

`tests/dashboard/test_mneme_clock_viz.py` on the live demo agent: `mutators`
all six `True`, `threaded_count == threaded_total == 6`, `store_wall_bound
False`, `self_test_passed True`, `store_honoured True`, `store_born_wall True`,
epoch `wall`, 0 future anchors.

### Readings

- **The finding does not depend on the clock hack.** Every number in the
  retrieval-practice paradigm is reproduced exactly when the study is born on
  `T0` instead of back-dated from the wall. The reason is mechanical: the
  relabelled timeline is the same timeline (`3 h` of decay between study and
  practice, then a delay), and promotion is `promote(...).rehearse(boost,
  current_time)` which restamps anchors anyway. That is also why the old
  `_rewind` "worked" — it was re-creating the same offsets the clock now
  supplies directly.
- **`now` is a birth time, not an identity.** Two `store("same", now=T0)` calls
  still produce two entries (distinct ids) — DEP-027 (idempotency key) is a
  separate blocker and was not touched; deduplicating here would change
  memorization semantics.
- **The clamp is still not shipped, and now the reason is explicit.** With
  `store(now=t0)` the rejected clamp would be a no-op for injected births, but
  the production default still births on the wall: `max(t0, created_at)` for
  such an entry reads ~1.7e9 and would charge it zero elapsed time forever.
  Pinned in `TestNoAnchorClamp` as `max(T0, entry.decay_anchor()) > WALL` vs
  `got[0].last_decayed == T0`.

## Tests

24 new tests:

`tests/test_mneme_store_clock.py` (16):

- `TestStoreHonoursTheClock` (5): `store(now=t0)` stamps the three anchors and
  leaves `last_decayed` unset (anchor == t0); no wall leak; default still wall
  within 60 s; `now` keyword-only; two stores at one clock are still two
  entries.
- `TestEncodingPathsForwardTheClock` (4): `store_batch(now=)` stamps every
  entry; default wall; `import_from_attention(now=)` stamps; reject path
  unchanged.
- `TestDrivenExperimentNeedsNoPrivateAccess` (4): a full
  study→consolidate→recall→consolidate timeline has no wall stamp in any tier;
  promotion keeps `created_at`/`last_decayed`/anchor at t0; 3 h of injected
  decay equals `2^(-3h/(86400·1.5))` (promotion's one rehearsal) to 1e-12; two
  runs of the driven experiment compare equal as exact floats.
- `TestNoAnchorClamp` (3): a backwards access still moves the anchor; a clamp
  would pin a wall-born entry; for an injected birth `max(t, anchor) == t`.

`tests/test_interference_probe.py` (8): no `_rewind` / no `dataclasses` / no
`._episodic` in the probe source; `_study` stamps every entry on `T0`;
facilitation-only numbers unchanged; RIF 0.0 at three delays; blocking is rank
not strength; clock confound gone with the default path still wall; driven
clock shows no protection (spurious 0.0); two runs match exactly.

Full suite: **2950 passed, 4 skipped, 1 failed** — the pre-existing env-only
`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` (mujoco
absent in this container). The four updated dashboard expectations in
`tests/dashboard/test_mneme_clock_viz.py` are part of this change (the contract
they asserted was DEP-024-open).

## What this does not do

- **No anchor clamp.** A wall-born entry accessed on an injected clock would
  still be pinned; the contract stays "an injected clock must be monotone".
  `access()` / `rehearse()` still stamp `t` unconditionally.
- **No idempotency key / content-hash dedup** (DEP-027) and no change to
  `content_hash()`'s 0 call sites.
- **No event-log identity** (DEP-025) and no fleet cut descriptor (DEP-026).
- **No `recall_by_tags` clock** (it has no access path) and no change to
  `forget()`, `consolidate()`, `promote()`, the +0.03/+0.15 boosts, or
  `FORGET_THRESHOLD`.
- **Pillar paths unchanged**: `MnemePillar` calls `store(...)` without `now`, so
  production behaviour is bit-identical.

## Files

- `isonome/mneme/hierarchical.py` — `store(now=)`, `store_batch(now=)`,
  `import_from_attention(now=)`; DEP-024 comment on the reverted clamp.
- `examples/interference_probe.py` — `_rewind` removed; study/practice on
  `T0`/`T0+3 h`.
- `dashboard/server.py` — self-test births on `store(now=t0)`, `store_honoured`
  cell, `store` in the threaded set (6/6).
- `dashboard/index.html` — badges, title, cells, note.
- `dashboard/README.md` — CLOCK CONTRACT section updated.
- `tests/dashboard/test_mneme_clock_viz.py` — 4 expectations updated.
- `tests/test_mneme_store_clock.py` (new, 16 tests).
- `tests/test_interference_probe.py` (new, 8 tests).
