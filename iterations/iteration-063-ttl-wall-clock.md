# Iteration 063: TTL is measured on a persisted wall clock — a reboot can no longer rewind it, and an expired read is an eviction (DEP-059)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A, state 0 → 1)
**Depends on**: `research/cache-coherence-calibration.md` §3.5, §5.1 (rules R3/R4),
`examples/cache_coherence_probe.py` cell H, iteration-045/046 (the caches),
DEP-057 (still open: three definitions of `certified`)
**Advances**: closes DEP-059. TTL is now `now − measured_at > ttl`, evaluated against a
wall-clock epoch that is the only stamp written to disk; `cached_at` (monotonic) stays
in-process and is never serialized. A pre-fix payload carrying only a monotonic stamp
is *refused* (treated as expired) whenever a TTL is set. An expired entry removed on
read is counted in `stats.evictions`.

## Summary

Cell H of the direction-12 probe measured the bug: both `CalibrationCacheEntry` and
`UnifiedCacheEntry` defaulted `cached_at` to `time.monotonic()`, `to_dict()` wrote it,
and `is_expired` compared `(time.monotonic() − cached_at) > ttl`. Monotonic is per-boot.
A file written by a previous, longer-lived boot reads as a **negative age**, so
`is_expired` stays `False` until the clock catches up — TTL is a same-boot-only
guarantee presented as a durability guarantee. In the same cell an expired `get()`
deleted the entry, incremented `misses`, and left `evictions` at 0, so a following
`evict_expired()` returned 0.

Measured after this change (`python examples/cache_coherence_probe.py --cell H`):

| quantity | before | after |
|---|---|---|
| key written to `entry.json` for the write time | `cached_at` (monotonic) | **`measured_at`** (epoch) |
| `cached_at` serialized | yes | **no** (`stored_entry_keys` = `certified, kernel_path, measured_at, metadata, ttl`) |
| 24 h-old entry after a restart | loaded, age −86 400 s, treated fresh | **expired** (`get() is None`) |
| pre-fix payload (monotonic `cached_at` in the future, `ttl=60`) | treated as fresh | **refused** (`legacy_monotonic_stamp_refused True`) |
| `core.stats` after an expired `get()` | `misses 1, evictions 0` | **`misses 1, evictions 1`** |
| `evict_expired()` after that read | 0 (entry already gone) | 0 (same; the count was moved into `get`) |
| clock injection | none (tests slept) | **`get/has/evict_expired(now=…)`** |

The exit question DEP-059 posed: after rewriting `entry.json`'s stamp to a previous
boot's value, does a fresh cache report the entry as expired (or refuse the stamp) instead
of fresh, and does `stats.evictions` count an on-read expiry? **Yes to both** — the
pre-fix payload is refused, the 24 h-old wall-clock entry expires, and the stats after an
expired read are `{hits: 0, misses: 1, evictions: 1}`.

## What changed

- `isonome/core/calibration_cache.py`:
  - `CalibrationCacheEntry.measured_at: float | None = field(default_factory=time.time)`
    (after `ttl`, so positional construction is unchanged). `cached_at` documented as
    in-process only.
  - `is_expired_at(now: float) -> bool` — the single rule: `ttl is None → False`;
    `measured_at is None → True` (a monotonic-only stamp cannot prove age);
    else `(now − measured_at) > ttl`. The `is_expired` property is now
    `is_expired_at(time.time())` so existing readers keep working.
  - `to_dict()` writes `measured_at`, not `cached_at`; `from_dict()` reads
    `measured_at=d.get("measured_at")` (absent → `None`, the legacy branch) and still
    accepts a legacy `cached_at` for the in-process field.
  - `get(key, certified_only=False, now=None)`, `has(key, now=None)`,
    `evict_expired(now=None)`. An expiry on the read path increments `evictions` in
    addition to `misses` (the entry really was removed from the store).
- `isonome/core/unified_calibration_cache.py`: the same entry contract
  (`measured_at`, `is_expired_at`, `to_dict`/`from_dict`), and `get`/`has`/`evict_expired`
  take `now=`. Persistence was the case that mattered: `_load_from_disk` restores
  `measured_at` verbatim and `is_expired_at` is what `get`/`has` now call.
- `examples/cache_coherence_probe.py` cell H rewritten to measure the fixed behaviour:
  keys present in `entry.json`, same-boot expiry, the 24 h "reboot", the pre-fix
  monotonic-only payload, an injected-clock hit/miss pair (`now=1030` hits, `now=1100`
  misses for a 60 s TTL written at 1000), the core round-trip, the eviction counters,
  and the calibrator retention numbers (unchanged: 200-window, 255 all-time bins,
  ECE 0.030392).
- Tests: `tests/test_ttl_clock.py` (new, 31 tests) pins the contract for both entry
  classes (parametrized), core `get/has/evict_expired` with an injected clock, the
  eviction count after an expired read, the `t0 − 2·ttl` round-trip through
  `from_dict`, and the on-disk restart path (fresh `UnifiedCalibrationCache(root_dir=…)`
  on a directory whose `entry.json` is 24 h old / legacy-only). `tests/test_cache_coherence_probe.py`
  `TestTtlClock` re-pinned to the new cells (8 tests) and `TestTtl`
  `test_core_expiry_on_read_counts_an_eviction` (was `…does_not_count_an_eviction`).

## Decisions (and what was rejected)

- **Two stamps, one serialized.** `measured_at` is what a file can carry; `cached_at`
  is kept because in-process readers and tests use it, but serializing it is what caused
  the bug. `to_dict()` no longer writes it.
- **Absent `measured_at` + a `ttl` → expired.** The alternative (treat as fresh, i.e.
  the old behaviour) is the bug; the other alternative (raise on load) would make a
  cache directory unreadable after an upgrade. Refusing the entry is the conservative
  reading of "cannot prove age", and it only applies when a TTL is set — a legacy entry
  with `ttl=None` still loads (`loaded.measured_at is None`).
- **`now` is a parameter, not a global clock object.** No clock plumbing through
  constructors, no monkeypatching in tests, no sleeping.
- **Eviction counting on the read path** (DEP-059 scope item 2) counts both `get` and
  `has`: both delete the entry, so counting only one would make the counter depend on
  which method asked.
- **Did not** give the praxis cache a TTL, did not add expiry threads, did not change
  the default `ttl=None`, did not touch DEP-056/057/058. `evict_expired()` still returns
  0 after a read that already removed the entry — that is the entry being gone, not an
  uncounted eviction.

## Verification

- `python -m pytest -q -p no:randomly` — **3,633 passed, 4 skipped, 1 failed**
  (the failure is the env-only `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`;
  no mujoco/jax in the sandbox), 86 s. Baseline before this change: 3,556 passed.
- `python examples/cache_coherence_probe.py --cell H --json`:
  `unified_entry_json_carries_wall_clock_measured_at True`,
  `stored_cached_at_key "measured_at"`, `monotonic_cached_at_serialized False`,
  `same_boot_expiry_on_read True`, `reboot_entry_treated_as_fresh False`,
  `legacy_monotonic_stamp_refused True`, `injectable_clock_hit_at_next_minute True`,
  `injectable_clock_miss_past_ttl True`, `core_restored_measured_at_equals_original True`,
  `core_stats_after_expired_get {hits 0, misses 1, evictions 1, puts 2}`.
- ruff: error count on the two core modules is back to the pre-change 32 (no new class
  of finding; `ruff format --check` clean on all five touched files); mypy clean on both
  core modules.

## What is not claimed

- No production caller sets a TTL on either calibration cache (`grep -rn "ttl=" isonome/`
  finds only `llm/cache.py` and the two `from_dict` restores; the CLI's `cache put` has no
  `--ttl`), so this fixes an armed defect, not an observed staleness incident.
- DEP-057 (three definitions of `certified`, shadow `CertifiedPolicyPackage`), DEP-058
  (re-calibration overwrites a certified entry in place) and DEP-056 (no coherence link
  to the live calibrator) remain open; this change did not touch certification or
  revisions. DEP-056's `CoherenceReport` still needs the `age_s` field it asked for, which
  can now be `now − measured_at` for both caches.
