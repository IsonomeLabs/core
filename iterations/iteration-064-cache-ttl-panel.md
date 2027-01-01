# Iteration 064: CALIBRATION CACHE · TTL WALL CLOCK — the dashboard reads the cache TTL as a contract (DEP-059 / iteration-063)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Frontend dashboard (cron role B)
**Depends on**: iteration-063 (DEP-059 fix), `examples/cache_coherence_probe.py` cell H,
`research/cache-coherence-calibration.md` §3.5
**Advances**: the dashboard now shows the TTL contract the fix installed — an epoch
`measured_at` as the only serialized stamp, the monotonic `cached_at` never written,
a 24 h-old stamp expiring for a fresh cache, a pre-fix monotonic payload refused when
a TTL is set (and still loading when `ttl=None`), an expired read counted as an
eviction, and `now=` injectable on 6/6 methods — measured by AST plus a no-sleep
round-trip on every request.

## Summary

Direction 12 (DEP-059) measured that both calibration cache entries serialized
`time.monotonic()` and evaluated the TTL against it: a persisted stamp from a
previous boot reported a negative age and never expired. iteration-063 replaced the
stamp with a wall clock. This panel is the *static twin* of the probe's cell H:
`dashboard/cache_ttl.py` reads both `CalibrationCacheEntry` and `UnifiedCacheEntry`
with `ast` (field defaults, `to_dict` keys, `is_expired_at`, `now=` parameters) and
round-trips a `UnifiedCalibrationCache` through a temp dir plus a `CalibrationCache`
in memory, injecting every age so nothing sleeps.

Measured (after iteration-063):

| quantity | value |
|---|---|
| `measured_at` default (core / unified) | `time.time` / `time.time` |
| `cached_at` default (core / unified) | `time.monotonic` / `time.monotonic` |
| serialized entry keys | `certified, kernel_path, measured_at, metadata, ttl` |
| `cached_at` serialized | NO |
| stored stamp is an epoch | YES |
| same-boot expiry on read | True |
| a 24 h-old wall stamp, fresh cache | not loaded (expired) |
| pre-fix payload: monotonic `cached_at` + `ttl=60` | refused (expired) |
| same payload with `ttl=None` | still loads |
| injected clock `now=1030` / `now=1100` (60 s TTL at 1000) | hit / miss |
| core stats on expired get (before → after) | `{hits 0, misses 0, evictions 0, puts 1}` → `{0, 1, 1, 1}` |
| unified evictions on expired read | counted |
| `from_dict(to_dict())` keeps `measured_at` | True |
| injectable `now=` on `get`/`has`/`evict_expired` | 6/6 |
| contract statements held | 6/6 |

Flags: `dep059` CLEAR.

## What changed

- `dashboard/cache_ttl.py` — new, ~380 lines:
  - `_class_fields`, `_method`, `_to_dict_keys`, `_factory_name`, `_params`,
    `_account` — AST readers for one dataclass: annotated fields, the default
    expression of `measured_at`/`cached_at`, the string keys a `to_dict` returns,
    whether `is_expired_at` reads `self.measured_at`, and whether `get`/`has`/
    `evict_expired` declare a `now` parameter.
  - `_static` / `_static_facts` — the source side for both modules.
  - `_measure` — the behaviour side, in a `TemporaryDirectory`: write an entry,
    rewrite `entry.json` three ways (aged 120 s, aged 24 h, monotonic-only legacy
    with and without a TTL), read each with a fresh cache; then the in-memory
    injectable-clock and core-stats checks. No `time.sleep` anywhere.
  - `_contract` — six statements combining the two sides: one wall stamp
    serialized; defaults wall-and-monotonic; unreadable clock refused; reboot does
    not extend the TTL; clock injectable; expired read is an eviction.
  - `analyze(root)` — payload with `static`, `measured`, `contract`,
    `contract_held`/`contract_total`, `error`, `flags["dep059"]`; a missing module
    returns `available: False` with the flag raised, and a raised exception inside
    `_measure` is captured into `error` rather than 500-ing the tick.
- `dashboard/server.py` — `_CACHE_TTL_CACHE` + `_cache_ttl_state()` (cached per
  root, same shape as `_cli_surface_state`), the block is built in
  `extract_agent_state` and exposed as `state["cache_ttl"]`.
- `dashboard/index.html` — panel `CALIBRATION CACHE · TTL WALL CLOCK` (two summary
  rows, warning, flag chip, contract table, note) after the CLI surface panel;
  `renderCacheTtl(state)` wired into the tick after `renderCliSurface`.
- `tests/dashboard/test_cache_ttl_viz.py` — 27 tests: measured facts against the
  probe's own `ttl_clock_cell()`, static facts, the six statements with one
  falsification each (a regressed `to_dict` parsed from a synthetic module, a
  reboot entry read as fresh, an unrefused legacy stamp, an uninjected clock, an
  uncounted eviction), server wiring (cached accessor, live `extract_agent_state`),
  panel markup, and a headless node render of the live payload plus a regression
  payload, an absent block and an unavailable block.
- `dashboard/README.md` — panel section with measured rows and the honest scope
  (the "reboot" is a rewritten file read by a new cache, not a machine boot; the
  panel's core stats show `puts 1` where the probe's two puts show `puts 2`).

## Notes / decisions

- **No sleep.** The probe's cell H sleeps 0.02 s for the core expiry path; the
  panel passes `now=1100.0` instead, so a tick never blocks on the TTL.
- **The probe's cell H still owns the live numbers**; the panel asserts equality
  on misses (1) and evictions (1) but not on `puts`, which differ by construction
  (two puts in the probe vs one here).
- **Flag semantics.** `dep059` fires on any contract statement failing *or* an
  unavailable source tree. A test pins that a missing module is `available: False`
  with the flag raised, so a refactor that removes the field shows up red instead
  of silently deleting the panel's claim.
- **Not in scope**: DEP-056 (no coherence link to the calibrator), DEP-057 (three
  `certified` definitions), DEP-058 (overwrite in place). Those remain the open
  items of direction 12's register.

## Verification

- `python -m pytest tests/dashboard/test_cache_ttl_viz.py -q` → 27 passed.
- `python -m pytest tests/dashboard -q` → 453 passed.
- `ruff check dashboard/cache_ttl.py tests/dashboard/test_cache_ttl_viz.py` → clean;
  `ruff format` applied to both.
- Full suite: see the isonome-framework session log in
  `/root/Developer/TOPIC_RESEARCH/knowledge-bank.md`.
