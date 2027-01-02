# Iteration 065: WRITE-ONCE CACHE REVISIONS — a later calibration can no longer destroy the certified artifact (DEP-058)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A; resumed after an interrupted run)
**Depends on**: direction 12 (`research/cache-coherence-calibration.md` §3.6, rules R1/R6),
iteration-063 (DEP-059 wall-clock TTL — the `revision` field sits beside `created_at` in
the same `meta.json`)
**Advances**: DEP-058 → RESOLVED. `CalibrationCache.put()` is now append-by-revision:
an occupied key archives the previous `meta.json`/`package.json` under `revisions/<n>/`,
a `revision` int is written to `meta.json`, and one line per put is appended to
`history.jsonl`. `CalibrationPipeline.run()` no longer caches an uncertified run unless
`CalibrationConfig.allow_uncertified_cache=True`. `isonome cache lookup` refuses an
uncertified hit by default (exit 4) and can read any revision with `--revision N`.

## Summary

Direction 12 (probe cell G) measured the praxis cache as a mutable single slot: `put()`
on an occupied key rewrote `meta.json`/`package.json` in place, so a certified `0.994`
package was replaced by an uncertified `0.62` one with no version, no previous copy, no
event, and no CLI view of the change. The shipped pipeline cached unconditionally, so a
re-run with a failing validator silently evicted the only good artifact for that
topology+task+VLA.

This iteration installs rule R1 (write-once revisions) and the write gate, and exposes
the revision axis on the CLI (R6 was the read side).

Measured (`examples/cache_coherence_probe.py --cell G`, certified then uncertified put
on the same key):

| quantity | before | after |
|---|---|---|
| entry files after 2 puts | `[meta.json, package.json]` | `[history.jsonl, meta.json, package.json, revisions]` |
| revisions readable | n/a | `[1, 2]` |
| revision 1 success_rate | unreachable | `0.994` |
| revision 1 certified | unreachable | `true` |
| history revisions / sources / certified | none | `[1,2]` / `[put,put]` / `[true,false]` |
| `overwrite_leaves_previous_version` | `None` | `0.994` |

Measured (`--cell I`, real pipeline, threshold 2.0 → uncertified):

| quantity | before | after |
|---|---|---|
| `uncertified_run_still_cached` | `true` | `false` |
| `uncertified_run_cache_entry_dir` | a directory | `null` |
| `uncertified_run_history` | n/a | `[]` |
| certified run history | n/a | `[{revision 1, certified true, source calibration_pipeline}]` |

Exit question answered: after a certified put and an uncertified re-put on one key,
`cache lookup --revision 1` returns the certified package (`success_rate 0.994`) and
the default lookup refuses the uncertified hit with exit code 4 and a message naming the
revision (`Cache entry revision 2 is uncertified (success_rate 0.62); pass
--include-uncertified to read it.`). The CLI reports `revision` and `revisions` in every
response. No previous revision is lost: `get(revision=1)` reads it from
`revisions/1/package.json`. Still open from the exit question: the refusal carries
revision + success_rate but **no age** — age is DEP-056 (there is no coherence link and
the entry's `created_at` is not a freshness statement), deliberately out of this change.

## What changed

- `isonome/praxis/calibration_cache.py` (+151):
  - `is_certified_package(package)` — one predicate for the praxis cache:
    `manifest.get("certified") is True` (absence is not evidence). Exported from
    `isonome.praxis`; this is *not* a new definition, it is the reading DEP-057 has to
    consolidate (the manifest field the pipeline already writes).
  - `put(..., source: str = "put")` — on an occupied key: copy `meta.json`/`package.json`
    to `revisions/<previous_revision>/`, `revision = previous + 1`, write the live pair
    (unchanged directory — the key hash is not touched), append a `history.jsonl` line
    `{ts, revision, certified, success_rate, source, key, archived_previous}`.
  - `get(key, revision=None)` — latest by default, `revisions/<n>/package.json` for an
    archived number, `None` for an unknown revision.
  - `latest_revision()`, `revisions()` (oldest first, `[]` when absent),
    `history()` (tolerant of a corrupt line — logged, skipped).
  - `_read_meta`, `_archive_revision`, `_append_history` helpers.
- `isonome/praxis/calibration/config.py` (+10): `cache_root: str | Path =
  "~/.isonome/cache"` (the pipeline hard-coded `CalibrationCache()`'s default, so no
  caller could keep a run out of the shipped cache) and `allow_uncertified_cache: bool =
  False`.
- `isonome/praxis/calibration/pipeline.py` (+46/−): `CalibrationCache(root_dir=config.cache_root)`;
  step 7 caches only `if certified or config.allow_uncertified_cache`, else logs
  `cache_write_skipped {reason: uncertified, success_rate}` (a log line, not an event —
  the event type was out of scope); `put(..., source="calibration_pipeline")`.
- `isonome/cli.py` (+42): `cache lookup` gains `--revision/-r` and
  `--include-uncertified`; an uncertified exact hit is refused (exit 4) unless the flag
  is passed; near matches are filtered to certified packages unless the flag is passed;
  response gains `revision` and `revisions`; `cache put` reports the revision it wrote
  and tags `source="cli"`.
- `examples/cache_coherence_probe.py` (+36): cells G and I extended with revisions,
  history and the `cache_root` pin (`uncertified_run_still_cached` is now false, which is
  the fix measured from the shipped write path).
- Tests: `tests/test_cache_revisions.py` (new, 341 lines, **22 tests**) — revisions,
  archives, history append-only, legacy entry without a `revision` field readable and
  archived on the next put, namespace isolation, the certified predicate (3 cases), CLI
  refusal / `--include-uncertified` / `--revision 1` / certified-latest / near-match
  filtering, and the pipeline write gate (uncertified not cached, opt-in cached at
  revision 2, certified→uncertified keeps revision 1). Pins updated where the surface
  grew: `test_cache_coherence_probe.py` (files 2→3, `revision` in meta keys, archived
  layout), `test_cli_surface_probe.py` + `tests/dashboard/test_cli_surface_viz.py`
  (options 27→29, with-short 18→19, with-default 22→23, flags 1→2),
  `test_sdk_surface_probe.py` + `tests/dashboard/test_sdk_surface_viz.py` (public
  functions 28→29, docstring coverage 0.8707→0.8712), `test_calibration_cache.py` (4).

Full suite: **3,685 passed, 4 skipped, 1 failed** — the failure is the env-only
`test_mjx_bridge_raises_without_jax` (no `mujoco` installed), present before this
change.

## Design notes

- **Revision, not a second directory.** DEP-058's suggested scope allowed
  `revisions/<n>/` *or* a timestamped package file. A numbered directory under the
  existing entry is the one that keeps the entry's identity (`<ns>/<sha256>/`) as the
  address the CLI already prints, and makes "read revision k" a path, not a search.
- **The live pair is always the latest.** `meta.json`/`package.json` stay the hot path
  so every existing reader (`cache lookup`, `find_near_matches`, `exists`) is unchanged;
  `revisions/<n>/` is the archive of *previous* revisions only. `revisions()` unions the
  archive with the live number, so a hand-edited archive cannot hide the latest.
- **A legacy entry has no `revision`.** `_read_meta` returning `{}` (or a pre-065 meta
  with no field) is read as revision 1: the next `put` archives it to `revisions/1/` and
  writes revision 2. Nothing has to be migrated; a pre-065 payload is pinned as
  readable (test).
- **`source` is a provenance label, not an authority.** `"put"` (direct API),
  `"cli"`, `"calibration_pipeline"` — recorded in `history.jsonl` so a reviewer can tell
  a hand-placed package from a pipeline artifact without a schema change.
- **Near matches are filtered too.** An uncertified revision is still the *latest* and
  therefore still the entry `find_near_matches` would return; the CLI filters the
  returned pairs rather than the search, so `--include-uncertified` shows them and the
  cache stays authoritative.
- **The write gate is on the pipeline, not on `put`.** `put()` must keep storing what it
  is told (the CLI's `cache put` stores an operator-supplied package); the defect was
  the pipeline's unconditional write. `allow_uncertified_cache=True` keeps the escape
  hatch and still writes a *new revision*, never over the certified one.

## Not done (registered, not silently skipped)

- **DEP-057** — three definitions of `certified` (core explicit field, praxis manifest
  predicate, unified inference on `sim_metrics["success_rate"]`). This change adds one
  module-local predicate in the praxis cache (`is_certified_package`) and documents
  itself as that module's reading until the consolidation lands; it deliberately does
  not unify. Probe cell C still reports
  `praxis_package_into_unified_cache_error: AttributeError ... 'is_expired_at'`.
- **DEP-056** — no coherence link / no age in the refusal (see above).
- **History is not read by any other module yet** — `history()` and `revisions()` are
  read by the CLI and the probe only; no monitor consumes them. Retention of old
  revisions is a policy that does not exist (nothing is deleted, by design).
- No `CacheRevision` event on `TensionEventLog`: the pipeline logs, the cache does not
  event. Cheap to add when a consumer wants it; not added without one.

## Repro

```bash
python examples/cache_coherence_probe.py --cell G   # revisions/history after overwrite
python examples/cache_coherence_probe.py --cell I   # pipeline gate: uncertified not cached
python -m pytest tests/test_cache_revisions.py -q   # 22 passed
python -m pytest -q                                 # 3,685 passed, 4 skipped, 1 env failure
```
