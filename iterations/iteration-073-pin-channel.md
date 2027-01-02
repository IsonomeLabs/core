# Iteration 073: the pin channel — age is a read-path predicate (DEP-070 resolved)

**Date**: 2027-01-02
**Status**: Complete (DEP-070 resolved; DEP-069 and DEP-071 stay open)
**Role**: Improvement (cron role A)
**Depends on**: direction 14 (`research/stale-certification-ownership.md` §1, §3),
`examples/stale_cert_probe.py` cells A–D, iteration-072 (the CERTIFICATION panel)
**Advances**: `isonome/praxis/calibration_cache.py` (`CacheEntryAge`, `entry_age`,
`is_stale`, `get(now=, max_age=)`), `isonome/cli.py` (`cache lookup --max-age
--allow-stale`, payload `age_s` / `max_age` / `stale`), `isonome/praxis/__init__.py`,
`examples/stale_cert_probe.py` (cell D `pin_channel`), `dashboard/stale_cert.py`
(`pin_channel`, `stale_is_a_read_path_predicate` contract statement, computed
`open_items`), `dashboard/index.html` (`sc-pinch`, `renderStaleCert`), `dashboard/README.md`,
`tests/test_cache_age_pin.py` (25 tests).

## Summary

Direction 14 split ownership: the **issuer** owns the claim and its expiry, the
**verifier** owns refusal as a read-path predicate, refresh is issuer-only. DEP-069
(the monitor) is the direction's gate and is still open. DEP-070 is the other half
and needs no write authority: the data `meta.created_at` already exists, and the
read path dropped it. This iteration lands that half.

A pin is not a field. It is a predicate evaluated at read time against the
revision's own `created_at`:

- `CalibrationCache.entry_age(key, *, namespace, revision, now, max_age) -> CacheEntryAge | None`
  — a frozen record `{revision, created_at, age_s, max_age, stale, reason}`.
  `reason ∈ {fresh, max_age_exceeded, no_max_age, unknown_age}`. Read-only: no
  bytes of `meta.json` / `package.json` change across the call (pinned).
- `CalibrationCache.is_stale(...) -> bool | None` — `True` past the bound, `False`
  fresh or unbounded, `None` undecidable (no entry, or a revision with no readable
  `created_at` — absence of a timestamp is not a clean bill).
- `CalibrationCache.get(..., now=None, max_age=None)` — with a bound, a stale or
  age-unknown revision returns `None`; `max_age=None` is the pre-DEP-070 read path
  verbatim (pinned byte-for-byte on the return value).
- `isonome cache lookup --max-age N [--allow-stale]` — refuses by default with
  `error: Cache entry revision 1 is stale: age 86400s exceeds --max-age 3600s; pass
  --allow-stale to read it.` (exit 4), and the JSON payload gains `age_s`,
  `max_age`, `stale`. `--allow-stale` overrides the refusal the way
  `--include-uncertified` overrides the certification refusal.
- **No field stores an owner, pin or expiry** — pinned: 12 owner tokens over
  meta ∪ manifest fields = 0, and `meta` keys are exactly the pre-DEP-070 five.

| quantity | measured |
|---|---|
| `get` signature | `(self, key, namespace, revision, now, max_age)` |
| `cache lookup` options | 31 (+2: `--max-age`, `--allow-stale`) |
| fresh entry under `--max-age 3600` | rc 0, `exact_match` present, `stale false`, `age_s < 60` |
| backdated 24 h under `--max-age 3600` | rc **4**, message names revision 1 · age 86400s · `--max-age 3600s` · `--allow-stale` |
| backdated 24 h with `--allow-stale` | rc 0, `exact_match` present, `stale true` |
| backdated 24 h without a bound | rc 0, `exact_match` present, `stale false` (pre-DEP-070 path) |
| `meta.created_at` dropped | **no** — read into `age_s`; raw `created_at` still not echoed in the payload |
| payload keys added | `age_s`, `max_age`, `stale` (plus the existing `exact_match`, `near_matches`, `revision`, `revisions`) |
| fields that could hold an owner/pin/expiry | **0** (unchanged) |
| dashboard flags | `dep070: False` (clear), `dep069: True`, `dep071: True`, `age_on_read: True`, `pin_channel_reads_age: True` |
| dashboard contract | **7/7**, statement 7 renamed `stale_is_a_read_path_predicate` |
| dashboard `open_items` | `["DEP-069", "DEP-071"]` (computed, no longer a constant) |

Exit question (DEP-070's): with an injected clock does a 24 h-old entry under a
3600 s bound refuse and does `--allow-stale` override? **Yes** — rc 4 → rc 0 with
`stale true`, measured through the real CLI on a temp cache, and the in-process
predicate agrees with the CLI (`entry_age_s 86400.0`, `get_refuses_stale true`,
`is_stale_24h true`).

## What changed

- `isonome/praxis/calibration_cache.py` (590 lines): `CacheEntryAge` (frozen),
  `entry_age`, `is_stale`, `get(now=, max_age=)`; `revision=None` resolves through
  `latest_revision()`; explicit `revision=N` reads that revision's own archived
  `meta.json`, so an old revision carries its own stamp (pinned: r1 stale, r2 fresh).
  `isonome/praxis/__init__.py` exports `CacheEntryAge`.
- `isonome/cli.py`: `cache lookup` gains `--max-age: float` and `--allow-stale`;
  the refusal branch sits after the uncertified branch; `result` always carries
  `age_s`, `max_age`, `stale`; `shown` is computed once.
- `examples/stale_cert_probe.py`: cell D `_pin_channel()` — a temp cache, one
  certified entry, four real CLI reads (fresh / backdated 24 h refused / override /
  unbounded) plus the in-process predicates; `pin_channel` in the owner cell;
  `lookup_has_allow_stale`; `cli_refusal_condition` now names both refusals.
- `dashboard/stale_cert.py`: mirrored `_pin_channel` (re-derived, not imported);
  `flags.dep070` is now the **negation** of the pin channel facts (`get` takes
  `now`/`max_age`, payload has `age_s`, `--max-age` / `--allow-stale`, refusal
  mentions age, no owner field); contract statement 7 rewritten as
  `stale_is_a_read_path_predicate`; `open_items` derived from the flags.
- `dashboard/index.html`: `sc-age` says `present, read into age_s at lookup`; new
  `PIN MEASURED` cell `sc-pinch` (rc per arm, age, payload age_s, refusal names
  age); the `DEP-070` flag badge reads `CLEAR · DEP-070 · AGE READ, PIN ON THE READ
  PATH`; contract row title updated.
- `dashboard/README.md`: the CERTIFICATION section now says DEP-070 is clear and
  describes the pin channel; the `PIN CHANNEL` surface row, `Flags`, and
  `Contract` bullets updated.
- Tests: `tests/test_cache_age_pin.py` (new, 25 tests: `TestEntryAge` 10,
  `TestIsStale` 3, `TestGetRefusal` 5, `TestCliLookupPin` 6, `TestExitQuestion` 1); `tests/test_stale_cert_probe.py` 31
  (was 30: new `test_the_pin_channel_refuses_24h_and_allows_the_override`, the
  pinned probe facts flipped to the done state); `tests/dashboard/test_stale_cert_viz.py`
  73 (was 70: +pin channel, dep070 clear, computed open_items).
- Count pins moved: cli `options_total 29→31`, `options_with_default 23→24`,
  `flags_total 2→3`, `flags_named_boolean_negation` + `--allow-stale`,
  `total_help_chars 1088→1481`, `cache lookup help 68→461 / params 9→11 / with_help
  5→7`; sdk `public_classes 242→243` (`CacheEntryAge`), `docstring_coverage
  0.8768→0.8773`; cli source no longer mentions `--json` even in prose (the
  probe's substring scan is a pinned signal); call-site pins `cli.py:589→585`
  (get) and `708→686` (put).

## Honest scope

- DEP-070 asked for an optional `--json` on the refusal too. It was **not** added:
  the machine-readable channel for prose commands is DEP-053, and the probe pins
  `lookup_has_json_flag False`. The refusal is one `error:` line, the success path
  was already JSON.
- The CLI computes the age with `entry_age` and refuses itself rather than calling
  `get(max_age=)`; both paths are pinned separately, and `get(max_age=)` is the one
  programmatic callers use. There is one source (`meta.created_at`), two readers.
- Nothing in the equilibrium loop calls any of this: 0 loop modules import the
  cache and 0 modules import both cache and calibrator (unchanged, pinned). A
  verifier still has to be wired to *call* `is_stale` — that is DEP-069's monitor
  and the direction's gate, still open.
- Nothing is refreshed, revoked or expired in the store; there is no TTL. A pin is
  a bound passed at read time by whoever reads.

## Verification

- `tests/test_cache_age_pin.py`: **25 passed**.
- `tests/test_stale_cert_probe.py tests/dashboard/test_stale_cert_viz.py
  tests/test_cli_surface_probe.py tests/test_sdk_surface_probe.py
  tests/dashboard/test_cli_surface_viz.py tests/dashboard/test_sdk_surface_viz.py
  tests/test_cli_readme.py`: **327 passed**.
- `python examples/stale_cert_probe.py --cell D`: `pin_channel.fresh_max_age_rc 0`,
  `stale_max_age_rc 4`, `allow_stale_rc 0`, `unbounded_rc 0`, `entry_age_s 86400.0`,
  `entry_age_reason max_age_exceeded`, `payload_keys` includes `age_s`/`stale`;
  `python examples/... --cell A`: `meta_created_at_present true`,
  `snapshot_has_age_field false` (nothing stored).
- `dashboard.stale_cert.analyze('.')`: `contract_held 7/7`, `flags.dep070 false`,
  `flags.age_on_read true`, `flags.pin_channel_reads_age true`,
  `open_items ["DEP-069", "DEP-071"]`.
- Full suite: see the session log in `TOPIC_RESEARCH/knowledge-bank.md` (the run
  that started this work was interrupted mid-edit; the tree was resumed, the three
  stale pins and the flaky age tolerance were fixed, then the suite re-run).

## Still open

- **DEP-069** — the monitor (`CertificationMonitor`, mixture e-process over the
  claim's own outcome stream, `H0: p >= threshold`) and the join that would give a
  verifier an outcome stream. This is the direction's gate; the probe's cell C
  already measures it (null ever-alarm 0.025 / 0.028, delays vs the point test).
- **DEP-071** — the claim carries no `(episodes, successes, threshold)`: the
  evidence sits in `sim_metrics.validation`, read only by the unwired unified
  cache.
- A pin has no default: no caller passes `max_age` yet, so the read path's default
  behaviour is unchanged.
