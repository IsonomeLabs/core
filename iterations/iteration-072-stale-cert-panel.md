# Iteration 072: CERTIFICATION · AGE IS NOT THE PREDICATE — the dashboard panel for DEP-069..071

**Date**: 2027-01-02
**Status**: Complete (panel + twin + tests + docs; DEP-069..071 stay open by design)
**Role**: Frontend dashboard (cron role B)
**Depends on**: direction 14 (`research/stale-certification-ownership.md`),
`examples/stale_cert_probe.py` (cells A–D), iteration-071 (the last role A change)
**Advances**: observation for DEP-069, DEP-070, DEP-071 — `dashboard/stale_cert.py`,
`dashboard/server.py` (`_stale_cert_state`, `_stale_cert_live`, `_stale_cert_state_for`,
`state["stale_cert"]`), `dashboard/index.html` (`sc-panel`, `renderStaleCert`),
`dashboard/README.md`, `tests/dashboard/test_stale_cert_viz.py` (70 tests).

## Summary

Direction 14 asked who owns a cached certification once it is stale, and answered
with a split: the issuer owns the claim and its expiry, the verifier owns refusal as
a read-path predicate (`age_s` / `E_t`), refresh is issuer-only. It gated that answer
on a monitor — an anytime-valid mixture e-process over the claim's own outcome
stream, testing the **contract** threshold (0.99) rather than the reported point
estimate (0.994).

The panel is the dashboard's read of the seam the direction measured: the claim the
pipeline actually writes, the monitor it requires and that does not exist, and the
read path that cannot refuse anything it knows is stale. It is the static twin of
`examples/stale_cert_probe.py` cells A–D, re-derived rather than imported. It changes
no framework behaviour and resolves no blocker.

| quantity | measured |
|---|---|
| claim (one real `CalibrationPipeline.run`, 20 episodes, threshold 0.0) | `{certified true, success_rate 0.0, iterations 1}`; manifest keys 6 |
| claim carries `episodes` / `successes` / `threshold` / `measured_at` | **no / no / no / no** |
| evidence location | `sim_metrics.validation`: episodes 20 · successes 0 · threshold 0.0 (7 keys) |
| readers of the claim (`manifest["success_rate"]`) | 1 — `isonome/cli.py` (the uncertified refusal) |
| readers of the evidence (`sim_metrics`) | 1 — `isonome/core/unified_calibration_cache.py` (0 instantiations) |
| age fields on the snapshot (meta ∪ manifest) | **0**; `meta.created_at` present, dropped by the read path |
| fields that could hold an owner/pin/expiry | **0** (12 owner tokens over 11 field names) |
| monitor identifiers in `isonome/**/*.py` | **0** (`implemented: False`) |
| e-process null ever-alarm (1000×2000, α 0.05) | **0.025** at p0 0.994 · **0.028** at p0 0.99 |
| repeated one-sided z-test, same nulls | **0.415** ever-alarm (0.062 if tested once, at the end) |
| delay medians 0.97/0.95/0.90/0.85/0.70 — point p0 | **129 / 68 / 15 / 10 / 4** |
| delay medians — contract p0 | **274 / 72 / 24 / 11 / 5** |
| window comparator (200-outcome mean, gap 0.05) | floor 200; at 0.97 alarms on 66% of streams (median 1166) |
| direction-12 stream (400 outcomes at 0.70) | log10 e **160.458** (point) / **134.326** (contract), alarmed |
| calibrator window after that stream | accuracy 0.70, ece 0.25, n_eff 200 → gap **0.294** against the 0.994 claim |
| write / read entry points | **2 put** (cli, pipeline) · **1 get** (cli) · **0** loop modules with cache access |
| `get` signature | `(self, key, namespace, revision)` — no `now`, no `max_age` |
| `cache lookup` options | `--namespace --revision --include-uncertified --near-match/--no-near-match --epsilon --cache-root` — no `--max-age`, no `--json`; the refusal mentions no age |
| modules importing cache **and** calibrator | **0** (the join does not exist) |
| contract | **7/7** (`static + measured`) |
| flags | `dep069: True`, `dep070: True`, `dep071: True` (all open) |

Exit question (the panel's): can a reader see, without changing a verdict, that
"still certified?" is undecidable from the claim alone? **Yes** — the manifest
carries a point estimate and no n, the evidence sits in a sub-dict read only by an
unwired module, the read path has no clock and no pin field, and no module in
`isonome/` implements the monitor the direction's gate requires.

## What changed

- `dashboard/stale_cert.py` (new, ~640 lines): `_claim` (one real
  `CalibrationPipeline.run` → `CalibrationCache.get` → manifest/meta/history read;
  claim and evidence readers by source scan; owner-token scan over meta ∪ manifest),
  `_log_e` / `_null_false_alarm` / `_fixed_test_false_alarm` / `_delay_table` /
  `_stream_evidence` (the mixture e-process and its comparators, same seeds as the
  probe), `_disagreement` (400 outcomes at 0.70 through `ConfidenceCalibrator`),
  `_contract_threshold` (read from `CalibrationConfig.validation`), `_monitor`
  (`_monitor_hits` identifier scan + construction + measurement), `_owner` (signatures,
  `cache_lookup` options from AST, `_lookup_envelope_keys`, put/get call sites,
  loop modules, joint importers), `_contract` (7 statements), `analyze(root)`.
- `dashboard/server.py`: `_STALE_CERT_CACHE`, `_stale_cert_state()`,
  `_stale_cert_live(agent)` (the live reasoning calibrator's last ≤200 predictions
  turned into the same e-value at 0.99 and at 0.994; `claim_attached` and `age_s`
  are read, never written), `_stale_cert_state_for(agent)`; `stale_cert` wired into
  `extract_agent_state` after `tool_risk`.
- `dashboard/index.html`: new panel **CERTIFICATION · AGE IS NOT THE PREDICATE**
  (`sc-panel`: 8 claim cells, 12 monitor/owner cells, warning, flags, claim-vs-
  evidence table 7 rows, delay table 5 rows, contract table 7 rows, note) and
  `renderStaleCert(state)` called from the render loop.
- `dashboard/README.md`: panel section before Context Plane.
- `tests/dashboard/test_stale_cert_viz.py` (new, 70 tests): matches probe cells A–D
  (readers, manifest keys, construction, null rates, delay tables, owner facts,
  payload keys), static facts (real pipeline write, no evidence in the claim,
  evidence in `sim_metrics.validation`, one reader each, no age/no owner, no monitor
  identifiers, threshold read from config, signatures, entry points, no join, missing
  source), measured (null rates, repeated test, delay ordering, window floor, stream
  evidence, disagreement, determinism), 17 contract-mutation cases, server wiring
  (state, cache identity, live calibrator, no-calibrator, read-only), markup
  (incl. a doubled-escape guard on the new render), headless node render, three
  regression renders (broken contract, closed flags, missing block).

## Honest scope

The panel is an observation. The claim is a **real** pipeline write but with the
cheap config (20 episodes, threshold 0.0, mock validator) so `success_rate` is 0.0,
not the 0.994 of the DEP-058 run: the structure (manifest vs evidence, no age, no
owner) is the measurement, not the number. It does not run the probe's refresh-cost
arm (a pipeline run already happens for the claim; its wall time is `write_s`,
~1.5 s). "No monitor" is an identifier scan, not a proof of absence: a monitor under
another name would not be seen. The live e-value is the reasoning calibrator's
window, not a certification monitor — nothing in the loop holds a claim to test.

## Verification

- `tests/dashboard/test_stale_cert_viz.py`: **70 passed**.
- `tests/dashboard`: **660 passed**.
- `tests/test_sdk_surface_probe.py tests/test_cli_surface_probe.py
  tests/test_mcp_surface_probe.py tests/test_stale_cert_probe.py`: **219 passed**
  (no pin movement: `dashboard/` is outside the SDK surface).
- `node --check` on the extracted `index.html` script: OK (225 KB).
- `ruff check` + `ruff format --check`: clean on both new files.
- Live `extract_agent_state(LiveAgent().agent)["stale_cert"]`: `available True`,
  `contract 7/7`, `flags {dep069: True, dep070: True, dep071: True,
  monitor_implemented: False}`, live `{window_n 5, window_successes 5,
  log10_e_contract -0.409, alarm_contract False, claim_attached False, age_s None}`.
- Rendered headless: badge `OPEN · AGE IS NOT THE PREDICATE`
  (`desc-badge desc-over`), `sc-null 0.025 (claim p0) · 0.028 (contract p0) at α 0.05`,
  `sc-delayk 274 / 72 / 24 / 11 / 5 outcomes`, `sc-sites 2 put · 1 get · 0 loop
  module(s) with cache access`, contract table 7 PASS.
