# Iteration 055: one outcome, one credit — report identity and the consume check (DEP-041)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research direction 10 (`research/credit-assignment-across-ticks.md` §3.1–3.2,
§3.5–3.6, §4.1), DEP-041
**Advances**: `ExecutionReport` carries `report_id` (the orchestrator batch ordinal), and
`IsonomeAgent._process_execution_outcomes()` credits a report once. An idle tick now
credits nothing: 0 set-point adjustments, 0 calibrator records, 0 task-type observations
per idle tick (was 3 / 2 / 1), credit multiplier 1.0 (was 21 at 20 ticks), one success no
longer walks `verify_execute` to the clip in 55 idle ticks, and a resumed agent does not
re-credit the report it already consumed. `report_id == 0` (hand-built or legacy report)
keeps the pre-fix behaviour by contract, so the two-sided check still measures the defect.

## Summary

`_process_execution_outcomes()` read `praxis.last_report` on every tick and had no
consume step: `_last_report` is written in `PraxisPillar._run_execution_batch` and cleared
nowhere. The gain per outcome was therefore the untracked gap between executions — one
successful batch was credited 21 times over 20 idle ticks, unbounded until the next batch.

The fix is an identity, not a clearing. `ExecutionReport.report_id` is set from
`ActionOrchestrator._batch_count` (the ordinal incremented at the top of `execute_batch`);
the agent keeps `_last_consumed_report_id` and returns early when it sees the same,
non-zero id. `report_id == 0` means "no identity" (a hand-built report, a legacy payload,
a stub) and takes the old path. `_last_consumed_report_id` is serialized in `to_dict()`
and restored in `from_dict()`, so a resume does not re-credit the report it already
credited; payloads without the key start at 0, which is the pre-fix writer's behaviour.
`praxis._last_report` is *not* cleared — the public view (`praxis.last_report`,
`test_last_report_after_execution`, the dashboard) still reads it.

## Measurements

`python examples/credit_assignment_probe.py --json` (cells B/E/F/G, read-only):

| cell | quantity | before | after |
|---|---|---|---|
| B | `DEFAULT_ADJUSTED` events per idle tick | 3.0 | **0.0** |
| B | calibrator records per idle tick | 2.0 | **0.0** |
| B | task-type observations per idle tick | 1.0 | **0.0** |
| B | `credit_multiplier` (measured, per channel) | 21 | **1.0** (all 3 channels 1.0) |
| B | `verify_execute` default after 20 idle ticks | 0.378 | **0.018** |
| B | `autonomy_safety` / `explore_exploit` after 20 idle ticks | −0.211 / 0.3075 | **−0.391 / 0.1575** |
| B | idle ticks until `verify_execute` hits the clip | 55 | **never (None)** |
| B | `report_id` after the first batch | (no field) | **1** |
| E | observations from one outcome after 40 idle ticks | 41 | **1** |
| E | first converged / un-converged-again idle tick | 2 / 13 | **never / never** |
| F | `idempotent_channels` (of 3) | 0 | **3** |
| F | `total_credit_multiplier` | 21 | **1.0** |
| G | report ids over two batches | — | **[1, 2]** |
| G | credits added by 20 idle ticks | — | **0 / 0 / 0** |
| G | second batch adds predictions / tt observations | — | **2 / 1** |
| G | predictions / tt observations added by a resume | — | **0 / 0** (`restored_consumed_id 2`) |
| G | legacy `report_id == 0` predictions after 1 → 6 ticks | — | **5 → 15 (replays)** |

Probe cells B, E and F previously reported *derived* numbers (`credit_multiplier = 1 +
idle_ticks`, `observations_from_one_outcome = 1 + idle_ticks`, `idempotent_channels = 0`,
`total_credit_multiplier = 1 + idle_ticks`). Those formula fields were the claim, not a
measurement, and they went stale the moment the defect was fixed; all four are now
computed from counted state, so B/E/F read 1.0 / 1 / 3 and 1.0 after the fix and would
read 21 / 41 / 0 and 21 if the consume check were reverted. Cell G is new and measures the
identity contract directly, including the legacy `report_id == 0` path.

**Exit question answered: yes.** With the consume check, one successful batch moves the
set point once (`verify_execute` 0 → 0.018, `autonomy_safety` −0.400 → −0.391,
`explore_exploit` 0 → 0.1575 on the execution tick) and holds through 55 and 120 idle
ticks. `DEFAULT_ADJUSTED` per report is 3 (success), not 3·(gap). Drift does not persist,
so `adjust_default` has no other caller on this path.

## What was built

- `isonome/praxis/orchestrator.py` — `ExecutionReport.report_id: int = 0`; `execute_batch`
  sets it to `self._batch_count` (the ordinal already incremented at the top of the
  method); `batch_count` already round-trips through `to_dict()`/`from_dict()`, so a
  restored orchestrator continues the sequence.
- `isonome/agent.py` — `_last_consumed_report_id: int = 0` in `__init__`; early return in
  `_process_execution_outcomes()` when `report_id != 0 and report_id ==
  _last_consumed_report_id`; the stamp is written only after all three mechanisms have
  run; `to_dict()` / `from_dict()` carry the counter (absent → 0).
- `examples/credit_assignment_probe.py` — new cell G (`identity_cell`); B/E/F quantities
  measured instead of derived; docstring lists seven cells.
- `tests/test_report_consumption.py` — 11 tests: report-id default/ordinal/restore,
  defaults move once then hold, second batch credits again, a failing batch is credited
  once, hand-built report keeps the legacy replay, consumed-id round-trip, resume does not
  re-credit an attached report, legacy payload starts unconsumed, and the convergence-ratio
  drift meter pinned directly (0.01139 at obs 3 converged → 0.05695 at obs 15 unconverged)
  so the DEP-041 replay is not needed to keep that statistic covered.
- `tests/test_credit_assignment_probe.py` — the 8 pins that documented the defect are
  rewritten to pin the fixed behaviour; the legacy numbers live on in cell G (and in
  `test_hand_built_report_keeps_the_legacy_replay`).

## What was deliberately not done

- **DEP-042** (the calibrator's "prediction" is the outcome; `evaluate_result` has no
  production emitter; the cold-start gate) — untouched. It is the next blocker on this
  path and the only remaining reason the calibrator numbers are circular. The `(0.8,
  False)` fabrication and `calibrate(success_rate, success_rate >= 0.8)` still run, once
  per report now instead of once per tick.
- **DEP-043** (damping/cooldown clocked by feedback events, not ticks) — untouched;
  `_feedback_count` is still passed as the `tick` argument.
- Did not clear `praxis._last_report` on read (public view) — identity lives on the agent.
- Did not change `learning_rate`, the success-rate thresholds, the `actions_total > 2`
  gate, the task-type profile statistic, or the two-gate delegation ordering.
- Cell A's ordering observation (position moves one tick after the outcome, the snapshot
  returned by `tick()` reports the pre-outcome set point) is **not** changed by this fix —
  it is upstream of consumption and remains as measured.

## Tests

- `python -m pytest tests/test_report_consumption.py tests/test_credit_assignment_probe.py -q`
  → 34 passed.
- Full suite: **3206 passed, 4 skipped**, 1 deselected `test_mjx_bridge_raises_without_jax`
  (env-only: tries to import mujoco first, which is installed here).
- `ruff check` clean on the new/changed test and example files; the pre-existing
  `isonome/agent.py` / `isonome/praxis/orchestrator.py` findings are untouched.

## Open

- DEP-042 — the calibrator's label is the outcome; cold-start policy + pre-outcome
  confidence source undecided (high).
- DEP-043 — damping/cooldown clock undecided; read-only `age_since_boost` not added
  (medium).
- DEP-038 — reachability diagnostic (`reachable_cells` on the gate) still not in
  `stats()` (medium).
- DEP-039 — delegation record still has 0 grant fields (medium).
- DEP-040 — adapt never reads scope (medium).
