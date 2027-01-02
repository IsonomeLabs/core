# Iteration 077: the watchdog is armed — core home, a latency, a one-shot zero stop (DEP-075 resolved)

**Date**: 2027-01-02
**Status**: Complete (DEP-075 resolved; DEP-076 stays open)
**Role**: Improvement (cron role A)
**Depends on**: direction 15 (`research/reflex-deadline.md` §1.4, §3.4, §3.5,
rule R5), probe cell D, iteration-076 (DEP-074: the rate bound)
**Advances**: `isonome/core/safety.py` (`ReflexWatchdog`: clock, dof, trip,
`fires`/`misses`, `stop_command`, `reset`), `isonome/core/agent.py`
(`Agent.reflex_watchdog`, armed in `Agent.tick` around `reflex.process`),
`isonome/safety/reflex_watchdog.py` (shim), `isonome/safety/__init__.py`
(re-export from core), `examples/reflex_deadline_probe.py` (cell D: healthy /
20 ms / second check / idempotent stop / agent tick), `dashboard/reflex_deadline.py`
(cell D twin, contract 9 → 11, DEP-075 flag cleared), `dashboard/index.html`
(`WATCHDOG` row, label, chip, note, provenance column), `tests/test_safety_watchdog.py`
(new, 26 tests), `tests/test_reflex_deadline_probe.py`,
`tests/dashboard/test_reflex_deadline_viz.py`, `dashboard/README.md`,
`research-directions.md`.

## Summary

Direction 15 measured the framework's only deadline device failing in three
independent ways, any one of which would disable it: **unreached** (0 callers;
`ReflexConfig.max_latency_ms` read only by its own constructor default),
**wrong quantity** (`check()` measured the interval since `record_tick()`
without saying whether that was a latency or a period), and **broken
actuation** (`emergency_stop()` built `MotorCommand(emergency_stop=True)` — no
such field — and raised `ValidationError` after setting the flag). The module
also lived in the deprecated `isonome.safety` package. This iteration lands P3
of DEP-075:

- **Core home.** `ReflexWatchdog` moves to `isonome/core/safety.py` (no new
  class, no new file — the public surface is unchanged at 247 classes);
  `isonome/safety/reflex_watchdog.py` is a shim that re-exports the same object
  and warns; the deprecated package `__init__` re-exports from core.
- **A latency, not an interval.** `record_tick()` marks the **start** of the
  reflex work and `check()` the end; `last_latency_ms` is the elapsed work.
  `check()` is True at or under `max_latency_ms` and silent (no log, no state);
  strictly over it is a miss. The clock is injectable (`clock=`).
- **Fires once.** The first miss counts, logs once and latches: `tripped`,
  `misses`+1, `fires` 1, `stop_command` = zeros(dof). A second check on the same
  overrun returns False and does **not** re-fire. `reset()` is the manual re-arm.
- **A working stop.** `emergency_stop(dof=None)` returns a valid zero
  `MotorCommand` of the declared width and is idempotent; without a dof it
  raises `ValueError` naming the missing width, and `check()` records the miss
  with `stop_error` set and `fires 0` instead of guessing a shape.
- **Armed by the tick.** `Agent.tick` calls `record_tick()` before
  `reflex.process(corrected_chunk)` and `check()` after, with the budget from
  `config.reflex.max_latency_ms` and the dof from the URDF mapper
  (`soma.naive_mapper.joint_count`). A miss logs `tick_reflex_over_budget`;
  the tick still plays its command — **delivering** the stop is DEP-076.

| quantity | measured |
|---|---|
| watchdog module | **`isonome.core.safety`** (was `isonome.safety.reflex_watchdog`) |
| `max_latency_ms` readers (config.py excluded) | `isonome/core/agent.py`, `isonome/core/reflex_deadline.py`, `isonome/core/safety.py` (was 2: deadline + safety shim) |
| `ReflexWatchdog` callers (defining module and shims excluded) | **`isonome/core/agent.py`** (was `[]`) |
| healthy check (record → check, < 10 ms) | `tripped false`, `fires 0`, `misses 0`, `stop_command null`, latency 0.002 ms |
| 20 ms of reflex work, budget 10 ms | `check false`, `latency 20.6 ms`, `fires 1`, `misses 1`, `tripped true` |
| same overrun checked a second time | `healthy false`, `fires 1`, `misses 2` (no re-fire) |
| `emergency_stop()` | **`MotorCommand`**, error `""`, idempotent `true`, `stop_command [0.0, 0.0]`, `is_emergency true` |
| `MotorCommand.model_fields` | `command` (unchanged — no `emergency_stop` field) |
| agent tick, 20 ms reflex work | budget **10.0 ms** from config · dof **7** from the URDF · latency 21.5 ms · `tripped true` · `fires 1` · `misses 1` · stop `[0.0]*7` |
| unit tests | **26** in `tests/test_safety_watchdog.py`; probe 50, dashboard panel 40 |
| dashboard contract | **11/11** (was 9/9), `open_items` 1 (DEP-076), `dep075` flag clear |
| public classes / docstring coverage | 247 (unchanged) / 0.879 (unchanged) |

Exit question (DEP-075's): on a tick whose reflex work exceeds 10 ms, does the
watchdog fire exactly once and produce a valid zero command; and on a healthy
tick, stays silent? **Yes** — the unit arms (`fire_once: {fires 1, misses 1,
tripped true}`, `stop_command [0.0, 0.0]`), the agent arm (`agent_tick: tripped
true, fires 1, stop_command_len 7`) and the healthy arm (`tripped false, fires
0, stop_command null`).

## What changed

- `isonome/core/safety.py`: `ReflexWatchdog(max_latency_ms=10.0, *, dof=None,
  clock=time.monotonic)` with `record_tick()`, `check()`, `emergency_stop(dof=None)`,
  `reset()` and read-only `max_latency_ms`, `dof`, `armed`, `last_latency_ms`,
  `tripped` (`is_emergency` alias), `misses`, `fires`, `stop_command`,
  `stop_error`. `emergency_stop` imports `torch` / `MotorCommand` lazily so the
  module stays torch-free at import.
- `isonome/core/agent.py`: `self.reflex_watchdog = ReflexWatchdog(max_latency_ms=
  config.reflex.max_latency_ms, dof=<urdf joints>)`; the arm/check pair around
  `self.reflex.process`. Nothing else in the tick changed.
- `isonome/safety/reflex_watchdog.py`: shim (re-export + `DeprecationWarning`).
  `isonome/safety/__init__.py` imports the class from `isonome.core.safety`.
- `examples/reflex_deadline_probe.py`: cell D rewritten — healthy arm, 20 ms
  miss, second check, idempotent stop, and a real `Agent` tick with 20 ms of
  reflex work (`_watchdog_tick_async`); header prose updated.
- `dashboard/reflex_deadline.py`: `_watchdog()` mirrors the probe's cell D and
  `_watchdog_tick_async()` the agent arm; `_static` gains
  `agent_has_watchdog_attr` and `tick_arms_watchdog` and excludes the two
  shims (plus the defining module) from `watchdog_callers`; `_contract` grows
  9 → 11 (`watchdog_is_armed_by_the_tick`,
  `watchdog_miss_fires_once_with_a_zero_stop`); `_flags.dep075` becomes
  `not(both)`; `OPEN_ITEMS` drops DEP-075.
- `dashboard/index.html`: `WATCHDOG` row reads the armed cell D; DEP-075 chip
  text and title; two contract labels; the note names DEP-075 fixed
  (iteration-077) and cell E as the one still-open item; the provenance column
  moves `cells A–C` → `cells A–E` (pinned by the row/note tests this time).
- `tests/test_safety_watchdog.py` (new, 26 tests): home and shim identity (and
  the warning), latency semantics at / under / over the budget, healthy silence
  (no log, no trip), fire-once across checks and ticks, `reset()`, zero stop
  shape and idempotence, the no-dof refusal and `stop_error`, the agent wiring
  (budget, dof, healthy tick, slow tick, no change to the tick's act), the exit
  question.
- `tests/test_reflex_deadline_probe.py`: cell D rewritten against the new
  readings; header docstring updated.
- `tests/dashboard/test_reflex_deadline_viz.py`: contract 11/11, `open_items`
  1, flags 4 clear / 2 active, new `WATCHDOG` row strings, note, readers 3,
  watchdog cell tests.
- `dashboard/README.md` (panel section: readers 3, watchdog row, open-item
  row, flags, 11-statement contract, honest scope) and `research-directions.md`
  (Direction 15 "Resolved so far").

## Honest scope

- **The stop is produced, not delivered.** The watchdog latches a valid zero
  `MotorCommand` and `Agent.tick` logs the miss, but the tick still executes
  the command it built and the loop keeps running. Halting the loop, sending
  the zero command and keeping `SAFE_STOP` sticky are DEP-076 (the e-stop
  path) and are deliberately not started here — a half-delivered stop that
  reset on the next tick would be worse than a clear open item.
- **`dof` is only known when a URDF is parsed.** With `soma.urdf_path` unset
  the watchdog still measures and trips, but cannot build the command:
  `stop_command` stays `None`, `stop_error` names the missing dof, `fires` 0.
  That refusal is tested; the alternative (a guessed shape) was rejected.
- **The budget is nominal.** `max_latency_ms` is the declared 10 ms from
  `ReflexConfig`; the watchdog measures wall-clock work with `time.monotonic`
  (injectable for tests) and does not compare against the tick's deadline
  report — the report stays read-only and the two instruments are independent.
- **Only the reflex work is watched.** `record_tick()`/`check()` bracket
  `reflex.process`, which runs only when the chunk cursor is exhausted; a tick
  playing from the cursor is not armed (measured: the second tick's `misses`
  stays 1). That is the unit the budget was declared for.
- **Still open**: DEP-076 (two `EmergencyStop` classes; a reflex kill escapes
  `Agent.run`; `SAFE_STOP` leaves the loop spinning, sends no zero command,
  resets to `idle`).
- The watchdog logs at critical on a miss and the tick logs
  `tick_reflex_over_budget`; in the probe/dashboard both are run with logging
  disabled, so the measured "silence" is state-based (no trip, no stop, no
  miss), and the log counts are pinned in the pytest suite instead.

## Verification

- `python -m pytest tests/test_safety_watchdog.py tests/test_reflex_deadline_probe.py
  tests/dashboard/test_reflex_deadline_viz.py`: **116 passed** (26 + 50 + 40).
- `python examples/reflex_deadline_probe.py --cell D`: `watchdog_callers
  ["isonome/core/agent.py"]`, `watchdog_module "isonome.core.safety"`,
  `healthy {tripped false, fires 0, misses 0, stop_command null}`,
  `check_after_20ms_interval false`, `latency_after_20ms_ms 20.61`,
  `fire_once {fires 1, misses 1, tripped true}`, `second_check {healthy false,
  fires 1, misses 2}`, `emergency_stop_returned "MotorCommand"`,
  `emergency_stop_error ""`, `emergency_stop_idempotent true`,
  `stop_command [0.0, 0.0]`, `agent_tick {budget 10.0, dof 7, latency 21.47,
  tripped true, fires 1, misses 1, stop_command_len 7}`.
- `python -c "from dashboard.reflex_deadline import analyze; ..."`: `available
  True`, `contract_held 11 / 11`, flags `{dep072 false, dep073 false, dep074
  false, dep075 false, dep076 true, report_is_read_only true}`, `open_items 1`
  (DEP-076 only).
- Full suite: **4,511 passed, 4 skipped, 1 env-only mujoco failure**
  (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`).
- `ruff check` on the touched modules: **11 findings, 0 new** — the same set as
  at the parent commit under the same invocation (import order in `agent.py`
  and the probe, five `F401` layer imports in `agent.py`, `UP045`, `PIE790`,
  `F821` on the `Agent` annotation, `RUF022` on `safety/__init__.__all__`);
  the new test file adds none. The old `reflex_watchdog.py` import-order
  finding disappears with the shim.

## Still open

- **DEP-076** — two `EmergencyStop` classes; the governor's `SAFE_STOP` leaves
  the loop spinning, sends no zero command, resets to `idle`; the watchdog's
  zero stop is not yet delivered.
- The policy still runs every tick and enforcement is paid at chunk load (both
  documented in iteration-075, not changed here).
