# Iteration 074: the deadline report — a slow tick is counted, not absorbed (DEP-072 resolved)

**Date**: 2027-01-02
**Status**: Complete (DEP-072 resolved; DEP-073 … DEP-076 stay open)
**Role**: Improvement (cron role A)
**Depends on**: direction 15 (`research/reflex-deadline.md` §1.1, §3.1), probe
cell A, iteration-073 (the read-path predicate pattern)
**Advances**: `isonome/core/reflex_deadline.py` (new: `ReflexDeadlineReport`,
`ReflexDeadlineMonitor`), `isonome/core/agent.py` (`Agent.deadline`,
`tick()` begin/end), `isonome/core/__init__.py` (exports),
`examples/reflex_deadline_probe.py` (cell A reads the report),
`tests/test_reflex_deadline_report.py` (26 tests),
`tests/test_reflex_deadline_probe.py` (pins flipped to the done state),
count pins in `tests/test_sdk_surface_probe.py` /
`tests/dashboard/test_sdk_surface_viz.py`.

## Summary

Direction 15 measured the reflex loop as `period = work + sleep`: with a 25 ms
policy call the 100 Hz tick runs at 23.5–25.1 Hz and **no component counted the
slip**. `ReflexConfig.max_latency_ms = 10.0` had no reader. This iteration lands
the P0 half of DEP-072 — a **read-only** report of each tick's work against the
declared budget — and nothing else:

- `ReflexDeadlineReport` (frozen dataclass): `{tick, work_s, period_s, budget_s,
  overrun}`. `overrun = work_s > budget_s` (strict: a tick exactly at the budget
  is not late). `period_s` is the start-to-start interval that **ended** when the
  tick began (`None` on the first tick) — a period cannot be known until it has
  elapsed, so a report's period belongs to the previous tick's work.
- `ReflexDeadlineMonitor`: `begin()` / `end()` around the work, an **injectable
  clock** (`clock=time.monotonic` default), lifetime `tick` / `overrun_count` /
  `max_work_s` counters, a bounded `reports` window (`DEFAULT_HISTORY = 1024`,
  ~10 s at 100 Hz), `last_report`, `reset()`, `summarize()`.
- `ReflexDeadlineMonitor.from_config(config.reflex)` takes `budget_s =
  max_latency_ms / 1000.0` — **the first reader of `max_latency_ms`**.
- `Agent` builds `self.deadline = ReflexDeadlineMonitor.from_config(config.reflex)`
  and `Agent.tick` wraps its existing body in `begin()` / `try … finally end()`.
  `Agent.run` is **unchanged**: same `await self.tick(); await
  asyncio.sleep(self.reflex.tick_period)`, same sleep, same cadence. A skipped
  tick (not running, not `can_execute()`) records nothing.

| quantity | measured |
|---|---|
| idle tick (fallback policy) | `work_s ≈ 1.5 ms`, `overrun false`, `period_s null` (first tick) |
| slow JEPA (25 ms) tick | work 27.3–31.5 ms, `overrun true` on **5 of 5** slow ticks |
| loop period with slow JEPA | 39.5–42.7 ms → `effective_hz 24.35` (target 100) |
| slip per period | `slip_ms_over_period 31.06` |
| `overrun_count` / `max_work_s` | 5 / 0.0315 s |
| `summarize()` | `ticks 6`, `overrun_count 5`, `overrun_fraction 0.833`, `effective_hz 30.1` (window) |
| `budget_s` | 0.01 (from `ReflexConfig.max_latency_ms = 10.0`) |
| counters named deadline/overrun/miss/slip/latency/budget on `Agent` | `["deadline"]` (was `[]`) |
| same on `ReflexLayer` | `[]` (unchanged — the report lives on the tick, not the layer) |
| `max_latency_ms` readers in `isonome/` | `["isonome/core/reflex_deadline.py", "isonome/safety/reflex_watchdog.py"]` (was the watchdog only) |
| `Agent.run` source | still no `deadline` / `overrun` / `slip` token — the schedule is untouched |
| unit tests, injected clock | boundary `work == budget → overrun false`; `work > budget → true`; 5-tick mixed sequence `[F,T,F,T,F]`, `overrun_count 2`, `max_work_s 0.031` |

Exit question (DEP-072's): with a 25 ms JEPA and a 10 ms budget, does the report
flag `overrun true` on every slow tick and `overrun false` on idle ticks?
**Yes** — cell A: `slow_overrun_flags [true, true, true, true, true]`,
`idle_overrun false`, both through the real `Agent.tick`.

## What changed

- `isonome/core/reflex_deadline.py` (new): `ReflexDeadlineReport` (frozen, 5
  fields, `to_dict()`), `ReflexDeadlineMonitor` (`begin`, `end`, `reset`,
  `summarize`, `from_config`; properties `budget_s`, `tick`, `overrun_count`,
  `max_work_s`, `last_report`, `reports`). No torch dependency; the config
  import is under `TYPE_CHECKING` (annotation only).
- `isonome/core/agent.py`: import, `self.deadline` in `__init__` (after the
  existing timing state), `begin()` before step 1 and `finally: end()` after
  step 7. Nothing consumed: no log line, no branch, no sleep change.
- `isonome/core/__init__.py`: eager exports `ReflexDeadlineMonitor`,
  `ReflexDeadlineReport`.
- `examples/reflex_deadline_probe.py`: cell A now reads the report instead of
  timing the tick itself — `idle_report`, `idle_overrun`, `budget_s`,
  `slow_ticks`, `slow_overrun_flags`, `slow_overrun_count`, `overrun_count`,
  `max_work_s`, `summary`; header prose for cells A and D updated.
- `tests/test_reflex_deadline_report.py` (new, 26 tests): `TestReportContract` 5,
  `TestOverrun` 3, `TestCounters` 9, `TestFromConfig` 4, `TestAgentWiring` 5
  (fake clock for the arithmetic; a real 25 ms deliberate for the overrun and a
  `run(duration_s=0.08)` loop for the periods).
- `tests/test_reflex_deadline_probe.py`: `test_no_deadline_counter_exists` →
  `test_deadline_counter_exists` (`["deadline"]` / `[]`), three new pins on the
  flags / idle / summary, new `test_tick_records_the_deadline_report`, the
  cell-D reader pin now names both readers (38 test ids, was 34).
- Count pins moved: sdk `python_files 109→110`, `public_classes 243→245`,
  `docstring_coverage 0.8773→0.8781`, wheel `file_count 113→114`, dashboard
  namespace row `files 109→110`, `classes 243→245`.

## Honest scope

- **No behaviour change.** No log line on overrun (a warning each 25 Hz tick
  would be log spam; the counters are the surface), no skip, no cadence change,
  no thread. `Agent.run` is byte-identical in its schedule arithmetic.
- The report is recorded per **executed** tick only; a tick skipped by mode
  gating is not counted (pinned).
- `period_s` belongs to the previous tick's work (start-to-start), which is why
  the probe's work/period pairing is lagged by one report. The counters do not
  care; a reader that wants a per-tick period can read `tick + 1`'s report.
- Nothing reads the report back: `overrun_count` is not a gate, `max_work_s`
  is not a limit. Consuming it (warn, reduce policy frequency, trip the
  watchdog) is DEP-075 / the direction's later phases.
- No dashboard panel and no CLI command for the report (role B's panel is the
  natural home; the report is one `summarize()` call away).

## Verification

- `tests/test_reflex_deadline_report.py tests/test_reflex_deadline_probe.py`:
  **64 passed**.
- `tests/dashboard/test_sdk_surface_viz.py tests/test_sdk_surface_probe.py`:
  **67 passed**.
- `python examples/reflex_deadline_probe.py --cell A`: `idle_overrun false`,
  `slow_overrun_flags [true × 5]`, `budget_s 0.01`, `overrun_count 5`,
  `max_work_s 0.0315`, `deadline_counters_on_agent ["deadline"]`.
- `python examples/reflex_deadline_probe.py --cell D`: `config_readers
  ["isonome/core/reflex_deadline.py", "isonome/safety/reflex_watchdog.py"]`.
- `ruff check` clean on the new and changed files; `mypy isonome/core/reflex_deadline.py
  isonome/core/agent.py` clean.
- Full suite: see the session log in `TOPIC_RESEARCH/knowledge-bank.md`.

## Still open

- **DEP-073** — no chunk cursor: 400 interpolated, 1 executed; last waypoint
  never emitted.
- **DEP-074** — no rate bound (`SafetyEnforcer` is a stateless position box,
  dof mismatch fails open).
- **DEP-075** — `ReflexWatchdog` has 0 callers, measures an interval, and its
  `emergency_stop()` raises. The budget now has a reader (this report), but the
  watchdog is still unwired.
- **DEP-076** — two `EmergencyStop` classes; the governor's `SAFE_STOP` leaves
  the loop spinning, sends no zero command, resets to `idle`.
