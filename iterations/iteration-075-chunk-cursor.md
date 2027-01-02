# Iteration 075: the chunk cursor — one command per tick, ending on the last waypoint (DEP-073 resolved)

**Date**: 2027-01-02
**Status**: Complete (DEP-073 resolved; DEP-074 … DEP-076 stay open)
**Role**: Improvement (cron role A)
**Depends on**: direction 15 (`research/reflex-deadline.md` §1.2, §3.2, rule R3),
probe cell B, iteration-074 (DEP-072: the deadline report)
**Advances**: `isonome/core/chunk_cursor.py` (new: `ChunkCursor`),
`isonome/core/layers/reflex.py` (`ActionInterpolator.interpolate` emits
`n * ratio` samples), `isonome/core/agent.py` (`Agent.chunk_cursor`, tick step 5
interpolates only when the cursor is empty, `_async_act` plays `cursor.next()`),
`isonome/core/__init__.py` (export), `examples/reflex_deadline_probe.py`
(cell B: cursor arm), `tests/test_chunk_cursor.py` (25 tests),
`tests/test_reflex_deadline_probe.py` (pins flipped to the done state),
count pins in `tests/test_sdk_surface_probe.py` /
`tests/dashboard/test_sdk_surface_viz.py`.

## Summary

Direction 15 measured the reflex path discarding its own interpolated stream:
a 5-waypoint chunk at 1 Hz policy / 100 Hz control produced **400** commands
(`(n-1) * ratio`, the last waypoint never emitted — `alpha` stopped at
`(ratio-1)/ratio`), and `Agent._async_act` executed `safe_commands[0]` only —
**1 of 400 (0.25 %)** — re-interpolating on every tick. This iteration lands
P1 of DEP-073:

- `ActionInterpolator.interpolate` now emits exactly `n * ratio` samples: the
  first `(n-1) * ratio` are **bit-identical** to the previous convention and
  the final waypoint is held for its own `ratio` samples (`start == end` on the
  last segment). A 5-waypoint chunk emits **500** commands ending on `4.0`.
- `ChunkCursor` (`isonome/core/chunk_cursor.py`, torch-free): `load(commands)`,
  `next(chunk=None)`, `remaining`, `position`, `chunk_length`, `exhausted`,
  `reset()`, `__len__`. `next()` returns one command per call; a chunk offered
  to `next(chunk)` is loaded **only when the cursor is exhausted** — a plan
  that arrives mid-stream is ignored and the current chunk is played to its
  last waypoint before the next one replaces it.
- `Agent` builds `self.chunk_cursor = ChunkCursor()`. `Agent.tick` step 5
  interpolates `reflex.process(corrected_chunk)` **only when the cursor is
  empty**; step 6 sends `cursor.next()` one command per tick. The chunk is
  therefore interpolated **once per chunk**, not once per tick — the 16-waypoint
  chunk's 15 ms interpolation cost is paid at the chunk boundary, not on every
  tick.

| quantity | measured |
|---|---|
| stream length, 5 waypoints, ratio 100 | **500** (was 400; `missing 0`) |
| last emitted command | **4.0** (was 3.99) |
| stream length, 16 waypoints, ratio 10 | **160** (was 150) |
| 500 ticks of the real loop, one chunk | `act_calls 500`, `commands_executed 500`, `commands_per_tick 1` |
| last executed command | **0.56** = the mapped last waypoint (`reaches_last_waypoint true`) |
| waypoints emitted in the executed stream | **5 of 5** |
| `reflex.process` calls while playing one chunk | **1** (was 500) |
| cursor after 500 ticks / after tick 501 | `remaining 0` / refilled (`chunk_length 500`, first command `0.0`) |
| `interpolations_for_chunk` | 1 |
| unit tests | **25** in `tests/test_chunk_cursor.py` (interpolator 7, cursor 8, agent 10) |

Exit question (DEP-073's): does a 5-waypoint chunk at 1 Hz / 100 Hz produce 500
executed commands over 500 control ticks ending at waypoint 4.0? **Yes** — cell
B `cursor`: `ticks 500`, `commands_executed 500`, `last 0.56 == last_waypoint`,
`waypoints_hit 5/5`, through the real `Agent.tick`.

## What changed

- `isonome/core/chunk_cursor.py` (new, torch-free): `ChunkCursor`. No imports
  from `isonome`, no torch — the cursor stores whatever command objects it is
  handed, so `import isonome.core` stays cheap and the import-closure test is
  unaffected.
- `isonome/core/layers/reflex.py`: `interpolate()` loops `for i in range(n)`
  with `end = commands[i+1] if i+1 < n else commands[i]`. Prefix samples are
  unchanged (`alpha = step / ratio`); the last segment is degenerate and holds
  the last waypoint. `process()` is unchanged otherwise (it still enforces
  safety on every emitted command).
- `isonome/core/agent.py`: `ChunkCursor` import; `self.chunk_cursor` in
  `__init__`; tick step 5 gated on `self.chunk_cursor.exhausted`;
  `_async_act(safe_commands=None)` calls `self.chunk_cursor.next(safe_commands
  or None)` instead of `safe_commands[0]`. `Agent.run` is **unchanged** (same
  schedule, same sleep).
- `isonome/core/__init__.py`: eager export `ChunkCursor`.
- `examples/reflex_deadline_probe.py`: cell B gains `cursor` (`_cursor_async`):
  500 ticks through the real loop with a canned 5-waypoint chunk, recording
  every executed command, `reflex.process` call count, cursor remaining at the
  chunk end and the refill on tick 501; `execution.commands_interpolated_per_tick
  = ratio * CHUNK_LEN` (500); header prose updated.
- `tests/test_chunk_cursor.py` (new, 25 tests): interpolation counts and
  bit-identity of the prefix, waypoint ordering/hold, single-waypoint and
  ratio-1 edges, `ChunkCursor` contract (empty → `None`, load/next order,
  chunk-on-exhaustion, mid-stream chunk ignored, `reset`, `load` replaces, len),
  agent wiring (one command per tick, small-ratio chunk ends on the last
  waypoint, stream interpolated once per chunk + re-plan at the boundary, a
  mid-stream plan does not replace the chunk, `_async_act([])` no-op, module is
  torch-free, exported from `isonome.core`).
- `tests/test_reflex_deadline_probe.py`: cell-B pins flipped to the done state
  (`emitted 500`, `missing 0`, `last_emitted 4.0`, `reaches_last_waypoint
  True`, `commands_interpolated_per_tick 500`, `executed_fraction 0.002`,
  `policy10hz.emitted 160`, two cursor arms); cell-C pins (`interpolated_emitted
  200`, `last_emitted 1.0`, `reaches_end True`); `_async_act` source pin now
  names `chunk_cursor.next(` and the tick gate.
- Count pins moved: sdk `python_files 110→111`, `public_classes 245→246`,
  `docstring_coverage 0.8781→0.8786`, wheel `file_count 114→115`, dashboard
  namespace row `files 110→111`, `classes 245→246`.

## Honest scope

- **Behaviour change, intended**: the executed command now advances through the
  interpolated stream instead of repeating the chunk's first sample. The first
  tick of a fresh agent executes the same command as before (`alpha = 0`); ticks
  2..500 execute the rest of the chunk; tick 501 re-plans.
- **The policy still runs every tick.** `Agent.tick` calls
  `jepa.deliberate()` on every tick; only the interpolation/enforcement step is
  gated on the cursor. Making the policy run at `policy_freq_hz` (1 Hz) is a
  separate decision (it changes DEP-072's per-tick overrun measurement and the
  cortex buffer cadence) and is **not** in this change — the cost of a 25 ms
  policy call per tick is still measured, not removed.
- **Safety enforcement is paid at chunk load.** `reflex.process` still runs
  `SafetyEnforcer` on every emitted command, so a 16-waypoint chunk costs
  ~16 ms in one tick at the boundary (the declared budget is 10 ms). Streaming
  and enforcing one sample per tick (O(1) per tick) is the natural follow-up
  but would change `ReflexLayer.process`'s return contract (`List` → one
  command) — deliberately not done here.
- No velocity bound (DEP-074), no armed watchdog (DEP-075), no e-stop fix
  (DEP-076). EmergencyStop still propagates out of `reflex.process` at chunk
  load and is still not caught by `Agent.run`'s handler.

## Verification

- `tests/test_chunk_cursor.py tests/test_reflex_deadline_probe.py
  tests/test_reflex_deadline_report.py`: **91 passed**.
- `python examples/reflex_deadline_probe.py --cell B`: `emitted 500`,
  `missing 0`, `last_emitted 4.0`; `cursor {ticks 500, commands_executed 500,
  last 0.56, last_waypoint 0.56, waypoints_hit 5, interpolations_for_chunk 1,
  cursor_remaining_after_chunk 0, cursor_refilled_on_next_tick true}`.
- `python examples/reflex_deadline_probe.py --cell C`: `interpolated_emitted
  200`, `interpolated_last_emitted 1.0`, `interpolated_reaches_end true`,
  `enforcer_step_delta 2.0` (rate limit still absent — DEP-074).
- `ruff check` clean on the new files; `tests/test_sdk_surface_probe.py`
  `tests/dashboard/test_sdk_surface_viz.py`: passed with the new counts.
- Full suite: 4,400+ passed, 4 skipped, 1 env-only mujoco failure (see the
  session log in `TOPIC_RESEARCH/knowledge-bank.md`).

## Still open

- **DEP-074** — no rate bound (`SafetyEnforcer` is a stateless position box,
  dof mismatch fails open).
- **DEP-075** — `ReflexWatchdog` has 0 callers, measures an interval, and its
  `emergency_stop()` raises.
- **DEP-076** — two `EmergencyStop` classes; the governor's `SAFE_STOP` leaves
  the loop spinning, sends no zero command, resets to `idle`.
