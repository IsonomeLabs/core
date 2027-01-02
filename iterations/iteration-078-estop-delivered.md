# Iteration 078: the e-stop stops (DEP-076 resolved — one class, loop exit, one zero command, sticky mode; DEP-080 registered)

**Date**: 2027-01-02
**Status**: Complete (DEP-076 resolved; DEP-080 registered open)
**Role**: Improvement (cron role A — working tree resumed from an interrupted
role-A run, verified and landed)
**Depends on**: direction 15 (`research/reflex-deadline.md` §1.5, §3.5), probe
cell E, iteration-077 (DEP-075: the armed watchdog)
**Advances**: `isonome/core/safety.py` (the one `EmergencyStop`), `isonome/core/layers/reflex.py`
(the duplicate class removed, re-export), `isonome/core/agent.py` (`_stop_delivered`,
`_deliver_stop()`, `Agent.run` exits on `SAFE_STOP`, `shutdown()` keeps `SAFE_STOP`),
`examples/reflex_deadline_probe.py` (cell E: the real `run()` + a `reflex.kill()`
arm, cell A: the cold first tick), `dashboard/reflex_deadline.py` (contract 11 → 13,
`dep076` cleared, `dep080` flag, `OPEN_ITEMS` → DEP-080), `dashboard/index.html`
(`ESTOP` row, DEP-080 chip, two contract labels, note), `tests/test_emergency_stop_delivery.py`
(new, 12 tests), `tests/test_reflex_deadline_probe.py`, `tests/dashboard/test_reflex_deadline_viz.py`,
`tests/test_sdk_surface_probe.py` / `tests/dashboard/test_sdk_surface_viz.py` (count pins),
`dashboard/README.md`, `research-directions.md`.

## Summary

DEP-076 was four defects that all pointed the same way — nothing actually
stopped:

1. **Two `EmergencyStop` classes.** `isonome.core.layers.reflex.EmergencyStop`
   was a distinct class from `isonome.core.safety.EmergencyStop`, and
   `Agent.run`'s `except EmergencyStop` bound only the safety one — a
   `reflex.kill()` raised out of the loop.
2. **`SAFE_STOP` did not stop the loop.** The governor set the mode and the
   loop kept calling `tick()` until `duration_s` ran out (11 tick calls in
   0.12 s).
3. **No zero command reached the body.** The watchdog latched one (iteration-077)
   and nothing sent it.
4. **The mode was lost at shutdown.** `shutdown()` reset the mode to `idle`, so
   a stop read the same as a clean exit.

This iteration lands P3 of DEP-076:

- **One class.** `reflex.py` imports `EmergencyStop` from `isonome.core.safety`
  and its duplicate class is deleted (`grep "class EmergencyStop"` → one). The
  public class count drops 247 → 246; `Agent.run` catches the unified class, so
  a reflex kill lands in the handler.
- **The loop exits on `SAFE_STOP`.** `while self._running and self.mode !=
  AgentMode.SAFE_STOP:` — the tick in flight finishes, no further tick starts.
- **One zero command, latched.** `Agent._deliver_stop()` builds the stop from
  the watchdog's own latch (which holds the body width from the URDF mapper and
  refuses to invent one), sends it once through the body bridge when connected
  and `soma.act` otherwise, and sets `_stop_delivered`; a second call is a
  no-op. Without a dof it logs `agent_stop_not_delivered` and sends nothing.
  It is called from `Agent.run`'s `finally` when the mode is `SAFE_STOP` —
  the governor path, the reflex-kill path and the handler all funnel there,
  and the latch means an already-sent stop is not repeated.
- **Sticky mode.** `shutdown()` returns to `IDLE` only when the mode is not
  `SAFE_STOP`; a stopped agent stays readable as stopped.
- **A miss still does not stop the agent — DEP-080.** The watchdog's latched
  stop is measured but never delivered: a miss logs and the tick plays its
  command (`mode_after_tick runtime`, `stop_delivered false`). A cold first
  tick measures 35.8 ms against the 10 ms budget (1.01 ms steady state), so
  "deliver on one miss" is a policy decision (how many misses, which clock,
  re-arm) rather than a patch; it is registered as **DEP-080**, not silently
  enabled.

| quantity | measured |
|---|---|
| `class EmergencyStop` in `isonome/` | **one** (`isonome/core/safety.py`; reflex re-exports it) |
| `same_class` / `reflex_stop_is_safety_stop` | **true / true** (was false / false) |
| reflex kill during `run()` | `escaped_run null`, `tick_calls 1`, zero command sent, `mode_after_run safe_stop` (was `kill_raised EmergencyStop`, escaped) |
| governor e-stop at tick 2 of a 0.12 s run | `tick_calls 2` (was 11), `acts_total 2`, `zero_commands_after_estop 1`, `stop_delivered_latch true`, `mode_after_run **safe_stop**` (was `idle`) |
| `mode_during_run_after_estop` | `["safe_stop"]` |
| watchdog miss in the tick | `tripped true`, `fires 1`, `latency ~24 ms`, `stop_delivered false`, `mode_after_tick runtime` → DEP-080 |
| cold first tick (fresh process) | 1.9–35.8 ms, `cold_first_overrun` recorded then monitor reset; idle tick 0.15–1.0 ms |
| public classes / docstring coverage | **246** (was 247) / **0.8786** |
| unit tests | **12** in `tests/test_emergency_stop_delivery.py`; probe 51; dashboard panel 41 |
| dashboard contract | **13/13** (was 11/11), `open_items` 1 (DEP-080), `dep076` clear, `dep080` active |

Exit question (DEP-076's): after `safety.emergency_stop()` on a running agent,
does the loop exit, does the body receive one zero command, and is the final
mode `safe_stop`? **Yes for all three** — 2 ticks (was 11), 2 acts with exactly
one zero after the stop (was 0), `mode_after_run safe_stop` (was `idle`). And a
`reflex.kill()` no longer escapes `run()`.

## What changed

- `isonome/core/layers/reflex.py`: the duplicate `EmergencyStop` class is
  removed and imported from `isonome.core.safety` (`raise EmergencyStop(...)`
  at both sites unchanged otherwise).
- `isonome/core/agent.py`: `self._stop_delivered = False` in `__init__`;
  `_deliver_stop()` (latch, bridge-aware send, log lines
  `agent_stop_delivered` / `agent_stop_not_delivered`); `Agent.run`'s loop
  condition adds `and self.mode != AgentMode.SAFE_STOP`, the `except
  EmergencyStop` comment names the unified class, and the `finally` calls
  `_deliver_stop()` before `shutdown()` when the mode is `SAFE_STOP`;
  `shutdown()` keeps `SAFE_STOP`; the tick comment names DEP-080 (a miss does
  not stop the agent).
- `examples/reflex_deadline_probe.py`: `_safe_stop_async` reports `acts_total`,
  `zero_commands_after_estop`, `stop_delivered_latch`; new `_reflex_kill_async`
  arm (`escaped_run`, `zero_command_sent`, `mode_after_run`); cell A records
  the cold first tick separately and resets the monitor; header prose updated.
- `dashboard/reflex_deadline.py`: `_estop_run_async` mirrors the probe (ticks,
  acts, zero after the stop, mode, latch); `_contract` gains
  `estop_is_one_class` and `estop_stops_the_loop_with_one_zero` (11 → 13);
  `_flags.dep076 = not(both)`; new `dep080 = not stop_delivered and
  mode_after_tick == "runtime"`; `OPEN_ITEMS` is DEP-080; `_watchdog_tick_async`
  reports `stop_delivered` / `mode_after_tick`; `_loop_async` records the cold
  tick; module docstring updated.
- `dashboard/index.html`: `ESTOP` row reads the cell E readings (`one class`,
  `module`, `run() catches it`, `ticks`, `zero commands after the stop`, `mode
  after run`); DEP-076 chip re-texted, new DEP-080 chip; two contract labels;
  the note names DEP-076 fixed (iteration-078) and DEP-080; the `ESTOP` title
  updated.
- `tests/test_emergency_stop_delivery.py` (new, 12 tests): one class and the
  re-export, loop exits, exactly one zero command, latch idempotence, sticky
  mode through `shutdown()`, the watchdog miss boundary (does not stop, does
  not deliver).
- `tests/test_reflex_deadline_probe.py`: cell E pins flipped to the fixed
  state, the reflex-kill arm, the cold-tick pin (51 tests).
- `tests/dashboard/test_reflex_deadline_viz.py`: contract 13/13, DEP-080
  open item and flag, new e-stop row strings, flags 5 clear / 1 open, note.
- `tests/test_sdk_surface_probe.py`, `tests/dashboard/test_sdk_surface_viz.py`:
  `public_classes 247 → 246`, `docstring_coverage 0.879 → 0.8786` (one class
  removed, no new class).
- `dashboard/README.md` (e-stop row, DEP-080, flags, 13-statement contract,
  honest scope) and `research-directions.md` (Direction 15 "Resolved so far",
  DEP-080 noted open).

## Honest scope

- **A missed deadline does not stop the agent (DEP-080).** The latch is still
  produced and still never delivered: measured `stop_delivered false`,
  `mode_after_tick runtime` while `tripped true`, `fires 1`. Delivering on one
  miss would have made the cold-start tick (35.8 ms vs 1.01 ms steady state) an
  e-stop on a healthy agent, so this is a policy decision left registered.
- **`_stop_delivered` is per agent lifetime**, not per run: a re-armed agent
  after a `reset_emergency_stop()` plus a new `run()` would need the flag
  cleared. No re-arm API exists yet — that is part of DEP-080's re-arm path.
- **`_deliver_stop` without a dof sends nothing** and logs
  `agent_stop_not_delivered`; the agent still exits with `SAFE_STOP`. A body
  whose width is unknown cannot be commanded, and a guessed shape was rejected
  in iteration-077 for the same reason.
- **The stop is one `soma.act` call** (or one bridge `act`); whether the body
  honours it is the bridge's contract, not something this repository can
  measure.
- **The dashboard cell E now runs a real 0.12 s `run()`**, so its tick count
  is a wall-clock bound like cell A (a very slow machine could not make it
  >2 ticks, but the panel's e-stop cell is not a pure single-step read any
  more).
- **Still open**: DEP-077 (observation history aliasing), DEP-078 (inference
  context / blocking policy call), DEP-079 (no world state, advisory), DEP-080
  (deliver the latched deadline stop).

## Verification

- `python -m pytest tests/test_emergency_stop_delivery.py
  tests/test_reflex_deadline_probe.py tests/test_safety_watchdog.py`: **89
  passed** (12 + 51 + 26).
- `python examples/reflex_deadline_probe.py --cell E`: `same_class true`,
  `reflex_stop_is_safety_stop true`, `kill_raised "EmergencyStop"`,
  `caught_by_agent_run_handler true`, `safe_stop {tick_calls 2, acts_total 2,
  acts_after_estop 1, zero_commands_after_estop 1, mode_after_run safe_stop,
  stop_delivered_latch true, stopped true}`, `reflex_kill {tick_calls 1,
  escaped_run null, zero_command_sent true, mode_after_run safe_stop}`.
- `python -c "from dashboard.reflex_deadline import analyze; ..."`: `available
  True`, `contract_held 13 / 13`, flags `{dep072 false, dep073 false, dep074
  false, dep075 false, dep076 false, dep080 true, report_is_read_only true}`,
  `open_items ["DEP-080 ..."]`.
- Full suite: **4,546 passed, 4 skipped, 1 env-only mujoco failure**
  (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`).
- `ruff check --isolated` on the touched modules: **0 new findings** vs the
  parent commit (baseline: `agent.py` 7, `reflex.py` 6 → 5, probe 1, dashboard
  twin 0; the new test file 0).

## Still open

- **DEP-080** — the watchdog's latched stop is never delivered (a miss still
  plays its command); delivery needs a policy and a re-arm path.
- The policy still runs every tick and enforcement is paid at chunk load (both
  documented in iteration-075, not changed here).
