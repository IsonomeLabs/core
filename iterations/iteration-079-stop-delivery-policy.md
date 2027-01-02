# Iteration 079: the latched stop is delivered (DEP-080 resolved — a delivery policy, one warm-up observation, one zero command, a re-arm path)

**Date**: 2027-01-02
**Status**: Complete (DEP-080 resolved; 0 open defects for direction 15)
**Role**: Improvement (cron role A — working tree resumed from an interrupted
role-A run, verified and landed)
**Depends on**: direction 15 (`research/reflex-deadline.md`), probe cell D,
iteration-077 (DEP-075: the armed watchdog), iteration-078 (DEP-076: the loop
exits on `SAFE_STOP`, one zero command through a latch)
**Advances**: `isonome/core/safety.py` (`DeliveryPolicy`), `isonome/core/agent.py`
(`stop_policy`, the delivery branch in `tick`, `clear_stop()`),
`examples/reflex_deadline_probe.py` (cell D: warm-up → delivery → re-arm),
`dashboard/reflex_deadline.py` (contract 13 → 15, `dep080` cleared,
`OPEN_ITEMS = ()`), `dashboard/index.html` (`WATCHDOG` row, DEP-080 chip, two
contract labels, note), `tests/test_stop_delivery.py` (new, 23 tests),
`tests/test_emergency_stop_delivery.py`, `tests/test_reflex_deadline_probe.py`,
`tests/dashboard/test_reflex_deadline_viz.py`,
`tests/test_sdk_surface_probe.py` / `tests/dashboard/test_sdk_surface_viz.py`
(count pins), `dashboard/README.md`, `research-directions.md`.

## Summary

DEP-080 was the gap iteration-078 left: `ReflexWatchdog` latched a zero stop
command on the first over-budget tick and **nothing delivered it** — the tick
played its planned command and the mode stayed `runtime`. The reason it was
not a one-line patch is measured: a cold first tick takes **35.8 ms** against
the 10 ms budget while the steady state is **1.01 ms**, so "deliver on the first
miss" stops a healthy agent on start-up.

This iteration lands the policy and the re-arm path:

- **`DeliveryPolicy` (`isonome.core.safety`)** — the separate decision of *when*
  a watchdog miss becomes a delivered stop. The unit is one **observation**:
  one armed `record_tick()`/`check()` pair (with the chunk cursor, DEP-073,
  that is one chunk load). Two rules: the first `warmup_ticks` (default 1)
  observations cannot deliver and are not evidence either way; the stop is
  delivered on the `consecutive_misses`-th (default 2) over-budget observation
  in a row, and an in-budget observation resets the run. `observe(miss)`
  returns True exactly once — on the deciding observation — and then latches.
  `summarize()` is the plain-data view; `reset()` re-arms.
- **`Agent.tick` delivers on the decision.** After `reflex.process`, the
  watchdog check is passed to `stop_policy.observe(miss=not inside_budget)`.
  When it returns True: the mode becomes `SAFE_STOP`, `_deliver_stop()` sends
  the one zero command from the watchdog's own latch (7-wide from the URDF
  mapper), and the tick **returns without playing its planned command**. The
  over-budget log line now records `deliver_stop`.
- **`Agent.clear_stop()` is the manual, symmetric re-arm.** It clears the
  one-shot latch, the watchdog trip, the policy's streak and warm-up, releases
  a reflex `kill()`, returns the mode to `RUNTIME` when it was `SAFE_STOP`, and
  returns True only when something was actually latched.
- **One new public class** (`DeliveryPolicy`), 246 → 247; docstring coverage
  0.8786 → 0.879; no new file, no new public function.

| quantity | measured |
|---|---|
| first slow tick (warm-up) | latency 21.7 ms, `tripped true`, `fires 1`, `misses 1`, `policy_observations 1`, `consecutive 0`, `stop_delivered false`, `mode runtime`, 1 act (the planned command) |
| second consecutive over-budget observation (obs 3) | `consecutive 2`, `delivered_at 3`, `policy_delivered true`, `stop_delivered true`, `mode safe_stop`, `acts_total 3`, `acts_in_delivery_tick 1`, 7-wide zero stop, `fires 1`, `misses 3` |
| `clear_stop()` | `cleared true`, `mode runtime`, next healthy tick acts (1), `mode runtime`, `watchdog_tripped false`, `stop_delivered_latch false`, `policy_delivered false`, `policy_observations 1` |
| policy defaults | `consecutive_misses 2`, `warmup_ticks 1`, `delivered_at` 1-based observation number |
| public classes / docstring coverage | **247** (was 246) / **0.879** |
| unit tests | **23** in `tests/test_stop_delivery.py`; e-stop 12; probe 55; dashboard panel 43 |
| dashboard contract | **15/15** (was 13/13), `open_items []`, `dep080` clear (all 7 flags clear) |

Exit question (DEP-080's): does a missed deadline actually stop the agent, and
can it be re-armed? **Yes** — one warm-up miss does not stop, the second
consecutive miss delivers exactly one zero command and sets `SAFE_STOP`, and
`clear_stop()` returns it to `RUNTIME` with the next healthy tick acting.

## What changed

- `isonome/core/safety.py`: `DeliveryPolicy` (`consecutive_misses`, `warmup_ticks`
  constructor validation; properties `observations`, `consecutive`,
  `warmup_remaining`, `delivered`, `delivered_at`; `observe`, `summarize`,
  `reset`; logs `delivery_policy_stop_decided` / `delivery_policy_reset`).
- `isonome/core/agent.py`: `self.stop_policy = DeliveryPolicy()` in `__init__`;
  the `tick` watchdog block computes `inside_budget`, `deliver`, logs
  `deliver_stop`, and returns after `_deliver_stop()` when the policy decides;
  new `clear_stop()`; comments name DEP-080.
- `examples/reflex_deadline_probe.py`: `_watchdog_tick_async` runs three slow
  chunk loads (warm-up, then two consecutive misses) and then a healthy tick
  after `clear_stop()`, reporting `first_observation`, `delivery`, `rearm`,
  `policy`, `policy_type`/`policy_module`; cell D adds `delivery_policy`,
  `delivery_policy_module`, `delivery_policy_hits`.
- `dashboard/reflex_deadline.py`: static facts for the policy attribute, the
  `observe(` call, the `_deliver_stop()` call, `clear_stop`, and the class;
  `_watchdog_tick_async` mirrors the probe; `_contract` gains
  `miss_delivers_a_stop_after_warmup` and `stop_can_be_cleared` (13 → 15);
  `_flags.dep080 = not(both)`; `OPEN_ITEMS = ()`.
- `dashboard/index.html`: `WATCHDOG` row reads the warm-up → delivery → re-arm
  sequence, DEP-080 chip re-texted, two contract labels, note names DEP-080
  fixed (iteration-079).
- `tests/test_stop_delivery.py` (new, 23 tests): the policy's warm-up, streak,
  reset, invalid arguments, the delivered-once latch, and the agent path
  (one warm-up miss plays its command; second consecutive miss delivers one
  zero and sets `SAFE_STOP` and does not play; clear_stop re-arms and the next
  healthy tick acts).
- `tests/test_emergency_stop_delivery.py`, `tests/test_reflex_deadline_probe.py`,
  `tests/dashboard/test_reflex_deadline_viz.py`: pins flipped to the delivery
  behaviour (probe 51 → 55 tests; panel 41 → 43; contract 15/15, 0 open items).
- `tests/test_sdk_surface_probe.py`, `tests/dashboard/test_sdk_surface_viz.py`:
  `public_classes 246 → 247`, `docstring_coverage 0.8786 → 0.879`.
- `dashboard/README.md` (delivery row, DEP-080 clear, 15-statement contract) and
  `research-directions.md` (Direction 15: DEP-080 resolved, no open defect).

## Honest scope

- **The policy's clock is observations, not wall time.** One observation is one
  armed `record_tick()`/`check()` pair, which the chunk cursor makes one chunk
  load — a 16-waypoint chunk at 1 Hz policy is one observation per second, so
  "second consecutive miss" can span ~2 s in wall time. That is the decision
  made (and documented in `DeliveryPolicy`); a time-bounded policy is a
  different design.
- **Warm-up is the first observation of the process**, not of every chunk: the
  35.8 ms cold tick is a one-time cost of interpreter/warm caches.
- **`clear_stop()` is manual.** There is no automatic re-arm and no `reset()`
  call from `run()`; a stopped agent stays stopped until the caller clears it.
- **The zero command is one `soma.act` (or one bridge `act`) call** and whether
  the body honours it is the bridge's contract.
- **Still open elsewhere**: DEP-077 (observation history aliasing), DEP-078
  (inference context / blocking policy call), DEP-079 (no world state) — all
  unchanged.

## Verification

- `python -m pytest tests/test_stop_delivery.py tests/test_emergency_stop_delivery.py
  tests/test_reflex_deadline_probe.py tests/test_safety_watchdog.py
  tests/dashboard/test_reflex_deadline_viz.py`: **159 passed** (23 + 12 + 55 + 26 + 43).
- `python examples/reflex_deadline_probe.py --cell D`: `first_observation`
  `{latency_ms 21.65, tripped true, fires 1, misses 1, policy_observations 1,
  policy_consecutive 0, stop_delivered false, mode_after_tick runtime, acts 1}`;
  `delivery` `{observations_until_stop 3, policy_observations 3,
  policy_consecutive 2, policy_delivered true, stop_delivered true,
  mode_after_tick safe_stop, acts_total 3, acts_in_delivery_tick 1,
  latency_ms 22.48, misses 3, fires 1, stop_command_len 7}`; `rearm`
  `{cleared true, mode_after_clear runtime, tick_after_clear_acts 1,
  mode_after_rearm_tick runtime, watchdog_tripped false,
  stop_delivered_latch false, policy_delivered false, policy_observations 1}`.
- `dashboard.reflex_deadline.analyze`: `available True`, `contract 15 / 15`,
  all flags false (`dep072..dep080`, `report_is_read_only true`), `open_items []`.
- Full suite: **3,775 passed** before the one env-only failure
  (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` — no
  jax, message names `mujoco`), then the touched suites 199 passed → 159 in the
  targeted run above.
- `ruff check --isolated` on the touched modules: one new finding
  (`F841` unused `wd_tick` in `_flags`) fixed; remaining findings are the
  parent commit's.

## Still open

- DEP-077, DEP-078, DEP-079 (policy context — observation buffer aliasing,
  inference context, world state).
- The policy still runs every tick and enforcement is paid at chunk load (both
  documented in iteration-075, not changed here).
