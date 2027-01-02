# Iteration 076: the rate bound — `max_velocity` per tick, and a dof mismatch refuses (DEP-074 resolved)

**Date**: 2027-01-02
**Status**: Complete (DEP-074 resolved; DEP-075, DEP-076 stay open)
**Role**: Improvement (cron role A)
**Depends on**: direction 15 (`research/reflex-deadline.md` §1.3, §3.3, rule R5),
probe cell C, iteration-075 (DEP-073: the chunk cursor)
**Advances**: `isonome/core/state.py` (`JointLimits.max_velocity`,
`SafeMotorCommand.clamp_reason`), `isonome/core/layers/reflex.py`
(`DofMismatchError`, `SafetyEnforcer` rate bound + fail-closed dof check),
`examples/reflex_deadline_probe.py` (cell C: bounded / per-joint / both-bounds /
no-dt / layer arms), `dashboard/reflex_deadline.py` (cell C twin, contract 7→9,
DEP-074 flag cleared), `dashboard/index.html` (`RATE` / `DOF` rows, labels,
note), `tests/test_safety_rate_bound.py` (34 tests),
`tests/test_reflex_deadline_probe.py`, `tests/dashboard/test_reflex_deadline_viz.py`,
`tests/test_sdk_surface_probe.py` / `tests/dashboard/test_sdk_surface_viz.py`
(count pins).

## Summary

Direction 15 measured the last unfixed safety defect on the reflex path: the
`SafetyEnforcer` was a **stateless position box**. Two consecutive commands
`[-1, -1]` → `[+1, +1]` were both inside the limits and the step (2.0 in one
control tick) passed with `was_clamped False`; a 4-dof command against 2-wide
limits was returned *unclamped* with `was_clamped False` — a check that cannot
be applied failed **open**. This iteration lands P2 of DEP-074:

- `JointLimits.max_velocity` — a per-joint rate bound in **command units per
  second**. `None` (the default) means *no rate bound*: the enforcer keeps no
  state, needs no `dt`, and its output is bit-identical to the pre-076 box.
- `SafetyEnforcer.enforce(cmd, limits, dt=None)` — with `max_velocity` set, the
  candidate is clamped to `reference ± max_velocity * dt`, where the reference
  is the previous **commanded** (post-clamp) value; the first call only
  establishes the reference (no rate clamp without a predecessor). `was_clamped`
  is `True` and `SafeMotorCommand.clamp_reason` names the bound: `"rate"`,
  `"position"` or `"rate+position"`. A rate bound with no `dt` raises
  `ValueError` (the enforcer does not guess a frequency).
- `DofMismatchError(ValueError)` — a command whose dof differs from the limits
  is **refused** with both dof counts named, instead of returned unclamped. A
  `max_velocity` whose shape differs from the limits is refused the same way.
- `ReflexLayer` passes `dt = 1 / control_freq` to every enforcement, so the
  stream the interpolator emits (0.02 per tick) is bound-limited to
  `max_velocity / control_freq` when the limits declare a rate.

| quantity | measured |
|---|---|
| legacy arm (no `max_velocity`), −1 → +1 | delta **2.0**, `was_clamped [false, false]`, reasons `[null, null]`, no state (unchanged) |
| bounded arm (`1 unit/s` per joint, `dt 0.01`) | `max_delta 0.01`, step **[-0.99, -0.99]**, `step_delta 0.01`, `was_clamped true`, reason **`rate`**, keeps the previous command |
| back-step from the clamped value | −1.0 requested from −0.99 → **-1.0**, delta 0.01; `max_step_delta 0.01` |
| per-joint (`0.5` / `2.0` units/s) | **[-0.995, -0.98]**, reason `rate` (0.005 / 0.02 per tick) |
| rate + position both bind | command **[1.0, 1.0]**, `was_clamped true`, reason **`rate+position`** |
| rate bound with no `dt` | `ValueError: max_velocity declares a rate bound; pass dt (the control period in seconds) to enforce it` |
| 4-dof command vs 2-wide limits | **`DofMismatchError: refusing command: 4 joints vs 2 in the limits (no clamp applied)`** (`dof_mismatch_command null`) |
| `JointLimits` fields | `lower, max_velocity, upper` |
| rate-bound tokens in the package | `isonome/core/layers/reflex.py`, `isonome/core/state.py` (no `ReflexConfig` field) |
| layer, bounded (`ReflexLayer.process`, 2 waypoints / 100 ratio) | 200 commands, max step **0.01**, 199 clamped, last 0.99 |
| layer, unbounded | 200 commands, max step **0.02**, 0 clamped, last 1.0 (unchanged) |
| unit tests | **34** in `tests/test_safety_rate_bound.py`; probe 46, dashboard panel 37 |
| public classes / docstring coverage | 247 (was 246: `DofMismatchError`) / 0.879 (was 0.8786) |

Exit question (DEP-074's): does a −1 → +1 step at 100 Hz clamp to the per-tick
delta with `was_clamped true`, and does the 4-dof/2-limit call refuse instead of
returning 5.0 unclamped? **Yes both** — cell C `bounded` (`step_command
[-0.99, -0.99]`, `step_delta 0.01`, `step_was_clamped true`, `step_clamp_reason
"rate"`) and `dof_mismatch_refused true`, `dof_mismatch_command null`.

## What changed

- `isonome/core/state.py`: `JointLimits.max_velocity: TensorLike | None = None`
  with a `model_validator(mode="after")` that rejects a wrong-dof or negative
  rate bound; `model_dump` keeps the pre-076 payload shape when the bound is
  absent. `SafeMotorCommand.clamp_reason: str | None = None` (`"position"`,
  `"rate"`, `"rate+position"`, or `None`).
- `isonome/core/layers/reflex.py`: `DofMismatchError(ValueError)`; `SafetyEnforcer`
  is now stateful **only** when a rate bound is declared (`_previous`,
  `reset()`, `previous_command`). The dof mismatch path raises. Rate clamp
  first, position clamp second (a position clamp cannot lengthen a step from a
  reference inside the box). `ReflexLayer.__init__` stores
  `dt = 1 / control_freq` and passes it to `enforce`.
- `examples/reflex_deadline_probe.py`: cell C is expanded to its own
  function (`rate_limit_cell`) with arms: legacy, bounded forward/back, per-joint,
  both bounds, no-`dt` refusal, dof refusal, and both layer streams; header prose
  and the `--cell C` output updated.
- `dashboard/reflex_deadline.py`: `_rate_limit()` re-derives the probe's cell C
  in the same nested shape (so the panel stays a twin of the probe, not a
  second convention); `_contract` grows 7 → 9 statements
  (`rate_bound_clamps_the_delta`, `dof_mismatch_is_refused`); `_flags.dep074`
  becomes `not(contract-held)` like DEP-072/073; `OPEN_ITEMS` drops DEP-074.
- `dashboard/index.html`: two new summary rows (`RATE`, `DOF`), their `put()`
  cells and zero-ids, two contract labels, the DEP-074 chip text
  (`RATE BOUND — max_velocity PER TICK, DOF REFUSED`), and a cell-C sentence in
  the note.
- `tests/test_safety_rate_bound.py` (new, 34 tests): legacy default bit-identity
  and statelessness; bounded clamp forward/back; per-joint; both bounds; dof
  mismatch refusal; `dt` required / positive; `JointLimits` validation (shape,
  non-negative, dump shape); `reset()`; `previous_command` clone; the layer's
  step bound and the legacy stream; the exit question.
- `tests/test_reflex_deadline_probe.py`: cell-C pins flipped to the done state
  (bounded, per-joint, both bounds, no-dt, both layer streams, token list);
  `TestRateLimit` legacy assertions kept and `dof_mismatch_is_refused` added.
- `tests/dashboard/test_reflex_deadline_viz.py`: `TestRateBoundCell` new (6
  tests); contract 9/9; `open_items` 2 (DEP-075, DEP-076); flags 3 clear / 3
  active; `RATE`/`DOF` rows; note names DEP-074 fixed, iteration-076.
- Count pins moved: sdk `public_classes 246→247`,
  `docstring_coverage 0.8786→0.879` (files stay 111, functions 34).

## Honest scope

- **The default is unchanged on purpose.** `max_velocity=None` keeps the
  position-only clamp, no state, no `dt`. A deployment that wants a rate bound
  must declare it per joint (`JointLimits(max_velocity=...)`) — the bound is
  **opt-in**, so no existing caller changes behaviour and no test that assumed
  a stateless box was weakened.
- **`ReflexConfig` still has no velocity field.** The bound lives on
  `JointLimits` because it is per joint (a scalar config field could not carry
  different rates). `config_has_velocity_bound` stays `False` and is asserted.
- **`dt` is the layer's control period, not a measured interval.** The enforcer
  uses `1 / control_freq` (100 Hz → 0.01 s) and does not read the tick's real
  duration; a tick that overruns its budget (DEP-072) still enforces against the
  nominal period. Clamping the *effective* rate to a measured `dt` would couple
  the safety bound to a wall-clock measurement — deliberately not done.
- **Rate clamp is applied to the commanded value, not the interpolated path.**
  The reference is the previous *post-clamp* command. When rate and position
  both bind the reason is `rate+position`; the order (rate then position) is
  documented in the class docstring.
- **No trajectory optimizer, no CBF, no dynamics.** The bound is a box on the
  per-tick delta. It does not know the plant, the payload or the controller.
- **Still open**: DEP-075 (`ReflexWatchdog` 0 callers, measures a period,
  `emergency_stop()` raises), DEP-076 (two `EmergencyStop` classes; a reflex
  kill escapes `Agent.run`; `SAFE_STOP` leaves the loop spinning).

## Verification

- `python -m pytest tests/test_safety_rate_bound.py tests/test_reflex_deadline_probe.py
  tests/dashboard/test_reflex_deadline_viz.py tests/test_sdk_surface_probe.py
  tests/dashboard/test_sdk_surface_viz.py`: **184 passed**.
- `python examples/reflex_deadline_probe.py --cell C`: `enforcer_step_delta 2.0`,
  `enforcer_was_clamped [false, false]`; `bounded.step_command [-0.99, -0.99]`,
  `bounded.step_was_clamped true`, `bounded.step_clamp_reason "rate"`,
  `bounded.max_delta 0.01`; `per_joint.step_command [-0.995, -0.98]`;
  `both_bounds.clamp_reason "rate+position"`; `dof_mismatch_refused true`,
  `dof_mismatch_command null`; `layer_rate_limited {emitted 200, max_step_delta
  0.01, clamped_count 199}`; `layer_legacy {emitted 200, max_step_delta 0.02,
  clamped_count 0}`.
- `python -c "from dashboard.reflex_deadline import analyze; ..."`: `available
  True`, `contract_held 9 / 9`, flags `dep074 False`, `open_items` 2
  (DEP-075, DEP-076).
- Full suite: **4,478 passed, 4 skipped, 1 env-only mujoco failure**
  (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`).
- `ruff check` on the touched modules reports **14 findings, 0 new** — every one
  is pre-existing (no `[tool.ruff]` in `pyproject.toml`: `UP006`/`UP035`
  `typing.List`, `UP037`, `PLR1730`, `PIE790`, and an `F821` at
  `isonome/core/state.py:464`); the same files at the parent commit report the
  same set under `--isolated`. Read this as "no new findings", not "clean".
  Do not run `ruff --fix` repo-wide — the `List` → `list` rewrites touch 100+ files.

## Still open

- **DEP-075** — `ReflexWatchdog` has 0 callers, measures an interval, and its
  `emergency_stop()` raises.
- **DEP-076** — two `EmergencyStop` classes; the governor's `SAFE_STOP` leaves
  the loop spinning, sends no zero command, resets to `idle`.
- The policy still runs every tick and enforcement is paid at chunk load
  (both documented in iteration-075, not changed here).
