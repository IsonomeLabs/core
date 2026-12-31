# Iteration 038: Fleet tension view — read-only aggregate over snapshots (DEP-011 phase 1)

**Date**: 2026-12-31
**Status**: Complete (phase 1 of 4; exit question answered NO in the tested regime)
**Role**: Improvement (cron role A)
**Depends on**: research/multi-agent-equilibrium.md (direction 4), dashboard fleet view (role B, direction 4 / DEP-011 read-only phase)
**Closes**: DEP-011 phase 1

## Summary

Every `IsonomeAgent` owns a private `EquilibriumEngine`. Nothing in the
framework aggregated tension state across agents, so "my axis is off" and "the
shared resource is exhausted" were indistinguishable from inside a controller,
and the only cross-agent surface was the dashboard's `extract_fleet_state`.

This iteration adds the framework-side surface: `FleetTensionView` in
`isonome/equilibrium/fleet.py`, a frozen dataclass that reads
`TensionSnapshot`s and writes to **nothing**. `coupling_w` defaults to `0.0`,
so no agent's trajectory changes (pinned by a lockstep trajectory test).

The view keeps the three quantities the research says must not be conflated
apart, and answers the phase-1 exit question with a **negative** result that is
recorded rather than buried:

- the fleet view's worst-agent attribution is **identical** to the per-agent
  `EquilibriumHealthScore` ranking (same agent picked on 100% of 1,394 scored
  windows);
- both are **worse than chance** at predicting which agent oscillates next
  (0.20–0.21 vs 0.333), while the *calmest* agent and the previous-window top
  oscillator both beat chance (0.48–0.52). Mean reversion dominates: the
  currently-worst agent is the agent most likely to be restored, not the agent
  most likely to oscillate next.

## Problem

```
grep -rn "Fleet\|fleet" isonome   # nothing
```

- DEP-011 (opened 2026-12-31 by role C after research direction 4): no
  fleet-level equilibrium surface. The dashboard built the consumer reference
  first (read-only `extract_fleet_state`, `/api/fleet`, FLEET VIEW panel) and
  measured that a fleet mean can cross the single-agent stuck threshold with
  only one biased member.
- The framework had no `TensionSnapshot` aggregation, no medium saturation Ω,
  and no way to ask the research's exit question at all: *"does the fleet view
  predict which agent oscillates next better than that agent's own
  health_score?"*

## Solution

### `isonome/equilibrium/fleet.py` (new, ~480 lines)

| Piece | Behaviour |
|---|---|
| `FleetTensionView(snapshots, coupling_w=0.0, envelope=1.0, axis_weights=None)` | Frozen dataclass. Validates `coupling_w >= 0`, `envelope > 0`, weights finite and `>= 0`. |
| `from_agents(agents, ...)` | Reads `agent.engine.snapshot()` per agent. Pure read; agents without an `engine` are skipped and counted in `skipped_agents`. |
| `aged(max_age_s, now=None)` | Gossip rule: drops stale snapshots (age `> max_age_s`), accumulates `stale_dropped`, preserves configuration. Boundary kept; future timestamps kept (clock skew ≠ staleness); naive and tz-aware timestamps both handled. |
| `medium_saturation()` | Ω_a = mean_i \|position_i − default_i\| / envelope. Unsigned load. `saturation_exceeded` when Ω_a ≥ 1. |
| `fleet_deviation()` | Signed per-axis mean of (position − default). Opposite deviations cancel. |
| `weighted_deviation()` | Scalar \|fleet deviation\| weighted over the selected axis subset (Σ w·\|dev\| / Σw). Uniform weights (no map given) → `plain_mean_equivalent = True` so nobody reads it as a slow-mode aggregate. |
| `offsets()` | Per-agent `default_position` carried by agent, never averaged; `mean_default_position` reported alongside for contrast only. |
| `per_axis()` | mean/min/max position, spread, mean & worst deviation, `worst_agent`, `hidden_gap`, `mean_hides_worst`, weight, `selected`, offsets. |
| `coupled_drive(agent)` | Pure computation of `own_dev + w · fleet_dev`. At `w = 0.0` it is exactly the agent's own deviation. Never applied by the framework. |
| `reciprocal()` | Identity health: `n_agents`, `reciprocal = distinct/snapshots`, `duplicate_agent_ids`, `unidentified_snapshots`, `stale_dropped`, `skipped_agents`. |
| `summary()` / `to_dict()` | JSON-serialisable view: per-axis state, relative stress verdict (`mean_stress` + `worst_agent` + `worst_stress` + `hidden_gap` + `mean_hides_worst`), diagnostics (`hidden_outlier_axes`, `saturation_exceeded_axes`, `missing_axis_contributors`). |

### Design rules encoded (each traceable to the research)

- `coupling_w = 0.0` default → no flag day; `behaviour_changes: False`.
- Fleet verdicts are **relative** (mean→worst gap + worst-agent attribution),
  never an absolute mean threshold (role-B measurement in a 3-agent fleet).
- Duplicate agent ids and unidentified snapshots are reported next to the
  numbers (an aggregate over rows is only valid if rows are distinct entities).
- Missing axes are counted per axis rather than silently shrinking `n`.

### `examples/fleet_view_probe.py` (new)

Reproducible measurement of the exit question: N real agents, random feedback
(independently or common-mode) each tick, then compare four one-step-ahead
predictors of the agent with the most sign reversals in the next W ticks.

```
python examples/fleet_view_probe.py --seeds 1 2 3 4 --ticks 200
INDEPENDENT  windows=709  chance=0.333
       fleet: 0.202
      health: 0.202
  min_stress: 0.484
     persist: 0.434
COMMON-MODE  windows=685  chance=0.333
       fleet: 0.213
      health: 0.213
  min_stress: 0.495
     persist: 0.521
```

**Exit question: NO.** In this regime the fleet view is not better than the
per-agent health score — it selects the same agent 100% of the windows — and
both are anti-predictive (≈0.20 vs 0.333 chance). This does **not** mean the
aggregate is useless (it is a diagnostic identity surface), but it means there
is no evidence here for phase-3 coupling or for the axes having shareable
structure that predicts the next oscillator. Any phase-3 work would need a
regime where the fleet view actually beats `health_score` first.

## Verification

- `tests/test_fleet_tension_view.py`: **71 tests**, covering validation, empty
  view, signed vs absolute deviation, Ω scaling & exceedance, worst-agent
  attribution & hidden-gap rule, offsets-not-averaged, weight normalisation &
  selection, unknown weight axes, zero-total weight (no NaN), staleness (drop,
  boundary, future, accumulate, naive timestamps), reciprocity/duplicate ids,
  missing-axis contributors, coupled drive at `w=0` and `w>0`, real agents
  (`from_agents` pure read, tick count unchanged, biased member is worst),
  JSON summary, dashboard cross-surface agreement (mean_position, spread,
  mean_deviation, worst_agent, coupling_w), and lockstep trajectory equivalence
  (observed vs control agents diverge by 0.0 over 5 ticks × 2 agents).
- `python -m pytest -q --ignore=tests/test_mjx_bridge.py --ignore=tests/test_sim_backend_gap.py`
  → **2430 passed, 4 skipped**. `tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`
  and `tests/test_mjx_bridge.py` fail only because mujoco/jax is not installed
  in the sandbox (pre-existing, env-only: message is "mujoco is required").
- `ruff check isonome/equilibrium/fleet.py tests/test_fleet_tension_view.py examples/fleet_view_probe.py` → clean.
- `mypy isonome/equilibrium/fleet.py` → clean.

## Files

- `isonome/equilibrium/fleet.py` (new)
- `isonome/equilibrium/__init__.py` (re-export `FleetTensionView`, `FLEET_HIDDEN_GAP`)
- `tests/test_fleet_tension_view.py` (new, 71 tests)
- `examples/fleet_view_probe.py` (new)

## What is NOT done (phase 2+)

- No shared attention-budget pool (phase 2: medium as common stomach).
- No coupled drive applied to any controller, no fleet gate, no `w` sweep. The
  phase-1 measurement gives no evidence to justify starting phase 3.
- Untested: a task-driven regime (real `Task`s, pillar feedback) rather than
  synthetic constant feedback; whether a fleet view of a *different* aggregate
  (e.g. per-axis spread or Ω) beats `health_score` when the health score is
  denied drift information.
