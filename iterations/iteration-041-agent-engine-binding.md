# Iteration 041: a fresh IsonomeAgent binds its pillars to its engine (DEP-016)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-040 (the per-tick consolidation path this makes reachable), iteration-024 (momentum-aware modulation), iteration-038-adjacent fleet work
**Closes**: DEP-016

## Summary

`BasePillar.bind_engine()` is what makes the equilibrium **pull** mechanism
work: after binding, `process_queued()` fetches a fresh
`PillarEquilibriumView` each tick, emits stress-reactive feedback, and calls
the pillar's `_on_equilibrium_sync()` hook. In the whole framework
`bind_engine()` had exactly one caller — `IsonomeAgent.from_dict()`.

A freshly constructed agent therefore had `pillar._engine is None` forever:

```
agent = IsonomeAgent(name="probe", mneme=MnemePillar(name="memory"))
agent.start()
agent._mneme._engine          # None
agent._mneme.equilibrium_view # None   (before and after tick())
```

so for an in-process agent none of the following ever ran:

- `_on_equilibrium_sync()` on any pillar,
- per-tick `MnemePillar` consolidation (the iter-040 decay path),
- iter-024 momentum-aware modulation (consolidate threshold boost, depth caps,
  parallelism reduction),
- cross-pillar modulation (Praxis in safe mode → reduce memory pruning),
- stress-reactive self-regulation feedback.

The same agent restored from a snapshot got all of it. **Behaviour depended on
how the agent was constructed**, and iteration-040's fix was reachable only for
restored (or manually bound) agents.

## Problem

```python
# isonome/agent.py, before
        self._pillar_map: dict[Pillar, BasePillar] = {}
        for p in [cognition, praxis, mneme]:
            if p is not None:
                self._pillar_map[p.pillar] = p

# ... bind_engine appears once, in from_dict():
        for pillar in agent._pillar_map.values():
            pillar.bind_engine(agent.engine)
```

Detection: `grep -rn "bind_engine" --include=*.py isonome/` → one call site,
inside `from_dict`. Repairing it was confined to the constructor; the restored
path already binds to the restored engine and re-binding to the same engine is
a documented no-op (`test_bind_engine_twice_same_is_ok`).

## Solution

### `isonome/agent.py`

```python
        # Bind pillars to this agent's engine so process_queued() pulls a
        # fresh PillarEquilibriumView each tick (same wiring from_dict uses).
        for _pillar in self._pillar_map.values():
            _pillar.bind_engine(self.engine)
```

- Placement: after `_pillar_map` is built, before any state/task setup, so the
  first `tick()` already has a view.
- `from_dict()` is unaffected: it constructs `cls(name=…)` with no pillars (so
  the constructor binds nothing), restores its own engine, attaches restored
  pillars, then binds them to the restored engine as before.
- Opt-out is unchanged and explicit: `pillar.unbind_engine()` → `process_queued`
  skips the view and the hook.
- A pillar already bound to a *different* engine now raises `IsonomeError`
  ("already bound … Call unbind_engine() first") at attach time instead of
  silently receiving no views. Sharing one pillar object between two agents is
  now a loud error rather than a silent no-op.

## Verification

`tests/test_agent_engine_binding.py` — 9 tests:

| Test | Asserts |
|---|---|
| `test_every_pillar_is_bound_to_the_agent_engine` | all three pillars `_engine is agent.engine` |
| `test_equilibrium_view_exists_before_the_first_tick` | view present right after construction |
| `test_tick_refreshes_the_view` | a new view object per tick |
| `test_mneme_consolidates_each_tick` | entry `last_decayed` advances on the first tick (iter-040 path live) |
| `test_repeated_ticks_do_not_drain_working_memory` | 50 fast ticks leave a WM entry > 0.99 (iter-040 + iter-041 together) |
| `test_unbind_disables_the_pull_path` | after `unbind_engine()`, no view and `last_decayed is None` |
| `test_pillar_already_bound_to_another_engine_raises` | `IsonomeError` at attach |
| `test_unbinding_first_lets_the_pillar_be_handed_over` | unbind → attach works |
| `test_restored_agent_keeps_the_same_binding` | restored agent bound to its own (distinct) engine |

- Full suite: **2484 passed, 4 skipped**, 1 pre-existing env-only mujoco
  failure. No existing test needed to change: the 2454-test baseline stayed
  green with the constructor binding in place.
- Probe: `strength` of a freshly stored entry went from `1.0` exactly (never
  decayed) to `0.99999997` after one tick — i.e. wall-clock decay is now
  applied to in-process agents at all.

## Files

- `isonome/agent.py` — constructor binds registered pillars to `self.engine`.
- `tests/test_agent_engine_binding.py` (new, 9 tests).

## What is NOT done

- No change to `_on_equilibrium_sync` itself, to stress-feedback policy, or to
  `coupling_w` (still 0.0; pillars still never write to each other's engines).
- Momentum-aware modulation is now *reachable* for fresh agents but was not
  re-measured against a frozen-parameter arm — that is DEP-012 (component
  attribution), untouched.
- A long-run (thousands of ticks) equilibrium trace for a fresh agent has not
  been compared against the restored-agent trace; the parity claim here is
  about wiring, not about trajectory equivalence.
