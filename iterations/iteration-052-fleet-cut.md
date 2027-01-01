# Iteration 052: the fleet cut — `TensionSnapshot.tick` and `FleetTensionView.cut()` (DEP-026)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research direction 4.1 (`content/systems/distributed-systems-architecture.md` §3), DEP-026 (registered from that research), iteration-051 (event identity — the same "a field named tick is not a clock" defect, one plane over)
**Advances**: DEP-026 — a fleet reading now labels the ticks it mixes: `min_tick`, `max_tick`, `skew`, `mixed`, `complete`, per-member ticks. Read-only; no aggregate arithmetic changed.

## Summary

A `FleetTensionView` built from three agents ticked 12 / 10 / 4 could not say
which ticks it mixed. `TensionSnapshot` had four fields
(`agent_id, axes, timestamp, trigger`) and **no tick**; `summary()` had no key
containing `tick`; and the only time on a member was `timestamp`, stamped by
`snapshot()` at **read** time — measured skew **3.4e-5 s** while the logical
skew was **8 ticks**. So a fleet gate or shared-budget pool reading
`weighted_deviation()` had no way to tell a simultaneous reading from an
8-tick-stale one, and the gossip rule `aged(max_age_s)` cannot fire on a view
built by `from_agents` (the timestamp belongs to the reader, not the member).

There is no snapshot algorithm to add: with no inter-agent channels every set
of per-agent reads is Chandy-Lamport-consistent for free. What is missing is a
**cut label** — and that is the whole change. Nothing about the aggregate
arithmetic moved: a labelled reading and an unlabelled one return the same
`per_axis`, `stress`, `weighted_deviation`, `medium_saturation` (pinned by
`test_cut_does_not_change_the_aggregate_arithmetic`).

**Exit question answered: yes.** On a 3-agent fleet ticked 12 / 10 / 4,
`view.cut()` reports `min_tick 4`, `max_tick 12`, `skew 8`, `mixed True`,
`complete True`; on an evenly ticked fleet (6 / 6 / 6) `skew 0`,
`mixed False`; and `from_descriptors(AgentDescriptor.from_agent(a) …)` returns
a `cut()` dict **equal** to `from_agents(agents).cut()`.

## What was built

`isonome/types/__init__.py`:

1. `TensionSnapshot.tick: int | None = None` (ge=0). Additive; a legacy
   payload restores it as `None` ("the reader did not know"), never 0. The
   field description says explicitly that it is the agent tick counter and
   **not** `EquilibriumEngine._tick` (the event ordinal, DEP-025).

`isonome/equilibrium/__init__.py`:

2. `EquilibriumEngine.snapshot(agent_id=None, trigger=None, tick=None)`. The
   engine never fills it from its own counter: with a log attached and 5
   events recorded `engine.snapshot().tick is None` while `engine._tick == 5`
   (`test_engine_does_not_substitute_its_event_ordinal`).

`isonome/agent.py`:

3. `IsonomeAgent.tick()` labels the snapshot it returns **and** stores on
   `state.tensions` with `self._tick_count` (`model_copy` after feedback is
   applied). The birth snapshot in `__init__` is tick 0. A pillar drained
   inside `tick()` therefore sees events and the snapshot carry the **same**
   tick N (the real path; DEP-025's attribution order).

`isonome/equilibrium/descriptor.py`:

4. `DescriptorSnapshot.tick: int | None = None`; `AgentDescriptor.to_snapshot()`
   carries `int(self.tick)` through — which is what makes the two construction
   paths agree.

`isonome/equilibrium/fleet.py`:

5. `_agent_tick(agent)` / `_snapshot_tick(snapshot)` — accept only a
   non-negative `int` (`bool` rejected, missing → `None`). No coercion.
6. `from_agents` stamps each snapshot with the agent's `tick_count` when the
   engine left it unset (a snapshot that already carries a tick keeps it);
   `model_copy` guarded with `hasattr` so a duck-typed engine still works.
7. `FleetTensionView.cut()` → `{unit, min_tick, max_tick, skew, mixed,
   complete, members, missing_tick, note}`; reported under
   `summary()["cut"]`. `skew = max_tick - min_tick` **in ticks**, never
   seconds. `mixed = skew > 0`. `complete` is False when any member has no
   tick — an unknown is reported as missing, not counted as tick 0.
8. `aged()` recomputes the cut from the surviving members (`stale_dropped`
   already accumulates; the test drops a 60 s-old member and the cut goes from
   mixed to a single tick 9).

`examples/distributed_semantics_probe.py` (cell A rewritten for DEP-026):

9. Reports the cut of the uneven fleet, the even fleet, the descriptor-path
   agreement, and a **bare** `engine.snapshot()` (tick `None`, cut
   incomplete) side by side with the old timestamp skew.

## Measurements

`python examples/distributed_semantics_probe.py` (cell A):

| quantity | before DEP-026 | after |
|---|---|---|
| `snapshot_fields` | `agent_id, axes, timestamp, trigger` | `+ tick` |
| `member_snapshot_ticks` | — | `[12, 10, 4]` |
| `view.summary()` tick keys | `[]` | `min_tick, max_tick, missing_tick` |
| member timestamp skew | 3.4e-5 s | 3.4e-5 s (unchanged — read time) |
| cut (12/10/4) | — | `min 4, max 12, skew 8, mixed True, complete True` |
| cut (6/6/6) | — | `skew 0, mixed False, complete True` |
| `from_descriptors` cut == `from_agents` cut | — | True |
| bare `engine.snapshot()` tick | — | `None` → skew `None`, mixed False, complete False, missing `[agent]` |
| engine `_tick` (event ordinal) | `[0,0,0]` | `[0,0,0]` (unchanged) |

Test count: **2 991 → 3 031 passed**, 4 skipped, 1 env-only mujoco failure
(`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`, no
mujoco in the sandbox, pre-existing). 28 new tests in `tests/test_fleet_cut.py`
(snapshot field, agent stamping incl. tick-driven pillar, cut on agents, cut on
hand-built snapshots, guards), 9 rewritten/added probe pins in
`tests/test_distributed_semantics_probe.py`, 1 descriptor equivalence test
updated to carry the tick on both paths.

## What was deliberately not done

- No agreement/locks/leases: the label is the object, not an algorithm.
- `tick` is not required; legacy payloads restore `None` and a view without
  ticks reports an *incomplete* cut.
- `weighted_deviation` / `stress` / `per_axis` untouched (pinned by equality).
- `aged()` still does not fire on read-time timestamps — that needs a
  publication time, a different change.
- No wall-clock skew threshold: the skew is in ticks.
- The dashboard fleet payload (`framework` dict in `dashboard/server.py`) was
  **not** extended with `cut`; the consumer note is registered for role B
  (fleet panels should print the cut beside the tick counter, and the demo's
  uniformly-ticked agents will read `skew 0` — the honest display is the
  label, not a claim that the fleet is synchronous).

## Files

- `isonome/types/__init__.py` — `TensionSnapshot.tick`
- `isonome/equilibrium/__init__.py` — `snapshot(tick=)` passthrough
- `isonome/agent.py` — tick stamping on tick()/birth
- `isonome/equilibrium/descriptor.py` — `DescriptorSnapshot.tick`, `to_snapshot`
- `isonome/equilibrium/fleet.py` — `_agent_tick`, `_snapshot_tick`, `from_agents`
  stamping, `cut()`, `summary()["cut"]`
- `examples/distributed_semantics_probe.py` — cell A (DEP-026 surface)
- `tests/test_fleet_cut.py` (new, 28), `tests/test_distributed_semantics_probe.py`,
  `tests/test_agent_descriptor.py`

## Open

- DEP-027 (`store()` idempotency key) — next low-urgency item from 4.1.
- DEP-026's `cut` is a framework surface only; no consumer renders it yet.
