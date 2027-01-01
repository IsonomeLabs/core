# Iteration 051: event identity — `event_id`, `agent_id`, `agent_tick`, `dropped_before` (DEP-025)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research direction 4.1 (`content/systems/distributed-systems-architecture.md` §4), DEP-025 (registered from that research), iteration-050 (store clock — unrelated, but the same "publish what the log is" theme)
**Advances**: DEP-025 — the event log's `tick` is documented as the engine's event ordinal, every event now carries `event_id`, `agent_id`, `agent_tick`, and the log reports `dropped_before`.

## Summary

Research direction 4.1 measured the tension event log's identity surface and
found it empty: `TensionEvent` had 8 fields, no event id and no agent id;
`EquilibriumEngine._tick` is an *event* counter that only advances while a log
is attached (a fresh agent reads 0, and 10 agent ticks × 8 axes record ordinal
80); tick values collide across every agent, so a merged log had nothing to
attribute a row to; FIFO eviction dropped the oldest event with no offset; and
`IsonomeAgent` never enabled a log, so the only producer in the tree was the
dashboard.

Depended on nothing external (additive fields, no consensus), so this is the
smallest honest fix: the log now **issues** an id, the engine **stamps** the
recorder, and the log **reports** what it dropped. Nothing about the update
path changed — `tick` is still the event ordinal (the serialized key is kept),
legacy payloads still deserialize, and no controller reads any of the new
fields.

**Exit question answered: yes.** For two agents ticked 10 times each with 8
axes (a pillar drained inside `tick()` — the real path), `agent_tick` reads
`[1 … 10]` while the engine's event ordinal reads 82 (`80` feedback events + 2
other events); a merged two-agent log keeps attribution (`e0` 80 events / `e1`
80 events, both `agent_id`s distinct) even though the ordinals still collide
across agents and the `event_id`s both start at 0.

## What was built

`isonome/equilibrium/event_log.py`:

1. `TensionEvent` gains `event_id`, `agent_id`, `agent_tick` (11 fields total,
   the 8 originals unchanged). `to_dict` / `from_dict` carry them; a
   pre-DEP-025 payload restores them as `None` (unknown), never guessed.
2. `TensionEventLog.record(..., event_id=None, agent_id=None, agent_tick=None)`
   — all keyword-only. With `event_id=None` the log issues the next id
   (`0, 1, 2, …`, never reused; a FIFO eviction drops the event, not its id).
   Passing an explicit `event_id` preserves it (re-ingest / merge).
3. `TensionEventLog.dropped_before` — how many events FIFO eviction has
   discarded from the front; `events()[0].event_id == dropped_before` on a
   saturated log. `next_event_id` reports the next id to be issued.
   `reset()` starts a new epoch (id counter 0, `dropped_before` 0).
4. `TensionEventLog.query(..., agent_id=None)` — the only join key that
   survives a merge.
5. `to_dict`/`from_dict` persist `next_event_id` / `dropped_before`; a payload
   without them resumes from the highest id present (0 when none).

`isonome/equilibrium/__init__.py`:

6. `EquilibriumEngine._record_event(...)` — the single write site (it replaced
   every `if self._event_log is not None: self._tick += 1; record(...)` block).
   A no-op without a log, so the ordinal behaviour is bit-identical.
7. `set_event_attribution(agent_id=, agent_tick=)` / `event_attribution` — the
   engine never guesses an identity; a bare engine leaves both `None`.
   `event_ordinal` — `_tick`, documented as an event counter.
8. `to_dict` / `from_dict` carry `event_ordinal` and `event_attribution`
   (pre-DEP-025 payload → ordinal 0, attribution unset: a restored agent no
   longer reuses 1..N against a log it restored).

`isonome/agent.py`:

9. `IsonomeAgent(..., enable_event_log: bool = False, event_log_max_events:
   int = 1000)` — opt-in, default off (memory + per-event cost). The agent
   binds its `agent_id` in `__init__` and re-binds `agent_tick` at the top of
   every `tick()` (before any pillar feedback), and after `from_dict`.

## Measurements (`python examples/distributed_semantics_probe.py`, cell B)

| quantity | pre-fix | post-fix |
|---|---|---|
| event fields | 8 (`axis_id, confidence, delta, event_type, position_after, position_before, source_pillar, tick`) | 11 (+ `event_id, agent_id, agent_tick`) |
| `store`-time attribution | — | `agent_id` == `agent.identity.id`, `agent_tick` == `tick_count` |
| 3 agents × 10 ticks (hand walk) | `agent_ticks [10,10,10]`, `event_counter_ticks [80,80,80]`, 80 ordinals shared | same ordinal behaviour; `event_id` 0…79 per log; attribution preserved |
| merged log (e0 + e1) | 160 events, nothing to separate them | 80 / 80 by `agent_id`, 2 distinct ids, ordinals still collide (documented) |
| bounded log (max 5, 8 records) | keeps 5, drop silent | keeps 5, `dropped_before 3`, first id 3 |
| fresh agent | no log, ordinal 0 | no log, ordinal 0 (opt-in unchanged) |
| tick-driven (pillar drained inside `tick()`, 10 × 8 axes) | `agent_tick` did not exist | `agent_tick` `[1 … 10]`, ordinal 82, `agent_tick == ordinal` **False** |

The two drivers attribute differently and both are honest: the hand-applied
`walk()` puts feedback into the engine *before* the tick that counts it, so
those events carry the tick count at that moment (0…9); the pillar drained
*inside* `tick()` sees `agent_tick == tick_count` (1…10). "The agent's tick
count at record time" is the contract, not "the tick this event belongs to".

Dashboard (`dashboard/server.py`, `dashboard/index.html`) is the consumer: the
EVENT IDENTITY block flipped by itself (it reads `TensionEvent` fields and the
`inspect` surface), the self-test now asserts `event_id` monotone, `agent_id`
stamped, `agent_tick` separate and `dropped_before` reported, and `LiveAgent`
binds the attribution before applying feedback (it drives the engine directly,
so it must maintain the same order as `IsonomeAgent.tick()`).

## Tests

- `tests/test_event_identity.py` — 29 tests: id issuance/never-reused, FIFO
  `dropped_before` and front id, legacy payload round-trip (`None`, not a
  guess), ordinal still counts events only with a log attached, attribution
  binding in `__init__` / `tick()` / `from_dict`, 10 ticks × 8 axes = ordinal
  80 with `agent_tick` 10, merged log attribution and `query(agent_id=…)`,
  `IsonomeAgent(enable_event_log=)` opt-in and max-events, restore continues
  the ordinal instead of reusing 1..N.
- `tests/test_distributed_semantics_probe.py` — 20 tests (cell B extended for
  the new fields and the exit-question driver).
- `tests/dashboard/test_event_identity_viz.py` — 17 tests (self-test cells,
  badges, live agent ordinal-vs-tick).
- Full suite: 2991 passed, 4 skipped; 1 env-only failure
  (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` —
  no mujoco/jax in this container, pre-existing).
- `ruff` clean on `isonome/equilibrium/event_log.py`, the new test file and the
  probe; `mypy` clean on `event_log.py`.

## What this does not do (out of scope, still open)

- No idempotency key for `store()` (DEP-027), no fleet cut descriptor
  (DEP-026), no wall clock anywhere (DEP-024, DEP-026).
- `tick` is not renamed in the serialized payload (kept for compatibility) and
  the ordinal stays per engine — there is no global counter and no consensus.
- The log is not enabled by default; `LiveAgent` still attaches one directly.
- Nothing reads `agent_id` / `agent_tick` in a controller; no replay tool yet.
