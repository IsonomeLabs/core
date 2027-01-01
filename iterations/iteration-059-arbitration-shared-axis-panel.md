# Iteration 059: ARBITRATION · SHARED-AXIS COLLISION — the dashboard watches `apply_feedback_batch` compose (direction 11 / DEP-048..051)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Frontend dashboard (cron role B)
**Depends on**: `research/cross-pillar-arbitration.md`, `examples/arbitration_probe.py`
(landed this run from the interrupted direction-11 research)
**Advances**: the live dashboard now shows what one feedback batch does to a shared axis —
offers, steps, the silent drop, the phantom event, the pooled conflict report — counted
from outside the engine because the framework has no expression for "offered but not
applied" (DEP-049).

## Summary

Direction 11 measured that `apply_feedback_batch()` keeps only the **last** offer per
axis (phase 1 computes a step per offer into `updates[axis]`, overwriting the earlier
one; phase 2 iterates the surviving keys), that priority is batch position rather than
confidence, and that the audit log records the dropped push as a move. The dashboard
panel re-measures the same facts on the live agent:

- `ArbitrationProbe` wraps `engine.apply_feedback_batch` and, per batch, groups the
  offers by axis in batch order, then reports **offered / steps / dropped**, the
  `FEEDBACK_APPLIED` events emitted for offers that did not step (**phantom events**),
  whether a dropped offer's `(pillar, axis)` cooldown `hit_count` moved (**ghost cooldown
  hit**), and whether an overwritten offer had higher confidence than the winner
  (**confidence inversion**).
- An AST scan gives the **reachable collision set**: 10 literal
  `Feedback(tension_axis_id=...)` sites, 1 cross-pillar (`isonome/cognition/pillar.py:929`
  → Mneme's `consolidate_prune`), 3 axes with more than one writer.
- The shipped `detect_cross_pillar_conflicts()` is read verbatim from the event log so
  the panel shows the conflict it reports for the dropped axis.

## What changed

- `dashboard/server.py`
  - `_arbitration_sites()` — AST scan of `Feedback(` call sites, owners from
    `EquilibriumEngine.DEFAULT_AXES`, cached in `_ARBITRATION_SITES`.
  - `ArbitrationProbe` — wraps `apply_feedback_batch`; counters as above; `last_batch`
    with per-offer `applied` flags and the actual position change per axis.
  - `_arbitration_state(agent)` — payload: rule (`last_writer_wins`), batch order
    (`agent._pillar_map` keys), sites, event types + `has_superseded_event_type`,
    `observed_counts`, `conflict_reports`, per-axis `rows`, `cooldown_manager`,
    `flags` (dep048..051), `counters`.
  - `extract_agent_state` gains `"arbitration"`; `LiveAgent.__init__` installs the probe
    before the first tick.
  - `LiveAgent.tick` sends a real collision every 5th tick: cognition −0.10 (0.70) then
    mneme +0.30 (0.70) on `consolidate_prune` in one `apply_feedback_batch` (the cell-D
    pair). `--attach-cooldown` wires a `FeedbackCooldownManager` (opt-in: attaching one
    by default damps repeated pushes and breaks the band-edge geometry other panels
    pin — measured, `test_safety_filter_viz.py::test_strong_feedback_lands_on_band_edge`).
- `dashboard/index.html` — panel **ARBITRATION · SHARED-AXIS COLLISION** after SDK
  SURFACE: rule row, live row, flag chips (DEP-048..051), LAST BATCH line, 8-row axis
  table (owner, AST writers, collisions, dropped, last winner, position), warning
  banner, note. Badge `LAST WRITER WINS` / `DROP SEEN` / `NO DATA` / `UNAVAILABLE`.
- `dashboard/README.md` — panel section, `--attach-cooldown`, `state["arbitration"]`
  field list.
- `tests/dashboard/test_arbitration_viz.py` — 36 tests: site scan vs the probe's own
  `_feedback_sites()`, rule vs probe cells A/B/C/E, engine behaviour with the probe
  (1 step / 1 drop / 1 phantom / 0.0155 end position / inversion / ghost cooldown /
  read-only), live block (flags, last_batch, conflict report, rows), markup and 10
  headless node renders.

## Measurements

Bare engine, the cell-D batch `[cognition −0.10 (0.70), mneme +0.30 (0.70)]` through
`ArbitrationProbe`:

| quantity | value |
|---|---|
| batches / offered / steps / dropped | 1 / 2 / 1 / 1 |
| end position (start −0.1) | 0.0155 (last writer's step; sum would be −0.023) |
| `FEEDBACK_APPLIED` events / phantom events | 2 / 1 |
| winner | mneme |
| actual change | 0.1155 |
| conflict report | `consolidate_prune`, cognition vs mneme, intensity 0.14 |
| ghost cooldown hits (with manager) | 1 |

Live `LiveAgent` after 5 ticks: batches 1, offered 2, steps 1, dropped 1,
phantom_events 1, winner mneme, flags `{dep048: True, dep049: True, dep050: False,
dep051: True}`; conflict intensity pools upward from 0.14 as later single-pillar pushes
join the same axis in the log (0.1806 at 5 ticks — DEP-051 "measures magnitude over the
whole log").

Dashboard suite 395 passed (359 + 36); full suite run in this session.

## What is not claimed

- The probe is a **dashboard-side observation, not framework telemetry**; the framework
  still has no `SUPERSEDED` event and no `ArbitrationRecord` (DEP-048/049 open).
- `DEP-050` reads clear unless `--attach-cooldown` is passed; the panel says so instead
  of showing an unobservable zero as a clean bill.
- The live actual change is not the probe's 0.1155: `LiveAgent` runs adaptive damping,
  so only direction (the last writer's) is asserted in the live test.
