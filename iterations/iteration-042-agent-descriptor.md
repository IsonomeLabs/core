# Iteration 042: bounded control-plane descriptor (DEP-017 phase 1)

**Date**: 2026-12-31
**Status**: Complete (phase 1 of DEP-017)
**Role**: Improvement (cron role A)
**Depends on**: iteration-038 (FleetTensionView, the aggregate this feeds), iteration-040 (anchored decay — the reason a maintenance budget is a delay, not a law change)
**Advances**: DEP-017 (P1 of the research roadmap in `content/robotics/control-plane-data-plane-robotics.md`)

## Summary

The fleet surface had no bounded publication contract. Measured here:

| Quantity | Bytes |
|---|---|
| `TensionSnapshot` JSON (one agent, 8 axes) | 1,612 |
| `FleetTensionView.summary()` JSON (3 agents) | 6,367 |
| `AgentDescriptor.to_bytes()` (one agent, 8 axes, pillars, no weights) | **343** |
| `AgentDescriptor.to_bytes()` (+ 8 slow weights + 2 flags) | **433** |
| Ceiling (`DESCRIPTOR_MAX_BYTES`) | 512 |

`AgentDescriptor` is now the contract the control plane may read: a frozen,
read-only, size-capped projection of one agent's tension state. Nothing on the
write path changed — this is P1 of the DEP-017 roadmap (read-only first).

## Problem

DEP-017 (research, role C, 2026-12-31) measured that a `TensionSnapshot` is
~1.6 kB per agent and `summary()` ~6.1 kB, against a published control-plane
budget of ~180 B at 10 Hz (context-plane paper, arXiv:2609.00659). Rule R4:
"the control plane may only see a bounded descriptor — never the data plane".
There was no descriptor type, no size ceiling, and no test that would keep one.

Detection: `grep -rn "AgentDescriptor\|max_entries\|tick_budget" isonome/` →
only an unrelated `max_entries` in `sim/vla_inspector.py`.

## Solution

### `isonome/equilibrium/descriptor.py` (new)

```python
@dataclass(frozen=True)
class AgentDescriptor:
    agent_id: str                       # "" = unidentified
    tick: int
    positions: Mapping[TensionID, float]
    deviations: Mapping[TensionID, float]   # position - default_position
    anchor_age_s: float = 0.0           # liveness of per-tick maintenance
    slow_weights: Mapping[TensionID, float] | None = None   # DEP-013, carried not applied
    flags: frozenset[str] = frozenset()
    timestamp: datetime = field(default_factory=now)
    pillars: Mapping[TensionID, Pillar] | None = None
```

- `to_bytes()` / `from_bytes()` — compact binary layout (magic `IDSC`,
  version 1, network byte order), float64 for positions and deviations so a
  snapshot → descriptor → snapshot round trip loses nothing beyond one
  rounding of `position - deviation`. `to_bytes()` **raises** over 512 B; it
  never truncates. `from_bytes()` refuses anything over the ceiling, bad
  magic, unknown version, truncation, trailing bytes, duplicate axis ids and
  invalid UTF-8 (a 511-byte truncation sweep is a test).
- Axes are serialised in sorted id order → identical bytes regardless of
  mapping insertion order; the decoder iterates the encoded order.
- `from_snapshot(snapshot, *, tick, anchor_age_s, slow_weights, flags)`:
  pure projection. `from_agent(agent)` reads `agent.engine.snapshot()`,
  `agent.tick_count` and derives `anchor_age_s` from `state.last_active`
  (an agent with no engine raises — publishing nothing is not the same as
  publishing).
- `to_snapshot()` returns a `DescriptorSnapshot`: snapshot-*shaped*
  (`timestamp`, `axes`, `agent_id`), not a `TensionSnapshot`. Pole names are
  not part of the contract and come back empty; `pillar` is carried per axis
  so the reconstruction does not have to guess attribution; an unidentified
  agent stays legal (`agent_id=""` → `None` → `unidentified-N` label).
- Validation at construction: positions finite in [-1, 1]; deviations cover
  exactly the same axes and cannot place the recovered default outside
  [-1, 1] (with 1e-12 slack); tick ≥ 0; `anchor_age_s` finite ≥ 0; slow
  weights finite ≥ 0 over known axes; flags non-empty ≤ 64 B; ≤ 255 axes.

### `isonome/equilibrium/fleet.py`

- `FleetMember: TypeAlias = TensionSnapshot | DescriptorSnapshot` — the
  aggregate now takes either member type through **one** code path
  (`_label`, `_axis_map`, `per_axis`, `aged`, `stress`, `coupled_drive`).
- `FleetTensionView.from_descriptors(descriptors, *, coupling_w, envelope,
  axis_weights)` — projects each descriptor with `to_snapshot()` and calls the
  same constructor as the snapshot path. `slow_weights` are **not** applied
  as `axis_weights`: the caller's weighting stays the only weight source, so
  the two paths cannot silently disagree about which axes are selected.
- Default `coupling_w = 0.0` and observation-only semantics unchanged.

### `isonome/agent.py`

- `IsonomeAgent.tick_count` — public read-only property over `_tick_count`
  (the descriptor's `tick` had no public source; everything else read the
  private counter).

### `isonome/equilibrium/__init__.py`

- Exports `AgentDescriptor`, `DescriptorSnapshot`, `DESCRIPTOR_MAX_BYTES`.

## Verification

`tests/test_agent_descriptor.py` — 40 tests:

| Group | Asserts |
|---|---|
| ceiling | 8-axis descriptor + weights + flags ≤ 512 B; weights grow the payload monotonically; 450-char agent id raises ("publication ceiling"); >512 B input rejected by `from_bytes` |
| round trip | every field survives (exact dict equality); re-encode is byte-identical; axis insertion order irrelevant; naive timestamp stays naive, aware stays UTC; `""` agent id → `unidentified-0` |
| strict parsing | bad magic, unknown version, every truncation offset 1..n-1, trailing bytes |
| validation | 14 parametrized invalid states + non-str agent id + bool tick |
| projection | defaults recovered (`position - deviation`), pillars preserved, poles empty, survives serialisation |
| equivalence pin | `from_descriptors` == `from_agents` on 3 live agents across 4 views (uniform; coupling 0.25/envelope 0.8; weighted; one axis zero-weighted) — full `summary()`, labels, axes, reciprocal and `coupled_drive()` compared at 1e-12; plus partial axis coverage |
| semantics | slow weights carried but not applied (uniform weights, identical `weighted_deviation`); `aged()` drops stale descriptor members and leaves the original untouched; summary is JSON-safe and `mode == "observation_only"` |
| from_agent | tick == `agent.tick_count` (public, read-only), `anchor_age_s >= 0`, id/pillars populated; engine-less agent raises |

- Full suite: **2551 passed, 4 skipped**, 1 pre-existing env-only mujoco
  failure (`test_mjx_bridge_raises_without_jax`, no jax in the sandbox).
- `ruff check` clean on `descriptor.py`, `fleet.py` and the test file;
  `ruff format` applied to the two new files only (agent.py has pre-existing
  format drift that was not touched).
- `mypy` clean on `descriptor.py` and `fleet.py` (4 pre-existing errors in
  `agent.py` at unrelated lines).
- Equivalence probe on real agents: 3 × 343 B wire payload for a fleet whose
  `summary()` is 6,367 B in JSON.

## Files

- `isonome/equilibrium/descriptor.py` (new, ~470 lines incl. docstrings).
- `isonome/equilibrium/fleet.py` — `FleetMember`, `from_descriptors`.
- `isonome/equilibrium/__init__.py` — exports.
- `isonome/agent.py` — `tick_count` property.
- `tests/test_agent_descriptor.py` (new, 40 tests).

## What is NOT done

- P2: no maintenance budget (`consolidate(max_entries=…)`) — DEP-017's
  falsifiable experiment (tick p99 vs retention equivalence) is still open.
- P3: no `PillarLease` epoch / execution-time authority check.
- P4: no coupled drive (still `coupling_w = 0.0`, no writer exists).
- No threads, no planes, no scheduler, no per-pillar split.
- `slow_weights` are carried on the wire but no derivation (DEP-013) fills
  them yet; `FleetTensionView` ignores them by design.
- The dashboard does not consume descriptors yet — it reads snapshots.
- `to_snapshot()` is lossy for pole names by design; a consumer that needs
  them must read the snapshot, not the descriptor.
