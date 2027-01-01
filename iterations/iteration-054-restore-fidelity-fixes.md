# Iteration 054: a restore is a restore — F1, F4, F5 of the resume-fidelity audit (DEP-035, DEP-036, DEP-037)

**Date**: 2027-01-01
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: research direction 9 (`research/resume-fidelity.md` §3.5–3.6, §4.2 F1/F4/F5, §5 Q1), DEP-035, DEP-036, DEP-037
**Advances**: Three of the five resume-fidelity fixes. `restore()` now leaves a pillar
initialized so `from_dict() → start()` no longer rebuilds `_on_initialize` over the
recovered state (DEP-035); the agent's lifecycle round-trips and a terminated
checkpoint resumes as idle (DEP-037); Praxis's safety/delegation gates get Cognition's
calibrator re-attached when the payload records that the pillar was wired to one
(DEP-036). Also fixed: `CognitionPillar._ticks_without_gc` (reported by `stats()` but
never serialized) now round-trips.

## Summary

The direction-9 audit found that a JSON checkpoint keeps counters and drops the state
they count. Three of its five fixes were the small ones: one line in `restore()`, one
mapping decision for lifecycle, one re-wire for a calibrator that cannot be serialized.
All three are in, and the probe measures them at the level where they are real.

**DEP-035 — `restore()` did not mark the pillar initialized.**
`BasePillar.initialize` guards on `if self._initialized: return`, and every pillar's
`restore()` rebuilt its subsystems directly without setting the flag. So the natural
`from_dict() → start()` sequence re-ran `_on_initialize`, built a new attention system
and reasoning engine, and wiped the recovered `gc_cycles`, attention ECE and calibrator
predictions. Fix: `BasePillar.mark_restored()` sets `_initialized = True` (all three
pillars call it at the end of `restore()`), and `initialize()`'s already-initialized
branch now binds `_state` if it is still `None` — so a restored pillar gets its
`AgentState` on `start()` without re-running anything. Nothing besides
`_on_initialize` reads `initialized` (grep over `isonome/`: only the guard and the
property; tests/dashboard are the only consumers), which answers the second half of Q1.

**DEP-037 — lifecycle did not round-trip.** `to_dict()` now writes `"lifecycle"` and
`from_dict()` restores it. TERMINATED maps to IDLE (a deserialised agent is being
resumed, not stopped); an unknown value warns and restores as idle; an older payload
without the key keeps the constructor default (`created`). Transient tick states are
restored verbatim, although `tick()` always returns to IDLE, so checkpoints taken
between ticks only ever carry idle/paused/created/terminated.

**DEP-036 — the delegator's calibrator is owned by Cognition.** The calibrator cannot
be serialized with Praxis, so `ActionOrchestrator.from_dict()` returned a gate with
`_calibrator=None` (mode UNCALIBRATED). The fix is a *recorded reference*: `PraxisPillar.serialize()` writes
`_pillar_config["has_calibrator_reference"]` (true when `PraxisPillar._confidence_calibrator`,
`ActionOrchestrator._confidence_calibrator` or the gate's `_calibrator` is set), and
`IsonomeAgent.from_dict()` re-attaches `cognition.reasoning.calibrator` via
`praxis.set_confidence_calibrator(...)` only when that flag is true. An agent that never
wired a calibrator does not acquire one on restore — the reverse divergence the
unconditional re-wire would have introduced. `DelegationGate.from_dict(..., calibrator=)`
and the ownerless `ActionOrchestrator.from_dict()` behaviour are unchanged.

**GC clock.** `CognitionPillar._ticks_without_gc` drives auto-GC scheduling and was
listed in `stats()` but never written by `serialize()`: 3 before the checkpoint → 0 after.
Now serialized/restored like the other pillar scalars.

## Measurements

`python examples/resume_probe.py --json`:

| cell | quantity | before | after |
|---|---|---|---|
| E | `payload_has_lifecycle` | False | **True** |
| E | lifecycle after restore | created | **idle** |
| E | pillar `initialized` after restore | False | **True** |
| E | after `start()`: `gc_cycles` / `attention_ece` / `calibrator_predictions` | 0 / 0.0 / 0 | **2 / 0.42 / 25** |
| F | flat stat keys differing (of 77) | 11 | **9** |
| F | `agent.lifecycle` in diff | yes | **no** |
| F | `cognition.ticks_without_gc` in diff | 3 → 0 | **no** |
| F | delegation gate, wired agent: live / restored mode | OVERCONFIDENT / UNCALIBRATED | **OVERCONFIDENT / OVERCONFIDENT** |
| F | wired payload `has_calibrator_reference` | (no key) | **True** |
| F | unwired agent: payload flag / restored orchestrator calibrator | — | **False / False** |
| A–D | registry, surprisal, trajectory, reasoning ledger | — | unchanged (DEP-033, DEP-034 still open) |

Probe cell F's gate measurement moved from an isolated `ActionOrchestrator` round-trip
to a full agent round-trip: the orchestrator has no owner for a calibrator, so the
agent is the level at which the defect (and the exit question) is defined. The isolated
orchestrator's `from_dict(..., calibrator=kwarg)` contract is still pinned in tests.

**Exit questions answered: yes (Q1, and Q4 with a caveat).**
- Q1: after `restore()` a pillar is initialized, and `start()` leaves `gc_cycles`,
  `attention._calibration_ece` and `calibrator.total_predictions` unchanged — and binds
  `pillar.state`. Nothing besides `_on_initialize` reads `initialized`.
- DEP-036: with the recorded reference, the gate's mode returns to OVERCONFIDENT on a
  payload whose live mode was, and an unwired agent stays unwired. The caveat: the
  re-attach is conditional on the payload's `has_calibrator_reference`, because an
  unconditional re-attach would make a never-wired agent delegating by calibration after
  a restart.

## What was built

- `isonome/base.py` — `initialize()` binds `_state` for an already-initialized pillar;
  new `mark_restored()`.
- `isonome/cognition/pillar.py`, `isonome/praxis/pillar.py`, `isonome/mneme/pillar.py` —
  `restore()` ends with `self.mark_restored()`.
- `isonome/cognition/pillar.py` — serialize/restore `ticks_without_gc`.
- `isonome/praxis/pillar.py` — `_pillar_config["has_calibrator_reference"]`.
- `isonome/agent.py` — `to_dict()` writes `lifecycle`; `from_dict()` restores it
  (TERMINATED→IDLE, unknown→IDLE+warning, absent→created) and re-attaches Cognition's
  calibrator to Praxis when the payload records a calibrator reference.
- `examples/resume_probe.py` — cell F gate measurement at agent level, plus the unwired
  control.
- `tests/test_resume_fidelity.py` — 28 → 34 tests; the pins that documented the defects
  are rewritten to pin the fixed behaviour.

## What was deliberately not done

- **DEP-033** (attention registry: persist the window vs declare it ephemeral) — still
  needs the design decision; not folded into this change. It accounts for 4 of the 9
  remaining differing stat keys.
- **DEP-034** (reasoning ledger wire-up) — `CognitionPillar.serialize()` untouched;
  accounts for the other 5 of 9.
- Did not make `from_dict` call `start()`; did not remove the `_initialized` guard;
  did not change `DelegationGate.from_dict`'s signature or the orchestrator-level
  contract; did not invent a default calibrator for an unwired pillar.
- The `already initialized` log line still fires for a restored pillar during `start()`
  (existing double-init path); it is now noise rather than a symptom.

## Open

- DEP-033 — decision needed (durable window vs declared-ephemeral); high urgency.
- DEP-034 — one call in `CognitionPillar.serialize()` + rebuild in `restore()`;
  high urgency.
- The 9 remaining `stats` keys that differ across an agent round-trip are exactly the
  four attention-window keys and the five reasoning-ledger keys.
