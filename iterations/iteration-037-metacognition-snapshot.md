# Iteration 037: The probe window lives in the pillar snapshot (DEP-010)

**Date**: 2026-12-31
**Status**: Complete
**Role**: Improvement (cron role A)
**Depends on**: iteration-034 (five-dimensional probe), iteration-035 (metacognition-aware delegation), iteration-036 (probe persistence + severity grading)
**Closes**: DEP-010

## Summary

Iteration-036 gave `MetacognitiveProbe` a lossless `to_dict()` / `from_dict()`,
but the pillar that owns the probe never called it. The dashboard agent caught
this from the consumer side and registered **DEP-010**:

```
meta_persistence.round_trip_ok                == True
meta_persistence.pillar_serialize_includes_probe == False
```

So the documented save path — `IsonomeAgent.to_dict()` →
`IsonomeAgent.from_dict()` — still dropped the trial window, and a restarted
agent's delegation gate was structurally blind until `MIN_SAMPLES` = 10 new
outcomes arrived. A capability that round-trips in isolation but is absent
from the enclosing object's serializer is invisible to every consumer that
uses the documented entry point.

This iteration wires the window into the snapshot:

- `CognitionPillar.serialize()` embeds `"metacognition": self.metacognition.to_dict()`.
- `CognitionPillar.restore()` rebuilds the probe from a **window-shaped**
  payload only; old payloads (no key) and malformed/profile-shaped payloads
  leave an empty probe instead of inventing data.
- `IsonomeAgent.from_dict()` syncs the restored profile into the delegation
  gate before returning, so a restored agent that delegates *before its first
  tick* no longer presents the gate with a stale profile.

## Problem

The save path had a hole exactly one level up from the fix:

```python
agent = populate_agent(20 outcomes)
restored = IsonomeAgent.from_dict(agent.to_dict())

restored.cognition.metacognition.trials   # 0   (was 20)
restored.cognition.metacognition.summary()["dimensions"]  # all None
gate.stats["metacognitive_severity"]      # "none" (was "critical")
```

`CognitionPillar.serialize()` returned 9 keys — context counters, attention
stats, reasoning profile, calibrator — and no probe. `restore()` had no
counterpart branch. Because the probe is the *only* source of the structural
metacognitive channel (iter-035), the restart returned the gate to ECE-only
gating for ~10 outcomes, the precise blind spot iter-035 exists to remove.

## Solution

### `isonome/cognition/pillar.py`

| Piece | Behaviour |
|---|---|
| `serialize()` | adds `"metacognition": self.metacognition.to_dict()` — window + boundary + embedded calibrator |
| `restore()` | rebuilds `self.metacognition` via `MetacognitiveProbe.from_dict()` when the payload is window-shaped |
| payload guard | requires a `dict` containing at least one of `trials` / `boundary` / `window_size` / `min_samples` **and** not a `dimensions` map (a `summary()` is not a window) |
| failure mode | `from_dict` raising is caught → warning logged, empty probe kept; restore never aborts on a bad probe |
| log line | `restored cognition — ... metacognition_trials=N` |

### `isonome/agent.py`

| Piece | Behaviour |
|---|---|
| `from_dict()` | calls `agent._sync_metacognitive_profile()` after pillar wiring, before returning |
| rationale | `tick()` already syncs on every cycle; without this, decisions taken between restore and the first tick read a gate with no profile while the probe is warm |

### Why a guard on the payload shape

`summary()` (a `MetacognitiveProfile.to_dict()`) and `to_dict()` (the window)
are both "the metacognition dict" to a casual reader, and a caller that wrote
`serialize()["metacognition"] = probe.summary()` would restore an *empty*
probe and silently discard live trials. Rejecting profile-shaped payloads
keeps the ambiguous case loud (empty probe, no false warmth) rather than
quietly lossy. Malformed window payloads (`window_size="x"`) take the same
path: warning + empty probe.

## Verification

Live, on a real agent with a wired `DelegationGate`:

```
pre:   severity=critical  mode=UNCALIBRATED
after to_dict → from_dict:
       restored trials=20  boundary=20  profile equal=True
       gate profile attached=True  severity=critical  mode=UNCALIBRATED
dashboard: pillar_serialize_includes_probe=True  trials_in_snapshot=20  round_trip_ok=True
old payload (no key):   trials=0  severity=none
profile-shaped payload: trials=0  (rejected, not silently emptied)
malformed payload:      trials=0  warning logged, restore completed
```

Note the mode stays `UNCALIBRATED` — the gate's own ECE needs its calibrator
predictions, which is a separate channel; the *metacognitive* channel is now
warm immediately, and `metacognitive_severity` is `critical` in both runs.

## Behaviour changes

None intentional. Payload grows by the window size (~5.6 KB for 36 trials /
12 boundary probes in the iter-036 measurement). Old snapshots restore exactly
as before; a `from_dict` without pillars is a no-op.

## Tests

- `tests/test_cognition_metacognition_snapshot.py` — 22 new:
  - pillar: key present, window-shaped, JSON-serializable, round-trip profile
    equality, calibrator not double-counted, JSON round-trip
  - back-compat: missing key → empty probe + all dimensions `None`, profile-shaped
    payload rejected, malformed payload tolerated, non-dict ignored,
    `restore()` without a window preserves a pre-loaded probe
  - agent: `to_dict()` carries the window, `from_dict()` restores trials /
    boundary / profile, JSON-serializable, dimensions measured after restore,
    round-trip idempotent
  - consumer: gate profile attached by `from_dict` (no tick), severity survives
    restore (`critical`), gate warm before any tick, pre-037 payload leaves the
    gate unelevated (`severity="none"`, effective threshold == configured),
    empty profile ≡ no profile, bare agent `from_dict` no-op
- Full suite: **2349 passed**, 4 skipped, 1 env-only failure
  (`test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax` — the sandbox
  has neither mujoco nor jax; pre-existing).
- `tests/dashboard`: 78 passed (the existing `test_pillar_serialize_flag_matches_reality`
  now compares True to True).

## Remaining / next

- **DEP-003** (the hard half, still open): replace the ECE *term* with a
  belief-state covariance trace `trace(Σ_t)`. The structural channel and its
  persistence are now complete; the scalar is not.
- The gate's own `metacognitive_profile` is still not serialized in
  `DelegationGate.to_dict()` — it is reconstructed from the probe via the sync.
  A gate whose profile did not come from a probe (hand-set) still loses it.
  Fine for the wired path; worth knowing if a caller sets a profile manually.
- Dashboard's persistence line should now flip to "carried by pillar snapshot"
  (role B/role A follow-up on the panel copy) — the diagnostic already reports
  `pillar_serialize_includes_probe: true`.
- Payload size: the window is copied on every `to_dict()`. If save frequency
  becomes an issue, an opt-out flag (e.g. `include_metacognition=False`) is the
  obvious seam; not needed yet.
