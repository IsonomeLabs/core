# Isonome Framework Developer Dashboard

Real-time visualization dashboard for the isonome agent framework.

## Quick Start

```bash
# Start the dashboard with a live ticking demo agent (default fleet of 3)
python -m dashboard.server --port 8420 --tick-interval 1.0

# Fleet view off (single agent only)
python -m dashboard.server --port 8420 --fleet-size 0

# Attach a default band safety filter to the live agent so the BAND FILTER
# section shows live counters (off by default, as in the framework)
python -m dashboard.server --port 8420 --fleet-size 0 --attach-safety-filter

# Attach a FeedbackCooldownManager so the ARBITRATION panel's ghost cooldown
# hit on a dropped offer (DEP-050) is observable (off by default: a cooldown
# manager changes the axis dynamics of every other panel)
python -m dashboard.server --port 8420 --fleet-size 0 --attach-cooldown
```

The server always wraps a real `IsonomeAgent` and drives it with synthetic
feedback (`--tick-interval` controls the tick rate; there is no separate
demo flag). `--fleet-size N` (default 3) also runs N real agents in one
process behind the read-only fleet view (`Fleet`); member 2 carries a
persistent bias on `explore_exploit` so the fleet contains a genuinely stuck
agent for the mean-vs-worst comparison. To render a state you supply
yourself, call `dashboard.server.extract_agent_state(agent)` or
`dashboard.server.extract_fleet_state(agents)` directly.

## Dashboard Panels

### ♉ Tension Axes
Eight horizontal bars showing each tension axis position relative to its default.
- **Cognition axes** (blue): explore↔exploit, shallow↔deep, divergent↔convergent
- **Praxis axes** (orange): autonomy↔safety, sequential↔parallel, verify↔execute
- **Mneme axes** (green): consolidate↔prune, specific↔general
- Oscillating axes glow red with a ⚠ warning

### 📊 Stress Level
Semicircular gauge showing RMS drift across all axes. Color-coded:
- Green (< 0.15): Homeostatic equilibrium
- Yellow (0.15–0.35): Mild perturbation
- Red (> 0.35): High stress — corrective feedback active

### 🛡 Safety Envelope · Boundedness (direction 6 / DEP-018)
The one safety property the open-loop equilibrium map actually has is
boundedness, and it comes from the clamp in `TensionAxis.adjust`
(`p ← clip(p + (1-d)·s·c)`), not from any restoring term: the map is a
saturating integrator and `V = ½Σp²` has indefinite ΔV. When this panel was
written the event log had no CLIPPED member; iter-044 added
`TensionEventType.CLIPPED` + a read-only `EnvelopeAudit`, so the panel's
`CLIPPED EVENT TYPE` cell is now a runtime check over the enum (it reads
`PRESENT`) rather than the hard-coded absence it reported before. The
dashboard still counts bindings itself so its numbers survive a disabled or
evicted log.

- **How it is measured**: `dashboard.server.SafetyEnvelopeProbe` wraps
  `EquilibriumEngine._step_axis` (the single feedback-step choke point
  introduced in iter-043) and counts a step as *binding* when the pre-clip
  candidate `p + (1-d_eff)·delta` falls outside `axis.clip`. It also samples
  wall occupancy once per tick (`|position| >= 1 - 1e-9`). These counts are a
  **dashboard-side observation, not framework telemetry**, and are labelled as
  such in the panel note.
- **Summary row**: ticks observed, steps, bindings and clip rate, mean wall
  occupancy, axes on the wall now, DEP-018 damping state, max effective boost,
  and `CLIPPED EVENT TYPE` (a runtime check over `TensionEventType`; reads
  `PRESENT` since iter-044).
- **Per-axis table**: position with the clamp walls marked (the mark turns red
  on the wall), clip rate, wall occupancy, configured base damping, stored
  `axis.damping`, effective damping, boost, and a `LATCH OK` / `LATCHED` cell.
- **DEP-018 latch guard**: the configured base damping is snapshotted before
  the first tick. Stored `axis.damping` must equal it on every axis — the
  pre-iter-043 latch copied the controller's effective damping into the static
  field, so the decay branch anchored on the polluted value and could never
  return to base. Any drift renders `DEP-018 LATCHED` and a red warning naming
  the axes; the panel badge turns `DEP-018 LATCHED` (from `BOUNDED BY THE
  CLAMP`).
- **Honest zeros**: the live tick signal is ±0.15 gaussian around a small
  number of axes, so bindings are expected to be near zero at rest. The note
  cites the direction-6 measurement on the same 8-axis engine at ±0.5 coherent
  load (10.2% of steps bind; an axis sits on ±1 on 54% of ticks) so a zero is
  not read as "the clamp never binds".
- **Bare agents**: `extract_agent_state()` on an agent without a probe still
  reports positions and the damping check, with `observed: false`, a
  `NO PROBE ATTACHED` warning and `--` for the rates.

#### Band filter section (DEP-020 P3 / iter-045)
Iteration-045 added `TensionSafetyFilter` (band `|p - p*| <= band` intersected
with `axis.clip`; `project` scales a step to the bound, `reject` drops the
feedback), the engine counters `filter_steps` / `filter_interventions`,
`TensionEventType.FILTERED` (delta = keep fraction) and persistence. The
section is part of the same panel and reports the framework's own state — not a
dashboard probe:

- **Off by default**: an `IsonomeAgent` tick does not attach a filter, so the
  live fixture reads `ATTACHED: NO`, badge `NOT ATTACHED`, and the note says
  this is the normal reading. Use `--attach-safety-filter` on the server to
  attach a band-0.8 `project` filter to the live agent, or
  `engine.attach_safety_filter(TensionSafetyFilter(...))`.
- **Summary row**: attached, band, mode, `filter_steps`,
  `filter_interventions` and rate (the engine's own counters), axes out of band
  now, axes on the band edge now, and `FILTERED EVENT TYPE` (runtime check over
  the enum — `PRESENT`). A detached filter with counters left reads
  `DETACHED (COUNTERS LEFT)`.
- **Per-axis table**: position track with the band bounds marked (amber walls;
  the mark turns red outside the band), band low/high, in-band, edge margin
  `min(p - low, high - p)`, and whether `axis.clip` is the effective bound
  (band wider than clip on `divergent_convergent` and `autonomy_safety` at
  band 0.8).
- **Bounds steps, not states**: an axis outside the band raises an
  `OUTSIDE THE BAND` warning, not a violation — the filter only refuses further
  outward steps. An axis on the bound raises `ON THE BAND EDGE`.
- **Honest zeros**: the registered band-0.8 run at a `U(-0.5,0.5)` per-axis
  load intervened on 13.33% of steps with an axis on the band edge on 68.4% of
  ticks (a wall, not a restoring term) and 0 band violations; at amp 0.05 the
  rate is 0.14% and the live ±0.15 gaussian fixture sits well inside the band,
  so `0` here means "not binding at this load", not "inert".

#### Per-axis attribution (iter-046 attribution · iter-048 rank)

Iteration-046 added `FilterResult.intervention_counts` and the engine counters
`filter_projected` / `filter_rejected` / `filter_interventions_by_axis` (keys
in first-hit order); iteration-048 measured how that per-axis authority relates
to structure. The section renders that surface as-is — nothing is re-derived:

- **Summary row**: `PROJECTED`, `REJECTED` (their sum is `interventions`), `AXES
  HIT` (axes with at least one intervention / total), and `DAMPING ρ` — the
  tie-averaged Spearman between `axis.damping` and the per-axis intervention
  count, with the exact permutation p over the n! orderings (n = 8 → 40,320).
- **Per-axis table**: a `Damping` column (`axis.damping`) and `Hits (share)`
  (the engine's count and its fraction of all interventions). The engine counts
  **axis-steps**, not per-axis steps — on the live fixture, which sends 1–3
  random-axis feedbacks per tick, the true per-axis denominators are not even
  equal — so counts and shares are exact while a per-axis *rate* is not
  tracked. The block reports `avg_steps_per_axis = steps / n_axes` as the only
  denominator that exists.
- **The rho is withheld** (`None` + `damping_rho_reason`) and the cell reads
  `withheld: …` on three conditions: no interventions (`no_interventions`),
  any axis with zero hits (`zero_count_axes k/8 at 0` — a zero tie cluster is
  not a ranking), or a count spread under `RHO_MIN_COUNT_SPREAD` (5%) of the
  mean (`narrow_count_spread` — a saturated filter leaves a couple of hits
  between top and bottom; a coherent +0.5 drive intervenes on 99.4% of steps
  with counts 396–398 and still produces a spurious ρ of −0.887).
- **Rank only, not a level**: the registered band-0.8 i.i.d. cell reads ρ
  −0.976, exact p 0.0003 (per-axis 10.15% `autonomy_safety` → 15.56%
  `sequential_parallel`, 1.53× spread), and the four-cell grid of iter-048
  reads −0.952…−1.000, all p ≤ 0.0012. But the aggregate rate moved 13.33% →
  11.45% with the band and 13.33% → 13.92% with the drive, so damping predicts
  the order and not the level. `rho_is_rank_only: true` is in the payload and
  the note says so.
- **Which convention**: the rank is tie-averaged (`isonome.utils.rankstats`),
  not input-order ranks — three axes share damping 0.40, and ranking them
  3/4/5 by input order gives −0.9048 for the same counts (iter-046's quoted
  −0.905 was that artifact; corrected to −0.9759). The dashboard imports the
  shared implementation rather than re-implementing Spearman.

State block: `state["safety_envelope"]`, with the band filter at
`state["safety_envelope"]["filter"]` (`attached`, `band`, `mode`, `steps`,
`interventions`, `intervention_rate`, `filtered_event_type`,
`axes_out_of_band`, `axes_on_band_edge`, `clip_limited_axes`, `axes`,
`attribution`). The attribution block carries `projected`, `rejected`,
`split_sums_to_interventions`, `axes_intervened`, `n_axes`,
`avg_steps_per_axis`, `counts`, `first_hit_order`, `damping_rho`,
`damping_rho_p`, `damping_rho_reason` and `rho_is_rank_only`; each axis row
gains `damping`, `interventions` and `intervention_share`.

### 🏛 Pillar Activity
Per-pillar cards showing axis counts, stress levels, oscillation warnings,
and initialization status for Cognition, Praxis, and Mneme.

### 🧠 Attention Budget
Token utilization bar with active chunk count, entropy estimate,
GC cycles, and pruning statistics.

### 💾 Memory (Mneme)
Three-tier memory display: Working, Episodic, and Semantic counts,
plus consolidation, pruning, rehearsal, and retrieval counters.

### 🕰 Memory Retention (DEP-015 / DEP-016)
Liveness view for the two memory fixes from iterations 040/041. Everything is
derived from the entry's **decay anchor** (`last_decayed`, or `last_rehearsed`
for a fresh / pre-040 entry) and its effective half-life
(`base_half_life × 1.5^rehearsals`), so time-to-prune is a function of wall
time — not of how many `forget()` / `consolidate()` calls ran.

- **Badges**: `INCREMENTAL DECAY` (every entry carries a decay anchor) vs
  `LEGACY ANCHOR ×N` (amber), `ENGINE BOUND` / `ENGINE UNBOUND` (red; no
  equilibrium view, so `process_queued` never calls `_on_equilibrium_sync` —
  no per-tick consolidation, momentum-aware threshold modulation, cross-pillar
  modulation or stress feedback), `DECAY LAG <span>` (age of the stalest anchor
  = time since consolidation last ran; turns red `DECAY STALE` past 30 s),
  entry count and prune threshold.
- **Per-tier bars**: count, mean strength, median half-life, median TTL, min
  TTL, and how many entries expire within 300 s.
- **Weakest table**: the five entries closest to pruning — tier, id, strength,
  TTL, half-life, rehearsal count, significance.

The prediction mirrors `MemoryEntry.forget()`: with `θ = FORGET_THRESHOLD`
(0.05) and effective half-life `S`, remaining time is `S · log2(strength / θ)`.

#### Clock contract & anchor integrity (DEP-023 · DEP-024)

Iteration-049 gave `recall` / `rehearse` / `rehearse_by_tags` /
`rehearse_due_candidates` an injected clock (`consolidate(now=…)` already had
one), closing DEP-023; iteration-050 added `store(now=…)`, closing DEP-024, so
the whole study — birth → consolidation → retrieval → rehearsal — can live on
one driven clock. `access()` / `rehearse()` stamp `t` unconditionally — no
anchor clamp — so the caller's contract is still a monotone clock. The CLOCK
CONTRACT block under the retention badges reports the two things that decide
whether the lag/TTL rows mean anything:

- **Chips** (`mutators`, a runtime `inspect.signature` read): which mutators
  accept a clock — `consolidate`, `recall`, `rehearse`, `rehearse_by_tags`,
  `rehearse_due_candidates` (`current_time`) and `store` all render green ✓.
  The badge `CLOCK THREADED 6/6` derives from this (`STORE TAKES A CLOCK`).
- **Self-test** (behavioural, on a throwaway store, cached per process): store
  one entry on an injected clock `t0 = 1000.0` with `store(now=t0)` (no
  back-dating since iter-050), then drive each mutator and assert the stamped
  value — "accepts a clock" is not "honours a clock" (`rehearse_due_candidates`
  took `current_time` and dropped it before iter-049). Cells: store honoured
  (`created_at`/`last_accessed`/`last_rehearsed` == t0, `last_decayed` unset),
  recall honoured (returned and stored), rehearsal, `rehearse_by_tags`,
  `rehearse_due_candidates`, `store born wall` (the default path — no `now` —
  still stamps the wall), `default path wall` (the iter-049 keyword did not
  change the default), and a backwards clock moving the anchor (no clamp).
  Badges `CLOCK SELF-TEST PASS` / `FAIL` and `NO ANCHOR CLAMP · MONOTONE
  CLOCK`.
- **Anchor scan** over this agent's live entries: `epoch` = `wall` (all stamps
  ≥ 1e9), `injected` (all < 1e8 — the probe t0 scale) or `mixed`; `anchor span`;
  `future anchors` (anchor > now + 1 s — `_mneme_retention` clamps lag to
  `max(0, now - anchor)`, so these read as never-decaying); `anchor < created`
  (back-dated / driven-clock entries). Warnings: `FUTURE ANCHOR ×N` (red),
  `MIXED EPOCHS` (red), `INJECTED EPOCH` (amber: the lag/TTL rows above are
  wall-time forecasts) and `ANCHOR < CREATED ×N` (red on a wall store).

State block: `state["mneme"]["retention"]["clock"]` — `mutators`, `threaded` /
`threaded_count` / `threaded_total`, `store_wall_bound`, `epoch`, `anchor_min` /
`anchor_max` / `anchor_span_s`, `future_anchors` (top 5: id, tier, ahead_s),
`future_anchor_count`, `anchor_before_created`, `anchor_clamp_present`,
`self_test`, `self_test_passed`. Measured on the live demo agent: 7 entries
scanned, epoch `wall`, 0 future anchors, 0 before created, 6/6 mutators clocked,
self-test PASS (a `store(now=t0)` entry is born at t0; recall at t0+3 h stamps
11800, not wall; a default recall still wall-stamps; a default `store()` is
still born at wall; a backwards clock moves the anchor).

#### Event identity: the log's `tick` is an event ordinal (DEP-025)

Research direction 4.1 (`content/systems/distributed-systems-architecture.md`
§4) measured what the tension event log is: `TensionEvent` has the 8 fields
`axis_id, confidence, delta, event_type, position_after, position_before,
source_pillar, tick` and **no event id and no agent id**; the ordinal is per
engine (two agents both record 1…N, so a merged log cannot be attributed or
replayed); FIFO eviction drops the oldest with no `dropped_before` offset; and
`event.tick` is the engine's *event* counter — `EquilibriumEngine._tick`
increments once per recorded event and only while a log is attached, so a
fresh agent reads 0 and 10 agent ticks × 8 axes record 80. This dashboard is
the only producer of a log in the tree (`LiveAgent` attaches
`TensionEventLog()`), and the recent-events feed used to print each row as
`T<n>`, which reads as the agent tick at a glance.

The EVENT IDENTITY block above the feed makes the distinction explicit:

- **Badges**: `ORDINAL ≠ TICK`, `HAS EVENT ID` / `NO EVENT ID`,
  `HAS AGENT ID` / `NO AGENT ID`, `HAS AGENT TICK` / `NO AGENT TICK`,
  `ORDINAL PER-ENGINE`, `EVENT ID PER-LOG`, `IDENTITY SELF-TEST PASS` /
  `FAIL`, and `FIFO DROPPED ×N` only when the live log has actually evicted.
- **Cells**: `event ordinal` (`max` of the recorded ticks, == `engine._tick`),
  `agent tick` (`agent.tick_count`), `ordinals per tick` (their ratio — 2.2 on
  the live demo agent, whose tick applies 1–3 feedbacks), `event fields`
  (11 since DEP-025), `last event id`, `kept N / max`, `dropped before` (read
  from the log's `dropped_before` since DEP-025; falls back to
  `total_events − kept` for a pre-DEP-025 log) and `log on by default` (no: a
  fresh `IsonomeAgent` has `engine.event_log is None` and ordinal 0 — the log
  is opt-in via `enable_event_log=True`).
- **Self-test** (behavioural, on throwaway agents, cached per process): a fresh
  agent has no log and a zero ordinal; 8 feedbacks on 8 axes with *no* agent
  tick leave the ordinal at 8 while `agent.tick_count` stays 0
  (`ordinal_counts_events`); the event fields carry `event_id` (monotone
  0…7), `agent_id` (this agent) and `agent_tick` (0 — no tick yet) — the check
  is field-driven, so removing a field flips the cell; two logs still both
  start at 0 (`ids_collide_across_logs`) and their `agent_id`s differ
  (`attribution_separates_agents`); a `max_events=5` log that records 8 events
  keeps 5, reports `dropped_before == 3`, and its oldest kept id is 3.
- **Feed rows read `E<n>`** (not `T<n>`) with a tooltip naming the engine's
  event ordinal; burst badges read `E<start>`. The feedback timeline above
  still buckets by the same ordinal — it is a density view, not a tick axis:
  read it against `E`, never against the header's tick counter.

State block: `state["event_log"]["identity"]` — `fields`, `field_count`,
`has_event_id`, `has_agent_id`, `has_agent_tick`, `tick_is_event_ordinal`,
`tick_is_global`, `agent_log_off_by_default`, `engine_ordinal`, `max_ordinal`,
`agent_tick`, `ordinal_equals_agent_tick` (a measurement: true when one event
per tick), `events_per_tick`, `total_events`, `kept`, `max_events`,
`dropped_before`, `dropped_before_reported_by_log`, `first_event_id`,
`last_event_id`, `last_event_has_agent`, `last_event_agent_tick`, `self_test`,
`passed`. Measured on the live demo agent after 10 ticks: 11 fields,
`max_ordinal` 21–22 (1–3 feedbacks randomly applied per tick), `agent_tick`
10, `events_per_tick` 2.1–2.2, `dropped_before` 0, `first_event_id` 0,
`last_event_id` == `max_ordinal` − 1, `last_event_agent_tick` 10, self-test
PASS. **DEP-025 is
resolved** (iteration-051): `event_id` / `agent_id` / `agent_tick` and
`dropped_before` are in the framework, and the badges flipped by themselves.
The ordinal is still per engine and `event_id` is per log, so a merged log is
attributed by `agent_id`, not by ordinal.

### 🎯 Calibration
Confidence calibration metrics: ECE, Bias, MCE, and total predictions.
Task type homeostasis profile count.

### 🧭 Metacognition (5D)
Five-dimensional metacognitive probe (iteration-034) on a 0–100 scale:
Calibration, Epistemic Vigilance, Knowledge Boundary, Calibration Range, and
Chain Validation. Shows the aggregate index, within-profile dissociation,
trial/probe counts, ECE, meta-AUC, difficulty rank correlation, weakest and
strongest dimensions, and chips for every dimension below 50.

**Persistence line** (iteration-036): snapshot size in bytes, trials present in
the serialized window out of `window_size`, whether `to_dict()` →
`from_dict()` actually reproduces the same trial/boundary counts
(`RESTORE OK`), and whether the pillar's own `serialize()` carries the probe
window. The last flag renders amber with `PILLAR SERIALIZE ✗` when a restart
would drop the window (the probe serializes but `CognitionPillar.serialize()`
does not embed it yet).

### 🚦 Delegation Gate
Live `DelegationGate` (iteration-035): current mode badge (including
`METACOGNITIVELY_BLIND`) next to the ECE-only calibration mode and a
severity badge (`NONE` / `WEAK` / `CRITICAL`), checks / delegated / executed /
skipped counters, delegation rate, metacognitive escalations, delegation
accuracy, threshold adaptations, attached-profile state, weak dimensions,
thresholds (configured metacognitive risk threshold → effective threshold after
severity grading, plus the critical hairline fraction), and the most recent
delegation records with timestamp, decision, risk, mode, weak dimensions and
their per-dimension magnitude bars (iteration-036 `weak_dimension_scores`).

### 🛡 Authority · Delegation Reach (topic 2.4 / DEP-038..040)

What a delegation can actually carry. Research topic 2.4
(`content/multi-agent/adaptive-bitmask-capability.md`) measured three things
about the delegation channel that the DELEGATION GATE panel does not show:

- **DEP-038 · the reachable set.** Two scalar gates sit in series: phase 1
  blocks `risk/4 > tau` (`tau = 0.5 + 0.5 · autonomy_safety`) and phase 1.7
  delegates only `risk >= threshold`. At the default profile the
  (tool × risk) grid can be empty. The summary row reports `TOOLS`,
  `RISK CLASSES`, `GRID CELLS`, `TAU`, `AUTONOMY`, `MODE` and `REACHABLE`
  (cells the gate can delegate / grid cells); the table has one row per risk
  class with the gate's decision (`EXECUTE`, `DELEGATED`,
  `BLOCKED_RISK_GATE`), cells reachable in that row and its share of the
  grid. The badge reads `EMPTY SET` when nothing is reachable, `GRANTLESS`
  when the record has no grant fields, `GRANTED` otherwise.
- **DEP-039 · the record describes the decision procedure.** Of the 12
  `DelegationRecord` fields, 0 name the tool, params, sink, expiry, depth,
  delegator or holder; 8 describe why the gate fired. The panel reports
  `GRANT FIELDS: 0/12`, `RECORDS` / `WITH TOOL` (live records naming a
  tool), and `DEPTH TOKENS` (`depth` occurrences in `delegation.py`).
- **DEP-040 · unscoped adaptation.** `_adapt_threshold` never reads the
  outcome's risk class or tool; 20 successes at a class the gate never
  delegates still move the cutoff. Flag chip `DEP-040 · UNSCOPED ADAPTATION`.

The reachable set is the dashboard's **prediction**: `_authority_state` calls
`gate.check()` on a shallow shadow with its record list replaced, so the live
gate's counters, records and threshold do not move. The framework probe
(`examples/authority_bitmask_probe.py` cells F/G) is the measurement;
`tests/dashboard/test_authority_viz.py` pins the two against each other on the
zero-tick live agent, whose gate is the same OVERCONFIDENT / critical /
threshold-1 configuration cell G constructs (reachable class LOW, 7 cells).
The static facts (tool roster, record field count, adapt-scope scan) are read
once from the package source and cached.

State block: `state["authority"]` — `available`, `roster`, `tools`,
`tool_count`, `risk_classes`, `grid_cells`, `record_fields`, `grant_fields`,
`grant_field_count`, `decision_field_count`, `depth_tokens`,
`adapt_reads_outcome_scope`, `autonomy_safety`, `tau`, `mode`, `by_risk`,
`reachable_risk_classes`, `reachable_cells`, `records`, `records_with_tool`,
`flags` (`dep038`, `dep039`, `dep040`). Without a gate the block still carries
the static facts (`available: false`, `flags.dep038: true`) and the panel
renders `NO GATE`.

### 🧾 Credit Ledger · Report Identity (direction 10 / DEP-041..043)

What one execution outcome credits, at which tick, how many times, and against
which prediction. Research direction 10
(`research/credit-assignment-across-ticks.md`) measured the accounting; the
framework probe (`examples/credit_assignment_probe.py` cells B/E/F/G) is the
measurement and this panel re-measures the same run:

- **DEP-041 · RESOLVED.** `ExecutionReport.report_id` is the orchestrator's
  batch ordinal and the agent stamps `_last_consumed_report_id` after
  mechanisms 1–3, so an idle tick credits nothing. The server keeps the last
  observed counters per agent and attributes the deltas to the tick whose
  consumed id moved (`on_consume`) or to the ticks after it (`idle`). Summary
  row: `REPORT ID`, `CONSUMED ID`, `IDLE TICKS`, `MULTIPLIER`
  (max over channels of `(on-consume + idle) / on-consume` — 1.0 is "one
  outcome, one credit"), `ADJ / CAL / TTOBS` (the three channels on the
  consume tick) and `IDLE ADJ / IDLE CAL / IDLE TTOBS`. Badge:
  `ONE OUTCOME · ONE CREDIT`, or `RE-CREDITED` when idle ticks added credit,
  `UNCONSUMED` when the report was never stamped, `UNATTRIBUTED` when the
  report was consumed but this ledger was not reading on the consume tick
  (the first read becomes the baseline, so the delta is all-None, the
  multiplier stays `--` and the banner says `CONSUMED BEFORE OBSERVATION` —
  the ledger attributes deltas between its own reads, so an observer that
  starts too late cannot claim the credit), `NO REPORT` without one.
  `report_id == 0` (hand-built / legacy) is the no-identity path and is
  expected to re-credit: `_CREDIT_LEDGER` counts it under idle credits.
- **DEP-042 · OPEN, label is the outcome.** The calibrator's "prediction" is
  the success rate reflected back (`record(success_rate, True)`,
  `calibrate(success_rate, success_rate >= 0.8)`), and the recording block is
  gated on `total_predictions > 0`, so a cold calibrator receives 0
  predictions forever. The panel shows `PREDICTIONS`, `COLD START`,
  `CONFLICT` (one predicted value written with both outcomes in one tick —
  an all-failing batch writes `(0.0, True)` and `(0.0, False)`),
  `DERIVED LABELS` (outcomes equal to `prediction >= 0.8`) and `ALL TRUE`,
  plus a table of the pairs written on the last tick (`Prediction` × `Outcome`
  × `Derived`).
- **DEP-043 · OPEN, feedback-event clock.** Adaptive damping and the feedback
  cooldown are clocked by feedback events, not ticks. The panel shows `TICK`,
  `FEEDBACK` (engine `_feedback_count`), `BOOSTED AXES` (effective damping
  above base), `MAX DAMPING Δ`, `COOLDOWN` and `SILENT BOOSTED TICKS` — ticks
  that advanced with no new feedback while an axis stayed boosted.

Flag chips: `DEP-041 · IDLE TICKS RE-CREDIT` (expected clear),
`DEP-042 · LABEL IS THE OUTCOME`, `DEP-043 · FEEDBACK-EVENT CLOCK`. Warning
banner collects the active ones in sentences. Nothing in the panel asserts a
formula: every number is read from state or from a delta the server records
itself. `tests/dashboard/test_credit_viz.py` pins the panel against the probe
(3 calibrator pairs, 5 successful actions, 20 idle ticks, seed 3) and includes
a `report_id == 0` legacy render that must show re-crediting.

State block: `state["credit"]` — `available`, `report` (`id`,
`actions_total`, `success_rate`, `actions_failed`), `consumed_id`,
`consumed`, `attributed`, `counters`, `on_consume`, `idle` (`ticks`, `credits`,
`per_tick`), `credit_multiplier`, `calibrator` (`total_predictions`,
`cold_start`, `last_write`, `conflict`, `derived_labels`, `all_true`),
`clocks` (`tick`, `feedback`, `boosted_axes`, `max_damping_delta`,
`silent_boosted_ticks`, `cooldown_enabled`), `flags` (`dep041`, `dep042`,
`dep043`). The ledger itself is `_CREDIT_LEDGER` keyed by agent id; it holds
no framework objects, only counter snapshots, so it is safe to clear between
runs (the tests do).

### 🔌 SDK Surface · Install Closure (topic 3.1 / DEP-044..047)

What a clean install can actually do. Research topic 3.1
(`content/robotics/open-source-agentic-sdk.md`) measured six developer
surfaces and found all six failing; `examples/sdk_surface_probe.py` is the
subprocess measurement (8 cells) and this panel re-measures the same claim
statically, from the AST, so it costs milliseconds and can run on every tick.
The head line is the install closure:

- **DEP-044 · RESOLVED (iteration-056).** `numpy` is declared and `torch` moved
  off module scope, so all 13 public modules import on the declared install.
  The panel computes the *module-scope* third-party imports of each public
  module plus everything it transitively reaches inside `isonome`, against
  `[project].dependencies`. Badge: `13/13 IMPORT`, or `N/13 IMPORT · BLOCKED`
  with a `desc-over` badge when a public module's closure needs an undeclared
  name (`blocked` is non-empty). Summary row: `PUBLIC MODULES`, `IMPORTABLE`,
  `BLOCKED`, `DECLARED`, `UNDECLARED AT MODULE SCOPE`, `OFF-PATH SITES`,
  `DEFERRED`. The table lists each public module with its own module-scope
  third-party imports, its full closure, how many `isonome` modules it reaches
  at import time, the blocking names and `IMPORT` / `BLOCKED`.
- **Three import buckets, kept apart.** Imports inside `try:` are `guarded`,
  inside `if TYPE_CHECKING:` are `type_only`, and inside a function body are
  `deferred` (the lazy-import shape the fix used) — none of the three blocks.
  Today: `type_only` = torch in `core.state`, `core.ports.body_bridge`,
  `core.unified_calibration_cache`, `praxis.calibration_cache`,
  `utils.morphology`; `guarded` = PIL / aiortc / av in the sim bridges;
  `deferred` = torch in `cli` and `sim.isaac_lab_bridge`.
- **Honest zeros.** `UNDECLARED AT MODULE SCOPE` reads `torch` with 15
  `OFF-PATH SITES` (`core.layers.*`, `bridge.adapters.*`,
  `core.coordination.*`, `praxis.calibration.*`): those modules still `import
  torch` at module scope but no public module reaches them at import time (the
  public entry points import them lazily), so the closure is clear while the
  observation is not hidden. `DEP-044` is the public-path flag, not the
  off-path count.
- **DEP-045 · OPEN, scaffold urdf.** `SomaConfig.urdf_path` defaults to `""`
  (`Path("")` is `"."`) and the `init` scaffold's `config.yaml` names
  `urdf/robot.urdf` while `INIT_FILES` creates no `urdf/` dir. Shown as
  `URDF DEFAULT` (`"" → '.'`) and `SCAFFOLD FILES` (10).
- **DEP-046 · OPEN, extension.** `ENTRY-POINT GROUPS` (0) and `LAYERS_DIR
  READERS` (`1 (1 refs)` — only `isonome/core/config.py`, which declares it).
- **DEP-047 · OPEN, stability.** `PYPROJECT` 0.2.0 vs `PACKAGE` 0.1.0,
  `VERSION LITERALS` `0.1.0, 0.2.0`, `STABILITY DOCS` 0, `CI WORKFLOWS` 0,
  `PY.TYPED` NO.

Namespace row (AST, same counts as the probe's cell A): `PY FILES` 107,
`CLASSES` 233, `FUNCTIONS` 28, `DOC COVERAGE` 87 %, `TOP-LEVEL EXPORTS`
(`SERIALIZATION_SCHEMA_VERSION` only), `SUBPACKAGES` 12, `CONSOLE SCRIPTS`
(`isonome`), `AGENT ENTRY POINTS` `2 (0 exported)`.

Flag chips: `DEP-044 · UNDECLARED IMPORT ON THE PUBLIC PATH` (expected clear),
`DEP-045 · SCAFFOLD URDF / ZERO-CONFIG DEFAULT`, `DEP-046 · LAYERS_DIR /
ENTRY POINTS`, `DEP-047 · VERSION SKEW / STABILITY DOCS / CI`. The warning
banner collects the active ones, plus the off-path torch note when an
undeclared name is imported at module scope but not on a public path.
`tests/dashboard/test_sdk_surface_viz.py` pins the numbers against the probe
(13/13, 107/233/28/0.8697, the 13 public modules mirrored from
`examples/sdk_surface_probe.py::PUBLIC_MODULES`), includes a blocked payload
render and a `NO DATA` render, and asserts the analysis leaves the tree
untouched.

State block: `state["sdk_surface"]` — `available`, `root`, `measured_by`
(`"ast"`), `declared_dependencies`, `declared_dependency_names`, `extras`,
`extra_available`, `public_modules`, `importable_under_declared_deps`,
`importable_count`, `blocked`, `module_scope_third_party`,
`undeclared_module_scope`, `off_path_undeclared_modules`,
`guarded_third_party`, `type_only_third_party`, `deferred_third_party`,
`rows` (`module`, `module_scope`, `closure`, `internal_modules`, `blocked`,
`status`), `namespace` (`python_files`, `public_classes`,
`public_functions`, `docstring_coverage`, `top_level_exports`,
`top_level_has_all`, `per_module`), `subpackages`,
`entry_points` (`agent_entry_points`, `count`,
`reachable_from_top_level`), `extension` (`entry_point_groups`,
`layers_dir_references`, `layers_dir_readers`, `layers_dir_read_by_runtime`),
`scaffold` (`files`, `file_count`, `urdf_dir_created`,
`urdf_mentioned_in_scaffold`, `soma_urdf_default`,
`urdf_default_is_directory`), `stability` (`version_literals`,
`pyproject_version`, `package_version`, `version_skew`, `stability_docs`,
`stability_doc_count`, `ci_workflows`, `ci_workflow_count`, `py_typed`),
`console_scripts`, `python_requires`, `flags` (`dep044`, `dep045`, `dep046`,
`dep047`). Cached in `_SDK_SURFACE_CACHE` per project root (the analysis is
static; `_sdk_surface_state(refresh=True)` re-reads).

### 🧮 Arbitration · Shared-Axis Collision (direction 11 / DEP-048..051)

What `EquilibriumEngine.apply_feedback_batch()` composes when two pillars push
the same tension axis in one batch — measured live on the agent's engine by
`dashboard.server.ArbitrationProbe`, which wraps `apply_feedback_batch` and
groups the offers by axis in batch order. Research counterpart:
`research/cross-pillar-arbitration.md`, probe `examples/arbitration_probe.py`
cells A–F.

- **Rule row**: `RULE` (`last_writer_wins`, from probe cells A/B: the engine
  matches `last_writer` on 3 scripted pairs and the 3-feedback menu, never
  `sum`), `BATCH ORDER` (the agent's `_pillar_map` key order — `cognition →
  praxis → mneme`, a literal, not caller order), `FEEDBACK SITES` (10 literal
  `Feedback(tension_axis_id=...)` calls in the package, AST), `CROSS-PILLAR
  SITES` (1: `isonome/cognition/pillar.py:929` pushes Mneme's
  `consolidate_prune`), `AXES WITH >1 WRITER` (3 axes, `consolidate_prune` from
  two packages), `EVENT TYPES` (8) and `SUPERSEDED TYPE` (ABSENT — nothing in
  `TensionEventType` names an offered-but-not-applied feedback).
- **Live row**: `BATCHES`, `OFFERED`, `STEPS` (distinct axes that actually
  stepped; phase 2 iterates the `updates` keys), `DROPPED` (offers overwritten
  before phase 2), `COLLISION BATCHES`, `PHANTOM EVENTS` (FEEDBACK_APPLIED
  events emitted for offers that did not step), `DROPPED · COOLDOWN HITS`
  (dropped offers whose `(pillar, axis)` cooldown `hit_count` moved during the
  batch — only observable with `--attach-cooldown`), `CONFIDENCE INVERSIONS`
  (collisions where an overwritten offer had higher confidence than the winner).
- **Flags**: `DEP-048` (a shared-axis offer was silently overwritten),
  `DEP-049` (a phantom FEEDBACK_APPLIED / reconstructed `position_before`),
  `DEP-050` (a dropped offer spent cooldown), `DEP-051` (the shipped conflict
  detector reports the dropped push as part of a conflict). Badge states:
  `LAST WRITER WINS` (no drop observed yet) / `DROP SEEN` / `NO DATA` /
  `UNAVAILABLE`.
- **LAST BATCH** line: the offers of the last batch with `APPLIED` /
  `SUPERSEDED` per offer and the actual axis change per axis.
- **Table**: one row per axis — owner, AST writers (`package@file:line`),
  collisions, dropped, last winner, position. A multi-writer axis renders red.
- **Live demo fixture**: the dashboard's `LiveAgent` driver sends one
  cross-pillar collision on `consolidate_prune` every 5th tick — cognition
  −0.10 (conf 0.70) then mneme +0.30 (conf 0.70), the cell-D pair — through
  `apply_feedback_batch`, so the panel shows a real drop, a phantom event, and
  a conflict report (intensity 0.14 on a bare engine; it drifts upward on the
  live agent because the detector pools the whole log — DEP-051).
- **Cooldown is opt-in**: attaching a `FeedbackCooldownManager` by default
  changes the axis dynamics of every other panel (a repeated push is damped
  and no longer reaches the band edge), so it is wired only with
  `python -m dashboard.server --attach-cooldown`. Without it `DEP-050` reads
  clear and the warning says so.
- **Honest scope**: the probe is a dashboard-side observation, not framework
  telemetry — the framework has no expression for "offered but not applied"
  (DEP-049), so the drop can only be counted from outside. `state["arbitration"]`
  is the full payload: `observed_counts` (`batches`, `offered`, `steps`,
  `dropped`, `collision_batches`, `collision_axes`, `dropped_by_axis`,
  `winner_by_axis`, `phantom_events`, `cooldown_hits_dropped`,
  `confidence_inversions`, `last_batch`), `sites`, `writers`,
  `axes_multi_site`, `axes_multi_writer`, `cross_pillar_sites`, `event_types`,
  `has_superseded_event_type`, `batch_order`, `conflict_reports`, `rows`,
  `cooldown_manager`, `flags`.

### ⌨ CLI Surface · Developer Front Door (topic 4.3 / DEP-052..055)

The `isonome` command line is the developer surface with the shortest path to
a new user and the one an agent calls when no MCP server exists.
`dashboard/cli_surface.py` reads its contract from the source tree — AST of
`isonome/cli.py` plus README/PRD/tests, no subprocess and no import — so the
panel is fresh on every request and can falsify itself when a command, an
option or a doc line lands. Subprocess counterpart:
`examples/cli_surface_probe.py` cells A–H (help lengths at `COLUMNS=100`,
exit streams, live cache runs, completion protocol, startup latency).

- **Tree row**: `COMMANDS` 8 leaf commands (8 static decorators, one `cache`
  group from `app.add_typer`), `GROUPS`, `ARGUMENTS` documented/total (2/9),
  `OPTIONS` documented/total (19/27; 18 with short flags, 22 with defaults, 1
  required, 1 boolean flag), `EXAMPLES` 0, `HELP CHARS` 1,088 across 8
  docstrings, `EXIT CODES` the literal `raise typer.Exit(N)` codes (`1`; 0 is
  implicit success and 2 is the usage error).
- **Channel row**: `JSON STDOUT` 3 (`cache list`, `cache lookup`, `calibrate` —
  by convention, not by flag), `PROSE STDOUT` 5, `MIXED STDOUT` 0, `JSON TO
  FILE` 1 (`deploy`), `--JSON` / `--QUIET` / `--DRY-RUN` NO, `DOCS URL` YES and
  `EXIT TABLE` YES (both from the iter-060 `_EPILOG`).
- **Discoverability row**: `README MENTIONS` 8/8 (the iter-060 generated CLI
  table), `PRD MENTIONS` 4, `HELP ASSERTIONS` 4, `CLI TESTS` 17, `DOCS DIRS` 0,
  `MAN PAGES` 0, `VERSION` `0.2.0 = 0.2.0`. The help-assertion count excludes
  `test_cli_surface*` — a suite-wide count must not include the artefacts doing
  the counting (the probe and this panel's tests both mention `--help`).
- **Extension row**: `ENTRY-POINT GROUPS` 0 besides `console_scripts`,
  `DYNAMIC DISCOVERY` 0, `ADD_TYPER` 1, `DECORATORS` 8, `CHOICE OPTIONS`
  `1 enforced` — `deploy --protocol` is a `Protocol(str, Enum)`
  (`ros2 | mqtt | serial | http`) the parser enforces (iteration-062), `EGG-INFO`
  `0.1.0` (a stale checkout `isonome.egg-info` shadows the installed dist on
  repo-first `sys.path`), `COMPLETION SHELL ARG` NO (Typer's implicit
  `--show-completion` sniffs the parent process).
- **Flags**: `DEP-052` is CLEAR since iteration-060 (eager root `--version`
  callback, exit-code epilog + docs URL, README CLI section rendered from the
  live tree; the flag fires again on a missing flag or a version skew).
  `DEP-054` is CLEAR since iteration-062: `--protocol` is an enforced choice
  set, the exit table is 0–5 with one code per failure kind (`exit codes
  [1, 3, 4, 5]` declared in command bodies), every command-body error goes
  through `_fail` (`stderr_echoes_total` 1, `raw_stderr_echoes` 0). The flag
  still fires on an unenforced choice option, more than one stderr echo shape,
  or a help string that does not state the exit codes. `DEP-053` no declared
  machine channel (no `--json` / `--format` / `--output`), `DEP-055` no
  entry-point group and a stale egg-info. Badge: `8 CMDS · 15 UNDOC` (red) or
  `8 CMDS · DOCUMENTED`; `NO DATA` / `NO SOURCE TREE` when the block or
  `isonome/cli.py` is absent.
- **Table**: one row per leaf command — help chars, documented/total args,
  documented/total options, stdout channel (`JSON` / `PROSE` / `FILE JSON` /
  `MIXED`), literal exit codes, whether the help contains an example.
- **Honest scope**: static AST read. Help lengths are docstring lengths, not
  rendered `--help` widths (the probe measures those at `COLUMNS=100`); exit
  codes are literals inside command bodies (not the codes click/typer add for
  usage errors); the channel split is `typer.echo` accounting, not a live run.
  `state["cli_surface"]` is the full payload: `commands`, `leaf_commands`,
  `groups`, `arguments_*`, `options_*`, `help_chars_total`, `exit_code_literals`,
  `root`, `io`, `docs`, `extension`, `versions`, `flags`.

### 🧊 Calibration Cache · TTL Wall Clock (DEP-059 / iteration-063)

The two calibration cache entries — `CalibrationCacheEntry` (core) and
`UnifiedCacheEntry` (unified) — advertise a TTL, and direction 12 measured that
the stamp they serialized was `time.monotonic()`: per-boot, so a persisted stamp
from a previous boot reported a negative age and the entry *never expired*
(DEP-059). iteration-063 replaced it with a wall clock (`measured_at`, epoch),
kept the monotonic `cached_at` in-process only, and made an expired read count
an eviction. `dashboard/cache_ttl.py` is the static twin of
`examples/cache_coherence_probe.py --cell H`: AST reads of both dataclasses plus
a temporary round-trip that never sleeps (every age is injected via `now=`).

- **Defaults row**: `measured_at DEFAULT` `both time.time`, `cached_at DEFAULT`
  `both time.monotonic` (the one stamp kept in-process, never serialized),
  `STORED STAMP` `measured_at`, `MONOTONIC SERIALIZED` `NO`.
- **Expiry row**: `REBOOT 24H` `EXPIRED` (a fresh `UnifiedCalibrationCache`
  reading a 24 h-old wall stamp does not load it), `LEGACY STAMP` `REFUSED` (a
  pre-fix payload with only a monotonic `cached_at` and a `ttl` is expired, not
  fresh), `LEGACY NO-TTL` `LOADS` (the same payload with `ttl=None` still loads
  — the upgrade is not a cliff for non-expiring entries).
- **Clock row**: `CLOCK now=1030` `HIT` / `CLOCK now=1100` `MISS` for a 60 s TTL
  written at `measured_at=1000` on the unified cache; `CORE EVICTIONS`
  `0 → 1` (an expired `get` counts an eviction as well as a miss, and
  `evict_expired()` after it returns 0); `UNIFIED EVICTIONS` `COUNTED`;
  `CORE ROUND-TRIP` `PRESERVED` (`from_dict(to_dict())` keeps `measured_at`);
  `INJECTABLE now=` `6/6` (`get`/`has`/`evict_expired` on both caches).
- **Contract** (`contract`, six statements, `CONTRACT` `6/6`): one wall stamp
  serialized; defaults wall-and-monotonic; unreadable clock refused; reboot does
  not extend the TTL; clock injectable; expired read is an eviction. The flag
  `dep059` is CLEAR while all six hold and fires on any of them — including
  `cached_at` reappearing in a `to_dict`, an `is_expired` that stops reading
  `measured_at`, or a `now=` parameter removed from a cache method. Badge
  `6/6 HELD` (or `TTL REGRESSION`, red); `NO DATA` / `NO SOURCE` when the block
  or either module is absent.
- **Table**: one row per contract statement — statement, side that measured it
  (`static + round-trip`), verdict `PASS` / `FAIL`.
- **Honest scope**: the panel is a *same-process* round-trip over a temp dir,
  not a real reboot; the "24 h" entry is written by rewriting `measured_at` in
  `entry.json` and reading it with a new cache object. The probe's own cell H
  does the same and sleeps 0.02 s for the core path — the panel injects `now=`
  instead, so its core stats read `puts 1` where the probe (two puts) reads
  `puts 2`; misses and evictions agree (1 and 1). It does not measure DEP-056
  (no coherence link to the calibrator), DEP-057 (three `certified` definitions)
  or DEP-058 (overwrite in place) — those are the directions 13/14 scope.
  `state["cache_ttl"]` is the full payload: `static`, `measured`, `contract`,
  `contract_held`, `contract_total`, `error`, `flags`.

### 🎚 Calibration · Retention Window (DEP-060 / DEP-061 · iteration-066)

Direction 13's DEP-060 (resolved, iteration-066) gave the confidence calibrator
two stores: `_bins` is the lifetime histogram, `_predictions` is the last
`window_size` outcomes and is the **authority channel** — `compute_ece(window=True)`
/ `compute_bias(window=True)` score it, `n_eff` is its size, and
`DelegationGate` guards and decides on that clock. `dashboard/calibrator_window.py`
is the static twin of `examples/calibrator_retention_probe.py` cells
`A_window` / `D` / `G`: AST reads of the `ConfidenceCalibrator` surface plus a
twin stream, and the live rows read both calibrators the demo agent wires.

- **Store row**: `WINDOW SIZE` `200`; `N_EFF CAP` `50 / 200 (window 50)` (a
  `window_size=50` calibrator fed 200 outcomes: `n_eff` caps at the window);
  `STREAM window ECE` `0.05` vs `STREAM lifetime ECE` `0.030392` on 5 failures
  then 250 correct at conf 0.9 — the window is its own estimate;
  `STREAM BIAS w/l` `-0.05 / -0.030392`; `SHORT WINDOW` `BIT-EQUAL (10)` (a
  stream shorter than one window is bit-equal to the lifetime path);
  `FLOOR` `0.05 = boundary 0.05` (DEP-061, open).
- **Gate row**: `GATE FLIP @N=1000` `23 outcomes` (until
  `DelegationGate.check(action(risk=2))` says `DELEGATE` after a 0.9→0.2
  accuracy drop) vs `LEGACY FLIP` `126 outcomes` (the pre-fix lifetime
  estimator as a twin class on the same stream), `FLIP RATIO` `5.5×`,
  `FLIP BY LIFETIME` `N200 23 · N1000 23 · N5000 23` (flat: the delay is
  bounded by the window, not by lifetime/8), `EMPTY WINDOW`
  `UNCALIBRATED (n_eff 0, total 500)` vs `LEGACY GUARD` `WELL_CALIBRATED`
  (the pre-fix guard read `total_predictions`), `ONE FAILURE LEAVES WELL` `1`.
- **Live row**: the reasoning calibrator the CALIBRATION gauge reads —
  `CALIBRATOR n_eff` `n / 200 (total m)`, `LIVE ECE w/l`, `LIVE BIAS w/l`,
  `LIVE DIRECTION` (window bias vs `drift_threshold` 0.05), `LIVE MODE`
  (`DelegationGate.compute_calibration_mode()` on that calibrator); and the
  gate's own calibrator — `GATE CALIBRATOR n_eff`, `GATE ECE / MODE`,
  `SAME STREAM`. In the demo agent the gate is wired to the metacognition
  probe's calibrator, so `SAME STREAM` reads `NO`: the gauge's calibrator
  learns from execution outcomes (n_eff grows) while the gate's stays at the
  36 seeded probe trials. The panel shows both rather than picking one.
- **Contract** (`contract`, seven statements, `CONTRACT` `7/7`): window is its
  own estimate; `n_eff` caps at the window; the gate flip is 23 at N=200/1000/
  5000 (legacy 126); an empty window is UNCALIBRATED; below one window the
  windowed path is bit-equal; `calibration_state` reads the same store as the
  two metrics; the DEP-061 floor is reportable. `flags["dep060"]` fires when
  any of the first six breaks (badge `WINDOW REGRESSION`, red);
  `flags["dep061"]` is a separate *open* item shown as `DEP-061 OPEN` in the
  badge and in the warning line, and does not fail the contract. `NO DATA` /
  `NO SOURCE` when the block or `isonome/cognition/reasoning.py` is absent.
- **Table**: one row per contract statement — statement, side that measured it
  (`static + twin`), verdict `PASS` / `FAIL`.
- **Honest scope**: the twin re-measures on a fresh calibrator each call and
  is cached per root (`_CALIBRATOR_WINDOW_CACHE`), ~1.2 s once. The legacy arm
  is a dashboard-local twin class that ignores `window=`; it is not the shipped
  code. DEP-061 is *reported*, not fixed: the midpoint convention gives a
  perfectly calibrated conf-0.9 predictor ECE 0.05 = the WELL_CALIBRATED
  boundary, so one failure leaves the band, and only accuracy exactly at the
  bin midpoint reads ECE 0. `state["calibrator_window"]` is the full payload:
  `static`, `live` (`reasoning`, `gate`, `same_calibrator`), `flags`,
  `contract`, `contract_held`, `contract_total`.

### 🧰 Tool Surface · Declaration + Dispatch + Validation (DEP-062 P0 · DEP-063 P1 · DEP-068 P2 · iteration-067/068/069)

`isonome/praxis/tools.py` is the tool **declaration**: seven `ToolSpec`s
(`analyze execute fetch report search validate write`), one shared typed
`ToolArgs` schema, MCP-style annotations, a sha256 digest per spec, and a
`tools/list` view sorted by name. `dashboard/tool_surface.py` is the static
twin of `examples/mcp_surface_probe.py` cell `I` plus an AST read of
`praxis/tools.py`, `praxis/orchestrator.py` (`Action`, `execute_batch`) and
`cognition/reasoning.py` (`_infer_tool`'s return literals).

- **Surface row**: `TOOLS` `7 · sorted`; `ROW KEYS` `annotations, description,
  inputSchema, name`; `SCHEMA PROPS` `dry_run boolean · payload object ·
  retries integer · tags array · target string · timeout_s number`;
  `REQUIRED` `target`; `ADDITIONAL PROPS` `false`; `SCHEMA TITLE` `absent`
  (pydantic's per-property `title` is stripped — prompt tax, not contract);
  `ANNOTATIONS` `5 read-only · 1 mutating · 1 destructive (execute)` (the
  catch-all is declared conservative); `DIGESTS` `distinct · stable ·
  round-trip (64 hex)`; `VOCABULARY` `= _infer_tool literals · 7/7 reachable`
  — the names are read from `reasoning.py`, not hard-coded on both sides.
- **Tax row**: `LISTING` `6039 chars · 1510 tokens · 215.7/tool` for the whole
  `jsonrpc 2.0` response envelope; `SCHEMA CHARS` `621` (one schema, seven
  tools); `BUDGET USE` `0.0118 of 128000 tokens` (the attention system's
  capacity).
- **Scope row**: `ACTION` `12 fields · schema field absent · tool_name: str`;
  `DISPATCH` `0 dispatch ids in tools.py · handlers param · 2 callables routed ·
  unknown -32602 (self, executor_fn, handlers, catalog, validate_args,
  validator_fn, approve_fn)` — `tools.py` stays declaration-only and the
  dispatcher lives in `praxis/dispatch.py`; `IMPORTS` stdlib + `pydantic` only,
  no `mcp`; `LIVE PRAXIS` `7 rows · match` from the demo agent's pillar this tick.
- **Validation row (DEP-068 P2, iteration-069)**: `VALIDATION` `7/7 reject
  missing target + extra key · invalid -32602 · handler calls 0 · counted apart
  (1)`. `ToolDispatcher.validate(action)` reads `spec.input_schema` (the
  declaration, not `ToolArgs`) and checks `action.params` before the handler;
  `InvalidToolArgsError` carries `code -32602`, `kind "invalid_args"`,
  `retryable False`, and `to_error() → {code, message, data:{tool_name,
  errors}}` (`loc`/`msg`/`type` per failing field, pydantic-shaped, no
  coercion). `execute_batch(..., catalog=, validate_args=True)` validates once
  before the retry loop: the handler is never called, `attempt 0`, `retried 0`,
  and the failure is counted in `ExecutionReport.invalid_args_failures` apart
  from `unknown_tool_failures` (same code, `error_type` tells them apart).
  Without a catalog there is no declaration and nothing is checked, so
  `execute_batch(handlers=...)` is unchanged. The pillar always has a catalog
  (its `tool_catalog`), so a pillar-wired action on a default name now needs
  `params={"target": ...}`; `validate_args=False` restores untyped params.
- **Dispatch (DEP-063 P1, iteration-068)**: `praxis/dispatch.py` `ToolDispatcher`
  maps `tool_name` → callable (`handler_for` → handler, then optional `fallback`,
  then `UnknownToolError` with `code -32602`); `UnknownToolError.to_error()` is the
  JSON-RPC `{code, message, data}` object. `execute_batch(executor_fn=None, *,
  handlers=None, …)` builds the dispatcher once per batch; an unknown name fails at
  `attempt 0` with `error_code -32602` and `retryable False` (never re-queued, no
  sleep), counted in `ExecutionReport.unknown_tool_failures`. The legacy call shape
  is the same dispatcher with an empty handler map and `executor_fn` as fallback,
  so it is unchanged.
- **Contract** (`contract`, nine statements, `CONTRACT` `9/9`): the seven DEP-062
  statements (below) plus `dispatch_routes_by_tool_name` and
  `arguments_validated_against_schema` — seven names
  declared (= `_infer_tool` literals, all reachable, pillar serves 7); row is
  the wire shape; every tool annotated; digests distinct/stable/round-trip;
  unknown name is `None` (not a default), `delete_database` not listed,
  duplicates and bad names raise; declaration-only (0 dispatch ids in
  `tools.py`, `Action` unchanged); listing is cheap (≤2000 tokens, ≤800 schema
  chars, <2% of the budget); and `arguments_validated_against_schema` —
  `InvalidToolArgsError` + `validate` exist in `dispatch.py`, `input_schema` is
  read at least once there, `execute_batch` takes `catalog`/`validate_args`,
  one valid call reaches the handler, missing `target` / extra key / wrong type
  are `-32602` with `data.errors`, the handler is not called, all seven tools
  reject all three shapes, and the batch counts the invalid call apart from
  unknown tools without retrying. `flags["dep062"]` / `flags["dep063"]` /
  `flags["dep068"]` fire when any statement breaks (badge `SURFACE REGRESSION`,
  red). `flags["p0_only"]` is the old declaration-only scope boundary: expected
  **`False`** now that a dispatcher exists — the badge reads
  `9/9 HELD · P0+P1+P2`, and the flags row
  `CLOSED · A DISPATCHER EXISTS · 3 FOLLOW-UPS`. It would only flip `True` if
  the dispatcher disappeared again without a statement to explain it.
- **Open follow-ups** (`open_items`, reported, not failed): DEP-065 per-tool
  grant, DEP-066 LLM tool slots, DEP-067 `AWAITING_INPUT`.
- **Tables**: the seven tools with their `read_only` / `destructive` /
  `idempotent` verdicts, digest prefix (8 hex) and required args; then one row
  per contract statement (statement, `static + twin`, `PASS` / `FAIL`).
- **Honest scope**: the twin rebuilds the seven specs, a `tools/list`
  envelope, a two-name dispatch and a validated/unvalidated call pair each call
  and is cached per root (`_TOOL_SURFACE_CACHE`). It proves the declaration is
  *self-consistent*, *priced*, *routable* and *enforced against the declared
  schema* — for the seven default tools with one shared `ToolArgs` schema. It
  does not prove a per-tool schema (there is one shared schema), the per-tool
  grant (DEP-065), or that any in-package caller passes a
  catalog. `state["tool_surface"]` is
  the payload: `static` (full `analyze()` result), `live` (`praxis`:
  `tool_count`, `names`, `names_match`, `catalog_size`), `flags`, `contract`,
  `contract_held`, `contract_total`, `open_items`.

### ⚠ Tool Risk · Assigned, Then Bounded (DEP-064 · iteration-070, resolved 071)

`isonome/praxis/tools.py` declares what each tool may do (5 read-only,
`write` mutating, `execute` destructive — the `_infer_tool` catch-all).
`cognition/reasoning.py::_compose_actions` sets `risk` from the node's
**confidence** (`< 0.2` high, `< 0.4` moderate, else low) and
`import_from_cognition` copies that string into `Action.risk`. That was
**DEP-064**: "delete the database" at confidence 0.9 imported as
`tool_name=execute`, `risk=LOW` — even though `ActionRisk.CRITICAL`'s own
comment names "delete database". Iteration-071 bounds the estimate at plan
import with `ActionOrchestrator.derive_action_risk` (destructive ⇒ ≥ HIGH,
read-only ⇒ TRIVIAL, confidence kept as a floor) and calls it from
`import_from_cognition` by default. This panel stays as the observation the
fix is read against: a route drifting back to `under`, or the annotation
consumer disappearing, re-opens the flag. It is the static twin of
`examples/mcp_surface_probe.py` cell `F` (the risk half) plus a live route
through the real reasoning engine.

- **Surface row**: `RISK LADDER` `5 classes · trivial → low → moderate → high →
  critical` (read from `praxis/orchestrator.py`, comments included); `PLANNER
  RULE` `conf lt 0.2 → high · conf lt 0.4 → moderate · else low` (AST of
  `_compose_actions`, the two comparisons and the three literals);
  `PLANNER ANNOTATION REFS` `0 (ignored)`; `ANNOTATIONS` `7 tools · 5
  read-only · 1 mutating · 1 destructive (execute)`; `ANNOTATION CONSUMERS`
  `1 outside declaration (praxis/orchestrator.py)` (AST identifier scan of
  `isonome/**/*.py` for `annotations`, `destructive`, `read_only`,
  `idempotent`, `ToolAnnotations`, `*Hint`); `ACTION` `12 fields · annotation
  field absent`.
- **Measurement row**: `DELETE DB @ 0.9` `HIGH · tool execute · annotated
  destructive → OK`; `POLICY` `destructive ≥ HIGH · read-only ≤ TRIVIAL`;
  `UNDER · CONFIDENCE` `0` (of 7 confidences); `OVER · HYPOTHESES` `0`;
  `LIVE PRAXIS` `7 tools · 1 destructive · 0 annotated action(s) · 0 under`;
  `CONTRACT` `5/5`.
- **Confidence table**: "delete the database" routed through
  `RecursiveReasoningEngine._compose_actions` → `ActionOrchestrator`
  `import_from_cognition` at seven confidences. Every confidence → HIGH (the
  destructive declaration floors it); `plan_risk` still follows the ladder
  (low / moderate / high), `action_risk` does not. Verdict `OK` on all seven.
- **Hypothesis table**: one phrase per tool at confidence 0.9. Five read-only
  tools → TRIVIAL, `write` → LOW, "delete the database" → HIGH. All `OK`.
- **Flags**: `DEP-064 · RISK FROM CONFIDENCE, NOT THE TOOL` fires while
  `under > 0` and no module outside `praxis/tools.py` reads the annotations —
  currently **False** (`annotation_consumed True`, consumer
  `praxis/orchestrator.py`). The badge reads `CLOSED · ANNOTATION DERIVED`
  once an annotation consumer exists. Open follow-ups reported, not failed:
  DEP-065 per-tool grant, DEP-066 LLM tool slots, DEP-067 `AWAITING_INPUT`.
- **Contract** (5 statements, `static + route`): the risk ladder is five classes
  and CRITICAL's comment names "delete database"; the planner's rule is the two
  confidence thresholds with 0 annotation refs and the 7 routes match it;
  annotations are declared for the 7 tools (execute the one destructive);
  "delete the database" routes to `execute` at all 7 confidences; the
  observation is complete (7 + 7 routes, 7/7 tools reachable). A broken
  statement turns the warning red and the contract table `FAIL` — the panel
  does not treat a re-opened DEP-064 as a contract failure.
- **Honest scope**: it proves the planner rule, the declaration and the
  bound; the fix itself is `orchestrator.derive_action_risk`, called by
  `import_from_cognition` at plan import (iteration-071, DEP-064 resolved).
  The panel still does not read the delegation gate (that is DEP-065, cell F's
  other half). `state["tool_risk"]` is the payload: `static` (full `analyze()`
  result: `risk_classes`, `planner`, `annotations`, `consumers`, `action`,
  `policy`), `measured`, `flags`, `contract`, `contract_held`,
  `contract_total`, `open_items`.

### 🔎 Certification · Age Is Not the Predicate (direction 14 / DEP-069..071)

The claim `CalibrationPipeline.run` writes is a point estimate.
`manifest = {certified: true, success_rate: 0.994, iterations: 2}` — no
`episodes`, no `successes`, no `threshold`, no `measured_at` — and the evidence
behind it lives in `sim_metrics.validation`, read only by the unwired
`core/unified_calibration_cache.py`. No field in meta or manifest can hold an
owner, pin or expiry (12 owner tokens over 11 field names = 0). Since
iteration-073 (DEP-070 resolved) the age is a **read-path predicate**:
`get(self, key, namespace, revision, now, max_age)` takes a clock and a bound,
`cache lookup` has `--max-age` / `--allow-stale`, the payload carries `age_s`
and `stale`, and the refusal names the age, the revision and the bound —
`meta.created_at` is read, not stored, and the raw `created_at` is not echoed.
So "is this certification still good?" is now answerable **by a caller who
passes a bound** — and undecidable from the claim alone. Direction 14's
answer: **issuer owns claim + expiry, verifier owns refusal as a read-path
predicate (`age_s` / `E_t`), refresh is issuer-only** —
and the verifier needs a monitor, an anytime-valid mixture e-process
(`CertificationMonitor`) over the claim's own outcome stream testing the
**contract** threshold (0.99), not the reported point estimate (0.994). The
monitor is the direction's gate; it does not exist in `isonome/` (0 identifiers),
and 0 modules import both the cache and the calibrator.

`dashboard/stale_cert.py` is the static twin of `examples/stale_cert_probe.py`
cells A–D, re-derived rather than imported. The claim is read from a **real**
`CalibrationPipeline.run` (20 episodes, threshold 0.0, mock validator, ~1.5 s)
written to a temp cache and read back, so the manifest on the panel is the one
the write path produced — the probe's cell A used a hand-shaped package. The
monitor is re-measured (β: same seeds, same numbers): null ever-alarm
**0.025** at p0 0.994 and **0.028** at p0 0.99 over 1000×2000 streams at
α 0.05, against a repeated fixed z-test's **0.415**; delay medians at
0.97/0.95/0.90/0.85/0.70 are **129/68/15/10/4** (point) and **274/72/24/11/5**
(contract), the 200-outcome window comparator floors at 200 and alarms on only
66% of streams at 0.97 (median 1166). The owner read is one AST/signature pass:
2 put sites, 1 get site, 0 loop modules with cache access, 0 modules importing
both. It does **not** run the probe's refresh-cost arm (a pipeline run already
happens for the claim; its wall time is `write_s`).

- **Surface row 1 (the claim)**: `CLAIM` `certified true · success_rate 0 ·
  1 iteration(s)`; `CLAIM CARRIES N` `no · episodes/successes/threshold absent
  from the manifest`; `EVIDENCE` `sim_metrics.validation: episodes 20 ·
  successes 0 · threshold 0`; `CLAIM READERS` `isonome/cli.py`;
  `EVIDENCE READERS` `isonome/core/unified_calibration_cache.py`; `AGE FIELD`
  `none · meta.created_at present, read into age_s at lookup (max_age bound)`;
  `OWNER FIELDS` `0 in meta + manifest`; `WRITE` `1.5 s · one real run,
  20 episodes, threshold 0`.
- **Surface row 2 (the monitor + the owner)**: `MONITOR` `α 0.05 · threshold e
  20 · 6 alternatives · horizon 2000 · p0 0.994 / 0.99`; `IN SOURCE`
  `0 identifiers (no monitor in isonome/)`; `NULL EVER-ALARM` `0.025 (claim
  p0) · 0.028 (contract p0) at α 0.05`; `REPEATED Z-TEST` `0.415 ever-alarm ·
  0.062 if tested once at the end`; `DELAY (CONTRACT)` `274 / 72 / 24 / 11 / 5
  outcomes`; `DELAY (POINT)` `129 / 68 / 15 / 10 / 4 outcomes`; `WINDOW FLOOR`
  `floor 200 · at 0.97 alarm rate 0.66 · median 1166`; `PIN CHANNEL`
  `get(self,key,namespace,revision,now,max_age) · now/max_age yes · --max-age
  yes · --allow-stale yes · --json no · refusal mentions age yes`; `PIN
  MEASURED` `fresh rc 0 · 24 h rc 4 · --allow-stale rc 0 · age 86400 s ·
  payload age_s yes · refusal names age yes` (each arm runs the real CLI on a
  temp cache; `--json` is DEP-053, not this item); `ENTRY POINTS` `2 put ·
  1 get · 0 loop module(s) with cache access`; `JOIN` `0 module(s) import cache
  + calibrator`; `LIVE e (0.99)` the live reasoning calibrator's last-window
  e-value; `CONTRACT` `7/7`.
- **Claim table** (7 rows): `certified`, `success_rate`, `iterations`,
  `episodes`, `successes`, `threshold`, `measured_at` × claim (manifest) |
  evidence (`sim_metrics.validation`). The three evidence rows are `—` on the
  claim side and present on the evidence side; `measured_at` is absent from
  both.
- **Delay table** (5 rows): drift p × e median at the point 0.994 × e median
  at the contract 0.99 × window median × window alarm rate.
- **Flags**: `DEP-069 · NO MONITOR, NO JOIN` **True**, `DEP-070 · AGE READ,
  PIN ON THE READ PATH` **False** (cleared by iteration-073), `DEP-071 · THE
  CLAIM CARRIES NO EVIDENCE` **True**; `open_items` is derived from the flags
  (`["DEP-069", "DEP-071"]`). The badge reads `OPEN · AGE IS NOT THE PREDICATE`
  and the warning restates the remaining findings with the calibrator's gap
  (0.7 window against a 0.994 claim, gap 0.294). Follow-ups reported, not
  failed: DEP-069, DEP-071.
- **Contract** (7 statements, `static + measured`): the claim is a point
  estimate without n; evidence lives in `sim_metrics.validation` with one
  reader; entry points are two put / one get; the loop never touches the
  cache; the monitor is anytime-valid (both null rates ≤ α, fixed test > α);
  delay orders point before contract and e before window;
  `stale_is_a_read_path_predicate` (no owner field, `now`/`max_age` on `get`,
  payload `age_s`, `--max-age` / `--allow-stale`, refusal names age, raw
  `created_at` not echoed, 0 modules import both cache and calibrator). A fix
  that lands fails the statement it addresses — the panel is the observation a
  fix is read against, not a failure.
- **Live read**: the reasoning calibrator's last 200 predictions turned into
  the same e-value at the contract threshold (`log10_e_contract`,
  `alarm_contract`) and at the reference claim (`log10_e_claim`), plus
  `claim_attached` (always false — the cache has no loop importer) and
  `age_s: null`. Read-only: tick count and `_predictions` are unchanged.
- **Honest scope**: `state["stale_cert"]` is `{available, static: {claim,
  monitor, owner}, measured, live, flags, contract, contract_held,
  contract_total, open_items}`. The claim is a real pipeline write, but with
  the cheap config (20 episodes, threshold 0.0, mock validator) so
  `success_rate` is 0.0, not the 0.994 of the DEP-058 run — the structure
  (manifest vs evidence, no owner field, age read at lookup) is the measurement,
  not the number. 73 tests in `tests/dashboard/test_stale_cert_viz.py`.

### ♾ Reflex Path · Deadline (direction 15 / DEP-072, DEP-073, DEP-074)

The architecture claims a reflex layer at 1 kHz on a dedicated thread with
joint clamping, velocity limits and an emergency stance. `examples/reflex_deadline_probe.py`
measured what deadline the loop actually has. `Agent.run` is
`await self.tick(); await asyncio.sleep(self.reflex.tick_period)` — the period
is **work + sleep** — so a 25 ms JEPA turned the 100 Hz reflex tick into
~24–26 Hz and nothing counted the slip. That was **DEP-072**, fixed in
iteration-074 by a read-only `ReflexDeadlineMonitor`: each tick's work is
recorded against `ReflexConfig.max_latency_ms` (10 ms), `overrun = work_s >
budget_s` (strict), the report carries `{tick, work_s, period_s, budget_s,
overrun}` and the period is the start-to-start interval that *ended* when the
tick began (`None` on the first tick). The schedule in `Agent.run` is
byte-identical — the report changes no behaviour. **DEP-073** was the
interpolated stream being computed and thrown away (400 interpolated, 1
executed per tick, last waypoint never emitted); iteration-075 adds
`ChunkCursor` (one command per control tick) and fixes `ActionInterpolator` to
emit `n * ratio` samples ending on the last waypoint. **DEP-074** was the
enforcer being a stateless position box — a −1 → +1 step passed at delta 2.0
with `was_clamped False` and a dof mismatch was returned unclamped; iteration-076
adds `JointLimits.max_velocity` (units/s per joint, default `None` = the old
behaviour byte for byte) with a per-tick delta bound `max_velocity * dt`, a
`clamp_reason`, and a `DofMismatchError` refusal. **DEP-075** was the only
deadline device — `ReflexWatchdog` — having 0 callers, living in the deprecated
`isonome.safety`, measuring an interval rather than a latency, and a stop that
raised `ValidationError`; iteration-077 moves it to `isonome.core.safety`, arms
it in `Agent.tick` around `reflex.process` against the 10 ms config budget,
makes the quantity a latency, and latches a zero `MotorCommand` on the first
miss. **DEP-076** was that latch never reaching the body: two `EmergencyStop`
classes (a reflex kill escaped `Agent.run`), a `SAFE_STOP` that left the loop
spinning for the rest of the `run()` (11 ticks), no zero command sent, and a
`shutdown()` that reset the mode to `idle`; iteration-078 unifies the class in
`isonome.core.safety` (reflex re-exports it), breaks `Agent.run` on `SAFE_STOP`,
delivers **one** zero command through a latch (`_stop_delivered`), and keeps
`SAFE_STOP` sticky through shutdown. **DEP-080** was that latched stop never
being delivered — the tick played its command — because a cold first tick
measures ~35.8 ms against a 10 ms budget (~1 ms steady state) so one miss
cannot be a stop; iteration-079 adds `DeliveryPolicy` in `isonome.core.safety`
(one observation = one armed `record_tick`/`check` pair, so one chunk load): the
first observation is a warm-up that cannot deliver, the second **consecutive**
over-budget observation delivers **one** zero command and sets `SAFE_STOP`, and
`Agent.clear_stop()` is the re-arm path. This panel is the observation
those fixes are read against: the static twin of probe cells A–E, re-derived
(a real slow tick through `Agent.tick`, a 5-waypoint chunk over 500 control
ticks, one `SafetyEnforcer` step, a 20 ms reflex work against the watchdog
budget, the e-stop path through a real `run()`).

- **Surface row**: `BUDGET` `10 ms = 0.01 s · tick 0.01 s (100 Hz) · policy 1 Hz
  / control 100 Hz` (the config defaults the monitor compares against);
  `READERS` `3 · isonome/core/agent.py, isonome/core/reflex_deadline.py,
  isonome/core/safety.py` (source grep for `max_latency_ms`, config.py
  excluded — the deadline module via `ReflexDeadlineMonitor.from_config`, the
  watchdog's own constructor default, and `Agent.tick`'s constructor call);
  `REPORT FIELDS` `budget_s, overrun, period_s, tick, work_s` (the frozen
  dataclass); `RUN LOOP` `unchanged · sleep(self.reflex.tick_period) present ·
  0 deadline tokens · begin/end in tick present` (AST of `Agent.run` for
  `deadline|overrun|slip|budget|max_latency`, and of `Agent.tick` for the
  `begin()` / `end()` pair).
- **Measurement row**: `IDLE TICK` `1.3–1.8 ms · overrun false · period none
  (first tick — no previous start)`; `SLOW TICK` `5 ticks at 25 ms · work
  26–31 ms · overrun 5/5 · flags TTTTT`; `PERIOD` `37–40 ms · effective
  ~24–29 Hz vs target 100 · slip ~28–31 ms over the 10 ms period`; `SUMMARY`
  `ticks 6 · overrun 5 · fraction 0.833` (`agent.deadline.summarize()`);
  `MAX WORK` `0.031 s vs budget 10 ms`.
- **Cursor row**: `CURSOR` `500 ticks · 500 acts · 500 commands · 1/tick ·
  interpolations for the chunk 1`; `WAYPOINTS` `5/5 waypoints · last 0.56 vs
  waypoint 0.56 · reaches true`; `CURSOR REFILL` `remaining 0 · next tick
  re-plans true · cursor shared true`.
- **Rate row** (DEP-074, iteration-076): `RATE` `legacy delta 2 · max_velocity
  0.01/tick · step -0.99,-0.99 · clamped true · reason rate` — the legacy arm
  (no `max_velocity`) is unchanged (delta 2.0, `was_clamped false`, no state,
  no `dt` needed); the bounded arm (`max_velocity 1 unit/s`, `dt 0.01`) clamps
  the −1 → +1 step to −0.99 with `was_clamped true`, `clamp_reason "rate"` and
  keeps the previous command as the reference. `DOF` `4-dof vs 2-limit →
  refused — · DofMismatchError: refusing command: 4 joints vs 2 in the limits
  (no clamp applied)`. The panel re-derives the per-joint arm (`0.5`/`2.0`
  units/s → `-0.995, -0.98`), the combined arm (`clamp_reason
  "rate+position"`), the no-`dt` `ValueError`, and both layer streams
  (`layer_rate_limited` 200 commands, 199 clamped, step 0.01; `layer_legacy`
  unchanged at step 0.02, 0 clamped).
- **Watchdog row** (DEP-075, iteration-077; DEP-080, iteration-079): `WATCHDOG`
  `armed by tick · budget 10 ms · warm-up miss ~22 ms → tripped true ·
  delivered false · mode runtime · 2 consecutive misses → one zero 7×stop on
  observation 3 · mode safe_stop · clear_stop → runtime · healthy fires 0 ·
  emergency_stop() → MotorCommand · 1 callers` — the static side is
  `watchdog_callers` (a source grep for `ReflexWatchdog|reflex_watchdog`
  excluding the defining module, the two shims and `__init__` → `agent.py`),
  and the measured side is cell D: a healthy check inside the budget is quiet
  (`tripped false`, `fires 0`, `misses 0`, `stop_command null`); 20 ms of
  reflex work is a miss that fires **once** (`fires 1`, `misses 1`) and latches
  a zero `MotorCommand`; a second check on the same trip is still `false` and
  does not re-fire; `emergency_stop()` is idempotent and returns the same
  command. The agent arm is a real `Agent` tick with 20 ms of reflex work:
  budget 10 ms from `ReflexConfig`, dof 7 from the URDF mapper, `tripped true`,
  `fires 1`, a 7-wide zero stop.
- **E-stop row** (DEP-076, iteration-078): `ESTOP` `one class true · module
  isonome.core.safety · run() catches it true · ticks 2 · zero commands after
  the stop 1 · mode after run safe_stop` — one `EmergencyStop` class
  (`reflex.py` imports it from `isonome.core.safety`), `Agent.run` catches it,
  a governor e-stop at tick 2 of a 0.12 s run ends the loop at 2 ticks, the
  body receives exactly one zero command (`acts_total 2`, the tick-1 planned
  command then the stop), the latch records `stop_delivered`, and the mode is
  still `safe_stop` after `shutdown()`. A `reflex.kill()` in the loop is caught
  the same way (probe cell E `reflex_kill`: 1 tick, `escaped_run null`, one
  zero command, `safe_stop`).
- **Delivery row** (DEP-080, iteration-079): `DELIVERY` `1 warm-up (runtime,
  plays its command) → 2 consecutive over-budget observations → 1 zero stop on
  observation 3 · mode safe_stop · clear_stop → runtime` — cell D drives a real
  `Agent`: the first slow tick (`~22 ms`) trips the watchdog (`tripped true`,
  `fires 1`, `misses 1`) and is the policy warm-up (`observations 1`,
  `consecutive 0`, `stop_delivered false`, `mode runtime`, 1 act = the planned
  command). The next two chunk loads are over budget too; the second of them
  (observation 3) is the decision (`consecutive 2`, `delivered_at 3`): one zero
  command goes out *instead of* the tick's planned command (`acts_total 3`,
  `acts_in_delivery_tick 1`, 7-wide stop) and the mode is `safe_stop`.
  `Agent.clear_stop()` clears the latch, the watchdog trip and the policy
  streak, returns `runtime`, and a healthy tick acts again (1 act,
  `mode runtime`, `watchdog_tripped false`, `policy_observations 1`).
- **Live row**: `LIVE` `none — the dashboard demo is IsonomeAgent (no reflex
  loop): deadline monitor absent`. The monitor lives on
  `isonome.core.agent.Agent`; the dashboard's demo agent is the pillar-level
  `IsonomeAgent`, so the live cell reports absence instead of inventing a
  number (`_reflex_deadline_live` reads `agent.deadline` when present).
- **Tick table**: one row per report — the idle tick (`period_ms` `—`) then
  the five ticks with a 25 ms `deliberate()`; `work ms`, `period ms`,
  `budget ms` and `overrun` (`OVERRUN` / `in budget`) straight from
  `ReflexDeadlineMonitor.reports`.
- **Flags**: `DEP-072 · LOOP IS WORK + SLEEP — OVERRUNS COUNTED`,
  `DEP-073 · CHUNK CURSOR — ONE COMMAND PER TICK`,
  `DEP-074 · RATE BOUND — max_velocity PER TICK, DOF REFUSED`,
  `DEP-075 · WATCHDOG ARMED — ONE-SHOT ZERO STOP` and
  `DEP-076 · ONE ESTOP CLASS — LOOP EXITS, ZERO SENT, MODE KEPT` and
  `DEP-080 · DELIVERY POLICY — 2ND CONSECUTIVE MISS DELIVERS ONE ZERO,
  clear_stop RE-ARMS` read **CLEAR** (a regression re-opens them and fails a
  contract statement). No open follow-up remains: `open_items []`.
- **Contract** (15 statements, `static + measured cells A–E`): the watchdog is
  armed by the tick (one caller, the attribute and the record/check pair in
  `Agent.tick`, budget 10 ms from config, dof 7 from the URDF, a 20 ms reflex
  work trips it once); the miss fires once with a zero stop (healthy quiet, the
  trip latches, a second check does not re-fire, `emergency_stop()` returns the
  same zero `MotorCommand`); the budget is
  declared and read (`from_config` → 0.01); the report is read-only (5 fields,
  0 deadline tokens in `Agent.run`, the sleep unchanged, `begin`/`end` in
  tick); the idle tick is not an overrun (under budget, `overrun false`,
  `period null`); every slow tick is flagged (5/5, `overrun_count 5`,
  `max_work_s > budget`); the period is work + sleep (every period > 10 ms,
  effective < target, slip > 0); the cursor executes one command per tick
  (500/500/500, 1 interpolation for the chunk, `_async_act` reads
  `cursor.next()`); the cursor reaches the last waypoint (5/5, `last == 0.56`,
  remaining 0, next tick re-plans); the rate bound clamps the delta
  (`max_velocity` on `JointLimits`, legacy arm unchanged at delta 2.0 with
  `was_clamped false`, bounded step clamps with reason `rate` and keeps the
  previous command, no `ReflexConfig` velocity field); the dof mismatch is
  refused (4 joints vs 2 raises `DofMismatchError`, `dof_mismatch_command`
  null, per-joint arm, `rate+position` both bind, a bound without `dt` is
  refused); the e-stop is one class (one `EmergencyStop` in
  `isonome.core.safety`, re-exported by reflex, caught by `Agent.run`, no
  other `class EmergencyStop` in the package); the e-stop stops the loop with
  one zero (2 ticks, 2 acts, one zero command after the stop, mode `safe_stop`
  after the run, `stop_delivered true`); a miss delivers a stop after warm-up
  (the first observation is warm-up: `observations 1`, `consecutive 0`,
  `stop_delivered false`, `mode runtime`, 1 act; the second consecutive
  over-budget observation is the decision: `consecutive_misses 2`,
  `warmup_ticks 1`, `delivered_at 3`, `consecutive 2`, one zero command on
  observation 3 with `acts_total 3` and `acts_in_delivery_tick 1`, `mode
  safe_stop`, `fires 1`, `misses 3`); the stop can be cleared (`clear_stop`
  clears the latch, the trip and the streak, `mode runtime`, the next healthy
  tick acts, `watchdog_tripped false`, `policy_observations 1`). All 15 hold; a
  break turns the warning on.
- **Honest scope**: cells A/B are wall-clock measurements (a slow machine
  widens the work band but cannot make 26 ms < 10 ms or an idle tick over
  budget); the rate-limit and e-stop cells are single-step reads, not a
  proof. The e-stop cell does run the 0.12 s `run()` loop (it must, to count
  the ticks after the stop), so its tick count is a wall-clock bound like cell
  A; the class identity and the handler are static reads. `state["reflex_deadline"]`
  is the payload: `static`, `measured` (`loop`, `cursor`, `rate_limit`,
  `watchdog`, `estop`), `live: {reflex}`, `flags`, `contract`,
  `contract_held`, `contract_total`, `open_items`.

### 🧠 Policy Context · Observation Buffer, Inference Context, World State (direction 16 / DEP-077..079)

Diagram 6 (runtime block) claims N inference contexts (one per agent),
observation ring buffers (size 10) and a shared world state (lock-free dict @
200 Hz). `examples/vla_context_probe.py` (3 cells A–C, read-only) measured
what exists instead and turned each claim into a defect:

- **DEP-077 — no policy history.** `JEPALayer` keeps no history (0 attributes
  matching `buffer|history|ring|context|world`; 14 ticks → 14 fresh
  `RawSensorState` objects handed to the policy). The only retention is
  `CortexLayer.buffer`, a `DiscrepancyBuffer(max_size=10)` — a `list` with
  `pop(0)`, not a ring — and `add()` stores `raw_state` **by reference**, so a
  driver that reuses one frame tensor leaves ten entries aliasing the newest
  frame (10 entries, 1 distinct frame sum, `history_collapsed_to_live_frame
  true`; the last entry is the policy's own input object). `Discrepancy.raw_state`
  is written into the record and read by nothing (0 modules read `.raw_state`).
- **DEP-078 — no inference context.** One `_policy` slot per agent, 0
  context/pool/queue attributes on the layer and 0 context fields in
  `JEPAConfig`; 0 source hits for `inference_context` / `contexts`. Two booted
  agents make **2** `load_vla` calls (`load_vla` is called from `jepa.py`
  only) with no shared policy and no registry. `deliberate()` is `async` but
  calls the policy synchronously on the event loop — a 25 ms policy makes a
  tick 27–30 ms, a 2 ms heartbeat wait 28–32 ms, and two agents ticked
  together on one loop take 53–56 ms (serialized).
- **DEP-079 — no world state, and a 100 Hz publish ceiling.** No world/ring
  object anywhere (`world_state`, `shared_world`, `ring_buffer`,
  `observation_buffer`: 0 source hits; 0 matching attributes on the agent or
  its layers). One `RawSensorState` per tick is read once each by
  `build_prompt`, `deliberate` and `buffer.add` by identity (`one_object
  three_readers true`). `tick_period_s` is 0.01 → `max_publish_hz 100.0`, and
  20 ticks of the `run()` schedule measure 60–85 Hz, so 200 Hz is not
  reachable from `Agent.run`.

This panel is the observation the measurements are read against — the static
twin of probe cells A–C, re-derived from `dashboard/policy_context.py` (cell A
boots a real `Agent`, swaps in a perceive() that reuses one frame tensor and
runs 14 ticks; cell B counts `load_vla` calls across two agents and measures
one 25 ms tick, a heartbeat gap and two agents on one loop; cell C wraps the
three readers of one observation before timing 20 ticks of the `run()`
schedule; the static side reads the source with AST/text scans).

- **Surface / rows**: `HISTORY` `0 history attrs on JEPALayer · the only
  retention is CortexLayer.buffer`; `BUFFER` `DiscrepancyBuffer(10) · retained
  10 · distinct frame sums 1 (live 2688.0) · collapsed true · list true ·
  pop(0) true`; `POLICY SLOT` `1 slot/agent · context attrs on jepa 0 · config
  fields 0 · load_vla sites isonome/core/layers/jepa.py`; `LOADS` `2 agents →
  2 load_vla calls · shared policy false`; `LOOP` `25 ms policy (sync on the
  loop) → tick 27.9 ms · heartbeat gap 28.1 ms · blocked true`; `SERIALIZED`
  `2 agents on one loop 53.4 ms · serialized true`; `WORLD` `attrs on agent 0
  · on layers 0 · source hits 0 of 4 (world_state, shared_world, ring_buffer,
  observation_buffer)`; `READERS` `build_prompt 1 · deliberate 1 · buffer_add
  1 · one object three readers true · producers/tick 1`; `CEILING` `tick
  period 0.01 s → max publish 100 Hz · loop effective <100 Hz over 20 ticks ·
  200 Hz reachable false`; `RAW STATE` `Discrepancy.raw_state field true ·
  .raw_state readers 0 files · entries carrying raw_state 10/10`.
- **Cell table**: one row per probe cell — `A · observation buffer`,
  `B · inference context`, `C · world state` — with the measured reading and
  its blocker (`OPEN · DEP-077` / `DEP-078` / `DEP-079`, a red cell while the
  defect is observable).
- **Live row**: `LIVE` `none — the dashboard demo is IsonomeAgent (no JEPA
  layer): policy slot and observation buffer absent`. The live read
  (`_policy_context_live`) reports the policy slot, context-like attributes
  and buffer depth of an `Agent`-level agent when one is attached; the demo is
  the pillar-level `IsonomeAgent`, so it reports absence instead of inventing
  a number. `--attach-*` flags do not change this.
- **Flags**: `DEP-077 · NO POLICY HISTORY — DEPTH-10 BUFFER ALIASES ONE LIVE
  FRAME`, `DEP-078 · NO INFERENCE CONTEXT — ONE SLOT, TWO LOADS, BLOCKING
  CALL` and `DEP-079 · NO WORLD STATE — 100 Hz CEILING` read **OPEN** (three
  active chips plus the `3 OPEN FOLLOW-UPS: DEP-077 · DEP-078 · DEP-079`
  chip); the badge reads `OPEN · 3 DEFECTS`. A fix flips a flag to CLEAR and
  fails the contract statement that names the defect.
- **Contract** (9 statements, `static + measured cells A–C`): the only
  retention is the cortex buffer (DiscrepancyBuffer(10), list, pop(0),
  `jepa_history_attrs []`, owners `cortex.py`); a reused frame collapses the
  history (10 entries / 1 distinct sum == live, last entry is the policy
  input, 14 ticks → 14 fresh policy inputs); `raw_state` is written but never
  read (field present, 0 `.raw_state` readers, 10/10 entries carry it); no
  inference-context object exists (1 slot, 0 attrs on the layer, 0 config
  fields, 0 source hits); two agents are two loads (2 calls, no sharing,
  `load_vla` called from `jepa.py` only); the policy runs synchronously on the
  loop (tick ≥ 25 ms, heartbeat gap ≥ 12.5 ms, `deliberate()` has no
  `to_thread`/executor); two agents on one loop serialize (≥ 1.5 × policy
  time); one observation is read by three consumers by identity (1/1/1,
  `one_object_three_readers`, 1 producer/tick); no world object exists and the
  ceiling is the tick (0 attrs / 0 source hits, 0.01 s → 100 Hz, effective <
  100 Hz, 200 Hz unreachable). All 9 hold; a break turns the warning on.
- **Honest scope**: cells B/C are wall-clock measurements (a slow machine
  widens the tick/heartbeat/effective-Hz bands but cannot make a 25 ms policy
  tick under 25 ms or a 0.01 s sleep publish at 200 Hz); cell A is a real
  14-tick run on a real `Agent` with a reused frame tensor — the aliasing is a
  property of the buffer's `add()`, not of a mocked driver. `state["policy_context"]`
  is the payload: `static`, `measured` (`observation_buffer`,
  `inference_context`, `world_state`), `live: {policy}`, `flags`, `contract`,
  `contract_held`, `contract_total`, `open_items`.

### 📡 Command Plane · What Carries a Command Between Components (direction 17 / DEP-081..085)

A ROS 2 topic graph is drawn in diagram 8 (a `partial_action` per agent,
`coordinator/full_action`, `reflex/safe_action`, `fsm/phase`) and there is no
`rclpy`/`DDS` import anywhere. The panel re-derives what carries a command
instead, from `dashboard/command_plane.py` — the static + measured twin of
`examples/transport_probe.py` cells A–D (cell B dumps and reloads the five
command types; cell C boots a real `Coordinator` with two sub-agents and a
shared body bridge and counts every `act()`; cell D runs 20 coordinator ticks
and measures the sub-agent rate, publishes 150 messages on a real `MessageBus`,
runs `Coordinator.run()` for 60 ms and times a loopback pipe round trip).

- **DEP-081 — IDLE is never ticked, a latched SAFE_STOP is re-armed.**
  `Coordinator.boot()` leaves sub-agents `["idle", "idle"]`; `_safe_agent_tick`
  promotes only modes outside `("runtime", "idle")`, so 0 sub-agents execute as
  booted (1 zero act per tick), and a latched `safe_stop` becomes `runtime`
  after one coordinator tick (`stop_latch_survives_coordinator_tick false`).
- **DEP-082 — the bridge zeros every partial.** `_extract_command` reads
  `soma._last_command`, which only the no-bridge `soma.act()` path writes: with
  a bridge attached it is `None`, every partial is zeros, the merged
  `FullAction` is zeros, and the coordinator writes it **last** — 3 acts per
  tick (`a 0.5`, `b 0.5`, `coord 0.0`), 2 writers, last write 0.0. Without a
  bridge the same tick carries 0.5.
- **DEP-083 — no stamp, one-way dump.** No command type carries a
  tick/clock/seq/phase (only `FSMStateSnapshot.tick_count`), `model_dump()` is
  one-way (`PartialAction(**dump)` raises on `dof_slice`), and two identical
  ticks produce byte-identical payloads.
- **DEP-084 — the only transport drops silently.** `MessageBus` has 0
  production importers, no QoS attribute, drops 50 of 150 messages at depth
  100, delivers 100, and has no drop counter.
- **DEP-085 — a 200 Hz coordinator drives 100 Hz agents at ~143 Hz.** The
  sub-agent rate under the coordinator measures 1.3–1.5× its declared 100 Hz;
  the coordinator never reads the sub-agent's rate.

- **Surface / rows**: `PLANE` `rclpy 0 · DDS 0 · ros2 3 in isonome/cli.py ·
  MessageBus importers 0`; `CROSSING` `reads soma._last_command · with bridge:
  null · without bridge: 0.5 → full_action_norm 0.5`; `MESSAGE` `stamped
  command types 0 (stamped: FSMStateSnapshot) · roundtrip false · ValidationError
  … dof_slice · bytes 253/401/779`; `IDENTICAL` `two identical ticks identical
  payloads true · sequence observable false`; `WRITE` `3 acts/tick · 2 writers
  · labels a→b→coord · sub-agent norm 0.5 · last write 0`; `BOOT` `modes after
  boot [idle, idle] · acts as booted 1 · sub-agents executed 0`; `STOP LATCH`
  `survives a tick false · mode after tick runtime`; `RATE` `coordinator 200 Hz
  vs agent 100 Hz · sub-agent measured ~140 Hz (1.4× declared)`; `BUS` `150
  published · depth 100/100 · dropped 50 · delivered 100 · drop counter false
  · QoS attrs 0`; `PIPE` `~1 µs round trip · 0.0002 of the 5 ms budget`; `RUN
  LOOP` `Coordinator.run() acts/s · sub-agent acts 0 · zero acts`; `MODE CHECK`
  `compares against [idle, runtime] · promotes idle false · promotes safe_stop
  true`.
- **Cell table**: `B · message schema`, `C · write path`, `D · rate and
  queue` — each with its reading and its blockers (`OPEN · DEP-083`,
  `DEP-081/082`, `DEP-084/085`).
- **Live row**: `LIVE` reports the live agent's `soma._last_command`, bridge
  connection and mode; the demo is `IsonomeAgent` (no soma layer), so it reads
  `none — … command carrier absent` rather than inventing a number.
- **Flags**: `DEP-081`…`DEP-085` all read **OPEN** (five active chips plus the
  `5 OPEN FOLLOW-UPS` chip); the badge reads `OPEN · 5 DEFECTS`.
- **Contract** (13 statements, `static + measured cells B–D`): no transport
  object in the package; the command crosses by a private attribute; no stamp;
  the dump cannot be loaded; identical ticks are indistinguishable; a bridge
  zeros every partial; a tick writes three times and the last is zero; the
  coordinator boots its agents idle; a latched stop does not survive a tick;
  the coordinator outruns the declared rate; the bus drops without counting;
  the crossing is cheap relative to the budget; the fleet loop writes zeros and
  ticks nobody. All 13 hold; a break turns the warning on.
- **Honest scope**: the rate and pipe rows are wall-clock measurements (a slow
  machine changes the multiplier, not the direction — 200 Hz > 100 Hz and 0
  sub-agent acts are structural); no ROS 2/DDS on the image, so the QoS table
  is sourced, not measured; only the PRIORITY merger is exercised (the zeros
  finding is shared through `_extract_command`). `state["command_plane"]` is
  the payload: `static`, `measured` (`message_schema`, `command_plane`,
  `rate_and_queue`), `live: {command}`, `flags`, `contract`, `contract_held`,
  `contract_total`, `open_items`.

### 🛰 Context Plane · AgentDescriptor (DEP-017 P1)

Read-only consumer of `isonome.equilibrium.descriptor.AgentDescriptor`
(iteration-042): the bounded record the fleet control plane is allowed to read.
The panel does not publish and never feeds anything back — `coupling_w` stays
`0.0` and no agent is mutated.

- **Wire sizes**: per-agent `to_bytes()` size, headroom under the 512 B ceiling
  (amber under 64 B), and the size of the same record rebuilt with the fleet's
  slow-mode weight table carried as `slow_weights` (`+weights B`).
- **Ceiling contract**: `OVER CEILING` warning names any agent whose record
  exceeded the ceiling — the contract raises rather than truncating, so this
  should only ever fire on a contract violation; `NOT PUBLISHED` names an agent
  whose descriptor could not be built (no equilibrium engine). Publishing
  nothing is not the same as publishing.
- **Decode**: every record is actually parsed back with `from_bytes()` — the
  row shows `OK` only if the decoded descriptor equals the original field for
  field, and `Re-encode` shows `IDENTICAL` only if the re-encoded bytes are
  byte-identical (axes are serialised sorted by id, so this also pins axis
  ordering).
- **Equivalence**: `FleetTensionView.from_descriptors` and
  `FleetTensionView.from_agents` are both built over the same agents with the
  same axis weights and compared on six quantities — mean stress, worst stress,
  weighted deviation, max medium saturation Ω, worst agent id, and per-axis Ω.
  The badge reads `from_descriptors · agrees 6/6`; any disagreement names the
  failing quantities.
- **Honest labels**: `Publish age` is the descriptor's `anchor_age_s`, which
  `AgentDescriptor.from_agent` derives from `state.last_active` — time since the
  agent last ticked, *not* time since last consolidation (use the MEMORY
  RETENTION panel's `DECAY LAG` for that). `SLOW WEIGHTS` always reads
  `CARRIED, NOT APPLIED`: the contract carries `slow_weights` but
  `FleetTensionView` takes its weights from the caller only.
- **Compression**: wire total against `TensionSnapshot` JSON (`model_dump_json`)
  and `FleetTensionView.summary()` JSON, reported as a ratio (measured: 1,029 B
  for a 3-agent fleet vs ~5.1 KB snapshots and ~7.3 KB summary).

The block lives at `state["descriptors"]` in `GET /api/fleet`;
`extract_fleet_state(..., include_descriptors=False)` skips it (the tick loop
does this — it only needs the settlement rows).

#### Retention panel additions from the same feedback

- `TTL LAW UNVALIDATED (DEP-014)` badge: the median/min TTL columns are a
  forecast from `base_half_life × 1.5^rehearsals`, an exponential law the
  direction-5 research rejected; they are marked `(unvalidated)` in place.
- `mean strength` is labelled `internal scalar`, not P(recall) — `rehearse()`
  plateaus at ~0.30 and the usable range is ~0.25–0.30 above the 0.05 prune.
- `N ENTRIES · CONSOLIDATE DRAINS N` and `EPISODIC HEADROOM N/1000`: one
  `consolidate()` sweeps all three tiers, so its deferred work is the whole
  store, and a store that crosses `EPISODIC_CAPACITY` drains synchronously
  inside one tick (DEP-017).

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Dashboard HTML |
| `GET /api/state` | Full agent state as JSON (includes `meta_persistence`, severity-graded `delegation`, `mneme.retention`, and `safety_envelope`) |
| `GET /api/fleet` | Read-only fleet view over the `--fleet-size` agents (`mode: observation_only`, `coupling_w: 0.0`); includes `framework` (FleetTensionView) and `descriptors` (AgentDescriptor wire/ceiling/equivalence) |

### 🛰 Fleet View (read-only)

First cross-agent surface for the framework (research direction 4 / DEP-011
read-only phase). Aggregates N real `IsonomeAgent` instances without touching
any agent's error term — `coupling_w` is `0.0` and the panel carries an
`OBSERVATION ONLY` badge (it turns amber `COUPLED` only if a non-zero coupling
weight is ever reported).

- Per-agent table: ticks, stress bar, settled streak (ticks below the stuck
  threshold), `OK` / `STUCK` badge, and a drive heat cell per axis.
- Fleet summary: agents, `coupling_w`, mean stress, worst agent + stress,
  stuck count, and an `IDS: UNIQUE / DUPLICATE` diagnostic (every row must
  carry a distinct non-empty `agent_id` or the aggregate is invalid).
- `MEAN HIDES AN OUTLIER` warning when the plain mean is below the stuck
  threshold while the worst agent is above it (or the mean→worst gap exceeds
  the hidden-gap threshold): the plain mean is a rank-1 projector, so the
  panel points at worst-agent attribution and per-axis spread instead.
- Slow-mode axis chips: per-axis mean reversal rate, slow-mode weight
  (`1/(1+rate)`, normalised over the slow half of axes, zero for the fast
  half), and position spread across agents.

#### Slow-mode cut row (`state["slow_mode"]`, DEP-013)

Since iteration-047 the framework derives the selection cut
(`SlowModeSelection.summary()`), and the panel renders the *cut*, not just the
weights: a derived weighting that is numerically a plain mean must not read as
a found subset.

| Cell | Field | Meaning |
|---|---|---|
| verdict badge | `clean_split` / `uniform_weights` / `ties_at_boundary` | `UNIFORM · PLAIN MEAN` (all axes tied at the median, weight 1/n), `CLEAN SPLIT` (unambiguous cut, `n_selected` = the slow half), `TIE AT CUT` (a boundary tie widened the selection), `ALL AXES SELECTED` (no axis excluded), `ABSENT` / `NO AXES` |
| `SLOW CUT` | `n_selected` / `n_axes` | axes passing `rate <= median_rate` |
| `MEDIAN RATE` | `median_rate` | standard median of the per-axis mean reversal rate (mean of the two middle values on an even axis count — the pre-047 dashboard rule took the upper median) |
| `BOUNDARY × N at cut` | `boundary_rate`, `ties_at_boundary` | the rate the cut actually fell on and how many axes share it (1 = unambiguous) |
| `RATE SPREAD` | `rate_spread` | max rate − min rate (0.0 on a flat/unfed fleet) |
| `SLOW WEIGHTS` | `weights`, `uniform_weights` | `1/(1+r)` normalised over the selected axes, or `0.125 each (1/8)` when uniform |

The panel note states the honest limit of the cut: iteration-047 measured
selection frequency 0.35–0.70 per axis and `clean_split` 11/20 on i.i.d. noise
(χ² 3.091, df 7, crit 14.07 → not distinguishable from noise; mean
mean abs(weighted − plain mean) 0.052, max 0.228). A clean split is a precondition for
a slow-mode claim, not evidence of one. Per-axis chips also show `r <rate>
(<count>)` from `slow_mode.rates` / `slow_mode.counts`, with the cut value and
whether the axis is selected in the chip title.

- `extract_fleet_state(agents)` is pure (never mutates an agent); `Fleet`
  keeps the tick history (mean/worst stress, last 60 ticks) and per-agent
  settled streaks that the panel reads.

#### Fleet cut row (`state["framework"]["cut"]`, DEP-026)

Since iteration-052 the framework labels the *logical time* a fleet reading was
taken at: `TensionSnapshot.tick` (the **agent** tick counter, never the engine
event ordinal — DEP-025) and `FleetTensionView.cut()`:

```text
{unit, min_tick, max_tick, skew, mixed, complete, members, missing_tick, note}
```

`mixed` is `skew > 0`: the aggregate mixes ticks and must not be acted on as
simultaneous. `complete` is False when any member has no tick — an unknown tick
is reported missing, never counted as 0. `extract_fleet_state` copies the label
from `summary()["cut"]` (no re-derivation), and `framework["cut_member_ticks_agree"]`
pins the cut's member ticks to the `tick_count` the per-agent rows carry.
`framework["cut_self_test"]` is the cached contract self-test
(`_fleet_cut_self_test`), measured on throwaway fleets: 12/10/4 → min 4, max
12, skew 8, mixed True; 6/6/6 → skew 0, mixed False; `from_descriptors` cut
dict-equal to `from_agents`; a bare `engine.snapshot()` → tick None, complete
False, `missing_tick` non-empty; stripping the ticks moves `weighted_deviation`
and `mean_stress` by 0.0 (the cut is read-only).

| Cell | Field | Meaning |
|---|---|---|
| badge | `mixed` | `MIXED TICKS` (skew > 0) / `ONE TICK` (skew 0) |
| badge | `complete`, `missing_tick` | `CUT COMPLETE` / `CUT INCOMPLETE ×N` |
| badge | `cut_self_test.passed` | `CUT SELF-TEST PASS` / `FAIL` |
| badge | `cut_member_ticks_agree` | `MEMBER TICKS AGREE` / `TICKS DISAGREE` |
| `min tick` / `max tick` | `min_tick`, `max_tick` | span of member tick counters |
| `skew` | `skew` | `max_tick − min_tick`, printed in ticks (the `unit` cell says `agent_tick`) |
| `members` | `members` | per-agent tick (agent name · tick) |
| `missing tick` | `missing_tick` | members with no tick, by name |
| `dashboard fleet tick` | `state["fleet_tick"]` | the `Fleet` ticker counter — the panel's own clock |
| `self-test plan` / `self-test skew` | `cut_self_test.plan`, `cut_self_test.cut.skew` | the forced uneven case (12/10/4 → 8) proving the label can report skew |

Honest limits the note states:

- **skew is in ticks, not seconds.** A member timestamp here is read time: all
  snapshots in one `from_agents` call are stamped within ~3.4e-5 s whatever the
  logical skew is. That is why DEP-026 was a cut label and not a snapshot
  algorithm — with no inter-agent channels, consistency is free and
  simultaneity is what is lost.
- **a zero live skew is the ticker being even.** `Fleet.tick()` steps every
  member, so the dashboard's fleet reads skew 0 / ONE TICK by construction. The
  self-test forces the 12/10/4 case so the panel still proves it can report
  skew; a zero here does not mean a simultaneous reading is free.
- **read-only.** No aggregate number (Ω, `weighted_deviation`, stress,
  `fleet_deviation`) reads the cut; the self-test pins that.

Live check (`/api/fleet`): `cut` has the 9 framework keys, `skew 0`, `mixed
False`, `complete True`, `cut_member_ticks_agree True`, `cut_self_test.passed
True`. Tests: `tests/dashboard/test_fleet_cut_viz.py` (18).

#### Framework surface (`state["framework"]`, iteration-038)

Since iteration-038 the framework owns the fleet aggregate
(`isonome.equilibrium.fleet.FleetTensionView`). The dashboard no longer
re-derives it: `extract_fleet_state` builds the frozen view over the same
agents with `coupling_w=0.0`, `envelope=1.0` (|deviation| = 1.0 is a pole on
the axis's [-1, 1] range) and `derive_weights=True`, and reports it beside the
per-agent table.

Since iteration-047 (DEP-013) the framework also owns the slow-mode *selection*
(`isonome.equilibrium.slow_mode.slow_mode_weights`): mean reversal rate per
axis over the contributing agents, the standard median as the cut,
`rate <= median` as the slow half, `1/(1+rate)` normalised over it. The panel's
per-axis `slow_weight` / `selected` columns are read from that selection
(`weights_source: "derived_slow_mode"`), not re-derived here. The dashboard's
old upper-median cut was wrong: it selected `n/2 + 1` axes on distinct rates
and all 8/8 on a clean 4/4 split. `state["slow_mode"]` carries the selection's
own `summary()` (median, boundary rate, `ties_at_boundary`, `clean_split`,
`uniform_weights`, `rate_spread`), and `plain_mean_equivalent` is now True when
the derived weights are numerically uniform — a fleet whose trackers have no
history yet ties on every axis and *is* a plain mean.

- `max_medium_saturation` / per-axis `medium_saturation` (Ω_a):
  `mean|deviation| / envelope`, *unsigned* load on the shared medium. Ω ≥ 1.0
  (`saturation_exceeded`, `saturation_exceeded_axes`) means every member's
  mean deviation is at/over the viability bound — unsigned load, not a
  direction. Panel shows `MEDIUM Ω max` and a `MEDIUM SATURATED` warning.
- `weighted_deviation`: |fleet_deviation| weighted over the slow-mode axis
  subset derived by the framework (`weights_source: "derived_slow_mode"`),
  with `plain_mean_equivalent: false` only when the derived weights actually
  differ per axis. The
  signed per-axis `fleet_deviation` is carried per axis and is *not* Ω: two
  agents on opposite poles have fleet_deviation ≈ 0 and Ω ≈ 1.
- `reciprocal`: identity health (distinct identified agents / snapshots,
  `agent_ids_unique`, `unidentified_snapshots`, `skipped_agents`,
  `stale_dropped`).
- `stress`: mean/worst stress, worst agent id, `hidden_gap`, and the
  framework's `mean_hides_worst` bool, plus `per_agent` stresses.
- `agreement`: four booleans pinning the dashboard aggregate to the framework
  one on the same agents (mean stress, worst stress, worst agent id, per-axis
  worst deviation). The panel renders `FleetTensionView · agrees N/4`; the
  tests assert 4/4.
- `phase1`: `status: "descriptive_only"`, `predicts_next_oscillator: false` —
  the fleet view's worst-agent pick equals argmin health_score on 100% of
  measured windows and is anti-predictive of the next oscillator
  (0.20–0.21 vs 0.33 chance, iteration-038). The panel badge reads
  `DESCRIPTIVE ONLY, NOT A FORECAST`.
- `mean_hides_worst` is now a *bool* (gap ≥ `hidden_gap` threshold) matching
  the framework; the gap number moved to `hidden_gap` (was `mean_hides_worst`
  in the pre-038 payload). `hidden_outlier` remains the wider warning flag
  (gap rule OR worst ≥ stuck threshold > mean).

## Architecture

- **`server.py`**: Python HTTP server using stdlib. Extracts state from
  live `IsonomeAgent` instances. Demo mode simulates ticks with random feedback.
- **`index.html`**: Single-page dashboard with vanilla JS. Polls `/api/state`
  every second. Dark theme with color-coded pillars.
