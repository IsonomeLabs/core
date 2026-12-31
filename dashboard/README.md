# Isonome Framework Developer Dashboard

Real-time visualization dashboard for the isonome agent framework.

## Quick Start

```bash
# Start the dashboard with a live ticking demo agent (default fleet of 3)
python -m dashboard.server --port 8420 --tick-interval 1.0

# Fleet view off (single agent only)
python -m dashboard.server --port 8420 --fleet-size 0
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
  `LEGACY ANCHOR ×N` (amber), `ENGINE BOUND` / `ENGINE UNBOUND` (red; the
  pillar is not bound to the agent engine, so it gets no momentum-aware
  threshold modulation, cross-pillar modulation or stress feedback — it still
  consolidates through the `process_queued` fallback), `DECAY LAG <span>` (age
  of the stalest anchor = time since consolidation last ran; turns red
  `DECAY STALE` past 30 s), entry count and prune threshold.
- **Per-tier bars**: count, mean strength, median half-life, median TTL, min
  TTL, and how many entries expire within 300 s.
- **Weakest table**: the five entries closest to pruning — tier, id, strength,
  TTL, half-life, rehearsal count, significance.

The prediction mirrors `MemoryEntry.forget()`: with `θ = FORGET_THRESHOLD`
(0.05) and effective half-life `S`, remaining time is `S · log2(strength / θ)`.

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

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Dashboard HTML |
| `GET /api/state` | Full agent state as JSON (includes `meta_persistence`, severity-graded `delegation`, and `mneme.retention`) |
| `GET /api/fleet` | Read-only fleet view over the `--fleet-size` agents (`mode: observation_only`, `coupling_w: 0.0`) |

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
- `extract_fleet_state(agents)` is pure (never mutates an agent); `Fleet`
  keeps the tick history (mean/worst stress, last 60 ticks) and per-agent
  settled streaks that the panel reads.

#### Framework surface (`state["framework"]`, iteration-038)

Since iteration-038 the framework owns the fleet aggregate
(`isonome.equilibrium.fleet.FleetTensionView`). The dashboard no longer
re-derives it: `extract_fleet_state` builds the frozen view over the same
agents with `coupling_w=0.0`, `envelope=1.0` (|deviation| = 1.0 is a pole on
the axis's [-1, 1] range) and the slow-mode weights from the table above, and
reports it beside the per-agent table.

- `max_medium_saturation` / per-axis `medium_saturation` (Ω_a):
  `mean|deviation| / envelope`, *unsigned* load on the shared medium. Ω ≥ 1.0
  (`saturation_exceeded`, `saturation_exceeded_axes`) means every member's
  mean deviation is at/over the viability bound — unsigned load, not a
  direction. Panel shows `MEDIUM Ω max` and a `MEDIUM SATURATED` warning.
- `weighted_deviation`: |fleet_deviation| weighted over the slow-mode axis
  subset (`weights_source: "caller"`, `plain_mean_equivalent: false`). The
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
