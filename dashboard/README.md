# Isonome Framework Developer Dashboard

Real-time visualization dashboard for the isonome agent framework.

## Quick Start

```bash
# Start the dashboard with a live ticking demo agent
python -m dashboard.server --port 8420 --tick-interval 1.0
```

Then open http://localhost:8420 in your browser.

The server always wraps a real `IsonomeAgent` and drives it with synthetic
feedback (`--tick-interval` controls the tick rate; there is no separate
demo flag). To render a state you supply yourself, call
`dashboard.server.extract_agent_state(agent)` directly.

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
| `GET /api/state` | Full agent state as JSON (includes `meta_persistence` and severity-graded `delegation`) |

## Architecture

- **`server.py`**: Python HTTP server using stdlib. Extracts state from
  live `IsonomeAgent` instances. Demo mode simulates ticks with random feedback.
- **`index.html`**: Single-page dashboard with vanilla JS. Polls `/api/state`
  every second. Dark theme with color-coded pillars.
