# isonome-framework Research Directions

Topics for deep research. Each entry should be investigated thoroughly,
with findings written to /root/isonome-framework/research/<slug>.md.

## Completed Research

### 1. Homeostatic Agent Regulation — 2026-08-14
- **Findings**: research/homeostatic-agent-regulation.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇
- **Summary**: Connected mathematical infinitesimal homeostasis (singularity theory) to multi-axis PID control for equilibrium-based agents. Key insights: homeostasis matrix H and det(H)=0 as design constraint, period homeostasis for oscillatory axes, dynamic homeodynamics in multi-timescale systems, gap in multi-agent homeostasis coordination.

### 2. Information-Theoretic Attention — 2026-08-14
- **Findings**: research/information-theoretic-attention.md
- **Publishability**: ★★★ | **Contribution**: ◆◆◇
- **Summary**: Unified rate-distortion theory, context compression (AutoCompressors, semantic compression), surprisal-based attention (energy-gated), and Nixon's semantic rate-distortion for multi-agent communication (quotient POMDP, phase transition at R_crit). Gap: no work connects surprisal-weighted attention with RD-optimal context compression.

### 3. Metacognitive Calibration — 2026-08-14
- **Findings**: research/metacognitive-calibration.md
- **Publishability**: ★★★ | **Contribution**: ◆◆◇
- **Summary**: ECE has Ω(T^{-0.472}) lower bound; CDL achieves O(log T/√T). Temperature scaling insufficient for soft labels. Metacognition ≠ calibration (Oliveira's 5-dim probe, Cacioli's SDT). Self-calibration in open-ended environments needs decision-theoretic metrics (CDL) and metacognitive signals (epistemic vigilance, knowledge boundary).

### 4. Multi-Agent Equilibrium — 2026-12-31
- **Findings**: research/multi-agent-equilibrium.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇
- **Summary**: The colony-level integrator lives in a shared saturable medium, not in an agent's controller (Schmickl & Karsai's "common stomach": Ω = S/S_max is both error signal and buffer). Observation is not coupling — only a coupled drive term D = D_own + w·D_partner changes behaviour (Yoshida & Man 2025). Under a bandwidth budget, shared signals should encode slow + frequently-perturbed modes; flat landscapes are robust but slow. Decentralised controllers converge to approximate correlated equilibrium, so a fleet gate is a correlation device. Negative result: single-agent control stabilises a fleet but cannot homogenise it — per-agent setpoint offsets must be carried. 22 sources; proposes FleetTensionView (read-only first, coupling_w=0.0 default) and DEP-011.

### 5. Memory Consolidation Theory — 2026-12-31
- **Findings**: research/memory-consolidation-theory.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: The forgetting function is a power law, not an exponential (Wixted & Ebbesen 1991; Murre & Dros 2015; FSRS R = (1+F·t/S)^−w₂₀) — an exponential is memoryless and cannot express Jost's second law; `MemoryEntry.forget()` uses the rejected family. Stability gain must depend on retrievability at review and on difficulty (DSR), but `rehearse()` adds +0.15 and multiplies the half-life ×1.5 regardless of timing, so peak strength plateaus at s* = 0.15/(1−2^−c) = 0.30 at interval = 1 HL; the interval is lengthened by significance, conflating estimated importance with stability (importance should set the retention target r*, not the decay). `promote()` is a move (×24/×720, semantic HL = 30 days) with no gist trace — trace-transformation accounts keep detail and abstraction in parallel. No interference/RIF, no reconsolidation, no replay (priority is earned during encoding: Nat Commun 2023 replay rate ∝ laps, ↓ with familiarity). Optimal timing is a threshold policy on recall probability (Tabibian 2019); `RehearsalScheduler` is not wired into the agent loop and its 24 h cap binds at rehearsal 8. Audit also surfaced a defect: `forget()` re-applies decay from a fixed `last_rehearsed` on every `consolidate()` call, so decay scales with tick count — WM lifetime 176 s vs 4.3 h measured. 28 sources; proposes read-only `RetentionModel` + `examples/retention_probe.py`; registers DEP-014 and DEP-015.

## Active Research Directions

8. **Liveness Monitors for Adaptive Components**
   - Every adaptive component (calibrator, damping, delegation gate, rehearsal
     scheduler) can degrade responsiveness in the name of a safety statistic.
     What is the monitor for "still acting" as opposed to "still safe"?
     Simplex / runtime assurance separates the two; the safety literature is
     thin on liveness for cognitive loops.
   - Literature: runtime assurance, Simplex, strong/weak fairness, deadlock
     detection in reactive systems, guardian/pattern-based liveness monitors.

## Completed Research (continued)

### 6. Safety-Constrained Autonomy — 2026-12-31
- **Findings**: research/safety-constrained-autonomy.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: Three properties are conflated by "safety". The equilibrium engine
  is a saturating integrator (`p ← clip(p + (1−d)·s·c)`, no restoring term):
  measured RMS deviation grows as t^0.47 at small amplitude (random walk, 0.5)
  and saturates at 0.59–0.71 vs the uniform-on-clip 1/√3 = 0.577 — so
  boundedness is the clamp's property and no Lyapunov function exists for the
  open loop. Separation between two engines under identical input is preserved
  exactly (max gap = start gap, 1e-16) and decays only after a clip binds —
  no contraction certificate. The closed-loop restoring term
  (`_emit_stress_feedback`) is a deadband relay (stress > 0.3 only, one
  axis, capped at stress·0.10 → 10% of a single caller's authority), making the
  loop switched; under ±0.6 feedback the deadband is open 96% of ticks and
  boundary occupancy is 8–12%. Measured defect (DEP-018): adaptive damping
  latches at 0.95 after one coherent oscillation episode (33 events, 7/8 axes)
  and never recovers in 500 quiet ticks — root cause: effective damping is
  written into `TensionAxis.damping`, destroying the decay anchor; the latch is
  serialized. No CLIPPED event exists in the tension log though 54% of noisy
  ticks have an axis on the wall. Proposes read-only `EnvelopeAudit` +
  `TensionSafetyFilter` (band p_max < 1); certificate objects are the filter
  and the cooldown budget, not the controller. `examples/safety_envelope_probe.py`.

### 7. Interference, Retrieval-Induced Forgetting, and Reconsolidation — 2027-01-01
- **Findings**: research/interference-reconsolidation.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: Decay, interference, or inference? In Mneme, decay. Measured on a
  retrieval-practice paradigm built from the framework's own API
  (`examples/interference_probe.py`): after six retrievals Rp+ gains +0.056126
  while Rp− and Nrp are **bit-identical** to their pre-practice values; the RIF
  signature mean(Rp−) − mean(Nrp) is +0.000000000000 at 0 h, 1 h and 24 h (at
  7 d the episodic tier is pruned, 0 of 12 alive, so the framework cannot even
  represent the week-delay test). Blocking exists only as a rank swap: practising
  the weakest of 12 tied candidates moves it rank 11 → 0 while the rival falls
  1 → 2 with strength 0.943874 → 0.943874, the whole interference budget being
  the +5.95% headroom to the 1.0 ceiling. Retrieval practice is a no-op on fresh
  entries (strength 1.0, access +0.03 clipped). The literature's missing object
  is Bjork & Bjork's Assumption 5 — a conservation law on the cue set ("any gain
  in retrieval strength … is offset by a corresponding loss … summed across other
  items") — and Mneme has neither of the two mechanisms (inhibition in the trace,
  blocking by a shared resource). `specific_general < 0` today multiplies Jaccard
  ×1.5 (a ranking bias, never a durability bias): the half Specific is missing is
  RIF. Reconsolidation does have a synapse-free signature — content blending /
  intrusions after a reminder, time- and context-gated (Hupbach 2007/2008) — and
  Mneme scores 0 (a store after a reminder creates a new entry, 12 → 13).
  Two defects: DEP-022 (no interference term) and DEP-023 (`recall()` takes no
  clock, so `access()` stamps wall time into `last_decayed`; on DEP-015's
  injected clock the accessed entry stops decaying — 0.973874 vs 0.925875, a
  spurious +0.048 "retrieval protection", exactly the signature reconsolidation
  predicts, which makes a λ experiment on the wall clock uninterpretable).
  25 sources; proposes read-only `competition_report` (cue size, HHI, top1
  margin) before any λ, and a default-off λ gated on score share.

## How To Use
The cron job reads this file, picks the next un-researched topic, does deep
research (literature review, mathematical analysis, practical implications),
and writes findings to research/<slug>.md. It then moves the entry to
"Completed Research" and commits.