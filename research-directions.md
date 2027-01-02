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

13. ~~Two retention regimes in the calibrator~~ — researched 2027-01-01, see
    Completed Research entry 13 below (DEP-060, DEP-061).

14. ~~Who owns a cached certification once it is stale?~~ — researched 2027-01-02,
    see Completed Research entry 14 below (DEP-069, DEP-070, DEP-071). The
    gate this direction set — "only if a monitor is built first" — is met by
    the probe's mixture e-process.

15. ~~Does the reflex path have a deadline?~~ — researched 2027-01-02, see
    Completed Research entry 15 below (DEP-072..DEP-076). Paired with
    architecture-gaps §8 (reflex @ 1 kHz on a dedicated thread): the loop's
    period is work + sleep, nothing counts the slip, the interpolated stream is
    1 of 400 executed, there is no rate bound, and the watchdog has no caller.

16. ~~Who owns the frames the policy saw?~~ — researched 2027-01-02, see
    Completed Research entry 16 below (DEP-077, DEP-078, DEP-079). Paired with
    architecture-gaps §9: the policy keeps no history, the only observation
    retention is the discrepancy buffer (depth 10, aliasing the live frame), an
    "inference context" is one attribute and N model loads serialized on the
    event loop, and a 200 Hz world state has no object and no reachable rate
    (the loop's ceiling is its tick period).

17. ~~Who carries the command plane?~~ — researched 2027-01-02, see
    Completed Research entry 17 below (DEP-081..DEP-085). Paired with
    architecture-gaps §7 (the last unpaired gap): no rclpy/DDS import
    anywhere, `MessageBus` has 0 production importers, the command plane
    crosses by reading `soma._last_command` (private, and `None` whenever a
    body bridge is attached), no command type carries a stamp, `model_dump()`
    is one-way, `Coordinator.boot()` leaves sub-agents IDLE so the fleet loop
    ticks nobody, and the coordinator's 200 Hz loop drives 100 Hz agents at
    143 Hz.

No open directions remain. architecture-gaps §7 was the last section without a
paired research direction; §8 and §9 were paired with 15 and 16, and the
remaining open item in the file is §3's Isaac Lab backend (an implementation
gap, not a research one).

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

### 8. Liveness Monitors for Adaptive Components — 2027-01-01
- **Findings**: research/liveness-monitors-adaptive-components.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: Liveness has no finite bad prefix (Bauer–Leucker–Schallhart), so
  "still acting" cannot be monitored as written; the only monitorable form is
  **bounded** liveness — *authority returns within D ticks of the last trigger* —
  which is what every runtime-assurance mechanism actually is (minimum
  intervention period, recovery-time certificate, reverse switch). The monitor
  must not read the component's own statistic: measured (cell A) after a 200-tick
  coherent oscillation burst the damping controller has spent **47% of the worst
  axis's gain** (base d=0.30 → effective 0.63, authority 0.5286) while its own
  trigger — windowed oscillation severity, fires only above 1.0 — reads **0.7051
  on all eight axes**, because the boost is what lowered the severity; restoring
  on "the cause cleared" chatters, the controller's own latch instead holds 22
  ticks from the last trigger and authority returns in 9 quiet ticks. Attention
  threshold (B): **one** GC observation is the whole evidence (0.85 → 0.79/0.89/
  0.98, reachable band [0.79, 0.98]); `tick()` — the only release path — has **0
  call sites**, and if wired silence drives 0.89 → 0.7977 in 50 ticks, i.e. it
  reads absence of evidence as ineffectiveness (DEP-032). Delegation (C): weak
  `epistemic_vigilance` (3.4/100, critical) drops the risk threshold 2 → 1 so
  **LOW-risk actions are delegated**, clearing only as the 200-trial window rolls
  (**68 trials**); and `_adapt_threshold`'s sign is inverted — 3 *successful*
  outcomes walk ECE 0.15 → 0.147 and flip MODERATE/EXECUTE → OVERCONFIDENT/
  **DELEGATE** (to the 0.05 floor in 57 outcomes) — DEP-030, the highest-value
  item here. Rehearsal (D): **13 of 25** grid points sit on the 24 h ceiling (it
  binds at rehearsal count 7/8/10), effective half-life at rc=20 is 138.6× the
  ceiling. Cooldown (E): a 1-per-tick source pins the multiplier at **0.01 from
  hit 7** (43 of 50 hits at the floor, mean authority 0.0483) because suppressed
  hits re-stamp the window; the only exit is 6 ticks of silence (DEP-031).
  Inventory (F): over `dir()` of all five components — no name matching
  authority/liveness/pinned/deadline/since/age/overhang/throttle/recover, and
  `reset_threshold()` has 0 call sites, `reset()` only from engine reset: four of
  five have a fallback that no liveness decision ever invokes, and all five are
  off by default. Proposes read-only `AuthorityLedger` + `LivenessMonitor`
  (one deadline per component, LIVE/SPENT/OVERDUE, exogenous clock, no shared
  state; DEP-029) and leaves the monitor additive because the two defects matter
  more than the monitor. 40 sources; registers DEP-029..032.

### 9. Resume Fidelity — 2027-01-01
- **Findings**: research/resume-fidelity.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: `to_dict()` promises "the agent can be reconstructed with identical
  state"; measured, the counters round-trip and the state they count does not. A
  9-chunk / 87-token context window (utilization 0.169922) serializes
  `chunks_active: 9` and restores with **0 chunks, 0 tokens, utilization 0.0**;
  5 of 26 `attention.stats` keys differ (chunks_active, tokens_used, utilization,
  entropy_estimate, enforcement.auto_gc_triggered) and the payload never carries
  tokens or content. The surprisal model is reset — `_token_frequencies` 42 keys /
  1230 tokens → 0 / 0, entropy 3.782608 → 0.0, and an identical probe string
  scores **3.793484 → 3.0** (the `_total_tokens_seen == 0` constant), so the term
  stops discriminating. Behaviour: live vs resumed twins fed the same chunk per
  tick diverge at **tick 9, the first tick after the checkpoint**; by tick 20 live
  ran 5 GC cycles with 9 pruned (utilization 0.164) and resumed ran 4 with **0
  pruned** (utilization 0.721). The reasoning ledger (sessions 1, total_nodes 94,
  branches 93, evidence 93, avg_confidence 0.8515, depth 5.0) is zeroed although
  `RecursiveReasoningEngine.to_dict()` carries it and has **0 production
  callers** — the pillar writes only `tension_profile`. `restore()` leaves
  `_initialized` False, so the natural `restore() → start() → tick()` re-runs
  `_on_initialize` and wipes what restore recovered: `gc_cycles 2 → 0`,
  attention ECE 0.42 → 0.0, calibrator predictions 25 → 0. Lifecycle is not
  serialized (idle → created). 11 of 77 flat stat keys differ. The delegation gate
  round-trips its thresholds and records but not its calibrator (OVERCONFIDENT →
  UNCALIBRATED), since `DelegationGate.from_dict(data)` is called with no
  `calibrator=`. Mneme is the contrast: the only pillar whose `serialize()` is a
  `to_dict()` delegation and whose round-trip tests compare contents. Proposes
  durable / derived / referenced classes + a read-only `ResumeReport`
  (`written`, `dropped`, `unbound`, `context_lost`); registers DEP-033..037.
  24 sources.

### 10. Temporal Credit Assignment Across Ticks — 2027-01-01
- **Findings**: research/credit-assignment-across-ticks.md
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: `_process_execution_outcomes()` reads `praxis.last_report` every
  tick and never consumes it: one 5-action success is re-credited on every tick
  until the next execution replaces the report. Measured — 3 `adjust_default`
  writes, 2 calibrator records and 1 task-type observation per idle tick, a **21×
  credit multiplier at 20 idle ticks**, and one success driving `verify_execute`'s
  set point 0 → **+1.0 (the clip) in 55 idle ticks** (`autonomy_safety` +0.18,
  `explore_exploit` +0.15 in 20). The two channels from one outcome arrive on
  different ticks: the axis position moves 1 tick after the execution (Feedback is
  drained at step 1 of the next tick), the set point moves in the execution tick
  (step 5), and the snapshot returned by `tick()` is taken at step 2 — so it shows
  the pre-outcome set point (`−0.400` vs engine `−0.391`). The calibrator's
  "prediction" is the outcome reflected back:
  `record(success_rate, True)` + `calibrate(success_rate, success_rate >= 0.8)`,
  so an all-failing batch writes `(0.0, True)` **and** `(0.0, False)` to the same
  calibrator in the same tick (bin 0.0: count 2, accuracy 0.5; ECE 0.47, bias
  +0.29). `ExecutionReport` has no predicted-confidence field; the honest channel
  (`CognitionPillar`'s `evaluate_result`) has **0 production emitters**; and the
  calibration channel is gated on `total_predictions > 0`, so a cold agent's
  calibrator receives **0 predictions forever** while its defaults drift. The
  adaptive controllers are clocked by feedback events: damping boosted to 0.95
  stays at 0.95 through 50 silent ticks and needs 22 stable feedback events to
  return to base; a 0.01 cooldown multiplier stays at 0.01 through silence and
  resets only after 6 feedback events on another axis (correcting DEP-031's
  "6 silent ticks" to "6 events elsewhere"). The task-type profile turns one
  outcome into 41 observations, converges at obs 3 (ratio 0.01139) and flips
  back out of convergence at idle tick 13 (0.056949) as the drift outgrows the
  0.05 test. Proposes a `report_id` consume-once marker, a plan-time
  `predicted_confidence` on the report (wiring `evaluate_result`), and the agent
  tick as the controllers' clock; registers DEP-041..043. 21 sources.

### 11. Cross-Pillar Arbitration on a Shared Axis — 2027-01-01
- **Findings**: research/cross-pillar-arbitration.md
- **Probe**: examples/arbitration_probe.py (7 cells, read-only) · 32 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: There is no arbitration on a shared axis. `apply_feedback_batch()`
  computes a step per offer and keeps **the last one in batch order**; earlier
  offers are silently overwritten, yet each still produces a `FEEDBACK_APPLIED`
  event, spends the cooldown and inflates a counter. Measured: [cognition −0.10
  (0.70), mneme +0.30 (0.70)] on `consolidate_prune` moves −0.10 → **+0.0155**
  (the mneme step only); the same two through `apply_feedback()` give **−0.023**
  (sum) — batch ≠ loop on the same public API. Priority is batch position, not
  confidence: a 0.05-confidence push arriving last beats a 0.95 (batch −0.10275
  vs 0.16125 reversed); 3 colliding offers give **3 distinct end positions**
  over the 6 permutations; splitting the batch across ticks gives a 4th. Batch
  order is the literal `[cognition, praxis, mneme]` of `_pillar_map` (Mneme
  always outranks Cognition on `consolidate_prune`; passing `mneme=` first does
  not change it). Reachable from shipped code: 10 literal `Feedback(
  tension_axis_id=...)` sites, **1 cross-pillar** (`cognition/pillar.py:929` →
  `consolidate_prune`), 3 axes written from >1 site; reproduced end-to-end via
  `collect_garbage` + `consolidate_now` in one tick. Audit: the log holds
  **2 `FEEDBACK_APPLIED`** events for one movement, chain broken
  (cognition `position_before 0.054`, mneme `−0.1`), signed deltas sum 0.14 vs
  actual 0.1155, `before + Σdelta ≠ after` even for a single feedback (delta is
  the pre-damping signal×confidence); `position_before` is reconstructed as
  `pos_after − eff·(1−d)` and is wrong under a clip (0.67 / 0.615 logged when
  the axis was at 1.0); a `CLIPPED` event is emitted for a step the overwrite
  then discards; `TensionEventType` has **no** `SUPERSEDED` member (8 types).
  A dropped feedback still spends cooldown (3 cognition offers → 1 step, 3
  cooldown hits, hit_count 3, multiplier 0.25, next push 0.125) and the agent
  counts 2 feedbacks where the engine counts 1. The shipped
  `detect_cross_pillar_conflicts()` reports the collision as a conflict of
  intensity 0.14 (min(Σ|totals|/2)) and keeps reporting it after 20 idle ticks
  on another axis (pools the whole log); same-sign collisions correctly return
  `[]`. Proposes a read-only `ArbitrationRecord` (per tick, axis: offered,
  rule, per-offer disposition ∈ applied/superseded/clipped/filtered/
  cooldown_damped), an explicit `rule=` argument defaulting to **sum**, and a
  tick-windowed disagreement detector. Registers DEP-048..051.

### 12. Cache Coherence Between the Calibration Caches and the Live Calibrator — 2027-01-01
- **Findings**: research/cache-coherence-calibration.md
- **Probe**: examples/cache_coherence_probe.py (9 cells, read-only, ~4.5 s) · 43 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Summary**: There is no coherence problem because there is no connection. Three
  cache classes (`core.CalibrationCache`, `praxis.CalibrationCache`,
  `core.UnifiedCalibrationCache`) share one digest (`sha256("topology:task:vla")`)
  and compute three incompatible answers to "certified" — explicit flag (core),
  nothing at all (praxis: 0 `certified_only` sites, stores uncertified packages),
  inferred from a flat `sim_metrics["success_rate"] >= 0.99` (unified). The
  unified cache is instantiated **0 times outside tests**; the praxis cache is
  the only wired store (2 put sites: CLI + pipeline; 1 get site: CLI), and no
  agent/pillar/equilibrium module reads any cache. Feeding the calibrator 400
  outcomes (measured accuracy 0.70, ECE 0.25) moves **0 bytes** of the cache:
  the manifest still says `success_rate 0.994, certified true` — a gap of
  **0.294**, permanently (praxis has no TTL, no age field, no stats, no
  invalidator). The pipeline writes the cache **regardless of certification**
  (threshold 2.0 → uncertified artifact cached and returned), and a second `put`
  on the same key overwrites `0.994` with an uncertified `0.62` in the same
  directory — no version, no history, no event (DEP-058). `unified` has a shadow
  `CertifiedPolicyPackage` class: a praxis package passes the wrong isinstance
  branch and `get()` raises `AttributeError: 'CertifiedPolicyPackage' object has
  no attribute 'is_expired'`; and the unified inference reads
  `sim_metrics["success_rate"]` which the pipeline never writes (its keys are
  `lighting` and `validation`), so a pipeline-certified artifact is classified
  uncertified and `certified_only=True` misses it (DEP-057). The TTL that exists
  is clocked on `time.monotonic` **and persisted**: a same-boot entry expires
  correctly, but an entry stamped on a longer-lived boot loads with a future
  `cached_at` (age **−50 000 s**) and never expires; core on-read expiry counts
  a miss, not an eviction (DEP-059). Restart asymmetries: the cache survives on
  disk (1 key) while the calibrator resets to 0 predictions / ECE 0.0 unless its
  `to_dict()` snapshot is carried (CognitionPillar does, the delegation gate does
  not — DEP-034); so the stale claim survives and the evidence that it is stale
  dies. Also: the calibrator has two retention regimes (all-time bins vs a
  200-prediction window), and the mock validator certifies a 0.0 success rate
  when `threshold == 0.0` (`>=` with no floor). Proposes a read-only
  `CoherenceReport` (age_s, measured_at in epoch seconds, evidence count,
  revision), rules R1–R8, and DEP-056..059; roadmap P0–P4, no control writes
  before P3. 8 sources.

### 13. The Retention Law of the Confidence Calibrator — 2027-01-01
- **Findings**: research/retention-regimes-calibrator.md
- **Probe**: examples/calibrator_retention_probe.py (7 cells A–G, read-only, ~2.3 s) · 35 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Registers**: DEP-060, DEP-061
- **Summary**: The direction assumed two retention regimes; there is one, plus a
  dead store. `_predictions` (deque, maxlen 200) is written by `record`, serialized
  by `to_dict`, restored by `from_dict` and **read by no metric** (AST attribute
  count: `compute_ece`/`compute_mce`/`compute_bias`/`calibrate_confidence`/
  `reliability_diagram` read `_bins` only); "window_size: sliding window" is a
  docstring promise no code honours. The all-time ECE's detection delay is
  **linear in lifetime**: outcomes until `compute_ece() > 0.15` after a regime
  change = 7 / 26 / 126 / **626** at N = 50 / 200 / 1000 / 5000 → `k ≥ N/8`
  (closed form: bin 9 ECE is `|acc − 0.95|`, `acc = 0.9N/(N+k)` crosses 0.80 at
  `N/8`). `is_overconfident` (`bias > 0.05`) flips on the **first** failure at any
  lifetime (midpoint bias of a perfect conf-0.9 predictor is already 0.05), so the
  gate's direction bit is noise-triggered while its magnitude is N/8 — and
  `cognition/pillar` and `mneme` read the flag directly. Swapping the estimator
  changes the gate: at N=1000 a 200-window calibrator (same midpoint convention)
  flips a MODERATE action EXECUTE → DELEGATE in **23** outcomes vs **126**
  (5.5×), and its delay is flat with lifetime (23–36 for window / decayed τ=200)
  where the all-time delay grows 24× from N=200 to N=5000; a Bernoulli CUSUM
  alarms in **2** outcomes. Recovery is asymmetric: window 200 outcomes, decayed
  τ=200 1178, all-time never within 2000 (ECE 0.155882 after 2000 good outcomes
  at N=1000, 0.1167 at the 4000 horizon); restart keeps bins+window+mode
  (ECE 0.257692 both sides, payload 3,568 B). The estimator's own floor is the
  gate's boundary: `CalibrationBin.avg_confidence` is the **bin midpoint**, so a
  perfectly calibrated conf-0.9 predictor reports **ECE 0.05** = the
  WELL_CALIBRATED boundary (passes only by float luck: `0.04999999999999993` vs
  `0.050000000000000044` in the window path), one failure leaves WELL_CALIBRATED,
  the floor is half a bin width (0 at midpoints 0.55…0.95, 0.05 at 0.60…0.90), and
  ECE is sign-blind inside a bin. The UNCALIBRATED guard counts lifetime
  predictions, so a 500-prediction calibrator with an empty window passes it and
  a windowed estimator would report ECE 0.0 → WELL_CALIBRATED on no evidence.
  Proposes retention rules R1–R8 (worth-gating statistics carry `n_eff`; decay in
  outcomes and time; all-time histogram for the reliability map only; alarm is a
  test, not a mean; hysteresis on recovery) and roadmap P1 (read the window +
  guard on `n_eff`), P2 (mean-confidence estimator, thresholds re-derived),
  P3 (CUSUM/e-process alarm), P4 (shared retention-policy object with Mneme,
  DEP-014). 15 sources.

### 14. Who Owns a Cached Certification Once It Is Stale? — 2027-01-02
- **Findings**: research/stale-certification-ownership.md
- **Probe**: examples/stale_cert_probe.py (4 cells A–D, read-only, ~6 s) · 30 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Registers**: DEP-069, DEP-070, DEP-071
- **Summary**: The answer is an ownership split, not a choice among the three
  options: the **issuer** (`CalibrationPipeline` / `calibrate`, the only writer —
  2 put sites, both outside the loop, 1.38 s per refresh, 0 loop modules import the
  cache) owns the claim and its expiry; the **verifier** owns the refusal, and
  pinning needs no write authority because it is a predicate computed at the read
  path (`age_s > max_age or E_t >= 1/alpha`); **refresh** is the issuer's alone —
  a reader that re-ran calibration would re-issue the certification it is checking.
  Today **none of the three exists**: the claim (`manifest`) carries a point
  estimate and a boolean with no `episodes`/`successes`/`threshold` (those live in
  the unread `sim_metrics.validation`), no field can hold an owner/pin/expiry
  (`owner_field_matches []`), `get()` has no `now`/`max_age`, `cache lookup` has no
  `--max-age`/`--json` and prints evidence but not age (though `meta.created_at`
  exists), and its only refusal is "uncertified" — a statement about the past. The
  direction's gate ("only if a monitor is built first") is met by a mixture
  e-process over the claim's own outcome stream: `H0: p >= p0` vs alternatives
  (0.40..0.97), threshold `1/α = 20`, Ville bound. Measured: null ever-alarm
  **0.025** (p0=0.994) and **0.028** (p0=0.99) at α=0.05 over 1000×2000 streams,
  against **0.415** for a one-sided z-test at 0.05 re-run every outcome (the trap
  Farran 2026 names) and a 200-outcome window comparator that cannot alarm before
  its window and misses 0.97 drift 37% of the time. Median detection delay at
  0.97/0.95/0.90/0.85/0.70 = **129/68/15/10/4** outcomes for the point claim
  (p0=0.994) and **274/72/24/11/5** for the certifier contract (p0=0.99) — the
  point test alarms on an agent the framework would still certify, so the monitor
  must test the threshold, not the point estimate. On the direction-12 stream (400
  outcomes at 0.70) the snapshot still says 0.994 certified, revision 1, 0 bytes
  changed, gap 0.294, `log10 e = 160.5` — nothing in the framework joins the two
  (`modules_importing_both_count 0`). Proposes read-only `CertificationMonitor` +
  `StaleCertificationReport`, rules R1–R8 (claim-threshold-only test, read-path
  pin, issuer-only refresh with a cost rule, age as backstop, undecidable is an
  output), roadmap P0–P3; cross-domain from PKI (issuer revokes, verifier checks,
  short-lived certs), TUF (`EXPIRES`, "clients MUST NOT trust an expired file"),
  FDA PCCP / EU AI Act (provider vs deployer change control), MLflow registry
  (`last_review_date`). 22 sources.

---

### 15. Does the Reflex Path Have a Deadline? — 2027-01-02
- **Findings**: research/reflex-deadline.md
- **Probe**: examples/reflex_deadline_probe.py (5 cells A–E, read-only, ~2.3 s) · 55 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Registers**: DEP-072, DEP-073, DEP-074, DEP-075, DEP-076, DEP-080
- **Resolved so far**: DEP-072 (iteration-074 — read-only `ReflexDeadlineMonitor`
  in `isonome/core/reflex_deadline.py`; budget from `max_latency_ms`, `overrun`
  on `work_s > budget_s`; `Agent.tick` begin/end, `Agent.run` unchanged);
  DEP-073 (iteration-075 — `ChunkCursor` in `isonome/core/chunk_cursor.py`,
  one command per tick, a stream interpolated once per chunk; `ActionInterpolator`
  emits `n·ratio` samples holding the last waypoint; `Agent._async_act` plays
  `cursor.next()`, 500 executed over 500 ticks ending at 4.0);
  DEP-074 (iteration-076 — `JointLimits.max_velocity` (units/s per joint) bounds
  the per-tick delta to `max_velocity · dt` with `was_clamped True` and
  `clamp_reason "rate"`; the default (`None`) is the old stateless box exactly;
  a dof mismatch raises `DofMismatchError` instead of returning unclamped);
  DEP-075 (iteration-077 — `ReflexWatchdog` moved to `isonome.core.safety` and
  armed by `Agent.tick` around `reflex.process` with the budget from
  `ReflexConfig.max_latency_ms` and the dof from the URDF mapper; the measured
  quantity is a latency, a healthy check is quiet, the first miss fires once and
  latches a valid zero `MotorCommand`; the deprecated module is a shim);
  DEP-076 (iteration-078 — one `EmergencyStop` class in `isonome.core.safety`
  (reflex re-exports it), `Agent.run` exits on `SAFE_STOP` and delivers one
  zero command through a latch, the mode survives `shutdown()`, a reflex kill
  is caught instead of escaping; the class count drops 247 → 246);
  DEP-080 (iteration-079 — `DeliveryPolicy` in `isonome.core.safety`: one
  observation is one armed `record_tick`/`check` pair (one chunk load), the
  first is a warm-up that cannot deliver (a cold first tick measures 35.8 ms
  against the 10 ms budget, 1.01 ms steady state), the second **consecutive**
  over-budget observation delivers one zero command and sets `SAFE_STOP`, and
  `Agent.clear_stop()` re-arms; class count 246 → 247).
  **No open defect remains for this direction.**
- **Summary**: `Agent.run` is `await tick(); await sleep(tick_period)` — the period
  is `work + 0.01 s`, so a 25 ms policy call turns the 100 Hz reflex loop into
  **23.5–25.1 Hz** (work 26.4–33.7 ms, period 37.4–47.6 ms, slip ~30 ms) and no
  counter named deadline/overrun/miss/slip/latency exists on the agent or the
  reflex layer. `ReflexLayer.process` interpolates a 5-waypoint chunk into
  **400** commands (not 500: `alpha ∈ [0,1)` never emits the last waypoint; last
  emitted 3.99, never 4.0) at 4.2–5.5 ms, and a 16-waypoint chunk at the default
  1 Hz policy costs **14.6–15.4 ms** against a declared 10 ms budget — but
  `Agent._async_act` executes `safe_commands[0]` only: **1 of 400 commands
  (0.25 %)** per tick, always the chunk's first waypoint, no cursor. The
  `SafetyEnforcer` is a stateless position clamp: consecutive `-1 → +1` commands
  pass at delta 2.0 with `was_clamped false`, no velocity token exists in the
  package, no config field bounds it, and a dof mismatch (4-dof command, 2-wide
  limits) is **skipped silently** at 5.0 with `was_clamped false`.
  `ReflexConfig.max_latency_ms = 10.0` is read only by `ReflexWatchdog`'s own
  constructor default; the watchdog has **0 callers**, lives in the deprecated
  `isonome.safety` package, its `check()` measures the interval since
  `record_tick()` (a period, not a latency) and its `emergency_stop()` raises
  `ValidationError` (`MotorCommand` has no `emergency_stop` field).
  `reflex.EmergencyStop` is a different class from `safety.EmergencyStop`:
  `reflex.kill()` raises an exception `Agent.run` does not catch, while
  `SafetyGovernor.emergency_stop()` leaves the loop spinning (11 tick calls in
  0.12 s), sends **no zero command**, and `shutdown()` resets the mode to `idle`
  (SAFE_STOP lost). Proposes P0 read-only `ReflexDeadlineReport`, P1 a
  `ChunkCursor` (500 commands over 500 control ticks ending at 4.0), P2 a
  stateful rate limit + fail-closed dof check, P3 one `EmergencyStop` + armed
  watchdog, P4 a separate reflex cadence only after P0–P3; rules R1–R8. 16
  sources (Liu & Layland 1973; Cervin et al. 2004 jitter margin; Schwarzmann &
  Käser 2025; ACT/Diffusion Policy/RTC 2506.07339/RRTC 2612.44153; ROS 2
  executors 2408.08440; ISO 13849-1 / 13850 / 10218-1 / TS 15066).

### 16. Who Owns the Frames the Policy Saw? — 2027-01-02
- **Findings**: research/vla-inference-contexts.md
- **Probe**: examples/vla_context_probe.py (3 cells A–C, read-only, ~3.9 s) · 21 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Registers**: DEP-077, DEP-078, DEP-079
- **Summary**: architecture-gaps §9 claims N inference contexts (one per agent),
  observation ring buffers (size 10) and a shared world state (lock-free dict @
  200 Hz). Measured: `JEPALayer` keeps **no history** (`jepa_history_attrs []`,
  14 ticks → 14 fresh `RawSensorState`s); the only observation retention is
  `CortexLayer.buffer`, a `DiscrepancyBuffer(max_size=10)` that is a list with
  `pop(0)` and stores `raw_state` **by reference** — a reused driver frame turns
  its ten entries into ten aliases of the newest frame
  (`retained_distinct_frame_sums 1`, sums `[2688.0 × 10]`, `live_frame_sum
  2688.0`), and `Discrepancy.raw_state` is write-only (`advise()` never reads
  it). One `_policy` slot per agent, no context/pool/queue attribute (source
  hits for `inference_context`/`contexts`: 0), 2 agents → **2 `load_vla`
  calls** and no sharing; `deliberate()` calls the policy synchronously on the
  event loop (25 ms policy → `one_tick_ms 30.0`, `heartbeat_max_gap_ms 30.1`;
  two agents on one loop `55.2 ms`, serialized). No world object:
  `world_state`/`shared_world`/`ring_buffer`/`observation_buffer` 0 hits, one
  `RawSensorState` per tick read by three consumers by identity
  (`{build_prompt 1, deliberate 1, buffer_add 1}`), publish ceiling
  `1 / tick_period` = **100 Hz** (measured `loop_effective_hz 85.2`), so 200 Hz
  is not reachable from `Agent.run`. Rules R1–R8 (history is declared, a stored
  tensor is owned or explicitly borrowed, N contexts = N slots over shared
  weights, a publish rate is bounded by its loop); phases P0 report, P1
  ownership decision on `Discrepancy.raw_state`, P2 policy registry (2 agents →
  1 load), P3 off-loop inference (heartbeat gap < one tick), P4 world state
  only with a named consumer. 16 sources (π0 2410.24164; OpenVLA 2406.09246;
  SmolVLA 2506.01844; TinyVLA 2409.12514; OpenVLA-OFT 2502.19645; ACT
  2304.13705; Diffusion Policy 2303.04137; vLLM/PagedAttention 2309.06180;
  Disruptor; Lamport 1977; ROS 2 intra-process design; V4L2 mmap streaming;
  asyncio "blocking the event loop"; CPython `id()` reuse; directions 15, 14).

### 17. Who Carries the Command Plane? — 2027-01-02
- **Findings**: research/transport-boundary.md
- **Probe**: examples/transport_probe.py (4 cells A–D, read-only, ~2.5 s) · 35 tests
- **Publishability**: ★★☆ | **Contribution**: ◆◆◇ | **Quality**: 4/5
- **Registers**: DEP-081, DEP-082, DEP-083, DEP-084, DEP-085
- **Summary**: architecture-gaps §7 ("no ROS2 integration anywhere") is
  confirmed and then outflanked: the problem is not the missing bridge, it is
  the **message**. No `rclpy`/`DDS` import (0 hits), `ros2` appears only as a
  deploy-manifest enum string in `cli.py`, and `MessageBus` — the only
  transport object — has **0 production importers**, six layer channels, no
  QoS attribute, and drops at depth 100 without a counter (150 published → 100
  queued/delivered, 50 dropped, `bus_has_drop_counter false`; a dropped
  message also skips the subscriber because `publish` returns before
  `create_task`, and every delivered message spawns one un-awaited task).
  What crosses instead is a private tensor: `Coordinator._extract_command`
  reads `agent.soma._last_command`, the field `SomaLayer.act()` writes — and
  `Agent._async_act` only calls `soma.act()` on the **no-bridge** path. So
  with any body bridge attached every partial is zeros, the merged
  `FullAction` is zeros, and the coordinator writes that zero **last** to the
  shared bridge: 3 acts per tick (`a 0.5`, `b 0.5`, `coord 0.0`), 2 writers on
  one bridge, last write 0.0. `Coordinator.boot()` re-boots its sub-agents and
  `Agent.boot()` sets mode `idle`, while `_safe_agent_tick` promotes only
  modes **not** in `("runtime","idle")` — so IDLE is never ticked (0 sub-agent
  acts, 1 zero act per tick; `Coordinator.run()` measured 157 acts/s, all
  zeros, 0 sub-agent acts) and a latched `SAFE_STOP` is promoted back to
  `runtime` by one tick (`stop_latch_survives_coordinator_tick false`). The
  message has no stamp: none of `PartialAction`, `FullAction`,
  `CorrectedMotorCommand`, `SafeMotorCommand` carries a tick/clock/sequence/
  phase (only `FSMStateSnapshot.tick_count`, whose `snapshot()` has 0
  production callers), `model_dump()` is one-way —
  `PartialAction(**json.loads(json.dumps(dump)))` raises
  `ValidationError: dof_slice — Input should be an instance of slice` — and two
  identical ticks are byte-identical payloads (257/405/783 bytes at 7/14/32
  dof). Rate: coordinator default 200 Hz (5 ms) against 100 Hz agents; its
  0.34 ms tick cost is a 2,939 Hz ceiling, so compute is not the limit — the
  coordinator's loop drives the sub-agent at **143 Hz (1.43× declared)**, which
  shortens a tick-counted 1 Hz chunk from 1.0 s to 0.70 s; 5 messages/tick at
  100 Hz = 500 msg/s; a loopback pipe round trip is 0.9 µs (0.019 % of a 5 ms
  budget), so the crossing is cheap and the header/owner are what is missing.
  Proposes read-only `CommandPlaneReport` (P0), a `tick` stamp (P1), a decoder
  (P2), one writer + the mode fix (P3), a rate contract (P4), transport last
  (P5); rules R1–R7. 18 sources (OMG DDS 1.4; ROS 2 QoS docs; ROS 2 zero-copy
  / intra-process; Macenski 2023 composition; Kronauer 2021 50 % overhead;
  Zhang 2024 middlewares; Casini 2019 / Blaß 2021 response-time analysis;
  ros2_control controller manager `update_rate` 100 Hz + transient-local
  lifecycle; Choi 2026 discovery storm; ros2probe; Lamport 1977; Hoare 1978).

---

## How To Use
The cron job reads this file, picks the next un-researched topic, does deep
research (literature review, mathematical analysis, practical implications),
and writes findings to research/<slug>.md. It then moves the entry to
"Completed Research" and commits.