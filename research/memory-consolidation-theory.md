# Memory Consolidation Theory: Research Findings

**Date**: 2026-12-31  
**Research Topic**: Research Direction 5 — Memory Consolidation Theory  
**Status**: Completed  
**Rating**: Publishability: ★★☆ | Contribution: ◆◆◇  
**Quality**: 4/5

---

## Summary

Direction 5 asked how biological memory consolidation informs artificial memory,
which forgetting-curve model predicts optimal retention, and what the
consolidation/replay literature implies for a three-tier system like
`isonome/mneme/hierarchical.py`. The literature answers these questions far more
sharply than expected — and it exposes that the framework's `Mneme` is, in
several places, a **caricature of the classic theory rather than the classic
theory**, plus one bookkeeping defect that no amount of theory would have found.

Key findings:

1. **The forgetting curve is a power law, not an exponential.** Wixted & Ebbesen
   (1991) tested six candidate functions across three experiments (word recall,
   face recognition, pigeon delayed matching) and reanalysed Ebbinghaus's own
   savings data: the power function won every time; Murre & Dros's (2015)
   70-hour replication agrees; every modern large-scale scheduler (FSRS) uses a
   power-form retrievability curve. An exponential is *memoryless* — two traces
   at equal strength decay identically regardless of age — and therefore cannot
   represent Jost's second law (older traces of equal strength fall off less
   rapidly). A power law implies it. `MemoryEntry.forget()` computes
   `R = e^(−t·ln2/S)` — the one family the evidence rejects.
2. **Stability growth is timing-dependent; the framework's is not.**
   `MemoryEntry.rehearse()` adds `+0.15` absolute strength and multiplies the
   half-life by `1.5` regardless of *when* the rehearsal lands or how much had
   already decayed. In the DSR model behind FSRS, the same successful review
   raises stability **more** when retrievability at review is low — that
   interaction is the formal content of the spacing effect. A fixed
   `1.5^n` multiplier discards the timing term entirely: reviewing a just-stored
   entry and a nearly-forgotten one produce the same half-life increment.
3. **A second consequence of the same mechanism: rehearsed memory plateaus
   below full strength.** With `interval = c·HL` and a `+0.15` absolute boost,
   the post-rehearsal strength converges to `s* = 0.15/(1 − 2^−c)` — 0.512 at
   `c=0.5`, **0.300** at `c=1.0`, **0.232** at `c=1.5` (computed, verified by
   replaying the exact `forget`/`rehearse` arithmetic). A *perfectly scheduled*
   memory therefore reads ~0.3 on the strength scale forever, so `strength` is
   not a retrievability probability and the top of its range is unreachable
   after the first cycle.
4. **Importance is being used as stability.** `RehearsalScheduler` computes
   `interval = effective_hl · (0.5 + significance) · …`, so *higher*
   significance → **longer** interval. Significance in `MemoryEntry` is an
   *estimated importance* [0,1], not a measured stability; in the literature,
   salience gates *consolidation and replay priority*, while retention target
   (hence review frequency) should be a function of the **value of recall
   relative to review cost** (Anderson & Schooler rational analysis; Richards &
   Frankland adaptive forgetting; FSRS's desired-retention parameter). Treating
   "important" as "stable" inverts the review-frequency channel: the important,
   under-rehearsed trace is the one most at risk. (The scheduler's docstring also
   states `significance_factor = 1.0 / (0.5 + significance)`, which contradicts
   the code `0.5 + entry.significance` — the two formulas move the interval in
   opposite directions.)
5. **Consolidation is a move, not a transformation; "semantic" is episodic with
   a longer half-life.** `promote()` deletes the entry from its source tier and
   multiplies `base_half_life` (24× episodic, 720× semantic); content is
   unchanged. The semantic tier's half-life is therefore
   `3600 s × 720 = 30 days`, not "persistent". Modern accounts of systems
   consolidation (Moscovitch & Gilboa 2022, reviewing and rejecting the standard
   premises; Trace Transformation Theory) hold that what is built cortically is
   an *abstraction* (gist/schema) that coexists with — not replaces — the
   detail-rich hippocampal trace. A tier that is the same record with a bigger
   multiplier is not that. The `specific_general` axis names abstraction but no
   mechanism produces a gist record.
6. **There is no interference and no reconsolidation.** Forgetting is decay-only.
   The two dominant empirical accounts of why we forget are decay *and
   interference* (retrieval-induced forgetting is a standard, replicable
   demonstration that retrieving A suppresses competitors B); and retrieval
   destabilises a consolidated trace so it can be updated (Nader; Lee et al.
   2017). `recall()` marks the top-k as accessed (`+0.03` strength) and never
   changes any non-retrieved entry, so the "Specific" half of
   `specific_general` has no mechanism.
7. **Replay is a separate process, and the framework has none.** Consolidation in
   `consolidate()` is a significance gate (WM→episodic) plus a pattern gate
   (episodic→semantic); nothing is re-exposed, interleaved or prioritised by
   experience. Biologically, sleep replay rate scales with the *amount* of
   experience and **decreases with familiarity**, and the cumulative number of
   awake replay events predicts which memories get sleep-replay priority
   (Nature Communications 2023). Priority is therefore *earned during encoding*
   and is not a static significance tag. Targeted memory reactivation can also
   be used to *promote forgetting* (Carbone & Diekelmann 2024) — a mechanism
   the framework has no analogue for.
8. **Optimal review timing is a threshold policy on recall probability, and the
   framework's scheduler is not wired in.** Tabibian et al. (2019) prove that
   for two standard memory models the optimal review time under a review cost is
   given by the recall probability itself (review at a threshold), and beat
   heuristic schedules in a Duolingo natural experiment; FSRS implements
   exactly this with a user-set desired retention (90% default; interval = S at
   r=0.9, 4 days at r=0.95 for S=10 days). Separately: `RehearsalScheduler` is
   **never invoked by the agent loop** — `rehearse_due_candidates()` /
   `get_rehearsal_candidates()` have no production callers, only tests — and its
   `MAX_INTERVAL = 86400 s` binds at rehearsal 8 for a working-tier entry
   (`3600 × 1.5⁸ = 25.6 h`), so past that point heavily- and lightly-rehearsed
   entries are indistinguishable ("due daily").
9. **A defect surfaced by the audit: decay is re-applied from a fixed reference
   on every consolidation call, so decay scales with the number of ticks, not
   with elapsed time.** `forget()` multiplies the *current* strength by
   `e^(−(t − last_rehearsed)·ln2/S)` and leaves `last_rehearsed` fixed; calling
   it again at the same clock re-applies the same elapsed interval.
   Measured: 6 `forget()` calls at one timestamp give 1.46e-11 instead of
   0.0156 (each call multiplies by 2⁻⁶ again, a 2³⁰ error in total); 6 hourly
   calls give 4.77e-7 instead of 0.0156. Because
   `MnemePillar._on_equilibrium_sync()` calls `consolidate()` **every tick**
   when an engine is bound, a working-tier entry with a 1-hour half-life is
   evicted after **176 s at a 1 s tick** (25 s at a 20 ms tick) instead of the
   correct 4.3 h. This is bookkeeping, not a modelling choice, and is
   independent of every research finding above.
10. **What the literature cannot yet give us.** There is no universal Ebbinghaus
    constant (Murre & Dros find the replicated curve is not smooth, with an
    upward jump at 24 h); isonome has no labelled retention outcome to validate
    *any* curve against; and the LLM-agent memory papers that cite Ebbinghaus
    (MemoryBank) offer no retention-model evaluation, so their citation is
    motivation, not evidence. Direction 5 therefore delivers a **model +
    read-only probe design**, not a controller change.

---

## Deep Analysis

### 1. Three questions, not one

The direction bundles three separable questions that the literature treats
separately and that have different confidence levels:

| Question | Evidence | Confidence |
|---|---|---|
| (a) Why two systems (fast store + slow abstraction)? | CLS theory (McClelland et al. 1995; Kumaran et al. 2016), interference argument | strong as theory, contested in detail |
| (b) What is the shape of forgetting? | Wixted & Ebbesen 1991; Murre & Dros 2015; FSRS fits on 2×10⁸ reviews | strong: power form, per-item parameters |
| (c) What selects memories for replay/consolidation? | Wilson & McNaughton 1994; Nature Commun 2023; TMR reviews | moderate: direction clear, mechanism incomplete |

Conflating them produces category errors — e.g. importing "consolidation" as if
it were a decay-law statement (the framework's `promote()` multiplies a
half-life; consolidation biology says little about half-lives) or importing
"importance" as if it were stability (see §3).

### 2. The form of forgetting: power law, and what it implies

Wixted & Ebbesen (1991) set out the candidates and their differential equations:

| Function | Equation | d y/d t |
|---|---|---|
| Linear | y = a − b t | −b |
| Exponential | y = a e^(−b t) | −b y |
| Hyperbolic | y = 1/(a + b t) | −b y² |
| Logarithmic | y = a − b log t | −b / t |
| **Power** | **y = a t^(−b)** | **−b (y / t)** |
| Exponential-power | y = a e^(−2b√t) | −b (y/√t) |

They ran three experiments — short-term word recall with distractor-filled
retention intervals, long-term face recognition, and pigeon delayed
matching-to-sample — plus a reanalysis of Ebbinghaus's 1885 savings data, and
in every case the power function was the best of the six. Two properties matter
for a controller:

- **Exponential is memoryless.** Age enters only through current strength, so
  two entries at identical strength but different ages are predicted to decay
  identically. That contradicts Jost's second law (older associations of equal
  strength lose strength more slowly), which every forgetting function with a
  decreasing hazard satisfies. The power law's `dy/dt = −b(y/t)` makes the
  decay rate depend on age explicitly.
- **Measured on the wrong scale, any form fits.** Wixted & Ebbesen themselves
  flag that proportion correct is only a monotone scale with respect to trace
  strength, so an exponential in one measure can be a power law in another.
  The practical implication for isonome: do not treat the curve's *form* as a
  fact about the agent; treat it as a fitting decision that needs a measurement
  (see §8 and DEP-014).

Murre & Dros (2015) replicated the original experiment (one subject, 70 hours,
retention intervals 20 min / 1 h / 9 h / 1 d / 2 d / 31 d). The 1885 curve
reproduces; a simple power function fits well (their Table 5); but the curve is
"not completely smooth" and shows an upward jump beginning at the 24-hour
point — a discontinuity that a single time-based law cannot express and that
plausibly reflects sleep. That is a concrete warning against assuming one
universal constant; the parameters belong per agent (and per item class).

FSRS-6 uses the power form explicitly:

```
R(t, S) = (1 + F · t / S)^(−w₂₀),   F = 0.9^(−1/w₂₀) − 1
I(r, S) = (S / F) · (r^(−1/w₂₀) − 1)
```

where `w₂₀` is a fitted decay exponent (default ≈ 0.1542 in FSRS-6), `S` is
stability (days to fall 100% → 90%), and `r` the desired retention. The shape
"drops faster at first, then flattens" arrived in FSRS-4.5 — i.e. the community
started from exponential and moved *to* the power family after fitting real
review logs (220 M reviews across ~10 000 users for the defaults). With S = 10
days the schedule at different targets is: 80% → 33 d, 85% → 19 d, 90% → 10 d,
95% → 4 d, 97% → 2 d. The workload cost of the last few percentage points is
brutal and non-linear — which is why the retention target is a *decision*, not
a constant.

### 3. Three quantities that the framework collapses into two

The DSR model keeps **difficulty** (D), **stability** (S) and **retrievability**
(R) separate. FSRS's own definition makes the separation visible:

- R is a probability of recall *now* — the thing a threshold policy acts on.
- S is a property of the trace: the time for R to fall from 1.0 to 0.9.
- D is how hard it is to raise S — a failing card gains less stability per
  review; the *same* success changes S by an amount that depends on D and on
  R at review time.

isonome's `MemoryEntry` has `strength` (a "strength [0,1]" that is used as a
decaying quantity), `significance` (an estimate of importance), and
`rehearsal_count` (which multiplies the half-life by 1.5ⁿ). There is no
difficulty, no per-entry decay exponent, and no retrievability target. Worse,
the failure modes are structurally forced:

- `rehearse(boost=0.15)` is an **absolute** addition to the decayed strength,
  not a reset to 1. With an interval of one half-life the peak strength obeys
  `s_{n+1} = 0.5 s_n + 0.15 → 0.30`. The system's own "strength" settles at
  0.3 for a well-managed memory (0.51 at half a half-life, 0.23 at 1.5×).
- The interval formula multiplies by `0.5 + significance`, so importance
  lengthens the gap. In value terms it should do the opposite: important
  content is worth *more frequent* review (a higher retention target) and/or a
  higher-stability encoding, but significance carries no information about
  stability. In the literature, salience operates on *consolidation* (whether
  the trace is stabilised at all, and how it is prioritised for replay) and on
  *what you are willing to pay* to keep it — not on the decay constant.

This gives a clean target for a refactor: **`significance` should select a
retention target r\*; `difficulty` (a measured property) should slow stability
growth; `stability` should be the state that schedule arithmetic uses; and
`strength`/R should be derived, not stored as an independent decaying scalar.**

### 4. Systems consolidation is contested: what actually survives

CLS theory (McClelland, McNaughton & O'Reilly 1995; updated by Kumaran,
Hassabis & McClelland 2016) starts from an interference argument: a network
that integrates new information by changing shared weights will overwrite old
information, so an agent needs (i) a fast, sparse, pattern-separating system
that encodes single episodes (hippocampus) and (ii) a slow, overlapping system
that extracts statistical structure by interleaving those episodes (neocortex).
The 2016 update adds that the fast system is not only a buffer: it supports
replay, bootstrapped inference, and one-shot use of individual experiences, and
that *what makes an experience worth storing* is a combination of surprise,
novelty, reward and uncertainty reduction — i.e. significance is computed at
encoding from several signals, not assigned a default of 0.5.

The classical corollary ("systems consolidation moves the memory to the cortex,
after which the hippocampus is not needed") has since been challenged on its own
premises. Moscovitch & Gilboa (2022) examine each premise of the standard model
and find them wanting, in particular time-limited hippocampal involvement, and
the equivalence assumption that consolidation affects all declarative memories
the same way. Trace Transformation Theory's replacement: detail-rich episodic
traces remain hippocampus-dependent; what the cortex acquires is an abstraction
(gist, schema, semantic fact) that coexists with the original rather than
replacing it.

The architectural lesson for `HierarchicalMneme`:

- tiers as currently implemented are **retention-scope levels** (same record,
  bigger half-life), not a fast/slow or episodic/semantic split in the CLS
  sense;
- promotion `del`s the source and inserts the same content into the next tier,
  so no parallel detail trace and no gist abstraction exist;
- "semantic" half-life = `3600 × 720 = 2 592 000 s = 30 days`, and semantic
  entries still decay and are still pruned at strength < 0.05. A tier called
  semantic but modelled as "a half-life two-and-a-half orders of magnitude
  longer" is a parameterisation, not a different memory system.

### 5. Replay: selection, timing, and what it is for

- **Reactivation is real and ordered.** Wilson & McNaughton (1994) found CA1
  place-cell ensembles that co-fired during behaviour re-fired together in
  subsequent sleep. Foster & Wilson (2006) and Diba & Buzsáki (2007) found
  forward and reverse replay in awake states. Pfeiffer's review of replay
  content shows the range: forward, reverse, and trajectories that were never
  run — replay is not a tape.
- **Prioritisation is experience-dependent, not tag-dependent.** Nature
  Communications (2023; *The role of experience in prioritizing hippocampal
  replay*): rats ran two novel linear tracks (16 laps vs 1–8 laps) and slept.
  Sleep-replay rate increased in proportion to the number of laps run, and
  *decreased* if the animal was more familiar with the track; the cumulative
  number of **awake** replay events during behaviour — driven by both novelty
  and duration — predicted which memories were prioritised in sleep. This is a
  concrete counterexample to a static `significance` field: the quantity that
  predicts consolidation priority is *accumulated during the episode*.
- **Replay can be steered in either direction.** Targeted Memory Reactivation
  (pairing a cue with learning, re-presenting it during sleep) reliably
  strengthens cued material (Hu et al. 2020 meta-analysis), with effects
  depending on timing within slow oscillations/spindles and on sleep stage; the
  2024 update (Carbone & Diekelmann) also documents TMR protocols that promote
  *forgetting* of cued material. Both directions are maintenance operations a
  memory controller can perform without new biology.
- **Replay in artificial networks is one family among several.** van de Ven,
  Soures & Kudithipudi (2024) organise continual learning into six families
  (replay, parameter regularisation, functional regularisation, optimisation-
  based, context-dependent processing, template-based classification); replay's
  necessity is not established for artificial learners, and the strongest
  biological-replay analogue (generative replay; van de Ven et al. 2020,
  Nature Communications) is evaluated on classification benchmarks. There is no
  transfer argument to isonome's text-entry store, which never has its weights
  overwritten.

### 6. Forgetting as computation

Richards & Frankland (2017) argue the transience of memory is not a failure:
persistence and transience trade off against each other in a changing
environment. A system that optimises *decision quality* rather than retention
benefits from forgetting (it generalises, regularises, and drops outdated
information). They separate the mechanisms into trace decay vs interference vs
active removal. The consequence for isonome is a framing result: `strength`
should not be interpreted as "how much of this memory is left" but as part of a
*decision* about whether recalling it would help. That is why a retention target
(r\*) rather than a decay constant is the natural control knob — it is where
value and review cost meet.

### 7. Scheduling: what "optimal" means

Tabibian et al. (2019) formalise spaced repetition as a marked temporal point
process with a review cost and an objective (maximise recall probability,
penalise reviews), treat it as stochastic optimal control with jumps, and show
for two standard memory models that the **optimal review time is given by the
recall probability itself**: i.e. the optimal policy is a threshold rule on
recall probability, not a heuristic like "multiply the interval by 2.5". They
implement `MEMORIZE` and run a large natural experiment with Duolingo learners;
scheduled users retained more than those following several heuristic schedulers.
FSRS is the practical descendant (fits per-user parameters; threshold = desired
retention).

Two design observations follow:

1. **A threshold policy requires a recall probability.** `strength` is not one
   (see findings 3 and 5: peak ≈ 0.3, no calibration to outcomes), so the
   framework cannot express the *form* of the optimal policy even though its
   scheduler's expanding intervals resemble one.
2. **The interval must be a function of stability and target only** —
   `I = (S/F)(r^(−1/w) − 1)`. isonome's interval multiplies by
   `(1 + calibration_modifier)(1 + 0.15·consolidate_prune)`; those two terms
   are legitimate *tension* inputs but they are applied multiplicatively to the
   interval, i.e. as if they were properties of the trace. The cleaner mapping
   is: calibration and tension should change the **retention target** (how sure
   the agent wants to be) or the **review budget**, not the stability estimate.

Cepeda et al. (2008; 1354 participants, gaps up to 3.5 months, final tests up
to 1 year) give the empirical spacing surface: final recall is an inverted-U in
gap at each retention interval, and the optimal gap — as a proportion of the
test delay — falls from ~20–40% of a 1-week delay to ~5–10% of a 1-year delay.
So no fixed fraction of the retention interval is right either; "optimal gap"
must be computed from a model, which is exactly what the threshold policy does.

### 8. Audit of `isonome/mneme/hierarchical.py` against the evidence

| # | Framework mechanism (file:line) | Literature verdict | Consequence |
|---|---|---|---|
| O1 | `forget()` R = e^(−t ln2/S) (hierarchical.py:102–131) | power family preferred (Wixted & Ebbesen 1991; Murre & Dros 2015; FSRS) | exponential cannot express Jost's law; family choice is unvalidated here |
| O2 | `_effective_half_life()` = base × 1.5^n (209–215) | DSR: stability gain depends on R at review and on difficulty | no timing term → spacing-effect interaction unrepresentable |
| O3 | `rehearse(boost=0.15)` absolute add (134–160) | review success restores R and raises S; peak should not be a fixed sub-1 level | peak strength fixed point 0.30 at interval = 1 HL (computed) |
| O4 | interval ∝ (0.5 + significance) (369–410) | value should set retention target r\*, not stability | important items reviewed *less* often; docstring/code contradiction (see below) |
| O5 | `promote()` moves entry, multiplies base HL ×24 / ×720 (184–207) | trace transformation: abstraction coexists with detail | no gist record; semantic HL = 30 days, still decays & prunes |
| O6 | `recall()` boosts top-k +0.03, no suppression (672–733) | RIF: retrieval suppresses competitors; reconsolidation updates traces | specific_general has no "specific" mechanism; no updating window |
| O7 | `consolidate()` is a gate, no replay (772–949) | replay is a separate prioritised, interleaved process | no encoding-effort priority; no interleaving |
| O8 | `RehearsalScheduler` only called from tests | threshold policy is the optimal form | scheduler dead code in production; `MAX_INTERVAL` binds at n=8 |
| O9 | `forget()` re-applies decay from fixed `last_rehearsed` each call (102–131, 772–804) | — (defect) | decay scales with tick count; WM lifetime 176 s vs 4.3 h (measured) |

**The defect in detail (O9).** `forget(current_time)` computes
`elapsed = current_time − last_rehearsed` and multiplies the entry's *current*
strength by `2^(−elapsed/S_eff)`, returning an entry whose `last_rehearsed` is
unchanged. `consolidate()` (Phase 1) calls `entry.forget(current_time)` on
every entry in every tier, and `MnemePillar._on_equilibrium_sync()` calls
`self.mneme.consolidate()` on every `process_queued()` tick when an engine is
bound. So for a fixed `last_rehearsed`, N consolidation calls apply the same
elapsed interval N times: strength decays as `2^(−N·t/S)` instead of `2^(−t/S)`.

Measured (script in the session log):

| Scenario | Observed strength | Correct value |
|---|---|---|
| 6 `forget()` calls at t = t₀+6 h | 1.46e-11 | 0.0156 |
| 6 `forget()` calls at 1 h, 2 h, …, 6 h | 4.77e-7 | 0.0156 |
| 141 agent ticks over 3.01 s (20 ms cadence, engine bound) | 0.9602 | 0.9994 |
| WM entry (S = 1 h) evicted, 1 s ticks | 176 s | 4.32 h |
| same, 0.1 s ticks | 55.8 s | 4.32 h |
| same, 0.02 s ticks | 24.9 s | 4.32 h |

The amplification is ≈ N/2 for evenly spaced ticks, and the wall-clock lifetime
of a working-tier entry falls from `S·log₂(1/θ)` to ≈ `√(2·S·ln(1/θ)/ln2)` —
i.e. it stops being a property of the memory and becomes a property of the
tick rate. Fix is mechanical: make `forget()` anchored (store the strength at
the anchor time and compute from it) or incremental (decay by Δt since the last
evaluation), then add property tests: `forget(t)` twice at the same t equals
once; N calls over elapsed T equal one call at T; monotone in t. **This is
independent of the modelling questions and should be the first change.**

**The docstring contradiction (O4).** `RehearsalScheduler`'s docstring gives
`significance_factor = 1.0 / (0.5 + significance)` and annotates both that and
the code's `significance_factor = 0.5 + entry.significance` as "higher sig →
longer". Only the code is self-consistent with that annotation; the docstring
formula would make higher significance → shorter interval. Whatever the sign
decision, one of the two is wrong as documentation. (Neither direction is the
literature's answer, which is that significance sets the retention target.)

### 9. What the literature does not settle

- **No universal curve.** Murre & Dros's replicated curve is not smooth (24 h
  discontinuity), and Wixted & Ebbesen note the scale problem. Per-agent,
  per-material fits are required; a shared constant is not evidence-backed.
- **Retention is not observable in isonome.** Entries are strings; recall is
  token-overlap scoring; there is no "did the agent need this memory and find
  it" label. Every curve-fitting claim would be unfalsifiable today. The first
  probe must therefore be a *model comparison on a simulated need process*, and
  the honest output is "the two schedules differ in X% of intervals / the same
  in Y%" — not "the agent remembers better".
- **LLM-agent memory systems import Ebbinghaus without testing it.**
  MemoryBank (2023) motivates its update rule with the Ebbinghaus curve and
  evaluates companionship and personality recall, not retention-model fit;
  HippoRAG (2024) imports hippocampal indexing and evaluates QA; the 2026
  heavy-tail audit (Song & Cai) measures retrieval concentration (log-normal
  under random walks, truncated power law under semantic policies) and uses it
  for budget allocation (24.48% fewer prompt tokens on LongMemEval at parity)
  — which is a *usage* finding, not a *forgetting* finding. These are useful
  for engineering (budgeting, indexing) but they are not evidence for a decay
  law.
- **Replay's necessity in artificial systems is unproven** outside
  classification continual-learning benchmarks (van de Ven et al. 2024).

---

## Cross-Domain Impact — mapping to isonome-framework

| Direction 5 question | isonome module | What changes if the evidence is right |
|---|---|---|
| How does systems consolidation inform artificial memory? | `mneme/hierarchical.py` tiers + `promote()` | tiers are scopes, not memory systems; abstraction must be a *new* record (gist), leaving the detail entry in place |
| What forgetting curve maximises retention per rehearsal? | `MemoryEntry.forget`, `_effective_half_life` | power-form R(t) with per-entry stability/difficulty; drop "1.5^n regardless of timing"; express retention target |
| Is importance the same as stability? | `significance` → interval multiplier | no: significance → retention target r\*; stability is measured |
| What selects memories to rehearse/consolidate? | `consolidate()` significance gate; `rehearse_*` signals | priority should accumulate during encoding (novelty × effort); replay is a separate interleaved step |
| What does forgetting cost? | `FORGET_THRESHOLD = 0.05`, capacity enforcement | adaptive-forgetting view: value of a trace is decision-theoretic, so the gate should be value- and target-conditioned |
| Is retrieval inert? | `recall()` | no: retrieval-induced suppression of competitors and a reconsolidation/update window are candidate mechanisms for `specific_general` |
| Is `strength` a probability? | `recall()` ranking; dashboard panels | no — fixed point ≈ 0.3; either recalibrate or rename before any panel or gate treats it as a probability |

**Consequential details that a refactor should not miss**

1. `FORGET_THRESHOLD = 0.05` combined with the peak-strength plateau (0.30)
   leaves headroom of only ~2.6 half-lives between "well rehearsed" and "pruned"
   — the usable dynamic range of `strength` is ~0.25–0.30 after warm-up, so
   ranking entries by strength (as `_relevance_score` does) becomes nearly
   flat. That is arguably the most visible symptom for the dashboard.
2. `consolidate()` calls `.rehearse()` on promotion, so promotion itself
   increments `rehearsal_count` (and thereby 1.5× the half-life) — the retention
   model confounds "moved tier" with "reviewed".
3. Tension modulation multiplies the interval (`(1 + 0.15·consolidate_prune)`);
   under the threshold-policy view, `consolidate_prune` should move the
   retention target (consolidate → higher r → shorter intervals is *consistent
   in sign* with the current code, but for a different reason), and
   `specific_general` should not touch scheduling at all (the docstring already
   says so).
4. `get_rehearsal_candidates` uses `is_due_for_rehearsal`, which compares
   `time.time()` to `last_rehearsed + interval`; because wall-clock is used,
   the same entry's due time is a function of real seconds while `consolidate()`
   runs per tick. A tick-rate-independent clock (or an explicit tick timestamp
   passed into `consolidate(now=...)`) is a prerequisite for testing any of
   this.

### Design sketch: read-only retention model and probe (phase 1)

Not implemented — a sketch for the improvement role to price.

```python
# isonome/mneme/retention.py (sketch)
@dataclass(frozen=True)
class RetentionModel:
    """Power-law retrievability with DSR-style stability growth.

    R(t) = (1 + F * t / S) ** (-decay),  F = r_ref ** (-1/decay) - 1
    """
    decay: float = 0.1542          # fitted; FSRS-6 default
    target: float = 0.9            # desired retention r*
    difficulty: float = 0.5        # [0,1], measured, not significance

    def retrievability(self, elapsed_s: float, stability_s: float) -> float: ...
    def interval_for(self, stability_s: float) -> float: ...      # I(r*, S)
    def stability_after_review(self, stability_s, r_at_review) -> float: ...
        # grows more when r_at_review is low (desirable difficulty)
```

Probe `examples/retention_probe.py` (read-only; touches no controller):

- build N synthetic entries with a known stability distribution, run a need
  process (renewal of "this entry is needed" events) and two policies —
  (a) the current `RehearsalScheduler`, (b) the threshold policy at r\* = 0.9;
- equal review budget; report (i) intervals at which the two policies diverge,
  (ii) fraction of needed items whose strength/R was below threshold at need
  time, (iii) rank agreement of the two schedules over the first 7 rehearsals;
- pre-register the MDE and state the null explicitly: **if the two policies
  agree on ≥95% of intervals for the first 7 rehearsals, the model difference
  is not behaviourally reachable in the current regime, and that is the
  finding.**

Exit question for DEP-014: *does a power-law/DSR retention model produce
schedules that differ from `RehearsalScheduler` on the same entries in the
regime the agent actually runs, by more than the pre-registered MDE?*

---

## Proposed integration roadmap

Ordered by evidence strength, not by ambition.

**Phase 0 — defect fix (no research dependency, do first)**
- Make `forget()` anchored or incremental; add property tests (idempotent at
  fixed t; N calls over T == one call at T; monotone in t; tick-rate
  independence). Re-measure: WM lifetime 4.3 h at S = 1 h.
- Add `consolidate(now: float | None = None)` so tests can drive a clock
  without monkeypatching `time.time`.

**Phase 1 — separate the three quantities (read-only first)**
- Add `RetentionModel` (above) as a pure helper; keep `MemoryEntry.strength`
  as-is but stop calling it a probability anywhere in docs/dashboard.
- Resolve the `significance_factor` docstring/code contradiction and write down
  which direction is intended: significance should select the retention target,
  not the interval directly.
- Tests pin `RetentionModel.interval_for` to the FSRS closed form at r=0.9 (I = S).

**Phase 2 — probe (the exit question of DEP-014)**
- `examples/retention_probe.py` as sketched; no controller writes, no
  production path changes; report the MDE and the negative result if any.

**Phase 3 — only if phase 2 shows divergence worth acting on**
- Replace the interval computation and the fixed `1.5^n` with measured
  stability + difficulty; make `promote()` create a *gist* entry (separate
  record, summarised content) rather than moving the original, so a detail
  trace survives (multiple-trace / trace transformation).
- Add a `consolidate(replay=True)`-style replay step only after the above:
  sample episodic entries interleaved, priority = novelty × encoding effort
  (accumulated during storage: number of imports, attention score, surprise),
  not static significance.

---

## Open Questions

1. What is the observable "recall success" for a text-entry memory system?
   Candidate: downstream use — an entry retrieved *and actually referenced by
   the planner/response*. Without a label, no retention curve can be fitted, only
   compared.
2. Does `specific_general` admit a retrieval-induced-forgetting mechanism, or is
   it purely a scoring bias? (Current implementation: a scoring bias only.)
3. How should `significance` be estimated at encoding so that it approaches
   "probability this experience matters later" rather than a caller default of
   0.5? CLS's answer is surprise/novelty/reward/uncertainty-reduction; isonome
   has attention scores and calibration state available.
4. Is the retention target a single global r\* or per-axis / per-task-type? The
   framework already has `TaskTypeHomeostasis` for axes; the same argument
   applies to r\*.
5. Does replay (interleaved re-presentation) have any measurable effect in a
   system whose "weights" are not overwritten? Possibly only for pattern
   extraction — which is testable without a neural network.

---

## Literature (annotated; what it gives / what it does not)

| Source | What it gives | What it does not give | Opened |
|---|---|---|---|
| Wixted & Ebbesen 1991, *On the Form of Forgetting* | 6-function comparison; power wins; Ebbinghaus savings is power; scale caveat | no AI application; doesn't settle per-item parameters | partial text |
| Murre & Dros 2015, *Replication and Analysis of Ebbinghaus' Forgetting Curve* | replication (70 h, 6 intervals); power fits; 24 h discontinuity | single subject; no per-item model | partial text |
| Anderson & Schooler 1991, *Reflections of the environment in memory* | rational analysis: retention tracks environmental need statistics; power-law emerges | assumes need statistics are fixed | snippet |
| Settles & Meeder 2016, *A Trainable Spaced Repetition Model* | half-life regression; per-item half-life from logs | predictive model only; no optimality claim | snippet |
| Tabibian et al. 2019, PNAS, *Enhancing human learning via spaced repetition optimization* | optimal review time = threshold on recall probability; MEMORIZE; Duolingo experiment | needs a memory model in the loop; assumes review cost is linear | partial text |
| Ye, Su & Cao 2022 (KDD) + FSRS-6 docs | DSR; power-law R; interval formula; 21 params; 220 M reviews; retention target table | benchmark is the project's own | docs full; paper snippet |
| Cepeda et al. 2008, *A Temporal Ridgeline of Optimal Retention* | inverted-U gap effect; optimal gap 20–40% of 1-week delay → 5–10% of 1-year | human fact learning; no mechanism | partial text |
| McClelland, McNaughton & O'Reilly 1995; Kumaran, Hassabis & McClelland 2016 | CLS; interference argument for two systems; encoding salience signals | not a scheduler; replay necessity argued, not proven | 2016 partial |
| Moscovitch & Gilboa 2022, *Has the concept of systems consolidation outlived its usefulness?* | premise-by-premise critique of the standard model; trace transformation | no formal model | partial text |
| Wilson & McNaughton 1994; Foster & Wilson 2006; Diba & Buzsáki 2007; Pfeiffer review | replay exists, ordered, can be reverse/never-run | mechanism → algorithm underdetermined | snippets |
| Nature Communications 2023, *The role of experience in prioritizing hippocampal replay* | replay rate ∝ experience amount; ↓ with familiarity; awake replay count predicts priority | rats, spatial tracks; no direct memory score | partial text |
| Carbone & Diekelmann 2024, npj Sci Learn; Hu et al. 2020 Psychol Bull | TMR strengthens cued memories; can also promote forgetting; timing matters | sleep-specific; not a scheduling algorithm | partial text (2024) |
| Nader et al. 2000; Lee, Nader & Schiller 2017 | reconsolidation: retrieval destabilises and allows updating | conditions vary; not settled when it happens | snippet |
| Richards & Frankland 2017, *The Persistence and Transience of Memory* | forgetting is adaptive; decision-theoretic framing; mechanisms | no scheduler; broad review | snippet |
| van de Ven, Soures & Kudithipudi 2024; van de Ven et al. 2020 | six continual-learning families; generative replay | classification benchmarks; weights overwritten | partial text |
| Zhong et al. 2023, MemoryBank | Ebbinghaus-inspired memory update for LLM agents | no retention-model evaluation | abstract + excerpt |
| Gutiérrez et al. 2024, HippoRAG | hippocampal-index analogue for retrieval | QA eval, not forgetting | abstract |
| Song & Cai 2026 (AAMAS 2027), *Heavy-Tailed Memory Traces in Long-Horizon Language Agents* | retrieval concentration is heavy-tailed; rank-based budget allocation; 24.48% token cut on LongMemEval | usage distribution, not retention | partial text |
| Anderson, Bjork & Bjork 1994; Wixted 2004 | retrieval-induced forgetting; interference account of forgetting | — | cited, not opened |

---

## Quality Rating

**4 / 5.** Why:
- The synthesis is decisive on the central question (power law vs exponential)
  and gives a mechanism-level account (memoryless exponential vs Jost's law),
  not a list of citations.
- The audit converts three textbook claims into *quantified* discrepancies in
  this codebase (peak strength 0.30, semantic HL 30 days, interval cap at n=8),
  and it surfaced one defect that is independently verifiable and independent
  of any modelling debate (O9).
- Honest about the ceiling: isonome cannot currently validate a retention curve
  at all, most sources were read at partial-text/abstract level, and one
  frequently-cited classic (Anderson, Bjork & Bjork 1994) was not opened.

**Publishability: ★★☆ (workshop).** A systematic "what memory science actually
predicts vs what agent-memory implementations do" paper is viable at workshop
level — the Ebbinghaus-importing systems (MemoryBank) and the schedulers (FSRS)
have not been compared on a common retention benchmark. **Contribution: ◆◆◇.**
Not a breakthrough: the individual findings are established; the contribution
would be the audit + a common benchmark, which this direction did not build.

**Why not higher:** no new data, no agent-level experiment, and the strongest
claims about the framework are one code audit, not a measurement of outcomes.

---

## References

1. Wixted, J. T., & Ebbesen, E. B. (1991). On the form of forgetting.
   *Psychological Science*, 2(6), 409–415.
   https://wixtedlab.ucsd.edu/publications/wixted1/Wixted%20&%20Ebbesen%20(1991).pdf
2. Murre, J. M. J., & Dros, J. (2015). Replication and analysis of Ebbinghaus'
   forgetting curve. *PLOS ONE*, 10(7), e0120644.
   https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644
3. Anderson, J. R., & Schooler, L. J. (1991). Reflections of the environment in
   memory. *Psychological Science*, 2(6), 396–408.
4. Settles, B., & Meeder, B. (2016). A trainable spaced repetition model for
   language learning. *ACL 2016*.
5. Tabibian, B., Upadhyay, U., De, A., Zarezade, A., Schölkopf, B., &
   Gomez-Rodriguez, M. (2019). Enhancing human learning via spaced repetition
   optimization. *PNAS*, 116(10), 3988–3993.
   https://www.pnas.org/doi/10.1073/pnas.1815156116
6. Ye, J., Su, J., & Cao, Y. (2022). A stochastic shortest path algorithm for
   optimizing spaced repetition scheduling. *KDD 2022*; and Ye, J. et al.
   FSRS-6 documentation.
   https://spacedrepetition.info/algorithms/fsrs
7. Cepeda, N. J., Vul, E., Rohrer, D., Wixted, J. T., & Pashler, H. (2008).
   Spacing effects in learning: a temporal ridgeline of optimal retention.
   *Psychological Science*, 19(11), 1095–1102.
8. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there
   are complementary learning systems in the hippocampus and neocortex.
   *Psychological Review*, 102(3), 419–457.
9. Kumaran, D., Hassabis, D., & McClelland, J. L. (2016). What learning systems
   do intelligent agents need? Complementary learning systems theory updated.
   *Trends in Cognitive Sciences*, 20(7), 512–534.
10. Moscovitch, M., & Gilboa, A. (2022). Has the concept of systems
    consolidation outlived its usefulness? *Faculty Reviews*, 11:33.
    https://pmc.ncbi.nlm.nih.gov/articles/PMC9720899/
11. Wilson, M. A., & McNaughton, B. L. (1994). Reactivation of hippocampal
    ensemble memories during sleep. *Science*, 265, 676–679.
12. Foster, D. J., & Wilson, M. A. (2006). Reverse replay of behavioural
    sequences in hippocampal place cells during the awake state. *Nature*, 440,
    680–683.
13. Diba, K., & Buzsáki, G. (2007). Forward and reverse hippocampal place-cell
    sequences during ripples. *Nature Neuroscience*, 10, 1241–1242.
14. Pfeiffer, B. E. The content of hippocampal "replay". PMC7027863.
    https://pmc.ncbi.nlm.nih.gov/articles/PMC7027863/
15. *The role of experience in prioritizing hippocampal replay.* (2023).
    *Nature Communications*, 14, 8157.
    https://www.nature.com/articles/s41467-023-43939-z
16. Carbone, J., & Diekelmann, S. (2024). An update on recent advances in
    targeted memory reactivation during sleep. *npj Science of Learning*, 9, 31.
17. Hu, X., Cheng, L. Y., Chiu, M. H., & Paller, K. A. (2020). Promoting memory
    consolidation during sleep: a meta-analysis of targeted memory
    reactivation. *Psychological Bulletin*, 146, 218–244.
18. Nader, K., Schafe, G. E., & LeDoux, J. E. (2000). Fear memories require
    protein synthesis in the amygdala for reconsolidation after retrieval.
    *Nature*, 406, 722–726.
19. Lee, J. L. C., Nader, K., & Schiller, D. (2017). An update on memory
    reconsolidation updating. *Trends in Cognitive Sciences*, 21(7), 531–545.
20. Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). Remembering can cause
    forgetting: retrieval dynamics in long-term memory. *JEP: LMC*, 20(5),
    1063–1087.
21. Wixted, J. T. (2004). The psychology and neuroscience of forgetting.
    *Annual Review of Psychology*, 55, 235–269.
22. Richards, B. A., & Frankland, P. W. (2017). The persistence and transience
    of memory. *Neuron*, 94(6), 1071–1084.
23. Rasch, B., & Born, J. (2013). About sleep's role in memory. *Physiological
    Reviews*, 93(2), 681–766.
24. van de Ven, G. M., Soures, N., & Kudithipudi, D. (2024). Continual learning
    and catastrophic forgetting. arXiv:2403.05175.
25. van de Ven, G. M., Siegelmann, H. T., & Tolias, A. S. (2020). Brain-inspired
    replay for continual learning with artificial neural networks. *Nature
    Communications*, 11, 4069.
26. Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y. (2023). MemoryBank:
    enhancing large language models with long-term memory. arXiv:2305.10250;
    *AAAI 2024*.
27. Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG:
    neurobiologically inspired long-term memory for large language models.
    *NeurIPS 2024*. arXiv:2405.14831.
28. Song, X., & Cai, Z. (2026). Heavy-tailed memory traces in long-horizon
    language agents. arXiv:2610.00010 (*AAMAS 2027*).
