# Direction 8: Liveness monitors for adaptive components — what monitors "still acting"?

**Status**: researched 2027-01-01
**Direction**: 8 of `research-directions.md` (liveness monitors for adaptive components)
**Probe**: `examples/liveness_probe.py` — 6 cells, 1.5 s, read-only
**Tests**: `tests/test_liveness_probe.py` — 21 tests
**Builds on**: direction 6 (`research/safety-constrained-autonomy.md`), direction 7
(`research/interference-reconsolidation.md`), iteration-043 (DEP-018 damping latch),
iteration-048 (DEP-021 per-axis authority by transfer)
**Registers**: DEP-029, DEP-030, DEP-031, DEP-032

---

## Summary

The direction asks: *every adaptive component can degrade responsiveness in the name
of a safety statistic — what is the monitor for "still acting" as opposed to "still
safe"?*

**1. The question has a theorem in front of it, not only a gap.** A liveness property
has no finite bad prefix, so no finite observation refutes it: by Bauer, Leucker &
Schallhart's monitorability result, every monitor's verdict on a liveness property is
"inconclusive" forever. "Still acting" cannot be monitored as written. The field's
only monitorable form is a **bounded** liveness — *authority returns within D ticks of
the last trigger* — whose violation is a finite prefix (D ticks with the authority
still spent). Every real liveness mechanism in runtime assurance is a deadline: the
minimum intervention period of a Simplex supervisor, the recovery-time certificate of
an adapting controller, the reverse-switch condition of Neural Simplex. So the
monitor this direction is looking for is not a predicate on state; it is **a clock and
a deadline, plus an independent record of the act**.

**2. The monitor must not read the component's own statistic, and this is not a
preference — the statistic is instrumented by the cut.** Measured (cell A): after a
200-tick coherent oscillation burst the damping controller has spent **47% of the
worst axis's gain** (`sequential_parallel`: base `d = 0.30` → effective `0.63`;
authority `0.5286`; 7 of 8 axes below 90%), while its own trigger statistic —
windowed oscillation severity, which fires only above `1.0` — reads **0.7051 on all
eight axes**. The boost *is* why the severity fell. A monitor that restored authority
when "the cause cleared" would restore at the peak, re-oscillate, and chatter; the
controller's own policy instead holds the boost for **22 ticks from the last trigger**
(9 of them quiet) and then returns to full authority. The deadline is the only
non-circular statement available: *authority must be back within D of the last
trigger*, where D is measured on a reference transient (22 here; 9 quiet ticks).

**3. Authority is recoverable from the audit record, so an independent monitor is
constructible.** Applied step `Δp = (1 − d_eff)·s·c`, so `1 − d_eff = Δp/(s·c)`: the
gain is an *input-output ratio*, not a private field. The same is true of the cooldown
multiplier and, by restatement, of the other three components (utilization at which GC
fires; execute-rate at a fixed risk; interval chosen for a given entry). This is the
same counterfactual ratio DEP-021 measured across axes — here it is per component.
A monitor needs the feedback record and a clock; it does not need to trust, or read,
the controller.

**4. Measured: five adaptive components, none of them reports authority, none of them
is on.** The inventory (cell F): `AdaptiveDampingController`,
`AdaptiveThresholdController`, `DelegationGate`, `RehearsalScheduler`,
`FeedbackCooldownManager` — **no public attribute on any of the five carries an
authority, an age-since-cause, or a deadline**; **no `=True` call site in `isonome/`
enables any of them** (damping, adaptive threshold, cooldown, velocity tracking);
a default `EquilibriumEngine` has all adaptive flags off. The liveness question is
therefore currently a question about components that only exist when a caller opts in.

**5. Four measured failure shapes of "still acting":**

| where | what was measured | liveness reading |
|---|---|---|
| damping (A) | 47% of gain spent on the worst axis; trigger statistic already 0.71 < 1.0; 9 quiet / 22 total ticks to return; i.i.d. noise costs **0.0000** | spend outlives the cause; returns, but only because the decay branch happens to be alive (DEP-018) |
| attention threshold (B) | **one** GC observation is the whole evidence: 0.85 → 0.79 (ineffective) or → 0.89 (half effective) or → 0.98 (fully effective); reachable band is **[0.79, 0.98]**, not the clamp's [0.60, 0.98]; `tick()` — the only release path — has **0 call sites**, and if called drives 0.89 → 0.7977 in 50 silent ticks | a one-sample estimator; silence reads as ineffectiveness |
| delegation (C) | critical `epistemic_vigilance` (3.4/100) → mode `METACOGNITIVELY_BLIND`, risk threshold 2 → **1**, so **LOW-risk actions are delegated too**; **68 trials** to clear after the stream improves (200-trial window); ECE threshold walks 0.15 → 0.05 in **57** outcomes and **3 successful outcomes invert the policy** (MODERATE → OVERCONFIDENT → DELEGATE) | authority to execute withdrawn by a weak window and returned only as the window rolls; and one adapt rule spends authority when accuracy is *high* |
| rehearsal (D) | **13 of 25** grid points sit on the 24 h ceiling; the ceiling binds at rehearsal count 7 / 8 / 10 (`sig` 1.0 / 0.5 / 0.0); at `rc = 20` the entry's effective half-life is **11,970,924 s = 138.6× the ceiling** | the scheduler loses its authority to lengthen: the spacing law is absorbed by the clamp |
| cooldown (E) | a source at the normal **1-per-tick** cadence: multiplier 1.0 → 0.5 → … → **0.01 at hit 7**, **43 of 50** hits at the floor, mean authority over the run **0.0483**; the only exit is **6 ticks of silence**; the window is re-stamped by the very hits it suppresses | permanently inert, and the cause never clears because the traffic *is* the cause |

**6. What to build (read-only first, small).** An `AuthorityLedger` of
`(component, unit, authority, cause, cause_age, deadline)` samples, appended by a
caller who has the audit record, and a `LivenessMonitor` that holds **one deadline per
component** and returns `LIVE` / `SPENT` / `OVERDUE`. The write path is not new
machinery: four of the five components already have a `reset()` (or `reset_threshold`)
that restores the configured value; what is missing is a **trigger** and the authority
to call it from outside. `RehearsalScheduler` has no state to reset at all, which is
its own answer: its interval is a pure function, so its "liveness" is a property of the
clamp, not of a controller.

**7. The honest priority.** The two findings that matter for the framework are
DEP-030 (a *successful* delegation outcome moves the gate from EXECUTE to DELEGATE —
its adapt rule has the sign its docstring says it prevents) and DEP-031 (a
1-per-tick source never gets a fresh window: the cooldown is pinned at 1% with no
recourse but silence). The liveness monitor (DEP-029) is additive and can wait. Wiring
`tick()` (DEP-032) should not be done before the sign question of the threshold's decay
is decided — as written, the release path reads silence as ineffectiveness.

**Quality**: 4/5. **Publishability**: ★★☆ (workshop: "bounded liveness for adaptive
agent components — a monitorability argument, a measured audit of five components, and
a deadline-based monitor"). **Contribution**: ◆◆◇.

---

## 1. The question, restated as a monitorability problem

### 1.1 Liveness has no finite bad prefix

A liveness property is *dense*: every finite prefix can be extended to a trace that
satisfies it. Equivalently, no finite observation refutes it — which is why
"eventually it acts" is not a monitorable specification. Bauer, Leucker & Schallhart
(2011) make this precise: a property is monitorable iff no finite prefix is "ugly"
(i.e. leaves both a satisfying and a violating continuation open), and they show the
monitorable set strictly contains safety and co-safety but not liveness. Their monitor
for a liveness property answers `inconclusive` on every prefix, forever. Later work
keeps the conclusion and changes the verdict form rather than the property: a
stochastic monitor replaces the hard verdict with a calibrated probability of eventual
satisfaction (arXiv:2508.07963) — which is a statistical claim, and so needs its own
calibration argument.

So direction 8's observation ("the safety literature is thin on liveness for cognitive
loops") is partly a theorem: safety monitors are abundant because safety is
*refutable* by a finite prefix, and liveness monitors are thin because liveness is not.

### 1.2 The only monitorable form is a bound

What *is* monitorable is the bounded version: a deadline. `within D ticks of the last
trigger, authority returns to ≥ 1 − ε`. Its violation is a finite bad prefix (D ticks
without the act), so a monitor exists, is total, and can be falsified. The runtime
assurance literature arrived at this form independently and uses it in exactly this
role:

- the adaptive Simplex for **bounded-liveness** properties (STL fragment) spec:
  *bounded* liveness, not liveness (Maderbacher et al., SPIN 2023);
- the VLA driving supervisor: the second spec φ₂ *is* liveness, implemented as a
  minimum intervention period `Tmin = 20` steps (arXiv:2604.01723);
- the recovery-deadline certificate: a distribution-free finite-sample upper bound on
  the adapting controller's *recovery time*, which "licenses delaying fallback"
  (arXiv:2606.25371);
- reverse switching: "avoids frequent back-and-forth switching" (Phan et al., NFM
  2020) — a dwell condition, again a bound in the time direction.

**Design rule 1**: the liveness specification for an adaptive component is
`D` (ticks), `ε` (tolerance), and the clock that stamps the last trigger. It contains no
"eventually".

### 1.3 The monitorable triple

For a component, define:

- **authority** `a_t ∈ [0,1]`: the fraction of the component's configured action weight
  it still applies (1 = fully acting). It has a *unit*: gain (damping), enforcement
  point (attention), risk threshold / execute-rate (delegation), interval (rehearsal),
  multiplier (cooldown).
- **cause** `c_t`: the safety statistic that justified spending authority, with its
  threshold (`severity > 1.0`, `effectiveness < target`, a weak dimension, a repeat
  within the window).
- **age** `τ_t`: ticks since the last tick at which the cause was binding.

A safety monitor asks `c_t > threshold` (refutable now). A liveness monitor asks
`τ_t ≤ D` (refutable in D ticks). `a_t` is the thing the two share, and the reason
"still safe" and "still acting" are not two components' concerns but two claims about
one number: **safety is closure of the state, liveness is convergence of the
authority** — Dijkstra's closure/convergence pair (1974; Schneider 1993) with the
authority in the place of the state.

Careful with the word: DEP-021/iteration-048 already use **axis authority** for the
causal influence of a tension axis (measured by transfer of a band-filter intervention
rate). That is a different quantity. This doc uses **response authority** for the
component's own throttle; the two meet only in §5.4, where the same counterfactual
ratio measures both.

---

## 2. What the runtime assurance field does with this exact question

### 2.1 The monitor is outside the component, and its job is to allocate authority

Simplex (Sha, 2001) separates three things: an advanced controller, a baseline
controller certified against a safety property, and a **decision module** that watches
and switches. Two structural properties of that split are what a liveness monitor
needs:

1. the monitor does not share state with the thing it monitors — it reads what the
   component *did*, not what it *says*;
2. the fallback is a real controller, so "authority" is a thing that can be handed
   *to* someone, not only taken *away*.

The modern surveys restate both: monitors check whether a data-driven controller's
assumptions still hold and switch when they do not (arXiv:2612.36318); RTA is
"conditional on observability" — a monitor is only as good as the channels it can see,
and the necessary and sufficient condition is in the observation map, not the
algorithm (arXiv:2610.00285). Both clauses are warnings for the isonome case: our
"monitor" cannot be the component's own windowed statistic (it is not an independent
channel), and there is no baseline controller — only a configured constant.

### 2.2 Reverse switching: the field's first liveness requirement

The original Simplex latches: once control goes to the baseline, it stays. Phan et al.
(NFM 2020) name that as a limitation — "there is relatively little work on switching
control back to the AC" — and add *reverse switching*: return authority when the state
is far enough from the switching boundary (or when simulating forward shows no forward
switch within a horizon). This is the first place in the RTA line where "still safe"
is separated from "still acting": a latching shield "is the correct response to
divergence and the wrong response to a recoverable transient".

### 2.3 Recovery deadlines, and what "distribution-free" buys

Shojaei (arXiv:2606.25371) sharpens it: an adapting controller is *unsafe by design
during a bounded recovery transient* (it must excite the plant to identify the fault),
so a latching shield "trips on that transient and suppresses a controller that would
have recovered". The proposal is a split-conformal upper bound on the recovery time,
which "discriminates capable from incapable controllers, keeping the recoverer
autonomous while catching the diverger", backstopped by a verified monitor at a hard
limit.

The transferable part for an agent is not conformal prediction; it is the **decision
rule**: a component in a transient and a component that has latched produce the same
snapshot of "authority spent" and are only distinguishable by how long the spend has
lasted. That is `τ` vs `D`. It also supplies the honest epistemic status of D: it is an
empirical bound with a coverage claim, not a theorem about the component. In isonome,
where no reference workload is stationary, D has to be stated as "measured on the
reference transient", with the workload named.

### 2.4 What RTA assumes that an agent does not have

RTA assumes a certified baseline controller (BC) exists and that switching to it
preserves safety. An adaptive *parameter* (a gain, a threshold, a window, an interval)
has no BC in that sense. But it has the next best thing: **the configured value**. The
unadapted parameter is a legal, pre-certified policy — it was the policy before anyone
opted into adaptation, and every component here keeps it (`TensionAxis.damping`,
`base_threshold`, `ece_threshold_initial`, `MIN/MAX_INTERVAL`, `cooldown_window`).
So the "baseline controller" for an adaptive component is *stop adapting*. Three
consequences:

- the fallback is cheap and always available (`reset()`), which makes a liveness
  monitor's verdict *actionable*;
- the safety argument for the fallback is exactly the safety argument the component
  started from (e.g. static damping = DEP-018's pre-adaptation behaviour, which is the
  state the latch used to be stuck in — so the fallback must not be "pin at max");
- the field's "authority" language survives: the monitor grants authority *to the
  adapted value* while the deadline holds, and revokes it to the configured value when
  it does not — which is a licensing decision, not a reset.

### 2.5 Self-adaptive systems: degradation must be paired with recovery

The MAPE-K line (Kephart & Chess 2003) and the self-adaptive roadmaps (de Lemos et al.
2013) treat graceful degradation as half of a pair. Chu, Koe, Garlan & Kang (SEAMS
2024) make the pairing explicit — a runtime adaptation framework that coordinates
degradation *and recovery* through requirement revision. D'Ippolito et al. (ICSE 2014)
give the strongest form: multi-tier controllers, one per assumption level, all running
concurrently, so that "graceful degradation" (assumption broken) and "progressive
enhancement" (assumption restored) are the same mechanism in two directions.

That is the missing half in isonome: all five components implement degradation
(spend), and only the damping controller's decay branch implements enhancement — which
is why DEP-018's dead branch was a *liveness* bug and not a tuning bug. The
architectural lesson from the multi-tier line: if recovery is a separate code path from
degradation, it can die silently; if both read the same "assumption holds" monitor,
they cannot diverge. (Cf. §1.3's `τ` — the enhancement path is `τ > 0 and a < 1`.)

---

## 3. The control-theory duals

### 3.1 Windup: spending after the authority is gone

Anti-windup (Åström & Rundqwist 1989) is the canonical statement of "the controller
keeps integrating while the actuator is saturated". The standard fixes: stop
integrating while saturated; back-calculate the integrator from the actual actuator
output; clamp. Read the cooldown cell (E) in that language: `hit_count` climbs to 50
while `current_multiplier` sits at the floor — integration continues after saturation,
and unlike windup there is no sign change available to discharge it, because the
window's `last_tick` is refreshed by the same hits (`check_and_apply` writes
`last_tick = tick` for suppressed feedback too). Anti-windup would say: do not count a
hit that was already at the floor. The measured exit is not a discharge but an
absence: 6 ticks of silence.

### 3.2 Persistence of excitation and bursting: the liveness of adaptation itself

Adaptive control has its own liveness condition: an adaptive law converges only while
the regressor is *persistently exciting* (Åström & Wittenmark; Narendra & Annaswamy),
and without it the estimator's own error signal goes quiet in a way that *looks* like
convergence. Anderson (1985) named the temporal signature: **bursting** — long quiet
periods of negligible parameter change, then an abrupt excursion. The parallel is
exact for the damping controller: it adapts only when the axis moves; the i.i.d. noise
regime spends **nothing** (measured 0.0000 authority lost over 300 ticks after warm-up
in cell A), so the quiet regime is not evidence of health, it is an absence of
evidence. In the attention controller silence is worse than neutral: the (unwired)
decay path treats no-GC ticks as declining effectiveness and walks 0.89 → 0.7977.

The consequence for a monitor: **authority is only observable when the component acts
on something**, so a liveness rate over a window of ticks is undefined in a quiet
workload (0/0). The honest denominator is *opportunities* (feedbacks applied, GCs
run, actions checked, rehearsals due) rather than ticks. The bounded-liveness form
already handles this: the clock runs from a *trigger*, and a quiet workload has no
triggers, so there is nothing to be overdue on.

### 3.3 The instrument is in the loop

Measured (cell A): at the peak spend, the controller's trigger statistic is 0.7051 —
below the 1.0 threshold on all eight axes — because the boost reduced the movement it
measures. Generalised: for any component whose statistic is computed on the same
observable the cut suppresses, `c_t` is a function of `a_t`. Then:

- `c_t < threshold` does **not** mean "the cause is gone"; it means "the cause is
  suppressed" (a cut can hide the failure it exists for);
- a monitor that restores on `c_t < threshold` oscillates: restore → the statistic
  rises → re-boost → fall. This is the chatter that Neural Simplex's reverse-switching
  design and the `Tmin` intervention period exist to prevent;
- the counterfactual statistic (what `c` would be at base authority) is the
  un-confounded quantity, and it is only computable offline, in replay, from the audit
  record.

**Design rule 2**: the monitor's trigger is exogenous — a trigger *event*, recorded at
the moment the component spends, not the component's own statistic re-read later. Its
`D` is calibrated on a reference transient with the component enabled.

### 3.4 Completeness vs accuracy: the failure-detector pair

Chandra & Toueg's (1996) failure detectors are specified by two properties, and the
split is exactly ours:

- **accuracy** (safety side): no healthy process is suspected;
- **completeness** (liveness side): every failed process is eventually suspected.

An adaptive threshold is a failure detector for "the safety statistic is violated": it
"suspects" the current operating point and acts. The literature's emphasis is that
completeness is usually free (a timeout always fires eventually under partial
synchrony) and accuracy is what you pay for. Here the emphasis **inverts**: the
thresholds that make the suspicion *accurate* are all present (guards, windows,
minimum samples, clamps, "critical" escalation) — what is absent is any construction of
*the suspicion being lifted*. In Chandra-Toueg terms, every component here has an
implicit "eventual accuracy" assumption ("eventually the boost is removed") that is
nowhere constructed and nowhere monitored. That is the hole direction 8 points at, in
the field's own vocabulary.

### 3.5 Fairness and starvation

Scheduling supplies the vocabulary for the same failure: *starvation freedom* is the
liveness property of an allocator, and weak/strong fairness (Manna & Pnueli) is the
assumption that makes the liveness property provable. A cooldown is an allocator: it
allocates authority to a source within a window. Its fairness guarantee is
**silence-gated** — the source is served iff it is quiet for 6 ticks — which makes the
liveness property conditional on the source *not needing service*. Measured: the
source that asks at every tick is served 1% forever. A monitor that recorded "the
source asked 50 times and was served 50 times at 0.01" is the same statement as a
starvation detector for that queue.

---

## 4. Measured audit of isonome's adaptive components

All numbers from `python examples/liveness_probe.py` (1.5 s, read-only) and pinned in
`tests/test_liveness_probe.py`.

### 4.0 What is in the tree, and what is on

| component | unit of authority | cause it responds to | on in a default engine | callback for the cause |
|---|---|---|---|---|
| `AdaptiveDampingController` | gain `1 − d_eff` per axis | windowed position stddev (severity > 1.0); reversal rate (preemptive) | no | `on_feedback()` per feedback |
| `AdaptiveThresholdController` | enforcement point θ | rolling GC effectiveness vs target 0.30 | no (`adaptive_threshold=False`) | `observe_gc()` per GC |
| `DelegationGate` | risk threshold / execute-rate | ECE > threshold; weak structural dimension | no (`praxis` gate is opt-in) | `check()` per action; `record_outcome()` per outcome |
| `RehearsalScheduler` | interval I (⇒ frequency 1/I) | calibration mode; `consolidate_prune` position | n/a (constructed by the pillar) | pure function of entry + calibration state |
| `FeedbackCooldownManager` | multiplier m | repeat from the same source within 5 ticks | no (`enable_feedback_cooldown=False`) | `check_and_apply()` per feedback |

Nothing is enabled by default: `grep -rn "enable_adaptive_damping=True\|adaptive_threshold=True\|enable_feedback_cooldown=True" isonome/` returns **0**;
`EquilibriumEngine()` has `adaptive_damping None`, `feedback_cooldown None`,
`safety_filter None` (cell F). The only adaptive machinery running in a default agent
is `TaskTypeHomeostasis` (learned set-points), which is a different kind of object —
it moves the *goal*, not the response — and is not audited here.

### 4.1 Damping: 47% of the gain gone, and the trigger statistic has already cleared

Cell A: `EquilibriumEngine(enable_adaptive_damping=True)`, 200 ticks of coherent ±1.0
sign-flip every 5 ticks (the DEP-018 episode), then quiet.

| quantity | value |
|---|---|
| worst axis | `sequential_parallel` |
| base / effective damping | 0.30 → 0.63 |
| authority `(1−d_eff)/(1−d_base)` | **0.5286** |
| axes below 0.9 authority | 7 of 8 |
| oscillation severity at the end of the burst (max over axes) | **0.7051** (threshold 1.0) |
| cause binding at the peak? | **False** |
| last tick that triggered a boost | 186 of 200 |
| quiet ticks to full authority | **9** |
| ticks from the last trigger to full authority | **22** |
| authority spent in 400 ticks of i.i.d. ±0.5 noise | **0.0000** (min 1.0) |

Two readings. The good one: the DEP-018 fix works — authority returns, in 9 quiet
ticks, and the ordinary regime costs nothing. The liveness reading: the spend is 47% of
the gain while the controller's own criterion for the spend has already fallen below
threshold, and the return takes 22 ticks from the last trigger. Any monitor built on
"restore when the severity is below 1.0" restores at tick 187 — thirteen ticks before
the burst ends — and would produce boost/restore chatter for the rest of the episode.
The only statement that does not depend on the instrumented statistic is the deadline:
`τ ≤ 22`.

Note also the shape of the *authority* itself: three axes share `d = 0.40`, and after
the burst their authority ratios differ (0.617, 0.617, 0.617 for
`explore_exploit`/`specific_general`/`verify_execute`, but `consolidate_prune` 0.673
and `autonomy_safety` 0.925 with base 0.6) — the authority is *relative to the
configured damping*, so a "which axis is throttled most" ranking must be read in gain
terms (1 − d), not in `d`. Ranking by `d_eff` would call the 0.6-base axis
(`autonomy_safety`, `d_eff` 0.94) the most (least) throttled when it has kept 92.5% of
its gain.

### 4.2 Attention threshold: one observation is the whole evidence, and the band is narrow

Cell B. `AdaptiveThresholdController(base_threshold=0.85)`, one `GarbageCollectionReport`
per observation, `token_capacity=1000`.

| observation | adapted threshold |
|---|---|
| one GC that freed nothing (effectiveness 0) | **0.79** |
| one GC that freed half the zone (effectiveness 0.5) | **0.89** |
| one GC that freed the whole zone (effectiveness 1.0) | **0.98** |
| six alternating bad/good observations | 0.79, 0.84, 0.8233, 0.84, 0.83, 0.84 |
| after 50 ticks of `tick()` decay from 0.89 | 0.7977 |

- the **evidence guard is one sample** — contrast the gate (`min_predictions=10`, and
  `_adapt_threshold` needs ≥3 outcomes) and the damping controller (≥4 history
  samples). One GC observation moves the enforcement point by 0.10 (10% of the
  context window); the window of 10 observations only smooths after the first.
- the reachable band is **[0.79, 0.98]**, not the clamp's [0.60, 0.98]: with
  `base=0.85, target=0.30, adapt_rate=0.20` the largest possible delta is
  `0.2·(1−0.3)=0.14` upward and `0.2·(0−0.3)=−0.06` downward. The `min_threshold=0.60`
  floor can never bind from the default base. So the "authority range" of this
  component is 0.19 of threshold width, i.e. the enforcement point may move between
  79% and 98% of capacity — a real but narrow band, and the whole of it is reachable
  in **one** observation from the base.
- `AdaptiveThresholdController.tick()` — documented as "called each tick to apply
  decay when no GC occurs ... prevents the system from keeping a high threshold based
  on old GC performance" — has **0 call sites** in `isonome/` (grep). So the decay
  never runs; the controller holds its last value indefinitely when GC stops, which is
  the frozen-evidence failure. And if it were wired, its direction is the wrong one
  for a quiet system: with no GC the effectiveness average decays to 0 → threshold
  → 0.79 → GC fires earlier in a regime where nothing is being collected. Wiring
  `tick()` is not a bug fix until that direction is decided (DEP-032).

### 4.3 Delegation: a weak window withdraws the right to execute — and success re-widens it

Cell C. `ConfidenceCalibrator` with 60 records at confidence 0.90 all correct
(ECE 0.05, mode `MODERATE`); `MetacognitiveProbe(window_size=200)` fed 200
uninformative trials; `DelegationGate(calibrator=..., metacognitive_profile=...)`.

| quantity | value |
|---|---|
| calibration mode (ECE channel only) | `MODERATE` |
| weak structural dimension | `epistemic_vigilance` at **3.4 / 100** (calibration 73.6) |
| severity | **critical** |
| effective mode | `METACOGNITIVELY_BLIND` |
| effective metacognitive risk threshold | 2 → **1** |
| decision on risk 2 (MODERATE) | `DELEGATE` |
| decision on risk 1 (LOW) | **`DELEGATE`** |
| trials until the weak dimension clears (informative stream) | **68** |

So an agent whose calibration is fine but whose confidence carries no information
(vigilance 3.4) has its risk threshold dropped to 1 — it delegates **LOW**-risk actions,
not just moderate ones — and the condition clears only as the 200-trial window rolls
(68 trials here). Both facts are the intended design (iteration-035's escalation, and a
window that can recover), but the recovery time is (a) unreported and (b) proportional
to the window: the worst case is the window size, which is 2.9× the measured recovery
here.

**The adapt rule has the sign it says it prevents.** `_adapt_threshold`'s docstring:
"accuracy > 0.8: tighten threshold (decrease by α), because the system is delegating
well but perhaps too cautiously"; bounds `[0.05, 0.5]`. But the ECE threshold is the
boundary between `MODERATE` (→ EXECUTE) and `OVERCONFIDENT`/`UNDERCONFIDENT` (→
DELEGATE), so lowering it moves a borderline agent *into* the delegating side.
Measured (`adapt_inversion`): a calibrator with ECE exactly at the threshold (0.15),
mode `MODERATE`, decision `EXECUTE` on a MODERATE-risk action; after **3** successful
delegated outcomes (the `len(recent) < 3` guard) the threshold is 0.147 and the gate
is `OVERCONFIDENT` → **`DELEGATE`**. With a stream of successes the threshold walks to
its 0.05 floor in **57** outcomes. So the rule's stated intent ("fewer delegations
when we delegate well") and its mechanism ("lower the boundary") point in opposite
directions, and the mechanism wins. This is DEP-030 and it is the highest-value item
in this doc: it is not a liveness monitor at all, it is a sign error that removes
authority to act *as a reward for acting well*, on the component that is the only
check on delegation.

### 4.4 Rehearsal: the ceiling absorbs the spacing law

Cell D. `RehearsalScheduler()` defaults `MIN_INTERVAL = 300 s`,
`MAX_INTERVAL = 86400 s`, 5 significances × 5 rehearsal counts.

| quantity | value |
|---|---|
| grid points | 25 |
| clamped at the 24 h ceiling | **13** |
| clamped at the 300 s floor | 0 |
| first rehearsal count at the ceiling (`sig` 0.0 / 0.5 / 1.0) | **10 / 8 / 7** |
| effective half-life at `rc = 20` | 11,970,924 s (138.6 days) |
| half-life ÷ ceiling at `rc = 20` | **138.6×** |

The scheduler's job is "determine WHEN to rehearse"; its interval is
`clamp(half_life · significance_factor · calibration · tension, 300, 86400)`. Two
things follow. First, the interval spans 48× in the sampled grid (1800 → 86400) and the
lower clamp never binds — the 300 s floor is decorative at `base_half_life = 3600`. Second,
because the entry's effective half-life grows as 1.5^rc without bound while the
interval is clamped, **13 of 25 points are on the ceiling** and the model's spacing law
is not expressed at all past `rc ≈ 7–10`: the interval is 24 h whether the half-life is
1 day or 138 days. The scheduler loses its authority to lengthen, exactly when its
model is most confident the memory is stable.

The liveness reading: this component has no state, hence no cause, hence no `τ` — its
authority is a function of its input, so there is nothing to restore and nothing to
monitor. What a monitor *could* say is a static fact: *"13/25 of the operating grid is
on the clamp; the interval has stopped depending on the half-life"*. That is a
**saturation report**, not a liveness verdict — and it is the same measurement DEP-021
made for authority ordering, one level up (a clamp absorbing the variation).

### 4.5 Cooldown: 1% authority forever at the normal cadence

Cell E. `FeedbackCooldownManager(cooldown_window=5, decay_factor=0.5)`, one source
pushing the same axis every tick.

| quantity | value |
|---|---|
| multipliers, first 10 hits | 1.0, 0.5, 0.25, 0.125, 0.0625, 0.0312, 0.0156, **0.01**, 0.01, 0.01 |
| index of first floor hit | 7 |
| hits at the floor (of 50) | **43** |
| mean authority over the run | **0.0483** |
| mean authority after the floor | 0.01 |
| multiplier after 6 silent ticks | **1.0** |

`ticks_since_last = tick − last_tick` with `last_tick` written on *every* call,
including suppressed ones. A source that pushes once per tick — the cadence of every
pillar that emits per tick — has `ticks_since_last == 1 ≤ 5` forever, so it never
gets a fresh window. The floor (`MIN_MULTIPLIER = 0.01`) is documented as "feedback
always has at least 1% effect — ensuring total suppression never happens"; over the
run the mean authority is 4.8% and after the floor 1%. The exit is 6 ticks of silence
(`window + 1`), i.e. the source must stop asking to be served.

This is the cleanest instance of the §3.1 windup shape and of the §3.5 fairness point:
the liveness guarantee is conditional on the absence of demand. It is also the only
one of the five whose exit path is *not* broken — it works exactly as documented —
which makes it the right first target for a liveness monitor: a monitor would say
"this source has been at the floor for 43 ticks" and nobody could argue with it.

### 4.6 Inventory: nothing exposes authority, age, or a deadline

Cell F, over `dir()` of each component, public names only:

| component | public names matching {authority, liveness, pinned, deadline, since, age, overhang, throttle, recover} | has reset |
|---|---|---|
| `AdaptiveDampingController` | ∅ | `reset()` |
| `AdaptiveThresholdController` | ∅ | `reset()` |
| `DelegationGate` | ∅ | `reset_threshold()` |
| `RehearsalScheduler` | ∅ | — |
| `FeedbackCooldownManager` | ∅ | `reset()` |

Some expose the *inputs* of authority (`effective_damping`, `adapted_threshold`,
`delegation_rate`, `get_multiplier_for`), none exposes **authority relative to the
configured value** (you must know the baseline to compute it), none exposes how long it
has been spent, and none names a deadline. `reset_threshold()` has **0 call sites**
outside its own definition; `reset()` on the damping controller is called only from
`EquilibriumEngine.reset()` (a full engine reset, not a liveness path). So the
"fallback controller" exists for four of five components and is **never invoked by any
liveness decision** — there is no such decision in the tree.

---

## 5. The liveness monitor to build

### 5.1 `AuthorityLedger` — the record, read-only

```
# isonome/equilibrium/liveness.py (proposal)
@dataclass(frozen=True, slots=True)
class AuthoritySample:
    component: str          # "damping" | "threshold" | "delegation" | "cooldown" | "rehearsal"
    unit: str               # "gain" | "enforcement_point" | "risk_threshold" | "multiplier" | "interval"
    authority: float        # 0..1 relative to the configured value (1 = unadapted)
    cause: str | None       # the statistic that justified the current value
    cause_value: float | None
    triggered: bool         # True if the component spends/restores on this tick
    tick: int               # the component's own clock, from the audit record
```

The ledger is append-only and is fed by the *caller* (the pillar or the tick loop),
from the audit record — `Feedback` + the applied `Δp`, the `GarbageCollectionReport`,
the `DelegationRecord`, the cooldown multiplier. It holds no reference to the
component. Sampling points already exist in the tree:

- damping: `TensionEvent` carries `position_before` and `delta`, so
  `gain = delta/(signal·confidence)` is recoverable from the event log for any tick
  with a log attached (DEP-025's `agent_tick` gives the clock);
- threshold: `GarbageCollectionReport.budget_utilization_before` at the moment
  `enforce_budget()` fires is the observed enforcement point;
- delegation: `DelegationRecord` carries `mode`, `decision`, `action_risk`;
- cooldown: the applied/expected step ratio for a `(source, axis)` pair.

This is where DEP-021's counterfactual ratio reappears: the same "what would the step
have been at the configured parameter" comparison that ranked axes by authority ranks
components by authority.

### 5.2 The monitor: one deadline, an exogenous clock, no shared state

```
@dataclass(frozen=True, slots=True)
class LivenessVerdict:
    component: str
    authority: float
    age_ticks: int          # since the last triggered sample
    deadline: int
    verdict: str            # "LIVE" | "SPENT" | "OVERDUE"
    reason: str
```

Rules, each forced by a measurement above:

1. **The clock starts at a trigger, not at a cause-clear.** §3.3: the cause statistic
   is instrumented by the cut. `age_ticks` counts from the last sample with
   `triggered=True`.
2. **The deadline is per component and is calibrated on the reference transient, then
   doubled.** Measured transients: damping 22 (9 quiet), delegation 68, cooldown ∞
   (no recovery on a 1/tick stream; the exit is silence), threshold 0 on the evidence
   path / 50+ on the (unwired) decay path. A default table that quotes these numbers
   must name the workload that produced them, exactly as a conformal deadline would
   (arXiv:2606.25371).
3. **The verdict is three-valued and asymmetric.** `LIVE` (authority ≥ 0.9),
   `SPENT` (spent, within the deadline), `OVERDUE` (age > deadline). The monitor never
   says "safe".
4. **`OVERDUE` is a licensing revoke, not a reset.** The monitor reports; the caller
   may pass `restore(component)` which calls the existing `reset()` /
   `reset_threshold()` — the configured value is the baseline controller (§2.4). Put a
   dwell time on the restore so the monitor and the controller cannot ring (§2.2's
   chatter).
5. **No read of component internals.** If the monitor imports
   `AdaptiveDampingController`, it will read `effective_damping()` and the whole
   independence argument of §2.1 is gone.

### 5.3 What a first iteration looks like

Scope, in the repo's own "read-only first" shape:

- `isonome/equilibrium/liveness.py`: `AuthoritySample`, `LivenessVerdict`,
  `LivenessMonitor(deadlines: dict[str, int])` with `observe(sample)` and
  `verdicts()`. No controller is touched; no flag changes a decision.
- `AuthorityLedger` can be a list inside the monitor for v1 (no new serialization).
- One producer: the engine, when a log is attached, emits a damping sample per
  feedback (`gain = delta/(s·c)`); this is the only producer that needs no new
  instrumentation at all.
- Tests: burst → peak authority 0.53, `SPENT` throughout, `LIVE` by tick 22 after the
  last trigger, never `OVERDUE` at D = 24; a synthetic latch (authority pinned at 0.05
  for 200 ticks) → `OVERDUE` at tick 24; a cooldown stream at 1/tick → `OVERDUE` from
  tick 7; a quiet workload → all `LIVE` with age 0 (no triggers, nothing overdue).
- The pair with DEP-026's cut: a fleet's `summary()` could report
  `pinned_agents` — the count of members whose verdict is `OVERDUE` — the same way
  `cut()` reports `mixed`. That is the fleet-level use: the cut says "these ticks are
  mixed", a liveness cut says "these members are inert".

### 5.4 What is out of scope, by evidence

- **No new threshold, clamp, or guard.** Every component already has more parameters
  than callers.
- **No enabling of the components.** All five are off; a monitor over a component
  nobody enables measures the empty set. DEP-029 is additive and low-urgency for that
  reason.
- **No liveness claim about the safety statistic.** §3.3: a statistic computed through
  the cut cannot separate "recovered" from "stilled".
- **No "eventually".** §1.1: not monitorable.
- **No change to `DelegationGate`'s decision semantics** as part of a monitor — that is
  DEP-030, a separate fix with its own exit question.

### 5.5 Falsifiable questions (exit questions)

1. **Chatter.** On the 200-tick burst workload, with a monitor that restores authority
   the first tick the controller's severity reads ≤ 1.0, how many boost/restore cycles
   occur? Predicted: ≥ 50 in 200 ticks (the restore re-oscillates within a few ticks);
   with a deadline D = 24 the count is 0. *This is the experiment that decides whether
   the deadline form is necessary or merely tidy.*
2. **Cooldown floor semantics.** If `check_and_apply` refreshes `last_tick` only on
   hits that were *not* already at the floor, does a 1-per-tick source's mean
   multiplier over 50 ticks rise above 0.5? Predicted: yes (the source resets every
   window boundary). If yes, "the window is refreshed by the traffic it suppresses" is
   a fixable rate-limiter bug; if no, the floor is the design and only the report
   changes.
3. **Delegation inversion.** Does the 3-outcome flip (MODERATE → OVERCONFIDENT →
   DELEGATE) disappear if the adapt rule acts on `overconfident_risk_threshold`
   instead of `ece_threshold` (i.e. on the decision knob rather than the regime
   boundary)? Predicted: yes, and the direction of the move then matches the docstring
   (delegate less when accuracy is high). DEP-030's exit question.
4. **Threshold decay.** If `AdaptiveThresholdController.tick()` is wired, in a regime
   where the budget is full but nothing is collectable, does the false-GC rate rise
   (threshold falls to 0.79 and GC fires at 79% instead of 85%)? Predicted: yes —
   which is why DEP-032 proposes deciding the direction first, not wiring the call.
5. **Authority from the log.** For a logged damping run, does
   `delta/(signal·confidence)` reproduce `1 − effective_damping()` to within 1e-9 on
   every identical-feedback tick? Predicted: yes for single-feedback ticks; the batch
   path may average, so the test must use one feedback per tick.

---

## 6. Cross-Domain Impact

**Equilibrium / damping.** The measurement that authority is relative to the
configured damping (three axes share `d = 0.40`; `autonomy_safety` keeps 92.5% of a
0.60 base while `sequential_parallel` keeps 52.9% of a 0.30 base) says any "throttled
axes" report must use gain `1 − d`, not `d`. A liveness monitor's `authority` field is
the gain ratio; DEP-021's authority is the intervention-rate ratio — same word, two
measurements, both counterfactual.

**Attention.** One GC observation is the whole evidence, the reachable band is
`[0.79, 0.98]` from a 0.85 base, and the release path is unwired. Before DEP-029 can
report an enforcement-point authority, the threshold controller needs the same
minimum-sample guard the gate has (`min_predictions=10`) — otherwise the monitor's
`authority` is a one-sample estimate and the `SPENT`/`LIVE` verdict inherits the noise
of a single GC.

**Mneme.** The rehearsal scheduler's ceiling is a static saturation, not a liveness
failure; `RehearsalScheduler` has no state and nothing to reset, which is the honest
reason it will be the one component the monitor reports as `LIVE` by construction
(its "authority" is a pure function of the entry) — and the one for which the verdict
is least interesting. The interesting Mneme liveness question is DEP-015/DEP-024's
(does a decay anchor advance), which has already been answered by measurement in
direction 7.

**Praxis / delegation.** DEP-030 is the actionable finding: three *successful*
outcomes at the boundary move the gate from EXECUTE to DELEGATE. The fix direction is
not obvious (the adapt rule may intend the mode change), so the exit question is
stated as a comparison (§5.5 Q3) rather than a prescription. The recovery-time
measurement (68 trials) also gives the dashboard a number to render if it shows the
gate's mode: "weak dimension clears in ~68 trials".

**Safety.** The safety filter's band (`TensionSafetyFilter`, DEP-020) is the safety
side of exactly this pair; `EnvelopeAudit`'s `pinned_while_stable` flag (iteration-044)
is the one place in the tree where a liveness flag already exists — for the *state* at
the boundary, not for the *authority*. The proposed `AuthorityLedger` is the same shape
for the controller side: the flag must be computed outside the controller, from the
record. The safety filter's own authority (`filter_interventions_by_axis`) is what
DEP-021 calls axis authority; do not merge the two names in one payload.

**Sim-to-real / calibration kernel.** The kernel-auto-calibration doc's central
requirement is *excitation design* (Fisher information, fixed-base PACE, SPI-Active) —
which is persistence of excitation by another name: an adaptive calibration that is
not excited stops being identifiable, and its quietness looks like convergence
(§3.2). The liveness question for a calibrating kernel is identical to the damping
one: how long after the transient may the kernel still claim it is learning? A
recovery-deadline statement on the identification error is the sim-to-real form of
`τ ≤ D`.

**Dashboard.** Cell F says five components expose no authority, age or deadline; the
dashboard can render what exists today (effective damping per axis, adapted threshold,
delegation mode, cooldown multiplier) but not the ratio to the configured value, since
the baseline is not in any payload. A future `AuthorityLedger` block would show five
bars: authority, age, deadline, verdict — the same visual grammar as the FLEET CUT
block (label the unit, show the forced case, say what a steady value means).

**Fleet.** `FleetTensionView.cut()` reports tick skew (DEP-026). A liveness cut would
report `pinned` = the number of members whose `OVERDUE` is true — the fleet-level
dual: "these members are on different ticks" vs "these members have stopped acting".
Both are read-side, both need a per-member field to exist first.

---

## 7. Literature

**Monitorability and liveness.**

1. Bauer, A., Leucker, M., Schallhart, C. (2011). Runtime Verification for LTL and
   TLTL. *ACM TOSEM* 20(4). — monitorable ⊃ safety ∪ co-safety, strictly; liveness is
   not monitorable.
2. Bauer, A., Leucker, M., Schallhart, C. (2007). The good, the bad, and the ugly, but
   how ugly is ugly? *RV 2007*. — three-valued semantics on finite prefixes.
3. Bauer, A. (2010). Monitorability of ω-regular languages. arXiv:1006.3638. —
   `G(req → F ans)` has no finite witness of either verdict.
4. "The Infinite, in Finite Time" (2026). arXiv:2608.23096. — hierarchy of
   monitorability notions; liveness as density.
5. "Runtime Verification for LTL in Stochastic Systems" (2025). arXiv:2508.07963. —
   replaces the hard verdict with a probabilistic prediction for liveness.
6. Alpern, B., Schneider, F. B. (1985). Defining liveness. *Information Processing
   Letters* 21(4), 181–185.
7. Manna, Z., Pnueli, A. (1992/1995). *The Temporal Logic of Reactive and Concurrent
   Systems* / *Temporal Verification of Reactive Systems: Safety*. — response
   properties, weak/strong fairness.
8. Dijkstra, E. W. (1974). Self-stabilizing systems in spite of distributed control.
   *CACM* 17(11). — closure vs convergence.
9. Schneider, M. (1993). Self-stabilization. *ACM Computing Surveys* 25(1).

**Runtime assurance, Simplex, recovery.**

10. Sha, L. (2001). Using simplicity to control complexity. *IEEE Software* 18(4),
    20–28.
11. Phan, D. T., Grosu, R., Jansen, N., Paoletti, N., Smolka, S. A., Stoller, S. D.
    (2020). Neural Simplex Architecture. *NFM 2020*, LNCS 12229, 97–114. — reverse
    switching; "avoids frequent back-and-forth switching".
12. Maderbacher, B., Schupp, S., Bartocci, E., Bloem, R., Ničković, D., Könighofer, B.
    (2023). Provable Correct and Adaptive Simplex Architecture for Bounded-Liveness
    Properties. *SPIN 2023*, LNCS 13872, 141–160. — bounded-liveness STL as the spec.
13. Shojaei, A. (2026). Conformal Recovery-Deadline Certificates for Runtime Assurance
    of Adapting Controllers. arXiv:2606.25371. — the distribution-free recovery
    deadline; "a latching shield trips on that transient".
14. Jäger, G., Friedrich, N.-J., Seyffer, N., Cecílio, J., Casimiro, A. (2026).
    Context-dependent Runtime Construction of Safe Regions of Attraction for
    Multi-Candidate Simplex Architectures. arXiv:2610.35040. — hand-back once in a
    contraction ellipsoid.
15. Mehmood, U., Sheikhi, S., Bak, S., Smolka, S. A., Stoller, S. D. Black-box Simplex
    for runtime assurance of autonomous CPS. *NFM*. — Simplex without a white-box
    plant.
16. "Causal Scene Narration with Runtime Safety Supervision for Vision-Language-Action
    Driving" (2026). arXiv:2604.01723. — Simplex with a liveness spec φ₂ and a minimum
    intervention period `Tmin = 20` steps.
17. "Guarantees and Assumptions in Data-Driven Cyber-Physical Systems: A Survey"
    (2026). arXiv:2612.36318. — monitors check assumptions; Simplex switches when they
    fail.
18. "Runtime Assurance Under Measurement Attack" (2026). arXiv:2610.00285. — a
    monitor's guarantee is conditional on what it can observe (2q-sparse
    observability).
19. "Uncertainty Aware Decision Making and Safety Guarantees in Proactive Systems with
    Physical Actuation" (2026). arXiv:2612.15787. — ASIF vs Simplex.
20. "Beyond Component Testing: Validating Agentic AI Systems" (2026).
    arXiv:2607.29405. — runtime observation / anomaly / intervention / recovery /
    assurance-evidence as separate activities.
21. Ames, A. D., Xu, X., Grizzle, J. W., Tabuada, P. (2017). Control Barrier
    Function Based Quadratic Programs for Safety Critical Systems. *IEEE TAC* 62(8). —
    CBFs are safety-only: the liveness side of a CBF-controlled system is not
    certified by the CBF.

**Adaptive control: windup, excitation, bursting.**

22. Åström, K. J., Rundqwist, L. (1989). Integrator windup and how to avoid it.
    *Proc. ACC 1989*, 1693–1698.
23. Åström, K. J., Wittenmark, B. (1995). *Adaptive Control*, 2nd ed. — persistence of
    excitation; dual control.
24. Anderson, B. D. O. (1985). Adaptive systems, lack of persistency of excitation and
    bursting phenomena. *Automatica* 21(3), 247–258.
25. Narendra, K. S., Annaswamy, A. M. (1989). *Stable Adaptive Systems*.
26. Feldbaum, A. A. (1960). Dual control theory. *Avtomatika i Telemekhanika*. —
    probing vs acting as one control problem.

**Distributed liveness and failure detection.**

27. Chandra, T. D., Toueg, S. (1996). Unreliable failure detectors for reliable
    distributed systems. *JACM* 43(2), 225–267. — completeness (liveness) vs accuracy
    (safety).
28. Dwork, C., Lynch, N., Stockmeyer, L. (1988). Consensus in the presence of partial
    synchrony. *JACM* 35(2). — liveness needs a bound; the bound is an assumption.

**Self-adaptive systems and recovery.**

29. Kephart, J. O., Chess, D. M. (2003). The vision of autonomic computing. *IEEE
    Computer* 36(1), 41–50.
30. de Lemos, R., et al. (2013). Software Engineering for Self-Adaptive Systems: A
    Second Research Roadmap. LNCS 7475.
31. Chu, S., Koe, J., Garlan, D., Kang, E. (2024). Integrating Graceful Degradation and
    Recovery through Requirement-driven Adaptation. *SEAMS 2024*. —
    arXiv:2401.09678.
32. D'Ippolito, N., Braberman, V., Kramer, J., Magee, J., Sykes, D., Uchitel, S.
    (2014). Hope for the best, prepare for the worst: multi-tier control for adaptive
    systems. *ICSE 2014*, 688–699. — degradation and enhancement as one mechanism.
33. "Adapting Specifications for Reactive Controllers" — goal/assumption weakening by
    graceful degradation (Imperial College).
34. Weyns, D., et al. (2023). Generative AI for Self-Adaptive Systems: State of the Art
    and Research Roadmap. *ACM TAAS*. — MAPE-K monitor obligations at runtime.

**Internal sources.**

35. `research/safety-constrained-autonomy.md` (direction 6) — the latch (DEP-018), the
    deadband relay, "a liveness monitor that flags damping pinned at max with stable
    windowed std" (its P2 recommendation, never built), and the safety-vs-liveness
    distinction.
36. `research/interference-reconsolidation.md` (direction 7) — the "no interference"
    shape: the component's own metric cannot see the effect.
37. `research/memory-consolidation-theory.md` (direction 5) — the DSR/HL model behind
    the rehearsal ceiling.
38. `iterations/iteration-043-adaptive-damping-latch.md` — DEP-018: the decay branch
    was dead, i.e. liveness was the bug.
39. `iterations/iteration-044-envelope-audit.md` —
    `pinned_while_stable` (the one existing liveness flag, on the state, not the
    authority).
40. `iterations/iteration-048-axis-authority-transfer.md` — the per-axis authority
    ratio this doc's component-level ratio mirrors.

---

## 8. Rating

**Quality: 4/5.** The doc's central claims are each backed by a measured cell and a
pinned test: the monitorability argument is a citation plus a design consequence (the
deadline), the instrument-in-the-loop claim is a measured number (severity 0.7051 at
peak spend), the "no authority anywhere" claim is a `dir()` scan, and the four
failure shapes are tables. What keeps it from 5: the conformal-recovery-deadline idea
is cited but not implemented or even mocked (no empirical coverage claim is made);
the "authority from the audit log" construction (§5.1) is argued from the damping step
formula but only partially measured (no probe cell recovers `1 − d_eff` from
`position_before`/`delta` yet — it is exit question Q5); and the delegation
recovery-time (68 trials) is measured on one synthetic stream, with no statement of
its distribution.

**Publishability: ★★☆ (workshop).** The honest paper is "Liveness monitors for adaptive
agent components: a monitorability argument, a deadline, and a measured audit" — the
argument that liveness monitors are thin because liveness is not monitorable, plus the
observation that the field's deadline form (bounded liveness, recovery deadlines,
reverse switching) is forced by the theory rather than chosen, plus an audit showing
what five real adaptive components do instead of recovering. It is a workshop paper
because the theory is borrowed (Bauer et al., Shojaei), the measurements are one
framework, and the monitor is proposed rather than evaluated against a baseline.

**Contribution: ◆◆◇ (solid).** The transferable items are the deadline-from-trigger
rule, the "the cause is instrumented by the cut" argument with a number, and the
completeness-vs-accuracy inversion (adaptive components construct suspicion without
constructing its lifting). The defects found (DEP-030 sign inversion, DEP-031
self-refreshing window) are worth more to the framework than the monitor itself.
