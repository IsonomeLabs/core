# Direction 13: The retention law of the confidence calibrator — the 200-outcome window is an appendix, the ECE is a lifetime average, and the estimator's own floor is the gate's boundary

**Status**: researched 2027-01-01
**Direction**: 13 of `research-directions.md` (two retention regimes in the calibrator:
all-time bins vs a 200-prediction window)
**Probe**: `examples/calibrator_retention_probe.py` — 7 cells (A–G), read-only, ~2.3 s
**Tests**: `tests/test_calibrator_retention_probe.py` — 35 tests
**Builds on**: direction 12 (`research/cache-coherence-calibration.md` §3.4, §4.2 —
the retention half was deferred to this direction; DEP-059 is the clock fix this
direction was waiting for and it landed in iteration-063),
direction 5 (`research/memory-consolidation-theory.md` — decay as a function of time
and evidence, not a fixed increment), DEP-030 / iteration-053 (the delegation gate's
adapt rule), DEP-058 / iteration-065 (write-once cache revisions)
**Registers**: DEP-060, DEP-061

---

## 0. The question, in one line

> `compute_ece()` / `compute_bias()` read `_bins` (never decayed, unbounded);
> `_predictions` is a `deque(maxlen=200)`; `adjust_weights()` is driven by the
> all-time `bias`. After 5 failures then 250 successes the window holds only
> successes while ECE is `0.030392` over all 255 pairs. **What retention law
> should the calibrator have, and does swapping the estimator change the
> delegation gate's regime transitions (DEP-030)?**

The direction assumed there are **two retention regimes** fighting inside one
object. Measured, there are not. There is **one** regime — an unbounded,
never-decayed histogram — and **one dead store**:

1. **The window is an appendix, not a regime.** `_predictions` is written by
   `record()`, serialized by `to_dict()`, restored by `from_dict()` and read by
   nothing else (cell A, AST attribute counts: `__init__`, `from_dict`,
   `record`, `to_dict`; no metric). `compute_ece`, `compute_mce`,
   `compute_bias`, `calibrate_confidence` and `reliability_diagram` all read
   `_bins` only. "Two retention regimes" is therefore one regime plus a
   200-outcome archive that only persistence reads.
2. **The all-time ECE's detection delay is linear in lifetime.** A calibrator
   that has made *N* well-calibrated predictions at conf 0.9 needs
   **0.125·N** consecutive failures before `compute_ece() > 0.15` — 7 outcomes
   at N=50, 26 at N=200, 126 at N=1000, **626 at N=5000** (cell C). The
   closed form is `k ≥ N/8`: ECE on bin 9 is `|acc − 0.95|` and `acc = 0.9N/(N+k)`
   crosses 0.80 exactly at `k = N/8`. **The more you have been right, the longer
   it takes to notice you are wrong** — a lifetime is not a retention law.
3. **The direction flag and the magnitude are on different clocks.**
   `is_overconfident` (`bias > 0.05`) flips on the **first** failure at any
   lifetime (cell C: `all_time_bias` delay = 1 for N=50/200/1000/5000), because
   the midpoint bias of a perfectly calibrated conf-0.9 predictor is *already*
   exactly 0.05. The gate therefore learns the *direction* on outcome 1 and the
   *severity* on outcome N/8. `cognition/pillar.py` and `mneme` read
   `is_overconfident` directly.
4. **Swapping the estimator changes the gate's flip point by 5.5× at N=1000**
   (126 → 23 outcomes to a MODERATE-risk action flipping EXECUTE → DELEGATE,
   cell D), and flattens the delay: a 200-window or τ=200 decayed estimator's
   delay is 23–36 outcomes regardless of lifetime, while the all-time delay
   grows 24× from N=200 to N=5000. So the answer to the second half is **yes —
   and the gate's thresholds are estimator-specific**, because of (5).
5. **The estimator's own floor is the gate's boundary.** `CalibrationBin`,
   `avg_confidence` is the **bin midpoint**, not the mean recorded confidence.
   A perfectly calibrated predictor at conf 0.9 reports **ECE 0.05** — exactly
   the `WELL_CALIBRATED` boundary (`ece <= 0.05`), which it passes only by
   IEEE luck (`0.04999999999999993`); one extra failure makes it MODERATE
   (cell G). The floor is half a bin width (0.05 for 10 bins) and is 0 at bin
   midpoints (0.55, 0.65, …, 0.95). ECE is also sign-blind inside a bin.

The answer to "what retention law should the calibrator have":

> **Every statistic that gates authority carries an effective sample size and a
> forgetting time constant; decay is expressed in outcomes (or wall time), never
> in lifetime; the all-time histogram is kept for the reliability map only; and
> a drift alarm is a hypothesis test, not a threshold on a decaying mean.**
> Measured, a Bernoulli CUSUM on the same stream alarms in **2 outcomes**
> instead of 626 (cell C).

Two blockers: **DEP-060** (retention: lifetime average, dead window,
one-outcome direction flag, lifetime-counted guard) and **DEP-061** (estimator:
midpoint quantization floor = WELL boundary, sign-blind ECE, float knife-edge).

---

## 1. What was measured

### 1.1 Which store each consumer reads (cell A)

| method | `_bins` | `_predictions` |
|---|---|---|
| `compute_ece` | ✔ | ✘ |
| `compute_mce` | ✔ | ✘ |
| `compute_bias` | ✔ | ✘ |
| `calibrate_confidence` | ✔ | ✘ |
| `reliability_diagram` | ✔ | ✘ |
| `record` | ✔ | ✔ (append) |
| `to_dict` / `from_dict` | ✔ | ✔ (serialize) |

`methods_reading_predictions` = `[__init__, from_dict, record, to_dict]` (AST
attribute names). `CalibrationBin` fields = `[correct, count, lower, upper]` —
no timestamp, no weight, no decay. `to_dict()` serializes both stores
(`bins`, `predictions`) plus `num_bins`, `window_size`, `drift_threshold`,
`evidence_weight`, `child_weight`, `ece_history`, `total_predictions`,
`total_adjustments`.

> Method note: a substring scan of the class source reports 7 methods "reading
> `_predictions`" because `_total_predictions` contains it; the probe counts AST
> attribute names (`self._predictions`), not substrings, and the test pins the
> difference.

### 1.2 The direction-12 stream (cell B: 5 failures then 250 successes at conf 0.9)

| quantity | value |
|---|---|
| total predictions / bin total | 255 / 255 |
| window length | 200 (all successes) |
| all-time ECE / bias | `0.030392` / `−0.030392` |
| window ECE / bias (midpoint, the framework's convention) | `0.05` / `−0.05` |
| window ECE / bias (mean confidence, the textbook convention) | `0.10` / `−0.10` |
| window says underconfident (mean) | yes (`−0.10 < −0.05`) |
| all-time says underconfident | no |
| all-time declares WELL_CALIBRATED | yes (0.030392 ≤ 0.05) |
| window (midpoint) declares WELL_CALIBRATED | no (`0.050000000000000044 > 0.05`) |

The two stores disagree, but under the framework's own midpoint convention the
disagreement is muted to the *threshold*: `−0.05` is not `< −0.05`, so the
window's bias never crosses the flag, while the textbook estimator would report
`−0.10`. Switching the convention moves a statistic across a gate threshold.

### 1.3 Detection delay after a regime change (cell C)

Stream: *N* outcomes at conf 0.9 with 90 % accuracy (well calibrated), then
every outcome a failure at conf 0.9. Delay = outcomes until the statistic
crosses its gate threshold (`ECE > 0.15`, `bias > 0.05`).

| estimator (convention) | N=50 | N=200 | N=1000 | N=5000 | growth N200→N5000 |
|---|---|---|---|---|---|
| **all-time ECE** (prod) | 7 | 26 | **126** | **626** | **24.1×** |
| all-time bias (`is_overconfident`) | 1 | 1 | 1 | 1 | 1.0× |
| window 200 ECE (midpoint) | 7 | 23 | 23 | 23 | 1.0× |
| window 200 ECE (mean) | 11 | 33 | 33 | 33 | 1.0× |
| decayed τ=200 ECE (midpoint) | 6 | 15 | 23 | 24 | 1.6× |
| decayed τ=200 ECE (mean) | 9 | 24 | 36 | 36 | 1.5× |
| Bernoulli CUSUM alarm (p0=0.1→p1=0.8, α=0.01, h=log(95)) | 2 | 2 | 2 | 2 | 1.0× |

- `all_time_delay_fraction_of_lifetime` = 0.14 / 0.13 / 0.126 / 0.1252 → N/8.
- A decayed estimator with τ=200 has an **effective sample size of 400**
  (`(1+α)/(1−α)`), whatever the lifetime.
- N=50 is inside the window, which is why the windowed rows equal the all-time
  rows there: a window is only a bound once the stream is longer than it.

### 1.4 The delegation gate's transitions under each estimator (cell D, N=1000)

`DelegationGate(calibrator=…)`, MODERATE-risk `Action`:

| | prod (all-time ECE) | windowed (same midpoint convention, reads the 200-deque) |
|---|---|---|
| before | mode WELL_CALIBRATED, EXECUTE, ECE 0.05 | same |
| outcomes to ECE > 0.15 | 126 | 23 |
| outcomes to mode flip | 126 | 23 |
| outcomes to action flip EXECUTE → DELEGATE | 126 | 23 |
| after | OVERCONFIDENT / DELEGATE, ECE 0.77 | OVERCONFIDENT / DELEGATE, ECE 0.95 |
| risk-threshold adapt rule moves | never | never |

**Ratio 5.5×.** The adapt rule (DEP-030) is driven by delegated outcomes, so it
never moves in this stream — the regime transition is entirely the ECE
threshold.

### 1.5 Recovery (cell E): the same asymmetry in the other direction

After poisoning (bad regime long enough for each estimator to cross 0.15), feed
well-calibrated outcomes again; count outcomes to `ECE ≤ 0.05`
(WELL_CALIBRATED):

| lifetime | window | decayed τ=200 | all-time |
|---|---|---|---|
| 200 | 200 | 1178 | not reached in 2,000 |
| 1000 | 200 | 1178 | not reached in 4,000 (0.1167 at the horizon) |
| 5000 | 200 | 1208 | not reached in 20,000 (0.1167 at the horizon) |

The window recovers in exactly one window. The decayed estimator needs ~1178
outcomes because `ECE ≤ 0.05` is the boundary its accuracy approaches
asymptotically (a knife edge again, §3.4). The all-time estimate does not
recover at all inside the measured horizon: for N=1000 it is still at ECE
0.155882 after 2000 good outcomes (above the 0.15 gate boundary) and 0.1167 at
the 4,000-outcome horizon — never back to WELL_CALIBRATED (≤ 0.05). **How long
you were good before you were bad determines how long you stay classified
bad.**

### 1.6 Restart (cell F)

`to_dict()` → `from_dict()`: bins, window and ECE all survive (1,300
predictions, window 200, ECE `0.257692` both sides, mode OVERCONFIDENT,
MODERATE action DELEGATE, payload 3,568 B). A restart does not reset retention.
Combined with §1.3, *the poison is durable and the recovery is not*.

### 1.7 The estimator's own floor (cell G)

| stream | ECE | MCE | mode |
|---|---|---|---|
| perfectly calibrated at conf 0.9 (90 % accuracy, 1000 outcomes) | 0.05 | 0.05 | WELL_CALIBRATED |
| same + 1 failure | 0.058028 | — | MODERATE |
| accuracy = bin midpoint 0.95 (conf 0.9) | 0.0 | 0.0 | WELL_CALIBRATED |

Sweep of perfectly calibrated predictors, conf 0.51 → 0.99: ECE is 0.0 at
0.55/0.65/0.75/0.85/0.95 and 0.05 at 0.60/0.70/0.80/0.90; **max ECE of a perfect
predictor = 0.05 = half a bin width**. The float values differ by arithmetic
path: the in-class computation gives `0.04999999999999993` (≤ 0.05, passes) while
the window estimator's path gives `0.050000000000000044` (fails). Whether a
perfect predictor is "well calibrated" is decided in the 16th digit.

---

## 2. Method

`examples/calibrator_retention_probe.py`, 7 cells, read-only, ~2.3 s, no
`time.sleep`, no monkeypatching:

- **A** — AST attribute counts per method (`self._bins`, `self._predictions`),
  `CalibrationBin` fields, `to_dict()` keys.
- **B, C, D, E** — the real `ConfidenceCalibrator` and the real `DelegationGate`
  driven by deterministic streams (`record(0.9, (i % 10) < 9)`), with four
  probe-local estimators over the *same* stream: `WindowEstimator(window=200)`
  and `DecayedEstimator(τ=200)`, each in both conventions (`midpoint=True`
  = the framework's `avg_confidence`; `midpoint=False` = mean recorded
  confidence). The decayed estimator is maintained in closed form (per-bin
  weights multiplied by `e^{−1/τ}` per outcome; `n_eff = (1+α)/(1−α)`).
- **C** — `CusumAlarm`: Bernoulli CUSUM, LLR `log(0.8/0.1)` per miss,
  `log(0.2/0.9)` per hit, `h = log(0.95/0.01)`, reference p₀ = 0.1 (the miss
  rate of a well-calibrated conf-0.9 predictor).
- **D** — `WindowedCalibrator(ConfidenceCalibrator)` overrides `compute_ece` /
  `compute_bias` to read `_predictions` (same midpoint convention, only
  retention differs) and is attached to a real gate.
- **F** — `to_dict()` → `from_dict()` round-trip, then `check()`.
- **G** — perfect predictors, one-failure perturbation, midpoint sweep.

Tests (`tests/test_calibrator_retention_probe.py`, 35) pin every number in §1
cell by cell; the fixture scope is module, so the whole file runs in ~2.1 s.

---

## 3. Deep analysis

### 3.1 "Two retention regimes" is a naming error, and it is the good kind of error

`ConfidenceCalibrator` holds a sliding window and an all-time histogram. The
window *would* be the natural estimator for "is the calibrator still good"; it
is instead the store nobody reads. So the framework has no recent-evidence
statistic at all: the only number that can gate authority (`compute_ece`) is
the lifetime average of a stream that never forgets, and the only windowed data
it keeps is for serialization.

Why this matters beyond the calibrator: a dead store is worse than an absent
one, because it **documents an intention that no code honours**. Any reviewer
reading `window_size: int = 200` and "sliding window" in the docstring (§
`__init__`) will believe the calibrator has a recent-accuracy estimator. The
probe's cell A is the cheapest possible falsification: count AST attribute
reads, not substrings.

### 3.2 The delay law: N/8, and why a lifetime average cannot be fixed by a threshold

On bin 9 (conf 0.9), `ECE = |acc − 0.95|`. After *N* correct outcomes at 0.9
accuracy and *k* failures, `acc = 0.9N/(N+k)`. Crossing the gate's 0.15 boundary
requires `acc ≤ 0.80` → `k ≥ N/8`. Measured delay: 7, 26, 126, 626 for
N = 50, 200, 1000, 5000 → fractions 0.14, 0.13, 0.126, 0.1252 (the residual is
the 0.05 starting bias, §3.4).

Three consequences:

- **The gate's sensitivity is a function of age, not of the agent.** A
  freshly-started agent (N=50) is flagged after 7 failures; the same agent
  after 5,000 well-calibrated predictions needs 626 — more failures than its
  *recent* window even contains. The framework de-tunes its own safety channel
  as the agent demonstrates competence.
- **No threshold repairs this.** Lowering 0.15 to 0.10 halves the delay (to
  ~N/15) and doubles the false-alarm rate on a perfectly calibrated stream,
  because the estimator's own floor is 0.05 (DEP-061). The problem is the
  retention, not the number.
- **Thresholds are estimator-specific.** A window or decayed ECE reads 23–36
  outcomes for the same change at any lifetime. Moving to one of them without
  re-deriving 0.05/0.15 silently changes the gate's meaning — 0.15 on a
  windowed midpoint ECE is a much weaker test than 0.15 on a lifetime average
  (measured: it fires 5.5× sooner).

### 3.3 Two clocks inside one flag

`is_overconfident` is `compute_bias() > 0.05`. For a perfectly calibrated
conf-0.9 predictor, `bias = midpoint − accuracy = 0.95 − 0.90 = 0.05` — exactly
the threshold, so the flag is `False` by 1 ulp and `True` on the first failure
(*any* lifetime; cell C column `all_time_bias` = 1). `cognition/pillar.py` (3
call sites) and `mneme/hierarchical.py` (2) read `is_overconfident` directly as
a metacognitive signal, and the delegation gate reads it to pick the direction
of OVERCONFIDENT vs UNDERCONFIDENT.

So the *direction* signal is a one-outcome detector — noise-triggered — while
the *severity* signal (ECE) is an N/8 detector. A single failure on top of 5,000
perfect predictions flips `is_overconfident` True and pushes "overconfident"
downstream, while the ECE-backed gate still says WELL_CALIBRATED and the agent
keeps executing. Two components, two answers, from one failure.

This is the mirror image of DEP-030 (the adapt rule acted on the regime
boundary instead of the decision knob): here the *direction* bit acts on the
noise and the *magnitude* bit acts on the lifetime.

### 3.4 The midpoint convention: a 10-bin histogram is a 0.05-resolution instrument

`CalibrationBin.avg_confidence` returns `(lower + upper)/2`, documented as
"Midpoint confidence for this bin". Consequences measured in cell G:

- A perfectly calibrated predictor's ECE is bounded below by its distance to
  its bin's midpoint: 0.0 at 0.55/0.65/…/0.95, 0.05 at 0.60/0.70/…/0.90. The
  **floor is half a bin width (0.05 for 10 bins)** and it is *independent of the
  data*: adding 100,000 samples does not reduce it.
- That floor equals the `WELL_CALIBRATED` boundary (`ece <= 0.05`). A perfect
  predictor at a bin edge sits exactly on it: whether it is WELL_CALIBRATED or
  MODERATE is decided by float summation order (`0.04999999999999993` vs
  `0.050000000000000044`). **One failure is enough to leave WELL_CALIBRATED**
  (cell G: `outcomes_to_leave_WELL_CALIBRATED = 1`).
- ECE is **sign-blind** inside a bin: `|0.90 − 0.95| = |1.00 − 0.95|`. Accuracy
  0.90 and accuracy 1.00 report the same ECE (0.05); only `bias` carries the
  sign. A single number that cannot distinguish over- from under-confidence is
  being used to select *which* risk threshold the gate applies (OVERCONFIDENT →
  MODERATE-risk, UNDERCONFIDENT → HIGH-risk), via a separate, noise-triggered
  flag (§3.3).
- 0.05 is also the midpoint-bias floor, so `|bias| > 0.05` is "one failure
  beyond perfect" — a threshold with no margin.

The textbook ECE (mean recorded confidence per bin; Guo et al. 2017) has no
such floor — it is estimated from the same counts with the empirical mean, at
the cost of storing per-bin confidence sums. The framework already stores the
window (which has the confidences), so the mean-confidence estimator is
available without a new field; it just is not the one used.

### 3.5 What a retention law looks like

The proposals in §5 give a checkable set; the reasoning is:

1. **Two quantities, two laws.** The *reliability map* (`calibrate_confidence`,
   `reliability_diagram`) is allowed to be a lifetime map: it answers "what does
   confidence 0.85 mean for this agent historically". The *health statistic*
   (ECE, bias, mode) answers "is it still true *now*" and must forget. Today
   one histogram answers both, so the map is fresh and the health statistic is
   stale.
2. **Effective sample size is part of the statistic.** A windowed estimator
   over 200 outcomes after an empty window reports ECE 0.0 → `WELL_CALIBRATED`
   (cell D, `windowed_ece_looks_perfect`). The gate's guard is
   `total_predictions < 10` — a **lifetime** count — so a calibrator with 500
   lifetime predictions and *zero* recent outcomes passes it and would report
   perfect calibration on no evidence. Any move to a windowed or decayed
   estimator must move the guard to the estimator's `n_eff` (200 for a window,
   400 for τ=200), or the guard becomes a lie.
3. **A drift alarm is a test, not a mean.** The CUSUM fires in 2 outcomes on
   the same stream where the ECE threshold takes 626. A mean must move; a
   likelihood ratio accumulates. Direction 12 §4.2 already recommends an
   anytime-valid monitor (Farran 2026) for the cache side; the same object,
   fed the calibrator's outcome stream, is the missing alarm here.
4. **Recovery is a separate budget.** The window recovers in one window; a
   decayed estimator approaches a knife-edge bound asymptotically (1178
   outcomes to `≤ 0.05`); the all-time estimate does not recover in 2000. If
   the framework keeps a lifetime map for the reliability diagram, there must
   be an explicit *hysteresis* rule for promotion back to WELL_CALIBRATED from a
   windowed statistic, not from the lifetime one.
5. **Decay in outcomes is not decay in time.** Direction 5's law is time *and*
   evidence. A calibrator that receives no outcomes keeps its last ECE forever
   (direction 12 §3.4) — τ in outcomes says nothing about wall-clock staleness.
   A time term belongs in the same statistic (`n_eff(t)` shrinking when
   outcomes stop), or an age is carried and the gate reads it. This direction
   did **not** measure time-based decay (see §8).

---

## 4. Cross-Domain Impact

### 4.1 Metacognition: a confidence estimator without a horizon cannot be
### both stable and responsive

The classical result for any estimate of a running process is the
bias-variance/bias-responsiveness trade-off: an average with *n* observations
has responsiveness `1/n` and lag `n`. A lifetime average has a lag equal to the
number of outcomes ever seen; a decayed estimator has lag `τ` and effective
sample `2τ`. The framework picked the lifetime average *and* a window it does
not read, so it has the lag without the boundedness and the boundedness without
the read. The metacognition pillar (`metacognition.py` reads `compute_ece` for a
metacognitive score, `100·(1 − ECE)`) therefore reports a *lifetime* score that
looks better the longer the agent has been good, and a *current* score would be
a different object.

### 4.2 Delegation and authority: the threshold is a function of the estimator

DEP-030 established that the delegation gate's adapt rule must move the decision
knob, not the regime boundary. This direction adds the other half: the regime
boundary itself is a number in the units of an estimator that is not specified
anywhere. `ece_threshold = 0.15` is "15 % average calibration error of an
unbounded midpoint-binned histogram". Measured, the same 0.15 on a 200-window
midpoint ECE fires 5.5× sooner and does not depend on lifetime, and on a
mean-confidence ECE the *perfect* baseline is 0.0 rather than 0.05 (so the
effective margin is different again). **A threshold without a named estimator is
not a policy**; the fix has to move the threshold with the estimator, or the
gate change is a tuning change dressed as a bug fix.

### 4.3 Calibration measurement (the ML literature) already knows these
### instrument defects — and would not accept them

ECE with equal-width bins is known to be binning-sensitive and to be gameable
(Nixon et al. 2019; Vaicenavicius et al. 2019); a histogram estimator with the
bin midpoint as "confidence" is the crudest variant, and its quantization floor
is exactly what those papers measure. The remedy in the literature is either
more bins (which halves the floor and quadruples the per-bin n needed — not a
fix with a fixed window), adaptive binning (Naeini et al. 2015), or a
kernel/spline estimator (Gupta et al. 2021) which has no floor and no bins. For
a framework that wants a *gate*, thresholded/adaptive ECE (Nixon et al.) is the
closest published convention. In other words: the framework's instrument is
coarse in a way the field has quantified, and using a coarse instrument to gate
authority means the gate's resolution (0.05) is also its margin.

### 4.4 Change detection: the tool for this is 70 years old and does not average

CUSUM (Page 1954), EWMA charts (Roberts 1959), drift detectors over streams
(Gama et al. 2014; ADWIN, Bifet & Gavaldà 2007), and sequential likelihood-ratio
tests (Kifer et al. 2004) all separate "what changed and when" from "what is the
current average". A framework that gates delegation on a drifting mean is using
the wrong class of instrument for the *transition* question — and the
delegation gate's question ("may this agent act alone, now?") is a transition
question. The measured 2-vs-626 gap is not a tuning gap; it is two different
instrument classes.

### 4.5 Biology / memory consolidation (direction 5, DEP-014)

The same finding appears in Mneme: decay must be time- and evidence-dependent.
The calibrator is the second place in the framework where a statistic is
accumulated forever: DEP-014 (Mneme's exponential decay with a fixed rehearsal
multiplier) was the first. A single *retention policy object* shared by both
(decimal τ, n_eff, evidence clock) would be the cross-pillar unification — and
would make the same bug impossible to reintroduce in a third pillar.

---

## 5. Design sketch

### 5.1 Rules (each checkable)

- **R1** No metric that gates behaviour may be a lifetime average. `compute_ece`
  / `compute_bias` either become decayed/windowed, or a second
  `current_ece(window=…)` is added and the gate reads the current one.
- **R2** Every retention-bearing statistic reports its effective sample size,
  and a gate refuses to act when `n_eff < n_min` (the guard moves from
  `total_predictions` to the estimator's count).
- **R3** `avg_confidence` is the mean of the recorded confidences for the bin
  (textbook ECE), or the midpoint convention is documented as the estimator with
  an explicit floor and the `WELL_CALIBRATED` boundary is set above it. A
  perfect predictor must not be one failure from MODERATE.
- **R4** ECE and bias are never read separately to make one decision
  (magnitude from one clock, direction from another): a single
  `calibration_state(n_eff, ece, bias, tau)` object, or the gate composes them.
- **R5** A regime *transition* is detected by a hypothesis test (CUSUM/e-process
  on the outcome stream), not by a threshold on a mean; alarm and changepoint
  are separate fields (direction 12 §4.2).
- **R6** Decay is expressed in outcomes **and** time: a calibrator that stops
  receiving outcomes loses confidence, not only accuracy evidence.
- **R7** The all-time histogram is kept for the reliability map
  (`reliability_diagram`, `calibrate_confidence`) and is *not* an input to the
  gate mode. One store, two consumers, two laws — enforced by two accessors.
- **R8** Recovery (promotion back to WELL_CALIBRATED) is hysteresis: promoted
  on the current statistic after `n_eff ≥ n_min` good outcomes, demoted
  immediately on the alarm.

### 5.2 Smallest first step that is honest

Probe-local first (this direction's own measurements make it a 20-line change):
add `compute_ece(window=…)` / `compute_bias(window=…)` reading `_predictions`
(same midpoint convention), leaving `compute_ece()` all-time and unchanged, and
one `n_eff` property (`len(_predictions)`), then have `DelegationGate`'s
`compute_calibration_mode` use the windowed pair *and* the guard
`n_eff < min_predictions`. Measured expectation: at N=1000 the mode flips after
23 outcomes (was 126), the delay stops growing with lifetime, and a fresh
calibrator with an empty window is UNCALIBRATED rather than WELL_CALIBRATED.

Second step (separate change, DEP-061): the midpoint → mean-confidence
estimator, and the 0.05 boundary re-derived (with the mean convention a perfect
predictor is 0.0, so `WELL_CALIBRATED ≤ 0.05` stops being a knife edge;
`0.15` should be re-chosen against the new convention, not carried over).

Third step (separate, needs a decision): the CUSUM / anytime-valid alarm on the
outcome stream, as an *additional* exponent on the gate (alarm → delegate until
re-calibrated), not a replacement for the mode.

### 5.3 What not to do

- **Do not just shrink the window.** 200 outcomes at 10 bins is 20 per bin
  nominally; at conf 0.9 only one bin is populated (20 outcomes) — a window of
  200 makes ECE 0.05 quantised and noisy, and the delay would still be 23
  outcomes. Shrinking to 50 makes the noise worse and the floor the same.
- **Do not use the mean-confidence estimator as a drop-in for the gate** before
  re-deriving thresholds: a perfect predictor's ECE moves 0.05 → 0.0 and every
  borderline agent's mode changes. (Measured: window mean 0.10 vs midpoint 0.05
  on the same stream, cell B.)
- **Do not raise `num_bins`** to lower the floor: the floor is `0.5/num_bins`
  but per-bin n falls as `1/num_bins`; at 10 bins a 200-window already populates
  one bin.
- **Do not make the alarm the only gate.** A CUSUM fires on a 1-outcome change
  (measured 2 outcomes) and would delegate on noise; it detects *change* — the
  mode/threshold should still be the magnitude (from the current statistic).
- **Do not wire this into `adjust_weights`** in the same change: the weight
  adaptation reads bias, and re-basing it on a decayed bias is a separate
  behavioural change with its own exit question (`is_overconfident` feeding
  pillar/mneme).
- **Do not add a second "window" store** — one already exists and is serialized;
  read it.

---

## 6. Registered defects

| ID | Blocking | Scope |
|---|---|---|
| **DEP-060** | The gate's detection delay grows as N/8 with lifetime; the 200-outcome window is written and serialized but read by no metric; `is_overconfident` flips on 1 failure at any lifetime while ECE needs N/8; the UNCALIBRATED guard counts lifetime predictions | correctness of the authority channel; the retention half of direction 12 §3.4 |
| **DEP-061** | The ECE estimator is a 10-bin histogram scored against bin midpoints: a perfectly calibrated predictor reports ECE 0.05 = the WELL_CALIBRATED boundary (float-knife-edge, one failure from MODERATE); the floor is half a bin width; ECE is sign-blind inside a bin | measurement quality of the gate's only magnitude channel |

Both registered in `dependency-tracker.md` with evidence, exit questions and
detection lines from this probe.

---

## 7. Roadmap

- **P0 (read-only, this direction)** — measured, pinned, no production change.
  Done: probe + 35 tests.
- **P1 (DEP-060, small)** — `compute_ece(window=…)` / `compute_bias(window=…)`
  over the existing `_predictions` + `n_eff`; gate reads the windowed pair and
  guards on `n_eff`. Exit question: at N=1000, does the mode flip drop from 126
  to 23 outcomes and stop growing with lifetime, without changing any mode for
  a stream shorter than one window? Predicted: yes (measured in cell D's
  probe-local twin).
- **P2 (DEP-061, medium, needs a threshold decision)** — mean-confidence
  estimator (per-bin confidence sums), re-derived WELL/MODERATE boundaries,
  `is_overconfident` threshold with a margin (bias compared to a noise band,
  not 0.05). Exit question: for a perfectly calibrated predictor at conf 0.9,
  does ECE become 0.0 and does 1 failure leave it WELL_CALIBRATED? Predicted:
  yes with the mean convention.
- **P3 (needs a policy decision)** — the drift alarm (CUSUM or anytime-valid
  e-process) as an extra delegation exponent, with alarm/changepoint fields;
  the mode stays magnitude-driven. Exit question: at a 0.9→0.2 accuracy drop at
  N=5000, does the alarm fire within 10 outcomes and does the gate delegate
  without waiting for ECE? Predicted: yes (CUSUM fires in 2).
- **P4 (unification, direction 5)** — one retention-policy object (τ, n_eff,
  evidence clock, decay-in-time) shared with Mneme (DEP-014); a third pillar
  cannot then invent a lifetime average again.

---

## 8. What this probe did not do / negative results

- **No time-based decay was measured.** All streams are in outcomes; the
  calibrator has no wall-clock field, so `n_eff(t)` for a silent calibrator is
  an analytic claim in §3.5, not a measurement. (Direction 12 §3.4 measured the
  related fact that a silent calibrator keeps its ECE forever.)
- **No Beta-Bernoulli / credible-interval estimator.** Direction 5's
  posterior-per-bin was not implemented here; the decayed estimator (τ=200) is
  the simpler forgetting law and already shows the needed property.
- **No decayed-estimator gate run.** Cell D swaps in a windowed calibrator, not
  a decayed one; the decayed numbers in cell C are estimator delays, not gate
  transitions. The τ=200 delay (23–24) is close to the window's, so the gate
  result is expected to be similar, not measured.
- **`adjust_weights` was not profiled for its reaction to a decayed bias.**
  The rule reads `is_overconfident` → all-time bias; with the present
  one-failure flip this is a distinct defect (DEP-060, the direction bit) not
  exercised here beyond counting its delay.
- **`calibrate_confidence` is not measured.** It interpolates between populated
  bins (`count >= 3`) from the all-time histogram; a windowed or decayed map
  would change its output, and that is a calibration-map question (R7), not a
  gate question.
- **The 0.05 float knife-edge was reproduced but not explained to the last
  bit** — the two sums differ in order of the 10 bin terms; the test pins the
  two repr strings rather than deriving them.
- **Window size was not swept** for the windowed estimator. 200 was chosen
  because that is what the class already keeps; a sweep would trade noise
  against delay.
- **Negative result (fairness)**: at N=50 (< window), the windowed and all-time
  delays are the same (7) because the window has seen everything. A window is a
  bound only for streams longer than the window — and the probe's "delay stops
  growing" claim is about N ≥ 200.

---

## 9. Literature

- **Guo, Pleiss, Sun & Weinberger (2017)**, *On Calibration of Modern Neural
  Networks*, ICML — defines ECE and MCE with equal-width bins and the weighted
  per-bin error; the estimator the framework implements. The mean-confidence
  convention and the midpoint shortcut are both in this lineage.
- **Nixon, Dusenberry, Zhang, Tran & Liu (2019)**, *Measuring Calibration in
  Deep Learning*, ICML Workshop — ECE is sensitive to binning and gameable;
  proposes adaptive/thresholded/class-conditional variants. The relevant
  precedent for a *gate*: thresholded ECE.
- **Vaicenavicius, Widmann, Andersson & Lindsten (2019)**, *Evaluating Model
  Calibration in Classification*, AISTATS — binning estimators are biased;
  kernel estimators remove the bin resolution floor.
- **Naeini, Cooper & Hauskrecht (2015)**, AAAI — Bayesian binning into
  quantiles (BBQ): adaptive bins instead of equal width.
- **Kull, Silva Filho & Flach (2019)**, AISTATS — Beta calibration: a
  parametric map instead of a histogram.
- **Gupta, Kaur, Ghosh & Li (2021)**, *Calibration of Neural Networks using
  Splines* — smooth, floor-free estimators.
- **Minderer et al. (2021)**, NeurIPS — *Revisiting the Calibration of Modern
  Neural Networks*: in-distribution calibration improves with scale but
  robustness under distribution shift does not follow; drift, not the
  in-distribution average, is where the risk sits.
- **Ovadia et al. (2019)**, NeurIPS — *Can You Trust Your Model's Uncertainty?*:
  calibration degrades under shift; a static average is not a safety claim.
- **Page (1954)**, Biometrika — continuous inspection schemes: the CUSUM.
- **Roberts (1959)**, Technometrics — control charts (EWMA); exponentially
  weighted estimators of a drifting mean.
- **Bifet & Gavaldà (2007)**, SIAM — ADWIN: adaptive windowing for drift.
- **Kifer, Ben-David & Gehrke (2004)**, PODS — *Detecting Change in Data
  Streams*: sequential likelihood-ratio tests with a false-alarm bound.
- **Gama, Žliobaitė, Bifet, Pechenizkiy & Bouchachia (2014)**, ACM Computing
  Surveys — *A Survey on Concept Drift Adaptation*: decay and detection are
  separate subproblems.
- **Farran (2026)** — anytime-valid monitors over an unbounded stream (as cited
  in direction 12 §4.2): the alarm class this direction measures the speed of.
- **Internal**: direction 5 (`memory-consolidation-theory.md` — time- and
  evidence-dependent decay, DEP-014), direction 12
  (`cache-coherence-calibration.md` §3.4 two stores, §4.2 anytime-valid,
  DEP-056/059), DEP-030 / iteration-053 (gate adapt rule), iteration-052/058/065
  (cache revisions, TTL wall clock, write-once), `iterations/iteration-060` (the
  CLI surface probe's AST measurement style).

---

## 10. Reproducibility

```bash
python examples/calibrator_retention_probe.py          # 7 cells, ~2.3 s
python examples/calibrator_retention_probe.py --cell C # one cell
python -m pytest tests/test_calibrator_retention_probe.py -q   # 35 passed
```

Measured on the tree at iteration-065 (commit `d96b26b`), Python 3.11.15,
3,685-test suite green except the env-only `mujoco` failure.

---

## 11. Assessment

**Quality: 4/5.** The probe answers the direction's two questions with
closed-form numbers (delay = N/8 measured at four lifetimes; 5.5× gate flip
change under an estimator swap) and it found two things the direction did not
ask for but that dominate the answer: the 200-outcome window is read by no
metric (so there were never two regimes), and the bin-midpoint convention puts
a perfectly calibrated predictor's ECE *at* the gate's WELL_CALIBRATED boundary
(so the estimator, not the data, decides the mode). The retention-law
recommendation is concrete and checkable (R1–R8).

**Publishability: ★★☆ (workshop)** — as a systems/measurement paper: "a
lifetime-average calibration gate: delay grows with age, the window is dead, and
the estimator's floor is the threshold". The general claim (lifetime averages
are the wrong instrument for an authority gate) is well established; the value
is the measured anatomy and the closed-form delay law.
**Contribution: ◆◆◇** — a real defect pair with measured exit questions, not a
new method.

**What would raise it to 5**: a P1 implementation measurement (the windowed
gate in production code, before/after on a realistic outcome stream with false
alarm rates), and the time-decay half (a silent calibrator's n_eff(t)), which
this probe could not measure because the class has no clock.
