# Direction 10: Temporal credit assignment across ticks — the outcome that is credited forever

**Status**: researched 2027-01-01
**Direction**: 10 of `research-directions.md` (temporal credit assignment across ticks)
**Probe**: `examples/credit_assignment_probe.py` — 6 cells, read-only
**Tests**: `tests/test_credit_assignment_probe.py` — 18 tests
**Builds on**: direction 8 (`research/liveness-monitors-adaptive-components.md`, DEP-031),
direction 9 (`research/resume-fidelity.md`, DEP-025 event identity),
iteration-023 (outcome learning loop), iteration-053 (DEP-030)
**Registers**: DEP-041, DEP-042, DEP-043

---

## Summary

The direction asks: *an outcome (execution success, recall hit, GC effectiveness)
is observed ticks after the signal that caused it — what attributes the outcome to
the right cause at the right time?* Measured on the framework's own loop, the answer
is: **one outcome is never attributed to a tick. It is attributed to every tick
after it, until the next outcome arrives.**

**1. One `ExecutionReport` is re-processed on every tick, forever.** `IsonomeAgent.tick()`
calls `_process_execution_outcomes()` at step 5; the method reads
`praxis.last_report` and never consumes it. `_last_report` is written in
`PraxisPillar._run_execution_batch` and cleared nowhere. Therefore one batch of 5
successful actions in tick 1 produces, in each of the next 20 idle ticks, **3
`adjust_default` writes, 2 calibrator records and 1 task-type observation** — a
**21× credit multiplier** at 20 ticks, unbounded until the next execution replaces
the report (cell B, F). With the default success branch the set point of
`verify_execute` travels 0 → **+1.0 (the clip) in 55 idle ticks** on the strength of
one successful batch, and `autonomy_safety` moves +0.18 and `explore_exploit` +0.15
in 20 (cell B). A failing batch walks the same axes the other way, per tick, at
−0.4 / −0.2 / −0.15 × `learning_rate`. There is no "consume" step and no idempotence
key: **a homeostat that learns from outcomes the way this one does has no finite
horizon between consequences.**

**2. The two channels from one outcome arrive on different ticks.** The execution
happens in step 4 (signal routed in step 3, processed in step 4). Its `Feedback`
is drained at step 1 of the *next* tick, so the axis **position** moves one tick
after the execution. Its report is read at step 5 of the *same* tick, so the
**set point** moves zero ticks after. The snapshot returned by `tick()` is taken in
step 2 — before both — so the returned snapshot is stale by one tick for the set
point (cell A: engine default −0.391, snapshot default −0.400 after the execution
tick). Nothing in the loop treats these as two clocks; nothing records which tick a
given outcome belonged to.

**3. The calibrator's "prediction" is the outcome, reflected back.** For a batch,
`_process_execution_outcomes` records

```
calibrator.record(predicted_confidence = success_rate, actual_success = True)
for each failed action: calibrator.record(0.8, False)
reasoning.calibrate(predicted_confidence = success_rate,
                    actual_success = success_rate >= 0.8)
```

so the prediction is computed *from* the outcome (cell C). A batch with
`success_rate = 0.0` writes **both** `(0.0, True)` and `(0.0, False)` in the same
tick into the same calibrator: the 0.0 bin ends at count 2, accuracy 0.5, i.e. the
two labels cancel. A success-only batch records `(1.0, True)` and leaves ECE at
0 → "perfectly calibrated" by construction. The honest channel — CognitionPillar's
`evaluate_result` signal, which takes a confidence *reported before* the outcome —
has **0 production emitters**; only three tests construct it. And the calibrator
channel is gated on `total_predictions > 0`: a cold agent's calibrator receives
**0 predictions forever** from execution while the set point drifts 21× anyway
(cell C, `cold_start`). Calibration's only teacher is itself.

**4. The adaptive controllers are clocked by feedback events, not by ticks.**
`AdaptiveDampingController.on_feedback` is called only from `apply_feedback` /
`apply_feedback_batch`, and `FeedbackCooldownManager.check_and_apply` receives
`engine._feedback_count` (the feedback ordinal) as its `tick` argument. Measured:
damping boosted to **0.95** stays at 0.95 after **50 agent ticks with no feedback**
and needs **22 stable feedback events** to return to base (cell D); a cooldown
multiplier pinned at **0.01** stays at 0.01 after total silence and resets to 1.0
only after **6 feedback events on another axis** (cell D). So "a tick of silence"
is not a unit of time in either component; DEP-031's "6 ticks of silence" exit is
really "6 events of feedback elsewhere".

**5. The task-type profile converges on the drift, then un-converges.** One outcome
becomes **41 observations** of the `analysis` profile in 40 idle ticks (cell E).
`is_converged` flips True at observation 3 (idle tick 2, ratio 0.01139), stays True
while the set point is being dragged, and flips back to False at idle tick 13
(ratio 0.056949 by observation 15, 0.15566 by 41). The profile's convergence test
is a drift meter in disguise: it converges because the observations are nearly
identical *per tick*, and then de-converges as the linear drift outgrows 0.05.
The set-point nudges the profile is meant to learn are being applied to the
profile's own input.

**6. What to build (read-only first, small).** Three separable changes, in priority
order:

| # | Fix | Scope | DEP |
|---|---|---|---|
| 1 | **consume-once**: `ExecutionReport` gets an identity (`report_id` / execution counter); `IsonomeAgent` keeps `_last_consumed_report_id` and step 5 no-ops on a report it already processed; `_last_report` is *not* cleared (inspection, dashboard) | 3 lines + tests | DEP-041 |
| 2 | **an honest label**: `ExecutionReport` carries `predicted_confidence` captured at planning time; the calibrator records `(predicted_confidence, success)` for the batch (and/or per action through the existing `evaluate_result` path, wired from Praxis → Cognition) | medium, decision needed on cold start | DEP-042 |
| 3 | **an explicit clock**: pass the agent tick (not the feedback ordinal) into the cooldown, and give adaptive damping an `on_tick()` / age so silence can decay; or state in the docs that "tick" means feedback event | small, design decision | DEP-043 |

Priority 1 is unconditional: it is the difference between learning and integrating
noise. Priority 2 needs the cold-start policy decided first (should a calibrator
with no predictions start from a prior, or should execution never feed it?). Priority
3 changes semantics that iteration-043/048 deliberately measured; the measurement
above is what the fix should be judged against.

---

## 1. The claim and the question

### 1.1 What the loop promises

`IsonomeAgent.tick()` documents its own order:

```
1. Drain signals from pillars → route to targets
2. Drain feedback from pillars → apply to equilibrium engine
3. Let each pillar process its queued signals
4. Pillars read current tension profile to modulate behavior
5. Repeat
```

and `_process_execution_outcomes` documents itself as closing "the outermost
homeostatic learning loop":

```
Praxis executes → outcomes observed → calibrator learns →
calibrator trends → default positions adapt → behavior shifts
```

`tick()` in code is: drain feedback (1) → apply batch, take snapshot (2) → route
signals (3) → `process_queued` on each pillar (4) → `_process_execution_outcomes` (5)
→ `_sync_metacognitive_profile` (6). An execution triggered by a signal happens
inside step 4.

### 1.2 The question, stated so it can fail

For a single execution outcome produced in tick *k*:

1. **When** does it move the axis position, the set point, the calibrator, the
   task-type profile?
2. **How many times** is it credited?
3. **Against which prediction** is the outcome scored?
4. Do the adaptive controllers read the error at the tick it appeared, or at some
   other event?

The pre-registered expectation was that the position and the set point would move in
the same tick (or one tick apart, consistent with the signal path) and that the
calibrator would be scored against the confidence the agent held at plan time.
Every one of those expectations failed.

### 1.3 Method

`examples/credit_assignment_probe.py` builds a real `IsonomeAgent` with a
`CognitionPillar` (a `ReasoningEngine` and its `ConfidenceCalibrator`, seeded with
three `(0.8, True)` records so the recording gate is open) and a `PraxisPillar`
with a deterministic executor, registers 5 `Action`s, sends
`Signal(kind="execute_pending", target=PRAXIS)` through `agent.send_signal` so the
signal is routed inside `tick()`, and then reads only public state: engine axis
positions/defaults, `calibrator.reliability_diagram` / `compute_ece` /
`compute_bias`, `agent.task_type_homeostasis`, and the tension event log
(`enable_event_log=True`, `count_by_type()`).

For the clock cell the probe drives an `AdaptiveDampingController` directly with a
synthetic history (`[0.9]×4 + [-0.9]×4` repeated 16 events) and a
`FeedbackCooldownManager` with an explicit ordinal, replicating the arguments the
engine passes.

---

## 2. What the adjacent fields do with this exact problem

### 2.1 Credit assignment: one transition, one update

Temporal-difference learning scores a prediction against the *next* observation
once (`Sutton 1988`; `Sutton & Barto 2018` ch. 6). Eligibility traces (TD(λ))
spread an outcome over the decisions that preceded it — but the trace *decays*
with each step and the update is applied **once per step, to that step's
prediction** (`Sutton & Barto 2018` §12.7). The failure mode the trace machinery
exists to prevent is exactly the one measured here: an outcome credited to
states it did not cause. Nothing in TD(λ) replays the same reward indefinitely;
a stale reward is the definition of a bug in an RL loop.

Delayed-reward methods make the timing explicit. `RUDDER`
(`Arjona-Medina et al. 2019`) redistributes a return over the *sequence* of
contributions; `Hindsight Credit Assignment` (`Harutyunyan et al. 2019`) asks
which action *increased the likelihood* of the observed outcome; semi-MDP
formulations (`Sutton, Precup & Singh 1999`) define the decision epoch so that a
discount is charged per decision, not per primitive tick. The common requirement
is that the object being credited has an identity and is retired when credited.
The framework has neither for an `ExecutionReport`.

### 2.2 Exactly-once: an update without a consume step is an integration

In distributed systems, a message that "at least once" arrives requires the
handler to be idempotent or to carry a deduplication key (`Helland 2012`). A
repeatable write with a non-zero effect is not a bug in the message — it is the
absence of a consume step. `_last_report` is a one-slot mailbox read without
acknowledgement: every tick re-delivers the same message. The failure is not
subtle at the level of arithmetic either: `adjust_default` adds
`outcome_signal × learning_rate` **not** `outcome_signal × learning_rate ×
(1 − consumed)`, so repeated delivery is a random walk whose step is the outcome.

### 2.3 Logical time: an ordinal is not a tick unless you say so

`Lamport 1978` separated logical clocks from physical time precisely because an
ordinal that advances only on events cannot measure silence. The framework has
both notions live in one loop: `IsonomeAgent._tick_count` (every tick) and
`EquilibriumEngine._feedback_count` (every applied feedback, already documented as
an *event* ordinal in DEP-025). `FeedbackCooldownManager` is handed the latter and
its attribute is named `tick`; `AdaptiveDampingController` has no clock at all
beyond the calls it receives. Simulators distinguish time-stepped from
event-stepped clocks for the same reason (`Law 2015`): a decay rule written
against the wrong one either never runs or runs only on demand.

### 2.4 Calibration: the forecast must precede the outcome

The standard definition of calibration is conditional on the forecast:
`P(Y = 1 | forecast = p) = p` (`Dawid 1982`), operationalised as ECE over
reliability bins (`Guo et al. 2017`; `Kuleshov et al. 2018`). Recording
`(predicted = success_rate, actual = True)` uses the outcome to build the forecast,
so the pair is uninformative by construction — the analogue of **target leakage**
in data mining (`Kaufman et al. 2012`), and of **outcome bias** in decision
evaluation (`Baron & Hershey 1988`), where a decision is judged by how it turned
out rather than by what was known when it was made. The framework already has the
honest object: `CognitionPillar._on_signal` implements `evaluate_result`, which
consumes a `confidence` supplied by the caller and records
`(confidence, success)` in both the calibrator and the five-dimensional
metacognitive probe. It has no emitter outside the tests.

### 2.5 Non-stationary tracking: a converged profile on a moving mean is a bug

A discount/window estimator over a drifting parameter converges to the wrong mean
by construction; the tracking literature treats *change detection* as a first-class
component (`Besbes, Gur & Zeevi 2014`). `TaskTypeProfile.is_converged` is
`RMS(last-half mean − first-half mean) < 0.05` — a stability test over the whole
observation window. Under a linear drift the RMS grows with window length, so the
profile passes at 3 observations, fails at 14, and its "norm" is the average of a
ramp. `record_defaults` is documented as being called "after outcome processing";
with the report replayed it is called every tick, so the profile is a stream of
near-identical vectors, a slower clock than the set point but the same drift.

---

## 3. Measured audit

### 3.0 Method and the tick order

```
tick()                         what happens
─────────────────────────────  ───────────────────────────────────────────────
1  drain feedback              feedback emitted last tick is drained here
2  apply_feedback_batch        ← axis POSITION changes for last tick's execution
   snapshot()                  ← the returned snapshot is captured here
3  route inter-pillar signals  ← execute_pending reached Praxis here
4  process_queued              ← EXECUTION happens here; _last_report is set;
                                  Praxis Feedback is emitted into the queue
5  _process_execution_outcomes ← reads last_report; adjust_default, calibrator,
                                  task-type recording
6  _sync_metacognitive_profile
```

### 3.1 Cell A — an execution in tick k moves the set point in tick k, the position in tick k+1, and the returned snapshot in tick k+1

5 successful actions, one `execute_pending` signal, 7 ticks observed.

| quantity | value |
|---|---|
| `tick_executed` | **1** |
| `tick_default_moved` | **1** (lag 0) |
| `tick_position_moved` | **2** (lag 1) |
| returned snapshot first shows the position change | **tick 2** |
| snapshot vs engine after tick 1 (autonomy default) | snapshot **−0.400**, engine **−0.391** |
| prediction records written on the exec tick | **2** |

So the agent's own `state.tensions` lags the outcome by one tick even for the channel
(set point) that was already written, because the snapshot is taken in step 2 and the
write is step 5. A consumer (dashboard, descriptor, fleet view) that reads the
snapshot from the tick an execution happened in sees the pre-outcome state.

### 3.2 Cell B — one outcome, twenty idle ticks

`analysis` task submitted; 5 actions executed once; 20 ticks with no signal, no
action and no new execution (`last_report.actions_total` stays 5).

| quantity | at exec tick | after 20 idle ticks | per idle tick |
|---|---|---|---|
| calibrator predictions | 5 | **45** | **2.0** |
| task-type observations | 1 | **21** | **1.0** |
| `autonomy_safety` default | −0.391 | **−0.211** | +0.009 |
| `verify_execute` default | 0.018 | **0.378** | +0.018 |
| `explore_exploit` default | 0.1575 | **0.3075** | +0.0075 |
| credit multiplier | 1 | **21** | — |

Trajectory (defaults after tick): t=5 (−0.346, 0.108, 0.195), t=10 (−0.301, 0.198,
0.2325), t=20 (−0.211, 0.378, 0.3075). On a longer run `verify_execute` reaches
**+1.0 (the clip) at idle tick 55** and stays there. The set point of the axis that
decides verification depth is thus fully determined by the last successful batch for
as long as no new batch runs.

### 3.3 Cell C — the label is the outcome

**Success batch** (5/5): 2 records on the exec tick; ECE 0.15 → 0.11; bins
`0.8 → count 3, acc 1.0` and `0.9 → count 2, acc 1.0`. The new records are
`(1.0, True)` (aggregate) and `(1.0, True)` (`calibrate(1.0, 1.0 >= 0.8)`) — both are
"predicted success, succeeded", i.e. perfectly calibrated no matter what the agent
believed.

**All-failing batch** (0/5): `success_rate = 0.0`, 7 records on the exec tick
(1 aggregate + 5 per failed action at 0.8 + 1 `calibrate`), ECE **0.47**, bias
**+0.29**, bins: `0.0 → count 2, acc 0.5` and `0.8 → count 8, acc 0.375`. The 0.0
bin's accuracy of 0.5 is the contradiction visible from outside: the same outcome
wrote `record(0.0, True)` (0 confidence, success → "underconfident") and
`calibrate(0.0, False)` (predicted 0.0, failed → "perfectly calibrated"). `ExecutionReport`
has **no `predicted_confidence` field** to score against.

**Controlled replay** of the same pairs on a fresh calibrator (seed `(0.8, True)`):
pairs `(0.0, True)`, `(0.8, False)×5`, `(0.0, False)` → ECE **0.625**, bias **+0.4**,
bins `0.0 count 2 acc 0.5`, `0.8 count 6 acc 0.167`. `calibrate`'s label is a
threshold function of the rate: `success_rate = 0.79` would be recorded as
`(0.79, False)` — a *severe overconfidence* signal for a batch that succeeded 79% of
the time.

**Honest channel**: `evaluate_result` has **1 consumer** (`cognition/pillar.py`,
`elif kind == "evaluate_result"`), **0 production emitters**, and is constructed only
by `tests/test_reasoning.py`, `tests/test_uncertainty_planning.py`,
`tests/test_metacognition.py`. The one path that scores a pre-outcome confidence
against an outcome is test-only.

**Cold start**: with no seeded predictions the calibrator gate
(`calibrator.total_predictions > 0`) is closed, so a fresh agent's calibrator gets
**0 predictions after 3 ticks** (and forever) while `autonomy_safety` default still
walks −0.400 → **−0.373** on the same replayed report.

### 3.4 Cell D — the controllers' clock is the feedback event

**Damping** (`AdaptiveDampingController`, base 0.3, 16-event oscillating history):
after the boost the effective damping is **0.95**; after **50 ticks of silence**
(no feedback → no `on_feedback` call) it is **still 0.95**; **22 stable feedback
events** return it to 0.300. The controller has no age and no decay path that is
reachable without demand.

**Cooldown** (`FeedbackCooldownManager(cooldown_window=5, decay_factor=0.5)`,
9th same-axis call): multiplier **0.01**; after "50 silent ticks" — which is to say
at the same ordinal, since nothing advanced the engine's `_feedback_count` — the
next call still returns **0.01**; after **6 feedback events on another axis from
another pillar** the next call returns **1.0**. DEP-031 recorded "6 silent ticks →
1.0"; this is a correction of the measurement, not of the defect: the window is
expired by *other traffic*, never by clocks.

### 3.5 Cell E — the profile converges on a moving set point and then flips out of it

One outcome, then 40 idle ticks: `analysis` observations **1 → 41**; `is_converged`
True at **idle tick 2** (observation 3, ratio 0.01139), still True at observations 11
(0.041762), **False again from idle tick 13** (observation 15, 0.056949; 0.079728 at
21; 0.15566 at 41). The ratio grows monotonically because the drift is linear in the
number of observations: the convergence statistic answers "is this ramp shallow
enough" and the way to pass it is to observe less. `get_norm()` (the mean of all 41
observations) is a midpoint of the ramp: `autonomy_safety −0.211`,
`verify_execute 0.378`, `explore_exploit 0.3075`. This is a consequence of DEP-041,
but it is its own defect surface: `record_defaults` is not tied to an outcome at
all in the current loop, so any future "record on every tick" call will reproduce it
even after the report is consumed once.

### 3.6 Cell F — the ledger of one outcome

With `enable_event_log=True`, counted through `TensionEventLog.count_by_type()`
(`DEFAULT_ADJUSTED`), the calibrator counter and the profile:

| channel | on exec tick | after 20 idle ticks | per idle tick | idempotent |
|---|---|---|---|---|
| `adjust_default` (DEFAULT_ADJUSTED events) | 3 | **63** | **3.0** | no |
| calibrator records | 2 | **42** | **2.0** | no |
| task-type observations | 1 | **21** | **1.0** | no |
| **total credit multiplier** | 1 | **21** | — | 0 of 3 |

---

## 4. The contract to build

### 4.1 Consume-once (DEP-041)

The report needs an identity and the agent needs to remember having seen it. The
existing event-identity work (DEP-025: `event_id`, `agent_id`, `agent_tick`) is the
same pattern one level up:

```python
# isonome/praxis/orchestrator.py — ExecutionReport (proposal, additive)
@dataclass
class ExecutionReport:
    ...
    report_id: int = 0            # monotone per orchestrator (batch_count today)
    executed_at_tick: int | None = None
    predicted_confidence: float | None = None   # DEP-042, see §4.2

# isonome/agent.py — once per (agent, report)
self._last_consumed_report_id: int | None = None

def _process_execution_outcomes(self) -> None:
    ...
    if report.report_id and report.report_id == self._last_consumed_report_id:
        return
    ...
    self._last_consumed_report_id = report.report_id
```

`_last_report` stays readable (inspection, dashboard, `tests/test_praxis.py`,
`test_outcome_learning_loop.py`); `report_id = 0` for legacy/hand-built reports
keeps the old behaviour so no existing test changes until it opts in. The cheap
alternative — set `praxis._last_report = None` after consuming — is *not*
recommended: a consumer that inspects `last_report` would see it disappear, and the
field is already a de-facto public view (`test_last_report_after_execution`).

A second, smaller question the probe exposes: should the set-point write happen in
tick *k* at all, or should it be part of the execution (step 4), so that the
returned snapshot and the set point are consistent? Moving it into the execution path
makes the lag honest (0) but changes `tick()`'s phase order, which DEP-017/025
measure. Leaving it at step 5 and labelling the report's tick is the smaller change.

### 4.2 An honest label (DEP-042)

For the calibrator to learn anything, the prediction must exist before the outcome.
There are two sources in the code base:

1. **Per-action**: `CognitionPillar._on_signal` already implements
   `evaluate_result` with `predicted_confidence = payload["confidence"]`, and feeds
   both `reasoning.calibrate` and `metacognition.record_trial`. What is missing is
   an emitter: `PraxisPillar._run_execution_batch` already emits an
   `execution_results` signal to Mneme; it does not emit one to Cognition. The plan
   that produced the action carries a confidence (`ReasoningEngine`'s
   `best_confidence` / plan confidence); that is the number to route.
2. **Per-batch**: `ExecutionReport.predicted_confidence` captured at
   `execute_batch` entry from the calibrator's own `calibrated_confidence(...)` of
   the plan confidence. Then:
   `calibrator.record(report.predicted_confidence, report.success_rate >= 0.5)`,
   one pair per batch, not `(success_rate, True)` plus one `(0.8, False)` per
   failure.

The gate `calibrator.total_predictions > 0` must be decided alongside: either a
calibrator starts empty and the first batch is recorded anyway (a uniform prior over
bins is the honest starting state), or the cold-start path is declared and
documented ("execution cannot teach calibration until something else has"). Today
it is neither — the agent drifts its defaults while the calibrator remains at 0.

**Do not** fix the label by clamping `success_rate` into a bin; the problem is the
direction of the arrow, not the binning.

### 4.3 An explicit clock (DEP-043)

Two options, both small:

- **Pass the agent tick.** `IsonomeAgent.tick()` calls `engine.set_event_attribution(
  agent_id, agent_tick=self._tick_count)` (DEP-025) — that tick is available at
  every feedback application and is the same number every consumer (descriptor,
  snapshot, dashboard) reads. `FeedbackCooldownManager` should receive it instead of
  `engine._feedback_count`; the window then expires on silence. This is a semantic
  change to a component whose present behaviour is measured in DEP-031: the exit
  question is whether a 1-per-tick source still pins at 0.01 (it does, window
  never expires) and whether 6 silent ticks now free it (yes).
- **Give damping an age.** `AdaptiveDampingController` should either receive
  `on_tick(axis)` with no feedback (a decay-only path) or report `age_since_boost`
  so a liveness monitor can decide. Note that a silent decay would undo the boost
  the oscillation caused — direction 8's finding that "the cause is not binding at
  the peak" is the reason to be careful; the decay should be a deadline on
  authority, not a hidden second controller.

### 4.4 What not to do

- Do not clear `praxis._last_report` on read (breaks inspection and existing tests).
- Do not change `learning_rate`, the success thresholds (0.95 / 0.80 / 0.50 / 0.70),
  or the `> 2 actions` gate in this fix — the replay is the defect, not the gain.
- Do not wire a tick-count decay into `AdaptiveThresholdController` (DEP-032) as
  part of this; its direction is still undecided.
- Do not reset or re-derive the task-type profiles; once the report is consumed
  once, the profile will record once per outcome and its convergence test can be
  re-measured before touching it.
- Do not make DEP-042 depend on DEP-041 landing: the label bug is independent and
  a stale report with an honest label is at least a stale label, not a fabricated
  one.

---

## 5. Falsifiable questions (exit questions)

**Q1 (consume-once).** With a `report_id` consume check, does one successful batch
still move `verify_execute` beyond its first-tick step? Predicted: the default moves
once (+0.018) and then holds; 55 idle ticks produce no further drift. If the drift
persists, the write is not the only caller of `adjust_default` on this path and the
gap is elsewhere.

**Q2 (the label).** If the calibrator records the pre-execution prediction instead
of the outcome rate, does ECE stop *falling* on success-only batches? Predicted: with
a seed at 0.8 and 100% success, ECE still falls (the seed is genuinely
underconfident), but a batch whose plan confidence was 0.95 and whose success rate
is 0.5 now raises ECE by ~0.45 instead of contributing 0.0-to-0.5 phantom bias. The
test to pre-register: a *calibrated-but-wrong* agent must show a nonzero ECE change
under the new rule and a zero one under the old rule.

**Q3 (the clock).** If the cooldown receives the agent tick, does a 1-per-tick
source's mean multiplier over 50 ticks rise from 0.0483 above 0.5? Predicted: yes
(the window expires on 6 ticks of real silence); if it does not, the windup is in
the re-stamp (DEP-031) and the fix is anti-windup, not the clock.

**Q4 (task-type).** After consuming the report once, does `is_converged` stop
flipping? Predicted: with one observation per outcome the profile is not converged
until ≥3 *outcomes* have been observed, and it will no longer un-converge on its own
drift. If it still un-converges, the convergence statistic itself (a half-window
mean pair) needs replacing with a variance-based test.

---

## 6. Cross-Domain Impact

**Reinforcement learning.** The trace machinery exists to prevent an outcome from
being credited to states it did not cause; the loop here credits an outcome to
every tick after it. Anyone reading the equilibrium loop as a homeostatic controller
should read `adjust_default` as an integrator of *stale* error until DEP-041 lands:
the set point is the sum of all past reports weighted by how long each survived
until the next one. That weight is the gap between executions — an accidental,
untracked quantity — so the same agent executing twice per tick and once per hour
learns the same outcomes with different gains.

**Event-driven systems / exactly-once.** A readable inbox slot with no ack is the
textbook "at-least-once delivery, non-idempotent handler". The general rule the
framework has not adopted: any write driven by an *observed* event needs an
identity, and the handler must be able to say "already applied". DEP-025 gave
events identities for the audit trail; the learning path did not get the same.

**Calibration and evaluation.** Calibration is defined conditionally on the
forecast (`Dawid 1982`); a forecast computed after the outcome is target leakage
(`Kaufman et al. 2012`) or outcome bias (`Baron & Hershey 1988`) in decision
evaluation. The framework has a correct channel implemented and unreachable, and a
substitute that fabricates a forecast from the outcome. The general lesson for
metacognitive architectures: "record a confidence/outcome pair" must record the
confidence *as it existed*, and the only credible source is the planner's own
pre-outcome state.

**Fault tolerance / checkpointing.** Direction 9 measured what a checkpoint
silently drops; this direction measures what an outcome silently repeats. Both are
the same question about the boundary of a tick: what belongs to tick *k* and must
be written once. A `report_id` + `consumed` marker is the sequence number of the
loop; `to_dict()`/`from_dict()` should round-trip it so a resume does not replay
the report of the tick before the checkpoint (today it would: `last_report` is not
serialized at all, so a resumed agent simply forgets it — the opposite failure, and
consistent with direction 9's finding that the payload carries counters, not state).

**Non-stationary estimation.** `is_converged` is a test on a moving mean; the
tracking literature treats change detection as separate from estimation (`Besbes,
Gur & Zeevi 2014`). For any "have we converged to the environment's set point" test,
the null of no drift has to be stated, and the observation window has to be long
enough that a linear ramp cannot pass.

---

## 7. Literature

**Credit assignment and delayed outcomes**
1. Sutton, R. S. (1988). *Learning to predict by the methods of temporal
   differences.* Machine Learning 3, 9–44.
2. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). *Neuronlike adaptive
   elements that can solve difficult learning control problems.* IEEE Transactions
   on Systems, Man, and Cybernetics, SMC-13(5), 834–846. — a delayed outcome
   improves an eligibility trace, not every later state.
3. Sutton, R. S., Precup, D., & Singh, S. (1999). *Between MDPs and semi-MDPs: a
   framework for temporal abstraction in reinforcement learning.* Artificial
   Intelligence 112(1–2), 181–211. — decision epochs make credit assignment
   well-posed; the credit is per decision, not per primitive tick.
4. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*
   (2nd ed.). MIT Press. — ch. 6 on TD prediction; ch. 12 on eligibility traces
   and the one-update-per-step rule.
5. Arjona-Medina, J. A., Gillhofer, M., Widrich, M., Unterthiner, T.,
   Brandstetter, J., & Hochreiter, S. (2019). *RUDDER: return decomposition for
   delayed rewards.* NeurIPS 32. — the return is redistributed over the sequence,
   once.
6. Harutyunyan, A., Dabney, W., Mesnard, T., Azar, M. G., Piot, B., Heess, N.,
   Konidaris, G., Kaelbling, L. P., & Singh, S. (2019). *Hindsight credit
   assignment.* NeurIPS 32.
7. Andrychowicz, M., et al. (2017). *Hindsight experience replay.* NeurIPS 30. —
   replay is a deliberate, re-scored operation on transitions; not the default
   consequence of an outcome existing.
8. Besbes, O., Gur, Y., & Zeevi, A. (2014). *Stochastic multi-armed-bandit problem
   with non-stationary rewards.* NeurIPS 27. — tracking vs estimation under drift.

**Calibration and label construction**
9. Dawid, A. P. (1982). *The well-calibrated Bayesian.* Journal of the American
   Statistical Association 77(379), 605–610. — calibration is conditional on the
   forecast.
10. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On calibration of
    modern neural networks.* ICML. — ECE, reliability diagrams, temperature scaling.
11. Kuleshov, V., Fenner, N., & Ermon, S. (2018). *Accurate uncertainties for deep
    learning using calibrated regression.* ICML.
12. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). *Leakage in data
    mining: formulation, detection, and avoidance.* ACM TKDD 6(4). — a feature
    derived from the target makes the fit look good for the wrong reason.
13. Baron, J., & Hershey, J. C. (1988). *Outcome bias in decision evaluation.*
    Journal of Personality and Social Psychology 54(4), 569–579.

**Time, clocks, and exactly-once**
14. Lamport, L. (1978). *Time, clocks, and the ordering of events in a distributed
    system.* Communications of the ACM 21(7), 558–565. — a logical clock advances
    only on events; it is not a measure of elapsed ticks.
15. Helland, P. (2012). *Idempotence is not a medical condition.* ACM Queue 10(4).
    — at-least-once delivery needs a dedupe key or an idempotent handler.
16. Law, A. M. (2015). *Simulation Modeling and Analysis* (5th ed.). McGraw-Hill. —
    time-stepped vs event-stepped clocks; a decay rule is defined against one.

**In-framework prior work**
17. `research/liveness-monitors-adaptive-components.md` (direction 8) — DEP-031
    cooldown pinned at the floor; the "6 ticks of silence" exit re-measured here as
    6 events of feedback elsewhere.
18. `research/resume-fidelity.md` (direction 9) — DEP-025 event identity (the model
    for a `report_id`); the payload not carrying `last_report` at all.
19. `iteration-023` — Praxis→Mneme `execution_results` signal (the sibling emitter
    that `evaluate_result` never got).
20. `iteration-053` (DEP-030) — the delegation adapt rule's sign; `DelegationGate.record_outcome`
    is the one place where a `(predicted_confidence, actual_success)` pair is
    recorded honestly → the gate's calibrator is the counter-example to this
    document's cell C.
21. `tests/test_outcome_learning_loop.py`, `tests/test_task_type_homeostasis.py` —
    the loop's existing pins: they check that defaults move, never that they stop.

---

## 8. Rating

**Quality: 4/5. Publishability: ★★☆. Contribution: ◆◆◇.**

The direction produces one sharp, reproducible defect — a single `ExecutionReport`
re-credited every tick until the next execution: 21× at 20 idle ticks, 2 calibrator
records and 3 set-point writes per tick, one success driving `verify_execute` to the
clip in 55 ticks — plus two supporting results that stand on their own: the
calibrator is scored against a prediction built from the outcome (same outcome, to
the same calibrator, in the same tick, writes `(0.0, True)` *and* `(0.0, False)`),
and the adaptive controllers' "tick" is the feedback ordinal, so silence neither
decays damping nor expires a cooldown window. Each is pinned by a probe cell and 18
tests rather than by an argument.

The limitation is that the fix for the first defect is a one-line consume check
whose consequences (what the set point *should* learn per outcome, and from what
confidence) are a design decision in DEP-042 that this document motivates without
choosing; the cold-start gate (`total_predictions > 0`) is the place that decision
has to be written down. The second limitation is scope: the probe measures the
Praxis→agent outcome path only. Whether `Mneme` rehearsal feedback or `Cognition`
attention feedback are replayed on their own clocks was not measured; a follow-up
should apply the same ledger to every `Feedback` source that is not emitted inside
`tick()`. Publishability is modest — the finding is an instance of two
well-understood rules (consume an event once; score a forecast made before the
outcome) rather than a new rule — but the measured magnitude (a single success
saturating the verification set point) is a quotable example of what "the loop
learns from outcomes" means in practice.
