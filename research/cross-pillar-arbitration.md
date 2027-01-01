# Direction 11: Cross-pillar arbitration on a shared axis — the last writer wins, and the log says everyone did

**Status**: researched 2027-01-01
**Direction**: 11 of `research-directions.md` (cross-pillar arbitration on a shared axis)
**Probe**: `examples/arbitration_probe.py` — 7 cells, read-only, ~0.4 s
**Tests**: `tests/test_arbitration_probe.py` — 32 tests
**Builds on**: direction 6 (`research/safety-constrained-autonomy.md`, DEP-019/DEP-020),
direction 8 (`research/liveness-monitors-adaptive-components.md`, DEP-031),
direction 10 (`research/credit-assignment-across-ticks.md`, DEP-041..043),
iteration-049..058
**Registers**: DEP-048, DEP-049, DEP-050, DEP-051

---

## 0. The question, in one line

> Three pillars can push the same tension axis in the same tick (`signal`,
> `confidence`, `source` on one axis id). What is the composition rule (sum,
> last-writer, confidence-weighted), is the order deterministic, and can two
> pillars cancel with no record of the cancellation?

The direction was written from the outside, as a suspicion. Measured on the
framework's own loop, the answer is sharper than the suspicion:

**There is no arbitration. There is an overwrite, and the audit log records the
overwritten push as if it had happened.**

`apply_feedback_batch()` computes a step for every feedback in the batch and
keeps the last one per axis. An earlier feedback on the same axis never reaches
the axis — its `updates[axis_id]` entry is overwritten — but it still produces a
`FEEDBACK_APPLIED` event that claims a transition, still charges the per-pillar
feedback cooldown, and still counts toward the agent's feedback counter. The
composition rule is therefore **last-writer-wins by batch position**, the batch
position is **hard-coded pillar order** (`cognition → praxis → mneme`, not
caller order), and the event log **cannot tell you which pillar actually moved
the axis** (cells D, E).

Four blockers fall out of this: DEP-048 (the composition rule and the silent
drop), DEP-049 (phantom events and a reconstructed `position_before` that is
wrong under a clip), DEP-050 (a dropped feedback still spends cooldown budget
and the two feedback counters disagree) and DEP-051 (the shipped conflict
detector measures magnitude, pools over the whole log, and counts dropped pushes
as applied).

---

## 1. Summary

**1. The composition rule is last-writer-wins — not sum.** Two feedbacks on
`consolidate_prune` in one batch, cognition −0.10 (conf 0.70) then mneme +0.30
(conf 0.70), move the axis from −0.10 to **+0.0155**: exactly the mneme step
(+0.30 × 0.70 × 0.55). Applying the same two with `apply_feedback()` one at a
time gives **−0.023** (the sum of both weighted steps). Every one of the three
scripted pairs matches `last_writer` and none matches `sum` (cell A). A batch
and a loop are two different operators on the same public API, and neither
documentation says so.

**2. The win is decided by batch position, so confidence is not priority.** A
push with confidence **0.05** arriving last overrides a push with confidence
**0.95** (batch −0.10275 vs 0.16125 for the reverse order; `max_confidence`
would have chosen +0.16125). Three colliding feedbacks produce **three distinct
end positions** across the six permutations (−0.1396, −0.0868, +0.0100), and
splitting the same three across two ticks gives yet another value (+0.0232)
(cell C). The engine is deterministic for a given batch, and the winner is not
chosen by confidence, magnitude, recency of the underlying event, or the axis
owner — only by position in the list.

**3. The batch position is a hidden constant, and it is pillar order.** The
agent builds the batch by iterating `_pillar_map`, which is filled from the
literal list `[cognition, praxis, mneme]` — passing `mneme=` first to
`IsonomeAgent(...)` does not change the order (measured: identical batch sources
and identical end position, cell E). So on any axis two pillars share, the
higher pillar in that literal order always wins: **Mneme outranks Praxis outranks
Cognition**, by construction-order accident, on an axis whose owner may be
neither. On the real tick in cell E the winner is Mneme (−0.1385) while the sum
rule would have given −0.1605 and the reversed order −0.122.

**4. The collision set is real and reachable from shipped code.** An AST scan of
the package finds **10** literal `Feedback(tension_axis_id=...)` sites; **3 axes**
are written from more than one site (and `shallow_deep` and `explore_exploit`
each from two sites inside Cognition), and exactly **1** site writes another
pillar's axis: `cognition/pillar.py:929` pushes `consolidate_prune`, which
belongs to Mneme. The dynamic stress feedback (`base.py:385`) adds a per-tick
writer on the pillar's most-drifted own axis whenever stress > 0.3. A collision
is reproduced end-to-end through the public signal API: `collect_garbage` to
Cognition and `consolidate_now` to Mneme in one tick, then `tick()` — both emit
`consolidate_prune` and the next tick's batch has 2 feedbacks on one axis.

**5. The event log records the drop as a move.** For the two-feedback collision
the log contains **two** `FEEDBACK_APPLIED` events: cognition
`0.054 → 0.0155` (`delta` −0.07) and mneme `−0.1 → 0.0155` (`delta` 0.21). The
axis moved **once**, from −0.1 to 0.0155. The second event's
`position_before` (−0.1) is not the first's `position_after` (0.0155): the
log's chain is broken (`log_chain_continuous False`), the signed deltas sum to
0.14 while the actual change is 0.1155 (and the absolute deltas sum to 0.28,
2.4× the movement), and `before + Σdelta` does not reconstruct `after`. "Who
moved this axis" cannot be answered from the log — both pillars are recorded as
having moved it.

**6. `delta` in the event log is not the movement, and `position_before` is
reconstructed by subtraction.** Even for a single feedback the logged `delta`
is the *pre-damping* `signal × confidence` (−0.07), not the applied step
(−0.0385): `before + delta ≠ after` in the baseline case as well. In batch mode
`position_before` is not recorded at all — phase 5 recomputes it as
`pos_after − effective_delta × (1 − damping)`. Under a clip that is wrong by the
overshoot: at the upper bound (1.0), two colliding pushes log
`position_before` **0.67** and **0.615** when the axis was at **1.0**. A
`CLIPPED` event is also emitted for a feedback whose step was then discarded by
the overwrite (measured separately: cognition clipped, mneme overwrote, the
axis ended at 0.78 while the CLIPPED event claims a clip against 1.0).

**7. There is no `SUPERSEDED` event type.** `TensionEventType` has 8 members
(`feedback_applied, default_adjusted, oscillation_detected, cooldown_applied,
clipped, filtered, convergence_shifted, reset`); none of them means "offered but
not applied". A dropped push is not silent in the log — it is *positively*
mis-recorded, which is worse for an audit.

**8. A dropped feedback still spends the cooldown and inflates a counter.**
`apply_feedback_batch` calls `FeedbackCooldownManager.check_and_apply` for every
offered feedback, before the overwrite. Three cognition pushes on one axis in
one batch produce **one** step (−0.1 → −0.067) but **three** cooldown hits
(`hit_count 3`, `current_multiplier 0.25`) and the next real push gets **0.125**
(cell F). In the same tick the engine counts **1** feedback
(`total_feedback_received` 1) while the agent counts **2** (`_feedback_applied`
2). Together with DEP-031 (suppressed hits re-stamp the window) this means a
feedback that never acted can still silence the ones that would.

**9. The shipped conflict detector sees a disagreement that never
disagreed-in-effect.** `TensionEventLog.detect_cross_pillar_conflicts()` reads
the same fabricated events: after the collision it reports
`consolidate_prune`, pillars `{cognition, mneme}`, `opposing_deltas
{cognition: −0.07, mneme: 0.21}`, `conflict_intensity 0.14` — and it reports it
unchanged after 20 further ticks on another axis, because it pools the whole log
with no tick window. Its intensity is `min(Σ|per-pillar totals| / 2, 1)`: a
function of *how hard* the pillars pushed, not of *how much they disagreed*
(0.07 + 0.21 = 0.28 → 0.14). Same-sign collisions are correctly not reported
(`[]`), so the detector is not useless — it answers "did two pillars ever push
this axis in opposite directions", not "was there a conflict in tick k, and what
was decided".

**10. What is actually missing is not a better rule but a disposition.** The
framework has no object that says, for tick k and axis a: these feedbacks were
offered, this one was applied, these were superseded, this is the conflict, this
is the rule that decided. Direction 5 (memory) asked for `RetentionModel`,
direction 6 for `EnvelopeAudit` + `TensionSafetyFilter`, direction 8 for
`AuthorityLedger` + `LivenessMonitor`, direction 9 for `ResumeReport`,
direction 10 for a `report_id` consume marker. Direction 11 asks for the same
shape: a read-only `ArbitrationRecord` per (tick, axis) plus an explicit rule
argument — and the measurement says the rule argument should default to **sum**,
because that is what the *sequential* public method already does and what the
batch docstring already claims.

---

## 2. Deep Analysis

### 2.1 What a batch actually is, as an operator

Let one axis have position `p`, damping `d`, clip `[lo, hi]`, and let feedback
`i` carry `(s_i, c_i)`. The single-feedback method `apply_feedback()` applies

```
T_i(p) = clip( p + (1 − d) · s_i · c_i )                (1)
```

`apply_feedback_batch()` phase 1 computes, for each `i`, from the pre-batch
`p_0`:

```
u_i = clip( p_0 + (1 − d) · s_i · c_i )                 (2)
```

and stores it in `updates[axis_id]`. Phase 2 writes `updates` into the engine.
Since `updates` is a `dict` keyed by axis, the store is an **assignment, not an
accumulation**: for a batch `F_1 … F_n` on one axis,

```
p_1 = clip( p_0 + (1 − d) · s_n · c_n )   =  T_n(p_0)   (3)
```

— the batch operator is `T_n`, the last element's operator, not the composition
`T_n ∘ … ∘ T_1`. The documented claim (docstring of `apply_feedback_batch`) is:

> "Apply multiple feedback signals atomically. All adjustments are computed
> before any axis is updated, **preventing ordering artifacts**."

Measured, the opposite holds: computing each step against the *same* pre-batch
`p_0` and then overwriting is precisely what makes the result depend on order.
The sequential path (`T_n ∘ … ∘ T_1`) is a sum in the unclipped region, which is
commutative, associative and order-free; the batch path throws that away and
substitutes "last in the list".

Three consequences follow immediately and are all measured in cells A, C, G:

| property | sequential `apply_feedback` | batch `apply_feedback_batch` |
|---|---|---|
| commutative (permute the batch) | yes (sum) | **no** — 3 distinct results over 6 perms (C) |
| associative across tick boundaries | yes (sum) | **no** — 1 batch −0.0868 vs 2-then-1 +0.0232 (C) |
| batch == sequential | — | **no** — −0.1385 vs −0.1605 (A) |
| conservation (Σ applied step = Δp) | yes | **no** — only the last step is applied |
| deterministic for a fixed input | yes | yes |
| winner chosen by confidence | n/a | **no** — confidence 0.05 wins if last (C) |

A fourth consequence is qualitative and matters for a homeostat: the drop is
**not directional**. In cell B the three pushes are (cognition −0.15 × 0.55,
praxis +0.40 × 0.75, mneme −0.08 × 0.50). The signed total is +0.1775, so the
sum rule would move the axis to −0.0024 (essentially home) and the mean to
−0.0675; the engine moves it to **−0.122**, the sign of the *last* push, because
Mneme is the last pillar. `sign_flip_vs_sum` is **True**: with a two-pillar
opposition, the arbitration does not produce a compromise, it produces the
last pillar's position. And with same-sign pushes (the normal case) the axis
moves by *less* than every pillar asked and less than the sum — i.e. under
stress the restoring loop systematically under-corrects by the sum of the
superseded steps (cell A same_sign: −0.1385 instead of −0.1605).

### 2.2 The rule menu, and what each rule would commit us to

"Arbitration" is not one rule. Six candidate composition rules were computed
for the same conflict set (cell B) and for the real tick (cell E); the spread is
**0.210375** of the axis range on a conflict set where the engine's answer
(−0.122) is 21% of the range away from the additive answer (−0.0024).

| rule | step on one axis | position (cell B) | commutative | associative | keeps | drops |
|---|---|---|---|---|---|---|
| **sum** (superposition) | `Σ s_i c_i (1−d)` | −0.002375 | ✔ | ✔ | every push, cancellation is exact | can exceed the clip faster; two weak pushes can out-vote one strong |
| **last-writer** (today) | `s_n c_n (1−d)` | −0.122 | ✘ | ✘ | the last push, cleanly | all earlier pushes, silently |
| **first-writer** | `s_1 c_1 (1−d)` | −0.145375 | ✘ | ✘ | the first push | all later pushes |
| **max-confidence** (subsumption-style priority) | `argmax c_i` | +0.065 | ✔ | ✔ (ties need a rule) | the most confident pillar | everything else; discontinuous in `c` |
| **confidence-weighted mean** (opinion pool) | `Σ c_i·(c_i s_i) / Σ c_i` | −0.051226 | ✔ | ✔ | a compromise proportional to confidence | magnitude saturates at the strongest single proposal |
| **mean** | `(1/n) Σ s_i c_i` | −0.067458 | ✔ | ✔ | a compromise | weakens as the crowd grows (a pillar can dilute by shouting twice) |

Which one is "true" is a design commitment, not a discovery. Two facts constrain
it:

1. **The framework already chose sum in the other public method.**
   `apply_feedback()` in a loop is a sum, and every test that applies feedback
   one at a time sees the sum. Making the batch path a different operator means
   the same logical event (three pillars pushing in one tick) has two different
   results depending on whether the caller batched. A single rule — sum — is the
   only choice that makes `apply_feedback_batch(batch)` equal to
   `for f in batch: apply_feedback(f)`. Today they differ on every collision.

2. **Sum is also the biologically and physically motivated rule.** Motor
   primitives superpose by vector addition (Mussa-Ivaldi, Giszter & Bizzi 1994
   measured vector summation of force fields in 83% of co-stimulation cases);
   potential-field and motor-schema navigation fuses behaviours by summing
   fields (Khatib 1986); the D-S combination rule normalises an additive
   product. Arbitration-by-overwrite belongs to a different family (priority,
   subsumption, winner-take-all), and that family is legitimate too — but it
   must *declare* its priority and it must report who lost. A last-writer rule
   inherits the costs of arbitration (information loss, non-commutativity)
   without any of its benefits (a declared priority order).

A reasonable target design: `rule` is a parameter with a per-axis or
engine-level default; the chosen rule is recorded with the record; and whatever
the rule, the record lists every offered feedback with a `disposition`
(applied / superseded / clipped / filtered / cooldown-damped). The measurement
above is compatible with any of the six — what it rules out is "no rule, no
record".

### 2.3 Order is a hidden priority list

Where does the batch order come from? `IsonomeAgent.tick()`:

```python
all_feedback: list[Feedback] = []
for pillar in self._pillar_map.values():
    all_feedback.extend(pillar.drain_feedback())
```

and `_pillar_map` is built in `__init__` from a literal list:

```python
for p in [cognition, praxis, mneme]:
    if p is not None:
        self._pillar_map[p.pillar] = p
```

The iteration order is therefore the constant `cognition, praxis, mneme`
regardless of the order of keyword arguments (measured: identical batch sources
and identical result with `mneme=` first, cell E). `drain_feedback()` returns a
FIFO copy of each pillar's pending queue, so within a pillar the order is
emission order.

So "priority" is: **Mneme > Praxis > Cognition** — a fact nowhere written down,
discoverable only by reading a literal list in a constructor, and applied to an
axis whose *owner* may be a different pillar. On a Cognition-owned axis that
Mneme writes (`consolidate_prune` is Mneme's; Cognition also writes it) the
"owner" has no precedence at all. Compare two engineered systems that do make
this explicit:

- **twist_mux (ROS 2)**: each input carries a declared integer `priority` 0–255,
  a `timeout` (a source that goes silent stops winning), and `locks` that
  suppress lower-priority inputs; exactly one input is selected per message.
  Priority is configuration, not iteration order, and staleness is part of the
  rule.
- **Subsumption (Brooks 1986)**: suppression and inhibition are wired in the
  architecture; the layer order *is* the priority rule and it is the documented
  design object.

The framework's hidden order also has a second-order effect that the probe did
not need to invoke: because the winner is the last pillar rather than the
strongest signal, changing the pillar list (adding a fourth pillar, or reordering
the literal) silently changes the decision rule of every axis, with no test
failing. That is the classic shape of an accidental policy.

### 2.4 The reachable collision set

Static scan of `isonome/**/*.py` for `Feedback(tension_axis_id=<literal>)`
(cell E):

| site | axis | axis owner | emitting package | cross-pillar |
|---|---|---|---|---|
| `cognition/pillar.py:322` | explore_exploit | cognition | cognition | no |
| `cognition/pillar.py:868` | explore_exploit | cognition | cognition | no |
| `cognition/pillar.py:880` | shallow_deep | cognition | cognition | no |
| `cognition/pillar.py:892` | divergent_convergent | cognition | cognition | no |
| `cognition/pillar.py:917` | shallow_deep | cognition | cognition | no |
| `cognition/pillar.py:929` | consolidate_prune | mneme | cognition | **yes** |
| `praxis/pillar.py:369` | autonomy_safety | praxis | praxis | no |
| `praxis/pillar.py:389` | sequential_parallel | praxis | praxis | no |
| `praxis/pillar.py:409` | verify_execute | praxis | praxis | no |
| `mneme/pillar.py:340` | consolidate_prune | mneme | mneme | no |

Ten literal sites; plus the dynamic stress writer in `base.py:385`, which
targets `max(own_drift)` on *any* pillar whenever `stress > 0.3` and the
most-drifted own axis has drifted ≥ 0.1 — so at stress any pillar whose own
axis is also written by a task-driven site adds a second same-tick candidate.

Three axes have more than one writer:

- **consolidate_prune** — cognition (GC pruned chunks, −0.08 × 0.5) and mneme
  (memory pressure, −0.1 × 0.7 at ≤200 entries, +0.1/+0.3 above). The only
  *cross-pillar* write in the package. Mneme's is last, so Mneme wins.
- **shallow_deep** — cognition twice: plan depth ≥ 5 (+0.10 × 0.5) and GC
  budget utilisation > 0.85 (−0.12 × 0.6). Both inside one pillar, both drained
  in the same tick if both fired, second one wins.
- **explore_exploit** — cognition twice: execution outcome (±0.08/0.12 × 0.65)
  and low plan confidence (−0.15 × min(0.7, 1−conf)).

The dynamic reproduction (cell E) is honest end-to-end: two public signals
(`collect_garbage` → Cognition, `consolidate_now` → Mneme) in one tick, one
`tick()` to process them, then the next tick's batch has 2 feedbacks on
`consolidate_prune`, `before −0.1`, `after −0.1385`, winner Mneme. The
counterfactual rules on that same batch: sum −0.1605, first-writer −0.122,
confidence-weighted mean −0.131625, mean −0.13025. The engine matches
`last_writer` (and, on this particular pair, `max_confidence` — because the last
pillar also happens to be the more confident one; cell A shows the two rules
diverge as soon as confidence disagrees with order).

Frequency was not measured in a long run — the honest statement is
**reachable and cheap to trigger**, not "happens every tick". What the static
scan does say is that the collision surface is exactly where the framework's
two heaviest emitters meet (GC feedback from Cognition and memory-pressure
feedback from Mneme, both on `consolidate_prune`).

### 2.5 What the audit trail says happened

For the two-feedback collision (cell D):

| | before | after | delta | actual movement |
|---|---|---|---|---|
| event 1 (cognition) | 0.054 | 0.0155 | −0.07 | — |
| event 2 (mneme) | −0.1 | 0.0155 | +0.21 | — |
| axis | −0.1 | 0.0155 | | **+0.1155** |

- **Two events for one transition.** `feedback_applied_events == 2` for a batch
  of 2 where the axis moved once.
- **The chain is broken.** `event[0].position_after` 0.0155 ≠
  `event[1].position_before` −0.1. A reader that walks the log backwards ("what
  was the position before the mneme push?") gets −0.1, i.e. the pre-tick value,
  which makes the mneme push look like it produced the whole move and the
  cognition push look like it started from 0.054 — a value the axis never held.
- **Deltas do not conserve.** Signed sum 0.14 vs Δp 0.1155; absolute sum 0.28
  (2.4× Δp). And the delta column is `signal × confidence`, not the applied
  step, even for a lone feedback: baseline −0.07 logged vs −0.0385 moved, so
  `before + delta ≠ after` **always** (damping is applied to the delta, never
  to the recorded column).
- **`position_before` is reconstructed, not recorded.** In batch mode phase 5
  does `pos_before = pos_after − effective_delta × (1 − used_damping)`. With no
  clip and a single winner this happens to be right (it recovers −0.1); with a
  clip it is wrong by the overshoot. Measured at the clip (axis at 1.0, two
  pushes): logged `position_before` **0.67** and **0.615**, actual **1.0**;
  `CLIPPED` deltas −0.33 and −0.385 are correct (they are the signed overshoot
  `clipped − unclipped`), so the log has one column that is exact and one that
  is fabricated in the same event.
- **A clip is logged for a step that was overwritten.** Independent measurement:
  axis at 1.0, batch = [cognition 0.9 (conf 1.0), mneme −0.4 (conf 1.0)]; the
  engine ends at 0.78 (mneme's step), yet a `CLIPPED` event for cognition is
  recorded with `position_after 1.0`. The log asserts an event at the boundary
  that the tick never visited.
- **No disposition vocabulary.** 8 event types, none for superseded/overridden.
  The dropped push is not absent from the log; it is present and wrong.

This matters because the event log is the framework's audit surface: it has
query helpers (`count_by_source`, `dominant_feedback_source`,
`detect_cross_pillar_conflicts`, `clip_stats`, `feedback_density`,
`stress_timeline`) and it is the thing a test or a dashboard reads to answer
"what moved the axis". Every one of those helpers reads the same fabricated
rows. `dominant_feedback_source` will attribute the axis to a pillar that never
moved it; `detect_cross_pillar_conflicts` reports a conflict between two pushes
of which only one was applied; `clip_stats` counts clips of steps that were
discarded.

### 2.6 The shipped conflict detector, examined

`TensionEventLog.detect_cross_pillar_conflicts()` (isonome/equilibrium/event_log.py:834)
is the framework's existing answer to "did pillars disagree". Read against the
measurement:

1. **It reads the same rows.** After the collision it reports
   `{axis: consolidate_prune, pillars: {cognition, mneme}, opposing_deltas:
   {cognition: −0.07, mneme: 0.21}, conflict_intensity: 0.14}` — one of those
   two pushes was dropped. `detects_that_one_pillar_was_dropped` is not a field
   it can fill.
2. **Its intensity is magnitude, not disagreement.** `intensity =
   min(Σ|pillar totals| / 2, 1)`. For (−0.07, +0.21) that is 0.14. Two pillars
   pushing −0.07 and +0.07 (perfect cancellation, the maximal disagreement in
   outcome terms) would read **0.07**, *smaller* than two pillars pushing −0.7
   and +0.07 (a mild disagreement, mostly agreement in magnitude) which reads
   0.385. The formula ranks "how much force was in the room" above "how much
   they disagreed". A disagreement measure is `1 − |Σ| / Σ|·|` (cf. the conflict
   coefficient `K` in Dempster–Shafer combination, which is exactly the mass
   assigned to the empty set) — in cell B that ratio is **0.579882**.
3. **No tick window.** It pools per-pillar totals over the entire `self._events`
   list. Measured: the entry is identical after 20 further ticks on another
   axis. A conflict from tick 3 is reported forever, merged with every later
   one; a real conflict at tick 90 is indistinguishable from noise at tick 3.
4. **Opposing signs require totals, not events.** A pillar that pushed −0.05
   at tick 1 and +0.05 at tick 2 nets to zero and is excluded from
   `opposing_deltas` — so a pillar that changed its mind is invisible, and a
   long alternating disagreement averages away.
5. **It is correct about the one thing it claims.** Same-sign collisions report
   `[]`; a single-pillar axis reports nothing. It is a conservative *existence*
   detector ("did two pillars ever push this axis oppositely"), not a per-tick
   arbitration record.

### 2.7 Shadow costs of a drop

A dropped feedback is not free (cell F). Three Cognition pushes on one axis,
one batch, cooldown enabled:

- **One step**: −0.1 → −0.067 (the last push at its cooldown multiplier).
  Algebraically: deltas 0.24 each, multipliers 1.0, 0.5, 0.25 → the surviving
  step is 0.24 × 0.25 = 0.06, × 0.55 gain = 0.033.
- **Three hits**: `cooldown_state_for(consolidate_prune, cognition)` →
  `{hit_count: 3, current_multiplier: 0.25}`, and the next real push from that
  pillar gets **0.125**.
- **So the drop both hides and silences.** A pillar that pushes three times in
  one tick (e.g. GC + plan + stress) reaches the axis once at a quarter
  strength and has spent its budget for the next push. Under DEP-031 (a
  suppressed hit re-stamps the window) the silence can be made permanent at
  cadence.
- **Counters disagree.** `engine.total_feedback_received` and `_feedback_count`
  increment once per *unique axis per batch* (1 for a 2-feedback batch);
  `IsonomeAgent._feedback_applied += len(all_feedback)` increments per offered
  feedback (2). Measured on the collision tick: agent 2, engine 1. `agent.stats()`
  reports `feedback_applied: 2`. Two public counters that are supposed to count
  the same thing differ by the drop rate.

### 2.8 Determinism

The direction asks "is the order deterministic". Measured: **yes, given the same
agent construction** — the same batch produces the same position on repeat, and
the agent's pillar order is a constant. What is not deterministic-by-design is
anything downstream of the *construction*: the order is an emergent property of
a literal list and of dict insertion, so adding a pillar to `_pillar_map`, or
reordering the literal `[cognition, praxis, mneme]`, changes which pillar wins
on every shared axis with no failing test. `from_dict()` rebuilds the map in the
same order but as three separate `if` blocks (lines 658/667/676), so the
constant is duplicated in two places; it is stable across a resume only because
both copies currently agree. A test that pins "Mneme wins
`consolidate_prune`" would currently be pinning an implementation constant
(`_pillar_map` literal order) rather than a contract — the probe's
`batch_order` cell exists precisely so a future change to that literal shows up
as a measured difference.

### 2.9 Does the drop have a size? (effect sizes)

- One collision, two feedbacks, same sign: 0.022 of axis range (13.7% of the
  movement the sum rule would have produced).
- Three feedbacks, mixed sign: 0.12–0.21 of range depending on the rule
  (spread 0.210375, cell B) — up to a sign flip.
- Log distortion: absolute logged deltas 0.28 vs 0.1155 movement (2.4×);
  `position_before` error up to 0.33 at a clip (0.67 logged vs 1.0 actual).
- Cooldown distortion: ×0.25 on the surviving step + ×0.125 on the next push
  after three offers.
- Counter distortion: 2× at a 2-feedback collision (agent 2, engine 1).

These are not small for a controller whose whole job is a few hundredths of an
axis per tick (the default `learning_rate`s are 0.03–0.08 and a typical
feedback is 0.05–0.15 weight).

---

## 3. What to build

Phased, smallest first; none of these is needed for the measurement to be
useful, which is why the probe is read-only.

**Phase 1 (read-only, additive): an arbitration record.** For each `(tick,
axis)` with ≥ 1 offered feedback, record: the offered list
`[(source, signal, confidence, reason)]`, the aggregate step, the rule name, and
per-offer `disposition ∈ {applied, superseded, clipped, filtered,
cooldown_damped}` with the multiplier each received. Expose it as
`engine.last_arbitration(axis)` or a `TensionEventLog.query(kind="arbitration")`.
This is the object direction 11 says is missing; it can be built without
changing a single number the engine computes today.

**Phase 2 (semantics): make the rule explicit.** `apply_feedback_batch(batch,
*, rule=None)` with `rule ∈ {"sum", "last", "first", "max_confidence",
"confidence_weighted_mean"}`; default `"sum"` — because that is what the
sequential method does and what the batch docstring already claims — and record
the rule in the arbitration record. Migrating default to `"sum"` changes numbers
on collisions only; the probe's table gives the expected values per rule so the
migration can be tested.

**Phase 3 (bookkeeping): stop charging for drops.** Call `check_and_apply` only
for the offers the rule actually applies (or charge and refund in the record);
count `total_feedback_received` once per *applied* feedback and make
`_feedback_applied` the same number, or split into `feedback_offered` /
`feedback_applied`.

**Phase 4 (detector): windowed, disagreement-based conflict.** Make
`detect_cross_pillar_conflicts(agent_tick=None, window=None)` group by
`(agent_id, agent_tick, axis_id)` using the attribution fields DEP-025 already
added (`event.agent_tick`), intensity `1 − |Σ| / Σ|·|` (a true disagreement
ratio), and mark whether the losing side was applied. This is a small change to
an existing helper, not a new subsystem.

### Design rules (R0–R8)

- **R0** — Every offered feedback gets a disposition. "Dropped" is a value in
  the record, never an absence.
- **R1** — A rule is a parameter with a name and a default written in one place;
  the rule in force is recorded with the outcome.
- **R2** — Priority, if used, is data (a declared rank per pillar or per axis),
  not the iteration order of a container.
- **R3** — `f(batch)` must equal `for f in batch: f()` for the rule the
  docstring claims. If a batch is a different operator than a loop, say so in
  the name (`arbitrate`, not `apply_…_batch`).
- **R4** — Record `position_before` from the axis, never reconstruct it.
- **R5** — A delta column means the applied movement, or it is named
  `weighted_signal`. Two quantities, two columns.
- **R6** — No side effect (cooldown, counter, history, oscillation window) for a
  feedback that did not move the axis. If an offer must be counted, count it as
  an *offer*.
- **R7** — Conflict is disagreement (`1 − |Σ|/Σ|·|`), not magnitude, and it is
  scoped to a tick.
- **R8** — A log that records a transition must chain: `event[i].before ==
  event[i-1].after` within a tick, and `first.before == axis.position` before
  the tick.

### Invariants the probe pins (cell G)

| invariant | today |
|---|---|
| commutative over batch permutations | ✘ |
| batch == sequential loop | ✘ |
| associative across tick boundaries | ✘ |
| log chain `before[i] == after[i−1]` | ✘ |
| every feedback has its own transition | ✘ |
| `before + Σdelta == after` | ✘ |
| deterministic on repeated identical input | ✔ |
| winner is the last element in the batch | ✔ |

---

## 4. Cross-Domain Impact

**4.1 Behaviour-based robotics already has this taxonomy, and it is a design
choice.** Pirjanian (1999) splits coordination into *arbitration* (one
behaviour takes control: priority-based, state-based, winner-take-all) and
*command fusion* (several behaviours contribute: superposition, fuzzy, voting).
The framework's batch is an arbitration mechanism wearing fusion's clothes: it
is winner-take-all with the winner chosen by list position, and neither the
taxonomy's arbitration rules (priority declared, winner-take-all by a winner
function) nor its fusion rules (sum, mean, weighted vote) are implemented. DAMN
(Rosenblatt 1997) is the reference design for the *correct* form of what the
framework needs: behaviours do not send commands, they send votes over a
command space, a single arbiter fuses them, and every behaviour is assigned a
weight reflecting its priority — the arbiter, not the arrival order, decides.
The reading for isonome: it already has the arbiter (the engine), it is missing
the vote/priority structure and the record of the decision.

**4.2 Control allocation is the mature engineering answer to "many controllers,
one actuator".** Johansen & Fossen (2013) survey control allocation for
over-actuated systems: a virtual control demand `τ_c` is distributed across
effectors, with `u ∈ U` (saturation and rate constraints) handled by an
explicit optimisation — `min ||Q s|| s.t. τ_c − h(u) = s` — where the weight `Q`
*prioritises which requirement is honoured when the demand cannot be met*. That
is the piece the framework lacks on two counts: (a) when a demand cannot be
honoured, a weighted residual records what could not be honoured (the "slack"
`s`) rather than silently discarding an input; (b) priorities are an explicit
weight matrix, not an order. Härkegård & Glad (2005) show the design freedom of
allocation and optimal control coincide for quadratic cost — i.e. "pick a rule"
is equivalent to "state the cost", and today's LWW rule corresponds to a cost
that weights the last pillar infinitely and the others at zero.

**4.3 "Last writer wins" is a named, priced semantics in distributed systems.**
A register that keeps only the last write is the LWW-Register of CRDT theory
(Shapiro et al. 2011), and the paper's own summary is the finding here: *"LWW
ensures a total order of operations, at the cost of losing concurrent updates."*
The framework pays that cost without getting the total order's guarantee —
because the "last" in its LWW is not a timestamp or a Lamport clock (`Feedback`
does carry a `timestamp`, which the arbitration never reads), it is position in
a dict iteration. In the database vocabulary this is a **lost update** (P4 in
the adversarial-ambiguity taxonomy of Berenson et al. 1995), and the isolation
literature's remedy is the same as the one proposed here: make the lost write
observable (the anomaly is defined by an interleaving in which one write is
overwritten and no record survives) rather than pretend it did not exist. If a
real LWW is wanted, the ordering key should be `(timestamp, pillar_rank)` — a
total order with a tie-break — not list index. Sequential consistency (Lamport
1979) is likewise the property a batch *claims* ("all adjustments computed
before any axis is updated") and does not deliver: the result is not the same as
any sequential execution of the individual operations — not the sum, not the
first, not the last *in program order*; it is the last in container order.

**4.4 Neuroscience: superposition vs competition are two different mechanisms,
and only one of them is arrival-order.** Mussa-Ivaldi, Giszter & Bizzi (1994)
stimulated two spinal sites in the frog and measured *vector summation* of the
two force fields (equivalent to linear summation in 83% of tested cases) — the
nervous system's superposition is additive and therefore order-free. When the
nervous system does use competition, it is not arrival order: Cisek's (2007)
affordance competition hypothesis has potential actions specified in parallel
and competing through lateral inhibition *over time* until one wins, with bias
inputs from prefrontal cortex and basal ganglia — competition is a dynamical
process with a resolution horizon, not a race to be processed last. Optimal
feedback control (Todorov & Jordan 2002) is the third form: multiple tasks are
combined as a weighted *sum of costs*, which again makes the composition an
addition. An architecture that flips a whole axis on the last-arriving nudge is
not doing any of the three.

**4.5 Evidence combination has the conflict-measurement lesson already.** In
Dempster–Shafer theory the combination of two bodies of evidence normalises by
`1 − K`, where `K = Σ_{B∩C=∅} m_1(B) m_2(C)` is *the mass assigned to conflict* —
and the standard critique (Zadeh 1986; Yager 1987) is that normalising conflict
away produces counter-intuitive results when sources disagree strongly. The
framework's conflict-intensity (`Σ|totals|/2`) is the opposite mistake from
Dempster's (it *over*-weights magnitude and under-weights disagreement), but the
family lesson is the same: a combination rule must expose the conflict mass, not
eat it. Cell B's `conflict_ratio 0.579882` is the conflict mass that today's
overwrite eats entirely.

**4.6 Machine learning: gating is learned arbitration and it is trained.**
Mixtures of experts (Jacobs, Jordan, Nowlan & Hinton 1991) put a *gating
network* over several experts; the gate is a learned function of the input,
normalised (`p_j = exp(x_j)/Σ exp(x_i)`), and its weights are trained by the
same objective as the experts. Two takeaways: (i) an arbiter is a parameterised
object that can be learned/measured, and (ii) the mixture is a soft one — the
stochastic switch chooses an expert with probability `p_j`, so a compromise is
the default and a hard choice is explicit. Opinion pooling (Stone 1961) gives
the closed-form version of the soft rule: choose weights `λ_i ≥ 0, Σλ_i = 1` and
pool; weights equal → democratic, weights on confidence → the
`confidence_weighted_mean` row of the menu. If the framework ever wants a
learned arbiter (which pillar to trust on which axis, given outcomes), the
gating-network form and the opinion pool are the two ready-made shapes, and
cell B's table is its correctness baseline.

**4.7 Impact on isonome's other surfaces.** (a) The dashboard's tension panel
reads the engine, so it inherits the drop invisibly — a "pillar activity" panel
that reads `count_by_source` will show two pillars as active movers on a tick
where one moved. (b) `FleetTensionView` aggregates snapshots, so a fleet-level
arbitration question ("which member's Cognition wins on `consolidate_prune`")
has the same answer as the single-agent one. (c) `TensionSafetyFilter` (DEP-020)
runs on the batch *before* phase 1 and scales or rejects feedbacks per offer —
it therefore filters offers that may then be dropped, i.e. its counters
(`filter_interventions`) can count interventions on discarded pushes as well;
the same disposition field would fix that. (d) Any consumer that fits a model to
the event log (`dominant_feedback_source`, `pillar_stress_scores`,
`detect_convergence_from_events`) is fitting to rows that include a push that
never acted.

---

## 5. Literature

Annotated; the number in brackets is the item's standing in this direction's
sources (28 items).

**Behaviour coordination / arbitration**

1. Brooks, R. A. (1986). A robust layered control system for a mobile robot.
   *IEEE Journal on Robotics and Automation*, 2(1), 14–23. [priority-based
   arbitration: layers suppress/inhibit; the layer order is the declared
   priority]
2. Pirjanian, P. (1999). *Behavior Coordination Mechanisms — State-of-the-art*.
   Tech-report IRIS-99-375, Institute for Robotics and Intelligent Systems,
   USC. [the arbitration/command-fusion taxonomy; names priority-based,
   state-based, winner-take-all, superposition, fuzzy, voting]
3. Rosenblatt, J. K. (1997). DAMN: a distributed architecture for mobile
   navigation. *Journal of Experimental & Theoretical Artificial Intelligence*,
   9(2–3), 339–360. [behaviours vote; a central arbiter fuses; weights express
   priority; the arbiter, not arrival order, decides]
4. Pirjanian, P. & Matarić, M. (1999). Multiple objective vs. fuzzy behavior
   coordination. [as cited in the survey; multi-objective fusion over a command
   space — the voting family in ML terms]
5. Khatib, O. (1986). Real-time obstacle avoidance for manipulators and mobile
   robots. *The International Journal of Robotics Research*, 5(1), 90–98.
   [potential fields: superposition of repulsive/attractive fields — the
   canonical additive fusion]

**Control allocation / saturation**

6. Johansen, T. A. & Fossen, T. I. (2013). Control allocation — a survey.
   *Automatica*, 49(5), 1087–1103. [demand distributed across effectors with
   `u ∈ U`; `min ||Q s||` — prioritisation by weights, slack recorded]
7. Härkegård, O. & Glad, S. T. (2005). Resolving actuator redundancy — optimal
   control vs. control allocation. *Automatica*, 41(1), 137–144. [for quadratic
   cost, allocation and optimal control give the same design freedom — a rule
   is a cost]

**Distributed systems / concurrency**

8. Shapiro, M., Preguiça, N., Baquero, C., & Zawirski, M. (2011). Conflict-free
   replicated data types. *SSS 2011*, LNCS 6976, 386–400. [LWW-Register: "a
   total order of operations, at the cost of losing concurrent updates"]
9. Berenson, H., Bernstein, P., Gray, J., Melton, J., O'Neil, E., & O'Neil, P.
   (1995). A critique of ANSI SQL isolation levels. *SIGMOD '95*, 1–10. [P4 lost
   update / P4C cursor lost update; anomalies are defined by the surviving
   interleaving]
10. Lamport, L. (1979). How to make a multiprocessor computer that correctly
    executes multiprocess programs. *IEEE Transactions on Computers*, C-28(9),
    690–691. [sequential consistency: the result must equal some sequential
    execution respecting program order — the claim a batch makes and fails]
11. Lamport, L. (1978). Time, clocks, and the ordering of events in a
    distributed system. *Communications of the ACM*, 21(7), 558–565. [a total
    order of concurrent events is a construction, not an accident of arrival]
12. Herlihy, M. P. & Wing, J. M. (1990). Linearizability: a correctness
    condition for concurrent objects. *ACM TOPLAS*, 12(3), 463–492. [a
    concurrent object's history must look atomic to its callers — the standard
    a batch "atomic" claim would have to meet]
13. Sha, L., Rajkumar, R., & Lehoczky, J. P. (1990). Priority inheritance
    protocols: an approach to real-time synchronization. *IEEE Transactions on
    Computers*, 39(9), 1175–1185. [priority inversion: a low-priority holder
    blocks a high-priority task — the structural analogue of a dropped high-
    confidence push consuming shared budget]

**Evidence combination / aggregation**

14. Dempster, A. P. (1967). Upper and lower probabilities induced by a
    multivalued mapping. *Annals of Mathematical Statistics*, 38(2), 325–339.
    [the combination rule]
15. Shafer, G. (1976). *A Mathematical Theory of Evidence*. Princeton University
    Press. [belief functions; `K` as the conflict measure to be normalised away
    or reported]
16. Yager, R. R. (1987). On the Dempster–Shafer framework and new combination
    rules. *Information Sciences*, 41(2), 93–137. [critique of discarding
    conflict mass; alternative rules]
17. Zadeh, L. A. (1986). A simple view of the Dempster–Shafer theory of evidence
    and its implication for the rule of combination. *AI Magazine*, 7(2),
    85–90. [Zadeh's paradox: combining strongly conflicting evidence counter-
    intuitively when conflict is normalised away]
18. Stone, M. (1961). The opinion pool. *Annals of Mathematical Statistics*,
    32(4), 1339–1342. [weighted linear pool with `λ_i ≥ 0, Σλ_i = 1` — the
    closed form of confidence-weighted combination]
19. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., & Hinton, G. E. (1991).
    Adaptive mixtures of local experts. *Neural Computation*, 3(1), 79–87.
    [gating network = learned arbitration; normalised soft switch]

**Neuroscience of action selection**

20. Mussa-Ivaldi, F. A., Giszter, S. F., & Bizzi, E. (1994). Linear combinations
    of primitives in vertebrate motor control. *PNAS*, 91(16), 7534–7538.
    [vector summation of force fields; superposition is additive]
21. Cisek, P. (2007). Cortical mechanisms of action selection: the affordance
    competition hypothesis. *Phil. Trans. R. Soc. B*, 362(1485), 1585–1599.
    [parallel specification and competition resolved over time, biased by PFC/BG
    — winner-take-all as a dynamics, not arrival order]
22. Todorov, E. & Jordan, M. I. (2002). Optimal feedback control as a theory of
    motor coordination. *Nature Neuroscience*, 5(11), 1226–1235. [multiple tasks
    combined as a weighted sum of costs — additive composition in the optimal
    controller]

**Shipped systems / runtime assurance**

23. ROS 2 `twist_mux` (docs.ros.org, `ros-teleop/twist_mux`). [declared integer
    priority 0–255 per input, per-input timeout, `locks` that mask lower
    priority; exactly one input selected; priority is configuration]
24. Bauer, A., Leucker, M., & Schallhart, C. (2011). Runtime verification for
    LTL and TLTL. *ACM Transactions on Software Engineering and Methodology*,
    20(4), 1–64. [witnesses for a violation must be observable; an event that is
    not in the trace cannot be verified — the disposition field is the witness
    a per-tick arbitration monitor needs] (from direction 8)
25. Johansen & Fossen (2013) §on saturation, again — cited here for the
    explicit "what could not be honoured" slack. (counted once, item 6)

**Framework (internal) sources**

26. `research/safety-constrained-autonomy.md` (direction 6). [DEP-019: `delta`
    in the log was already distinguished from the step in the CLIPPED branch;
    DEP-020: the band filter runs before phase 1, so it can act on an offer that
    is then dropped]
27. `research/liveness-monitors-adaptive-components.md` (direction 8). [DEP-031:
    `FeedbackCooldownManager` re-stamps its window on suppressed hits — the
    mechanism that turns a ghost hit into a lock-out]
28. `research/credit-assignment-across-ticks.md` (direction 10). [DEP-041..043:
    the tick/clocks that make a per-tick arbitration record possible; the
    feedback event clock that the adaptive controllers read]

*(Items 18–25 and 2–5 are the "second layer" citations; the measurement does not
depend on them, the design recommendations do.)*

---

## 6. Open questions

1. **How often does a collision actually occur in a run?** The probe shows
   reachability and a deterministic trigger; a long auto-GC/pressure run was not
   measured. The relevant quantity is collisions per 100 ticks per axis, and it
   is cheap to instrument once the disposition record exists (Phase 1).
2. **Is `sum` the right default for a homeostat?** Superposition is order-free
   and matches the sequential method, but it doubles the effective gain when two
   pillars agree (the axis moves 0.1155 + 0.0385 = 0.154 in cell A instead of
   0.1155) and can reach the clip sooner. A possibly better rule is
   "sum with a per-tick budget" (a control-allocation-style weighted residual) —
   a design question, not a measurement.
3. **Should `Feedback` carry a priority?** The event log already records
   `source_pillar`; a `priority: int = 0` or a per-axis priority table would let
   a declared rule replace the hidden one. The `timestamp` field is already
   carried and currently unread by the arbitration — a `(timestamp, rank)`
   total order is available without a schema change at the timestamp end.
4. **What is the right conflict semantics?** Origin vs subject disagreement: two
   pillars pushing the same axis in opposite directions (subject conflict) vs
   two pillars writing an axis neither owns (authority conflict — the
   cross-pillar write at `cognition/pillar.py:929`). The D-S `K` measures the
   first; the second has no analogue and may be the more important one for a
   three-pillar architecture.
5. **Does the batch also drop axis-level state?** `_history[axis_id].append`
   (oscillation window), `velocity_tracker.on_position_update`,
   `_adaptive_damping.on_feedback` and `_convergence_detector.on_position_update`
   each fire **once per unique axis** per batch, not once per feedback — so a
   collision also shrinks the oscillation evidence to one sample for that tick.
   Not measured here; a one-line extension of cell F.
6. **`filtered` and `clipped` events for dropped offers.** Measured for
   `CLIPPED` (a clip is recorded for a step that was overwritten). `FILTERED`
   events from `TensionSafetyFilter` in batch mode are recorded the same way —
   worth pinning separately when the disposition record lands.

---

## 7. Reproduce

```bash
cd /root/isonome-framework

# all seven cells, JSON
python examples/arbitration_probe.py --json

# one cell
python examples/arbitration_probe.py --cell A     # rule: last-writer vs sum
python examples/arbitration_probe.py --cell B     # the six-rule menu
python examples/arbitration_probe.py --cell C     # permutations / tick split
python examples/arbitration_probe.py --cell D     # the log, the clip, the detector
python examples/arbitration_probe.py --cell E     # static sites + real tick
python examples/arbitration_probe.py --cell F     # cooldown and counters
python examples/arbitration_probe.py --cell G     # invariants

# the pinned numbers
python -m pytest tests/test_arbitration_probe.py -q     # 32 passed, <1 s
```

Headline numbers to look for:

| cell | field | value |
|---|---|---|
| A | `same_sign.batch` / `.sequential` | −0.1385 / −0.1605 |
| A | `opposite_sign.batch` / `.batch_reversed` | 0.0155 / −0.1385 |
| A | `high_conf_then_low_conf.batch` | −0.111 (conf 0.1 wins) |
| B | `spread` | 0.210375 |
| B | `conflict_ratio` | 0.579882 |
| B | `engine_matches` | `["last_writer"]` |
| C | `distinct_count` (of 6 permutations) | 3 |
| C | `single_batch` / `split_2_then_1` | −0.0868 / 0.0232 |
| D | `collision.feedback_applied_events` | 2 |
| D | `collision.log_chain_continuous` | False |
| D | `clip_case.events[1].position_before` | 0.67 (actual 1.0) |
| D | `conflict_detector.after_collision[0]` | intensity 0.14, deltas −0.07 / 0.21 |
| E | `site_count` / `cross_pillar_sites` | 10 / 1 |
| E | `real_tick.after` | −0.1385 (sum would be −0.1605) |
| F | `cooldown.state_after.hit_count` | 3 (for 1 step) |
| F | `agent_counters_after_collision_tick` | agent 2, engine 1 |
| G | `commutative`, `batch_equals_sequential`, `conservation_logged_delta` | all False |

Full suite at the time of writing: **3376 passed, 4 skipped, 1 env-only
jax/mujoco failure** (`tests/test_sim_backend_gap.py::test_mjx_bridge_raises_without_jax`,
pre-existing, environment).

---

## 8. Ratings

- **Quality**: 4/5 — every claim is a number from a read-only probe, the
  composition rule is identified exactly (`last_writer` matches on all three
  scripted pairs and on the real tick), and the audit findings (phantom events,
  reconstructed `position_before`, clip on a discarded step, ghost cooldown
  hits) are independently reproducible. It loses a point because the *frequency*
  of collisions in a long run was not measured (only reachability), and because
  the "which rule is right" question is left as a design recommendation rather
  than settled by an experiment.
- **Publishability**: ★★☆ — workshop / systems paper. The general lesson
  ("an arbitration rule that is an iteration order and an audit log that records
  the losers as winners") is a good case study at the intersection of
  behaviour-based control and systems correctness, with the CRDT/LWW and
  control-allocation literatures as the two frames; the contribution is a
  measurement + a disposition-record design, not a new mechanism.
- **Contribution**: ◆◆◇ — solid: it names a defect class the framework's own
  tests cannot see (batch ≠ loop), quantifies it (0.21 of axis range spread
  across rules; 2.4× log-delta distortion; 3→1 cooldown), and proposes a small
  additive object (`ArbitrationRecord` with per-offer disposition) that also
  answers directions 6 and 10's open asks.
