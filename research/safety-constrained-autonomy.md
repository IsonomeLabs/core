# Safety-Constrained Autonomy: Research Findings

**Date**: 2026-12-31
**Research Topic**: Research Direction 6 — Safety-Constrained Autonomy
**Status**: Completed
**Rating**: Publishability: ★★☆ | Contribution: ◆◆◇
**Quality**: 4/5

---

## Summary

Direction 6 asked three things: how do we formally verify that a tension-based
controller stays within safety bounds; can a Lyapunov function be derived for an
equilibrium-based agent; and what does the safety literature say about governing
a controller that adapts its own gains. The answer to the first question turns
out to be **mostly "you are verifying the wrong object"**, and answering it
required measuring the engine itself.

Key findings:

1. **The equilibrium engine is a saturating integrator, not a controller.**
   `TensionAxis.adjust()` computes `p ← clip(p + (1−d)·s·c)`. Damping `d`
   multiplies the step (it is a gain), there is no term in `p − p*`, and the
   momentum restoring force is opt-in (`enable_momentum_restoring_force=False`
   by default). Measured on the default 8-axis engine with exogenous zero-mean
   feedback: at amplitude 0.05 the RMS deviation from default grows as
   `t^0.47` (log-log slope over ticks 10→100; a random walk is 0.5, restoring
   dynamics is 0.0), and at amplitude 0.5 the position saturates at an RMS of
   0.59–0.71 against the **1/√3 = 0.577** that a uniform distribution on the
   clip interval predicts. The stationary law is the signature of a reflected
   bounded walk, not of a setpoint controller. A Lyapunov function for the open
   loop does not exist: for `V = ½Σp²`, `ΔV = p·(1−d)·s·c` is indefinite —
   any caller can raise it.
2. **Boundedness is a property of the clamp, and the clamp is not in the audit
   trail.** Under ±0.5 per-tick feedback, 10.2% of steps (328/3,200) would
   leave the interval before clipping, 54% of ticks have at least one axis
   sitting exactly on ±1 (mean 1.38 boundary axes per such tick), and
   `TensionEventType` has no CLIPPED event — so the log cannot distinguish
   "the loop returned" from "the wall held the axis". Two trajectories under
   identical input with a 0.25 initial separation keep that separation **exactly**
   (max gap = start gap to 1e-16); their separation decays only *after* a clip
   binds (first decay tick 34 vs first clip tick 6; zero decays before any
   clip), i.e. the only contraction in the engine is the saturation nonlinearity.
3. **The closed-loop restoring term is a deadband relay, i.e. the closed loop
   is a switched system.** `BasePillar._emit_stress_feedback()` returns nothing
   when stress ≤ 0.3, and above it pulls **one** axis — the most-drifted own
   axis — by `min(|p − p*|, stress·0.10)`. Consequences: (a) there is no
   asymptotic stability to default even with pillars attached, only
   convergence to a deadband (practical stability); (b) the axis selector makes
   the vector field piecewise-affine with one mode per candidate axis, so the
   certificate object is a *switched*-system Lyapunov function, not a single
   quadratic; (c) **restoring authority saturates at 10% of a single caller's
   authority** (one `Feedback` may move an axis by up to 1.0; the pull is
   capped at 0.10). Measured with pillars attached and ±0.6 feedback at 50%
   density: the deadband is open on 96.3% of ticks (385/400), max stress
   0.74–0.88, boundary occupancy 7.8–11.5% — the closed loop rests near the
   wall rather than near default, and the deadband is not a selective
   emergency trigger in that load regime.
4. **The certificate the literature actually offers is a filter, not a
   theorem about the controller.** Control barrier functions (Ames et al.
   2019), predictive safety filters (Wabersich & Zeilinger 2021), backup
   CBFs (Chen et al. 2021), Simplex / runtime assurance (Sha 2001) and
   shielding (Alshiekh et al. 2018) all put the guarantee in a **separate,
   simpler component that can veto the potent controller**, not in the potent
   controller. The isonome analogue is a filter between a pillar's `Feedback`
   and `apply_feedback_batch`. The existing `clip` is already such a filter
   (an exact projection onto [-1,1]); its strength — it holds for *any* signal —
   is exactly why it certifies nothing about the caller.
5. **A sector-bounded-gain argument is unsound here.** The discrete-time
   Kalman conjecture is false (second-order counterexamples, Heath et al.
   2015; periodic constructions, 2020), so "damping ∈ [0.1, 0.95] ⇒ 0 < gain
   < 1 ⇒ stable" is not a proof. The realized nonlinearity (deadband +
   saturation + mode selector) has to be certified on its own terms:
   piecewise-affine reachability/SMT (decidable for this size), SOS/multiple
   Lyapunov per mode, or contraction analysis where a metric exists — and for
   the open loop no contraction metric exists either, since separation is
   preserved exactly on the unsaturated region (measured), a proof that no
   uniform contraction rate can be claimed.
6. **The adaptive damping controller latches at maximum damping after one
   oscillation episode (measured defect, DEP-018).** iid ±0.5 noise never
   triggers it (max severity 0.445 < 1.0, zero axes changed), but a coherent
   ±1.0 sign-flipping burst (period 5) produces 33 oscillation events and
   drives 7 of 8 axes to `d = 0.95` (gain 0.05 — a 5–20× authority cut) and one
   to 0.829; **500 subsequent ticks of quiet noise change nothing**. Root
   cause: both `apply_feedback()` and `apply_feedback_batch()` do
   `axis.model_copy(update={"damping": adaptive_d})` and store that copy, so
   the *static* `TensionAxis.damping` field (documented as "the configured
   static value", and the anchor the decay branch compares against) is
   overwritten every tick; phase 4 then passes the overwritten field as
   `base_damping`, so `new_damping > base_damping` is never true and the
   "stability sustained → decay" path is dead after the first boost. The
   latch is serialized by `to_dict()`, so it survives restart. This is the
   safety-vs-liveness distinction in one measurement: the scheduler trades all
   responsiveness for a safety statistic and never gives it back.
7. **The monitor is inside the controller and the safety function is not
   separate.** `_check_oscillation()` is called from the update path, is
   windowed (`deque(maxlen=8)`), threshold std 0.6, and only increments a
   counter / logs an event (its docstring still says it raises
   `TensionOscillationError`; the code deliberately does not). `SafetyGovernor`
   gates *lifecycle mode*, not trajectories, and `EmergencyStop` is an
   exception that bypasses layers. There is no component whose job is "is this
   axis inside the declared envelope, and if not, take authority" — which is
   what ISO 13849 / Simplex-style separation requires, and the reason the
   clamp goes unrecorded.
8. **What to build first (small, read-only):** an `EnvelopeAudit` observer that
   reports, per tick, boundary occupancy, prospective clip binds, deadband
   state, and a verdict `bounded_by ∈ {DYNAMICS, CLAMP}`, plus a CLIPPED event
   in the tension event log — no control-path change. Then a
   `TensionSafetyFilter` with a declared band `p_max < 1` (projection of each
   step to the band, default off) whose falsifiable question is: at `p_max = 0.8`,
   what fraction of feedback steps does it intervene on, and does the
   pre-registered trajectory change exceed the MDE? Registered as DEP-018
   (with the latch defect) in the dependency tracker.

---

## Deep Analysis

### 1. One word, three properties

"Safety" in a control context is at least three mathematically distinct claims,
and the isonome codebase supports one of them:

| property | statement | isonome object |
|---|---|---|
| boundedness (hard safety) | `x_t ∈ X` for all `t` | `TensionAxis.clip = (-1, 1)` |
| convergence (homeostasis) | `x_t → x*` (or to a band) under the design policy | *not in the engine*; only in callers |
| invariance (viability) | from `x_0` there exists an admissible input keeping `x_t ∈ X` for all `t` | no notion of admissible input exists |

Confusing these is the classic failure mode. A boundedness proof obtained from
a clamp is a statement about the clamp; a convergence proof for a feedback law
is a statement about the caller that supplies the feedback; an invariance
statement requires declaring which inputs are admissible, and the framework
currently declares only `|signal| ≤ 1, 0 ≤ confidence ≤ 1` per `Feedback`,
which is too weak to make any band but the clip invariant (see §5).

The second distinction is safety vs **liveness**, which this audit turns up in
concrete form: the adaptive damping controller (§6) achieves its safety
statistic (windowed position std) by cutting authority to 5% and then never
restores it. The system is "safe" and permanently inert. Runtime-assurance
work is careful about exactly this pair; a homeostatic agent has both
obligations — stay in the envelope *and* still act.

### 2. What the engine is: a saturating integrator

`isonome/types/__init__.py`:

```python
def adjust(self, delta: float, *, clip: bool = True) -> TensionAxis:
    effective_delta = delta * (1.0 - self.damping)
    new_pos = self.position + effective_delta
    if clip:
        new_pos = max(self.clip[0], min(self.clip[1], new_pos))
    return self.model_copy(update={"position": new_pos})
```

and `EquilibriumEngine.apply_feedback_batch()` applies
`axis.adjust(fb.signal * fb.confidence)` per axis. There is no error term in
`position − default_position` in the engine. `default_position` is used by
callers (health score, stress feedback, the velocity tracker) and by
`MomentumRestoringForce`, which is opt-in and off by default
(`enable_momentum_restoring_force: bool = False`).

Measured with `examples/safety_envelope_probe.py` (seed 0, 400 ticks, 8 default
axes, one `Feedback` per axis per tick from a uniform distribution):

```
amp=0.05  rms(t): t=1 .0116  t=10 .0646  t=50 .1307  t=100 .1913  t=200 .3146
          log-log slope 10→100 = 0.472        (random walk 0.5, restoring 0.0)
amp=0.50  rms(t): t=1 .1162  t=10 .5876  t=50 .7139  t=100 .6110  t=200 .6522
          log-log slope 10→100 = 0.017        uniform-on-clip RMS = 0.5774
```

Two independent checks of the same conclusion:

- **Diffusion.** At small amplitude, before the clip matters, RMS ∝ √t with
  slope 0.47 (seed 1: 0.470). A setpoint controller with any restoring term
  would show slope → 0.
- **Stationary law.** At large amplitude the RMS settles on 0.58–0.71, the
  value a *uniform* distribution on the clip interval has (1/√3 = 0.577). If
  the loop were pulled toward a default inside the interval, the stationary
  distribution would concentrate around it and the RMS would fall below
  1/√3. It does not (0.5876 at t=10, 0.6110 at t=100, 0.6522 at t=200;
  seed 1: 0.4584, 0.7591, 0.5689). The axis spends its time spread across the
  whole interval.

Consequence for the Lyapunov question: take `V(p) = ½‖p − p*‖²`. Then
`ΔV = (p − p*)·(1−d)·s·c`, which is negative only when the caller's signal
happens to point inward. Since the caller is free, `V` is not a Lyapunov
function of the engine; no other smooth `V` can be either, because the engine
admits trajectories that move away from `p*` indefinitely (until the clamp).
The formal statement: **the open-loop equilibrium engine is not asymptotically
stable, and no Lyapunov function can certify it, because it is not a controller.**
This is not a defect — it is the architecture (the engine is a shared
medium, not a regulator) — but it means any "the tension system is stable"
claim is a claim about the pillars.

### 3. Separation and the saturated boundary

`examples/safety_envelope_probe.py` experiment 2 runs two engines on the same
feedback sequence, one offset by `δ = 0.25` on every axis:

```
seed 0: start_gap 0.250  max_gap 0.250  min_gap 0.000
        ticks with gap < 0.25: 366/400, first at tick 34, first clip at tick 6
        decayed before any clip: False
seed 1: start_gap 0.250  max_gap 0.250, first decay tick 55, first clip tick 3
```

Two readings, both useful:

- On the unsaturated region, `p` and `p + δ` receive the same increments, so
  `|p − p'|` is **exactly** preserved. There is no incremental contraction; a
  contraction-metric certificate cannot hold on this map (contraction analysis,
  Lohmiller & Slotine 1998, requires a metric along which all directions
  contract; here the invariant direction is the whole tangent space).
- The only event that reduces separation is a clip: both copies pinned at the
  same wall are the same point. So the contraction that exists in this system
  is *saturation-induced*, and it costs information (the wall absorbs the
  difference between two trajectories that had different causes).

This is a clean example of why boundedness and stability must not be conflated
in a report: an axis can be "stably at 1.0" in the sense that all nearby
trajectories have merged there, which is the opposite of homeostasis.

### 4. The closed-loop restoring term is a deadband relay

`isonome/base.py:_emit_stress_feedback()`:

- returns immediately if `stress_level <= 0.3`;
- selects a **single** axis: the most-drifted among the pillar's own axes;
- computes `direction = default_pos − current_pos`;
- magnitude `= min(|direction|, stress * 0.10)` for stress > 0.5 (and
  `sigma × 0.05` in the 0.3–0.5 band);
- emits a `Feedback` whose `signal` is that magnitude with inward sign.

Three formal consequences:

1. **Practical, not asymptotic, stability.** Inside the deadband the restoring
   input is exactly zero, so the origin of `p − p*` is not asymptotically
   stable; the correct claim is convergence to a band whose radius is set by
   the caller's noise, not by the controller. Any Lyapunov statement must be
   of the form `ΔV ≤ 0` outside a neighbourhood, or an ISS estimate
   `‖p − p*‖ ≤ β(‖p_0 − p*‖, t) + γ(sup‖s‖)` — and the ISS gain is the
   quantity to compute, not "stability".
2. **The closed loop is switched.** Because the relay acts on one axis at a
   time, the closed-loop vector field is piecewise-affine with up to
   `n_axes` modes; which mode is active depends on the state (argmax drift),
   and the adaptive damping controller adds another state-dependent mode
   (see §6). Certification is therefore two-layered: a Lyapunov function per
   mode (multiple Lyapunov functions; Branicky 1998) or a common quadratic via
   LMIs, plus a condition on the switching signal (dwell time; Liberzon &
   Morse 1999). The dwell-time condition is the empirically checkable one: the
   `_oscillation_window` of 8 ticks and the 6-tick stability counter are the
   only switching-rate controls in the system — they are not designed as dwell
   times but they function as such.
3. **Authority saturation.** The restoring signal is capped at
   `stress·0.10 ≤ 0.10` (since stress is bounded by 1) — at most 10% of the
   maximum single-caller step of 1.0. A caller that emits `signal = ±1.0`
   every tick moves the axis by `(1−d)·1.0` per tick (0.6–0.9 with default
   damping); the relay can remove at most 0.1·(1−d) per tick, and only from
   the single most-drifted axis. **The restoring term cannot out-pull one
   sustained caller.** This is the formal reason a tension band cannot be
   invariant unless the caller's cumulative input is bounded (a budget).

Measured with pillars attached, agent ticking, ±0.6 feedback at 50% density
(experiment 4, seed 0/1):

```
deadband open:        385/400 ticks (96.3%)     [both seeds]
max stress:           0.738 (seed 0) / 0.883 (seed 1)
boundary occupancy:   31/400 (7.75%) / 46/400 (11.5%)
```

So in this load regime the "emergency" threshold is open essentially all the
time — the relay is the normal operating restoring term, not an exception path
— and the loop still ends up near the wall. That is consistent with §2: the
closed-loop equilibrium of a bounded random walk plus a 10%-authority relay is
closer to the wall than to default.

### 5. Viability: what the envelope can and cannot guarantee

The right object for "the axis must stay in a band `|p − p*| ≤ r`" is the
**viability kernel** (Aubin 1991) — the set of states from which an admissible
input keeps the trajectory in the band forever — or, equivalently, the maximal
controlled-invariant set (Maidens et al. 2013; Saint-Pierre 1994). Two
observations:

- With the *clip* as the constraint and the *null input* admissible, the
  viability kernel of `[-1, 1]` is `[-1, 1]` itself. Vacuous: the constraint
  and the safety function are the same mechanism.
- With a band `|p − p*| ≤ r < 1` and the admissible input set
  `{|s·c| ≤ u_max}`, the kernel is empty: an adversary who holds `s = +u_max`
  accumulates `(1−d)·u_max` per tick and exits any band of radius `r` in
  `⌈r / ((1−d)·u_max)⌉` ticks. With the framework's `u_max = 1` and default
  damping, that is **2 ticks** from default to the wall. Therefore: **no
  tension band is invariant under the framework's declared input model.**
  Invariance requires a *rate* or *budget* constraint on callers, not a better
  controller.

The framework already contains exactly one such constraint:
`FeedbackCooldownManager`, applied as a multiplier `cooldown_mult ≤ 1` to
`signal·confidence` in `apply_feedback_batch`. The safety argument the code
can support today is therefore: "per-window cumulative step is bounded by
`k·cooldown_mult·u_max`", which makes the band invariant with radius
`∝ 1/(1−cooldown_mult)` if the cooldown applies with a guaranteed factor.
That is the certificate-shaped object to formalize — a budget, not a gain.
(Note: the cooldown manager is optional and off by default;
`enable_feedback_cooldown=False`.)

This is also where the CBF literature is more honest than it first appears.
The discrete-time CBF condition (Agrawal & Sreenath 2017; Ames et al. 2019)

```
h(x_{k+1}) ≥ (1 − γ) h(x_k)
```

is a statement about a *control input chosen by the safety filter*. A CBF on
isonome's axis dynamics with the pillar signal as the input would be a
statement about the filter, not about the pillars: exactly the right thing,
provided the filter is a separate component that can override the signal.
`clip` is the degenerate version (`h(p) = 1 − |p|`, γ = 0, projection onto the
box); a band-level `TensionSafetyFilter` is the non-degenerate one. Practical
discrete-time CBF implementation issues (inter-sample/zero-order-hold effects,
arXiv:2404.12329) do not bite here because the engine is already a discrete
map; the discrete-time verification/synthesis literature
(arXiv:2509.18685) is directly applicable to the projected map, which is
piecewise-affine.

### 6. Adaptive damping: a switched gain, and a measured latch

`AdaptiveDampingController.on_feedback()` boosts per-axis damping when the
windowed position std (window 8, threshold 0.6) exceeds severity 1.0, boosts
preemptively on a velocity reversal signal, and decays damping back toward the
configured base after `stability_window = 6` stable ticks. Bounds
`[0.1, 0.95]` so the effective gain `(1−d)` lies in `[0.05, 0.9]`. Since the
gain multiplies the caller's step, this is a state-dependent gain schedule on
every axis — a switched system in the sense of §4, and the object adaptive CBF
and robust adaptive CBF (Ames et al. 2014; Taylor & Ames; arXiv:2003.10028)
address: an adaptive component that changes the certified quantity must carry
its own certificate or be excluded from the guarantee.

Measured (experiment 5, seed 0):

```
phase (a) iid ±0.5, 400 ticks:   max severity 0.445, axes changed from base 0
phase (b) coherent ±1.0 sign-flip every 5 ticks, 200 ticks:
          oscillation events 33
          effective damping: 7 axes 0.95, divergent_convergent 0.829
          static damping field (TensionAxis.damping): identical to effective
phase (c) 500 ticks iid ±0.5:    effective damping unchanged (0.95 / 0.829)
```

Before the run the static dampings were the configured defaults (0.60, 0.45,
0.35, 0.40, 0.30, 0.50, 0.40, 0.40 — `DEFAULT_AXES`). After the burst,
`TensionAxis.damping` itself reads 0.95 on 7 axes. Root cause in
`isonome/equilibrium/__init__.py`:

```python
# apply_feedback_batch, phase 1
if self._adaptive_damping is not None:
    adaptive_d = self._adaptive_damping.effective_damping(fb.tension_axis_id)
    axis = axis.model_copy(update={"damping": adaptive_d})
updates[fb.tension_axis_id] = axis.adjust(effective_delta)
...
# phase 4
self._adaptive_damping.on_feedback(axis_id, self._history[axis_id],
                                   self._axes[axis_id].damping)
```

and in `on_feedback()` the decay branch:

```python
new_damping = max(self._damping_min, current - self._decay_rate)
if new_damping > base_damping:
    new_damping = max(base_damping, new_damping - self._decay_rate)
else:
    new_damping = base_damping
```

Because the stored axis already carries `damping = d_eff`, `base_damping`
equals `current`, `current − 0.02 < base_damping`, the `else` branch sets
`new_damping = base_damping = current` — so `d_eff` can never fall. This
contradicts both the class docstring ("Base damping = axis.damping (the
configured static value)") and the documented "stability sustained → decay"
rule. The latch is also **persisted**: `to_dict()` writes `axis.damping`, so a
restarted engine comes back at 0.95.

Severity: liveness, not envelope violation — the axis stays inside the clip (it
moves less). But the agent's ability to respond to *any* feedback is cut by
5–20× permanently, and a pillar that reads damping as a health signal will see
a frozen axis as "rigid and stable". Register as DEP-018 with a one-line
reproduction.

Second-order note: `_check_oscillation()`'s docstring declares
`Raises: TensionOscillationError` but the implementation deliberately does not
raise (line 1680: "Don't raise — just increment the counter"). Stale docstring;
no runtime consequence, but it is the kind of mismatch that makes a reader
believe the controller has fail-stop behaviour it does not have.

### 7. Monitoring, and why the safety function must be separate

The safety-case principle in every domain that ships autonomous control is the
same: **the component that provides the performance is not the component that
provides the safety guarantee**, and the safety function has its own
specification, its own evidence, and authority to act. Simplex (Sha 2001;
Seto et al. 1998) pairs an unverified high-performance controller with a
verified safety controller; the safety controller must (a) keep the plant in a
recoverable set from the region where it is allowed to intervene, and (b) be
provably simple. In ISO 13849 terms the safety function is a separate channel
with its own PL; in the robotics domain the earlier research on fleet control
(control-plane/data-plane, topic 3.4) noted that person detection is certified
PL d under ISO 3691-4 Annex B while the navigation stack is not certified at
all.

isonome today:

- `SafetyGovernor` gates *lifecycle mode* (`can_execute`: RUNTIME/CALIBRATING;
  `can_load_kernel`: BOOT/IDLE) and `EmergencyStop` sets SAFE_STOP and kills
  reflex. Neither observes a tension trajectory.
- `_check_oscillation()` is inside the update path (called from
  `apply_feedback` after storing the new position, and per axis in
  `apply_feedback_batch` after writing all updates), is windowed and
  stateful, and only increments `_oscillation_events` (and logs
  OSCILLATION_DETECTED when an event log is attached). It is a detector
  embedded in the controller, with no authority and no independent
  specification.
- The event log has no CLIPPED type. With 54% of noisy ticks having an axis on
  the boundary, the audit trail is silent about the mechanism that is actually
  keeping the axes bounded. "The axis stayed in range" is recorded only as
  the absence of a violation; the cause (dynamics vs clamp) is unrecoverable.
- `apply_feedback_batch()` calls `_check_oscillation` inside the write loop
  after mutating `self._axes[axis_id]`; it does not raise today, so the batch
  is atomic in practice. If a future monitor raised, the loop would leave a
  torn batch (some axes updated, some not). Worth a comment or a phase
  reorder before any throwing monitor is added.

None of this is a safety defect in the ISO sense (there is no physical plant
behind the tension axis). It is a *safety-case* defect: the objects a reviewer
would ask for — an independent envelope monitor, a recorded saturation event,
a declared admissible input set — do not exist, and the one thing that does
hold (boundedness) is supplied by a line of `max/min` that no log mentions.

### 8. What the literature settles and what it does not

**Settled.**
- Boundedness of a controller whose input is clamped is not a stability result.
  Standard anti-windup/saturation analysis (Åström & Murray, *Feedback Systems*
  ch. 11; Kothare et al. 1994): the saturation is part of the loop and must be
  in the model; a plant driven by a saturating actuator with integral action
  has windup modes that are invisible in the linearization.
- Do not infer stability from a sector condition. The discrete-time Kalman
  conjecture — a LTI plant in feedback with any sector-bounded static
  nonlinearity in the linear-stability sector is absolutely stable — is false
  for second-order plants (Heath et al. 2015, *Automatica* 60), with periodic
  counterexamples (arXiv:2009.02468). isonome's damping map is literally a
  sector-bounded scalar nonlinearity plus a deadband relay; the shortcut would
  have produced a confident false certificate.
- For a switched system, individual-mode stability does not imply stability;
  multiple Lyapunov functions with a switching condition (Branicky 1998) or
  dwell-time bounds (Liberzon & Morse 1999) are the standard tools.
- For a controller that adapts, the safety certificate must either exclude the
  adaptive element (robust CBF against parametric uncertainty, arXiv:2003.10028)
  or adapt the certificate with it (adaptive CBF; composite adaptive CBF,
  arXiv:2601.17683); a gain schedule with no certificate is an unverified
  component.
- Runtime assurance answers "what do I do when the unverified controller goes
  somewhere bad": switch to a verified fallback with an explicit region from
  which the fallback can recover (Simplex; black-box Simplex, arXiv:2102.12981;
  recent multi-agent/LLM-validator variants, PMC13722150).
- Exact verification of piecewise-affine discrete maps is decidable via
  reachability (SpaceEx line: Frehse et al. 2011; hybrid-system verification
  surveys) or SMT-encoded bounded model checking. At 8 axes with scalar gains
  the encoding is small.

**Not settled / not applicable.**
- Nothing in the control literature defines safety for a *cognitive* variable
  like "tension". The mapping is the modelling choice; the paper worth writing
  makes it explicitly: tension axis = bounded internal state; envelope = soft
  constraint; clamp = last-resort actuator; pillar feedback = unverified input.
- Viability/compute-invariance scales poorly (Maidens et al. 2013 note the
  curse of dimensionality past ~4 dimensions). For 8 axes an exact kernel is
  not tractable; a sound outer approximation (interval/LP, or SOS with a
  pre-registered test set) is the realistic object.
- Homeostasis as a control paradigm has a large biology/cybernetics literature
  (Ashby's ultrastability 1956; allostasis as goal governance,
  arXiv:2607.21771; interoceptive-machine operating ranges, arXiv:2604.24527),
  but it is largely descriptive; it does not supply certificates. The
  engineering certificates all come from the control-theoretic side.

---

## Cross-Domain Impact — mapping to isonome-framework

| research result | isonome object | what changes |
|---|---|---|
| saturating integrator, no restoring term (§2) | `TensionAxis.adjust`, `EquilibriumEngine` | stop describing the engine as a controller; a "stability" claim belongs to the pillar policy; `V = ½Σp²` is not a Lyapunov function |
| separation preserved until clip (§3) | same | no contraction certificate; "the axis is at 1.0 and stable" is saturation, not homeostasis |
| restoring authority ≤ 0.1·stress (§4) | `BasePillar._emit_stress_feedback` | the closed loop cannot overcome one sustained caller; an ISS estimate is the honest form, with gain ≈ 0.1 |
| deadband relay inflates the mode count (§4) | same | certificates need multiple-Lyapunov / dwell-time; the 8-tick window + 6-tick counter are the de-facto dwell times |
| band invariance needs a budget (§5) | `FeedbackCooldownManager` (off by default) | the budget, not the gain, is the certificate object; measure cumulative step per window |
| CBF/clip as filter (§5) | `TensionAxis.clip` | the clip is the degenerate safety filter; it certifies nothing about callers; a band-level filter is a separate component |
| layered CBF / Simplex / ISO 13849 (§7) | `SafetyGovernor`, `EmergencyStop`, event log | the envelope monitor must be separate from the loop and have authority; the log must record CLIPPED |
| adaptive gain needs a certificate (§6) | `AdaptiveDampingController` | DEP-018: the latch; and the general lesson — an adaptive component that can only degrade liveness needs a liveness monitor |
| durability of a claim across restart | `to_dict`/`from_dict` | the latch persists; any audit must be run on restored payloads too |

Two existing DEPs are adjacent and should not be conflated with this one:
DEP-008 (Constitutional Equilibrium Guard — bounded *equilibrium adjustments*,
a design proposal) is the policy-layer analogue of the clamp; DEP-012
(component attribution: adaptive vs frozen arm) is the method that would let a
certificate say *which* component is doing the work — DEP-018 cannot be closed
credibly without it (an ablation of the damping scheduler would show the
livelock directly).

### Design sketch: read-only envelope audit (phase 1)

```python
# isonome/equilibrium/envelope.py  (sketch — not implemented)
@dataclass(frozen=True)
class EnvelopeSample:
    tick: int
    boundary_axes: tuple[TensionID, ...]   # |p| == clip bound
    prospective_clip_binds: int            # unclipped target outside clip
    deadband_open: bool                    # stress > deadband
    damping_min: float
    damping_max: float
    static_damping_changed: bool           # axis.damping != configured base

@dataclass(frozen=True)
class EnvelopeAudit:
    samples: tuple[EnvelopeSample, ...]

    @classmethod
    def from_engine(cls, engine: EquilibriumEngine, ticks: int) -> "EnvelopeAudit": ...

    def boundary_occupancy(self) -> float: ...       # fraction of ticks with any axis at clip
    def clip_bind_rate(self) -> float: ...           # prospective binds / steps
    def bounded_by(self) -> Literal["DYNAMICS", "CLAMP"]: ...
        # CLAMP if clip_bind_rate > 0 or boundary_occupancy > 0
    def saturated_axes(self) -> dict[TensionID, int]: ...
```

Plus: `TensionEventType.CLIPPED` recorded when `clip` changes a target, and a
`configured_damping` field on `TensionAxis` (or a separate
`_base_damping` registry) so "the static field was overwritten" is detectable.
Nothing on the control path changes; the audit only reads.

### Design sketch: band safety filter (phase 2)

```python
# isonome/equilibrium/safety_filter.py  (sketch)
@dataclass(frozen=True)
class TensionSafetyFilter:
    band: float = 0.8           # |p - p*| <= band; must be < clip bound
    mode: Literal["project", "reject"] = "project"

    def filter(self, engine, feedbacks) -> FilterResult:
        # for each fb: target = p + (1-d)*s*c
        # if |target - p*| > band: shrink s to the boundary (project) or drop (reject)
        # return (kept_feedbacks, interventions, max_scale)
        ...
```

Exit question (pre-registered): at `band = 0.8` and the §2 noise regime, what
fraction of steps does the filter intervene on, and is the difference in the
final strength/drift distribution against the unfiltered arm larger than the
MDE? If the filter intervenes on <1% of steps, the band is not binding in this
regime and that is the finding.

### Proposed integration roadmap

- **P1 (read-only, small).** `EnvelopeAudit` + CLIPPED event + `configured_damping`
  observable. Tests: the probe's four numbers pinned (slope < 0.55, stationary
  RMS within 0.1 of 1/√3, separation preserved, boundary occupancy > 0);
  audit against a synthetic trajectory with a known clip count. No controller
  change.
- **P2 (defect).** DEP-018: stop writing effective damping into
  `TensionAxis.damping` (use a copy for the step only; pass the configured base
  to `on_feedback`), add a regression test for recovery after a burst and a
  persistence test for the restored engine. Separately, a liveness monitor that
  flags "damping pinned at max with stable windowed std" (the state the latch
  creates).
- **P3 (filter).** `TensionSafetyFilter`, default off, with the pre-registered
  intervention-rate experiment; tests for exact projection semantics on the
  boundary and for a grid of inputs (assert no target outside the band).
- **P4 (certificate).** Exact k-step reachability for the unsaturated mode and
  the saturated mode (SMT/LP encoding of the piecewise-affine map; at 8 axes
  and scalar gains this is small), and a multiple-Lyapunov condition for the
  relay-selected modes with the observed dwell time. If P4 shows the relay
  cannot be certified in any regime, the honest report is "the restoring term
  is not a certificate component" — which is already the direction §4 points.

## Open Questions

1. Is the restoring relay's 0.1·stress cap empirically graded (i.e. is 0.1 the
   result of a tuning sweep)? If not, the cap is a constant that determines
   the plausible invariant band, and it should be derived from the caller's
   admissible input bound instead.
2. Does `FeedbackCooldownManager` bound the cumulative step per window in a
   way that can be stated as a certificate? `apply_feedback_batch` calls
   `check_and_apply(axis, source, self._feedback_count)` for every feedback in
   the batch — is `_feedback_count` incremented per axis or per batch? (The
   batch increments it per axis in phase 2, after phase 1 already read it, so
   a batch of n feedbacks may share one count. Worth checking if the cooldown
   is meant as a per-axis rate limiter.)
3. What is the right recovery mechanism for an axis pinned at the clip? The
   current answer is "a caller emits an inward signal", i.e. the safety
   function is delegated to the thing being bounded.
4. Could the deadband threshold (0.3) be set from an ISS gain instead of
   chosen? An ISS estimate would relate the deadband radius to the admissible
   input bound; with `u_max = 1` no finite band exists (§5), so the first step
   is a budget, not a threshold.
5. Does the latch in DEP-018 change any published measurement (e.g. the
   iteration-040 decay numbers or the fleet-view exit question)? Those runs use
   default damping (`enable_adaptive_damping=False`), so they should be
   unaffected — but any experiment that enabled adaptive damping should be
   re-read with the latch in mind.

## Literature (annotated)

1. **Ames, Coogan, Egerstedt, Notomista, Sreenath, Tabuada (2019), "Control
   Barrier Functions: Theory and Applications", ECC.** Gives the CBF
   condition, the QP filter form, and the discrete-time variant's shape.
   Doesn't give: any statement about an input you do not control; the
   guarantee lives in the filter.
2. **Agrawal & Sreenath (2017), "Discrete Control Barrier Functions for
   Safety-Critical Control of Discrete Systems..." RSS.** The discrete-time
   condition used by the sketch.
3. **Singletary, Ahmadi, Ames (2022), "Safe Control for Nonlinear Systems with
   Stochastic Uncertainty via Risk Control Barrier Functions".** Relevant
   because isonome's inputs are stochastic from the engine's point of view;
   risk-CBF is the right relaxation of a hard envelope. Doesn't: give a
   distribution-free bound.
4. **Ahmadi, Singletary, Burdick, Ames (2019), "Safe Policy Synthesis in
   Multi-Agent POMDPs via Discrete-Time Barrier Functions".** Barrier
   functions as policy synthesis (i.e. the barrier constrains the *policy*,
   which is the pillar analogue).
5. **Wabersich & Zeilinger (2021), "A predictive safety filter for
   learning-based control of constrained nonlinear dynamical systems",
   Automatica 129.** The backup/predictive filter as an alternative when a
   CBF is hard to find. Gives: filter feasibility region. Doesn't: cheap
   online cost (a finite-horizon OCP).
6. **Chen, Jankovic, Santillo, Ames (2021), "Backup Control Barrier
   Functions: Formulation and Comparative Study", CDC.** Safety via a backup
   controller; the formal object is "there exists a backup policy that keeps
   h ≥ 0 from here". Maps to "a pillar policy that restores"; none exists in
   isonome.
7. **Ames, Grizzle, Tabuada (2014), "Control Barrier Function Based Quadratic
   Programs for Adaptive Cruise Control"** and **Taylor & Ames, "Adaptive
   Control Barrier Functions"**; **"Robust Adaptive CBFs" (arXiv:2003.10028)**;
   **"Composite Adaptive CBFs" (arXiv:2601.17683)**. The adaptive-certificate
   line: a parameter-adaptive controller needs either a robust certificate or
   a certificate that adapts. This is the direct literature for
   `AdaptiveDampingController`.
8. **Heath, Carrasco, de la Peña et al. (2015), "Second-order counterexamples
   to the discrete-time Kalman conjecture", Automatica 60**; **"Construction
   of Periodic Counterexamples to the Discrete-Time Kalman Conjecture"
   (arXiv:2009.02468).** Kills the sector-bound shortcut. Essential citation
   for any "damping < 1 ⇒ stable" claim.
9. **Lohmiller & Slotine (1998), "On contraction analysis for non-linear
   systems", Automatica 34(6):683–696**; **Tsukamoto, Chung, Slotine (2021),
   "Contraction theory for nonlinear stability analysis and learning-based
   control: A tutorial overview", Annual Reviews in Control 52**; **Giesl et
   al., "Review on contraction analysis and computation of contraction
   metrics" (arXiv:2203.01367)**. Gives the tool that this system fails to
   admit (measured: separation preserved), which is itself a useful negative
   result.
10. **Branicky (1998), "Multiple Lyapunov functions and other analysis tools
    for switched and hybrid systems", IEEE TAC 43(4)**; **Liberzon & Morse
    (1999), "Basic problems in stability and design of switched systems",
    IEEE Control Systems Magazine 19(5)**. The certificate objects for the
    deadband-relay modes.
11. **Aubin (1991), Viability Theory**; **Saint-Pierre (1994), "Approximation
    of the viability kernel"**; **Maidens, Kaynama, Mitchell, Oishi, Dumont
    (2013), "Lagrangian methods for approximating the viability kernel in
    high-dimensional systems", Automatica 49(7)**. Viability as the formal
    object for "the envelope"; the last one is honest about dimension limits.
12. **Sha (2001), "Using simplicity to control complexity", IEEE Software
    18(4)**; **Seto, Krogh, Sha, Chutinan (1998), "The Simplex architecture
    for safe on-line control system upgrades", ACC**; **"The Black-Box Simplex
    Architecture for Runtime Assurance of Autonomous CPS" (arXiv:2102.12981)**.
    The separation principle and its practical form.
13. **Alshiekh, Bloem, Ehlers, Könighofer, Niekum, Topcu (2018), "Safe
    Reinforcement Learning via Shielding", AAAI.** The pre-action filter
    (the isonome analogue: pre-`apply_feedback` filter).
14. **Åström & Murray, Feedback Systems, ch. 11 (PID); Kothare, Campo,
    Morari, Nett (1994), "A unified framework for the study of anti-windup
    designs", Automatica 30(12).** Saturation is in the loop; windup is the
    canonical warning that a clamp changes the stability story.
15. **Gelb & Vander Velde (1968), Multiple-Input Describing Functions**;
    **Slotine & Li (1991), Applied Nonlinear Control.** Deadband/relay
    analysis: the describing-function route to limit cycles is the classical
    alternative when a Lyapunov function is not available, and it is directly
    applicable to the relay of §4.
16. **Bartocci et al. (2018), "Specification-based monitoring of cyber-physical
    systems: a survey"**; **Frehse et al. (2011), "SpaceEx: Scalable
    verification of hybrid systems", CAV.** Monitoring as a distinct component;
    reachability tooling for piecewise-affine maps.
17. **Ashby (1956), An Introduction to Cybernetics**; **"Allostatic Control
    Systems: Goal Governance in Changing Environments" (arXiv:2607.21771)**;
    **"Interoceptive machine framework" (arXiv:2604.24527)**. The biological
    framing of homeostasis/allostasis and viable ranges. Descriptive, not
    certifying.
18. **"Safety-constrained and runtime-assured LLM multi-agent decision making
    for intelligent vehicle systems" (PMC13722150, 2025/2026).** A recent
    instance of an independent safety validator wrapped around an LLM planner
    — the closest architectural analogue to a pillar + safety filter stack.

## Quality Rating

**Quality: 4/5.** The measured results are sharp and reproducible (probe
committed, five experiments, seed-stable): the random-walk slope (0.47),
the uniform stationary RMS (0.59–0.71 vs 0.577), the exact preservation of
separation, the 54% boundary occupancy, the 96% deadband-open fraction, and the
damping latch with its root cause. The mapping to CBF/Simplex/viability is
standard and cited. Marked down from 5 because: (a) the closed-loop
measurement uses synthetic exogenous feedback, not a task-driven pillar
workload, so the 96% deadband figure is regime-specific; (b) the certificate
phase is a sketch (SMT/reachability and multiple-Lyapunov conditions are named,
not computed); (c) the latch is a code defect, found by probing rather than
predicted by the theory — the research direction would have been better served
by auditing the gain scheduler first. Publishability ★★☆ (workshop / systems
note): the general lesson ("boundedness by clamp is not stability; certify the
filter and the budget, not the controller; adaptive gains need liveness
monitors") is solid but the specific system is not public benchmark material.

## References

1. Ames, A. D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K., &
   Tabuada, P. (2019). Control barrier functions: theory and applications.
   *European Control Conference (ECC)*, 3420–3431.
   https://doi.org/10.23919/ECC.2019.8796030
2. Agrawal, A., & Sreenath, K. (2017). Discrete control barrier functions for
   safety-critical control of discrete systems with application to bipedal
   robot navigation. *Robotics: Science and Systems*.
3. Singletary, A., Ahmadi, M., & Ames, A. D. (2022). Safe control for
   nonlinear systems with stochastic uncertainty via risk control barrier
   functions. http://ames.caltech.edu/singletary2022safe.pdf
4. Ahmadi, M., Singletary, A., Burdick, J. W., & Ames, A. D. (2019). Safe
   policy synthesis in multi-agent POMDPs via discrete-time barrier functions.
   http://ames.caltech.edu/ahmadi2019safe.pdf
5. Wabersich, K. P., & Zeilinger, M. N. (2021). A predictive safety filter for
   learning-based control of constrained nonlinear dynamical systems.
   *Automatica*, 129, 109597.
6. Chen, Y., Jankovic, M., Santillo, M., & Ames, A. D. (2021). Backup control
   barrier functions: formulation and comparative study. *CDC*.
7. Taylor, A. J., & Ames, A. D. Adaptive control barrier functions.
   *IEEE TAC* (2018/2020); and Robust adaptive control barrier functions
   (arXiv:2003.10028); Composite adaptive CBFs (arXiv:2601.17683).
8. Heath, W. P., et al. (2015). Second-order counterexamples to the
   discrete-time Kalman conjecture. *Automatica*, 60, 140–144.
   https://doi.org/10.1016/j.automatica.2015.07.005
9. Construction of periodic counterexamples to the discrete-time Kalman
   conjecture (arXiv:2009.02468).
10. Lohmiller, W., & Slotine, J.-J. E. (1998). On contraction analysis for
    non-linear systems. *Automatica*, 34(6), 683–696.
11. Tsukamoto, H., Chung, S.-J., & Slotine, J.-J. E. (2021). Contraction
    theory for nonlinear stability analysis and learning-based control: a
    tutorial overview. *Annual Reviews in Control*, 52, 135–169.
    https://arxiv.org/abs/2110.00675
12. Giesl, P., et al. Review on contraction analysis and computation of
    contraction metrics. https://arxiv.org/abs/2203.01367
13. Branicky, M. S. (1998). Multiple Lyapunov functions and other analysis
    tools for switched and hybrid systems. *IEEE Transactions on Automatic
    Control*, 43(4), 475–482.
14. Liberzon, D., & Morse, A. S. (1999). Basic problems in stability and design
    of switched systems. *IEEE Control Systems Magazine*, 19(5), 59–70.
15. Aubin, J.-P. (1991). *Viability Theory*. Birkhäuser.
16. Saint-Pierre, P. (1994). Approximation of the viability kernel. *Applied
    Mathematics Letters*, 7(2), 29–33.
17. Maidens, J. N., Kaynama, S., Mitchell, I. M., Oishi, M. M. K., & Dumont,
    G. A. (2013). Lagrangian methods for approximating the viability kernel in
    high-dimensional systems. *Automatica*, 49(7), 2020–2029.
    https://www.cs.ubc.ca/~mitchell/Papers/myAutomatica13.pdf
18. Sha, L. (2001). Using simplicity to control complexity. *IEEE Software*,
    18(4), 20–28.
19. Seto, D., Krogh, B. H., Sha, L., & Chutinan, A. (1998). The Simplex
    architecture for safe on-line control system upgrades. *ACC*.
20. The black-box Simplex architecture for runtime assurance of autonomous CPS
    (arXiv:2102.12981).
21. Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., &
    Topcu, U. (2018). Safe reinforcement learning via shielding. *AAAI*.
    https://arxiv.org/abs/1708.08611
22. Åström, K. J., & Murray, R. M. *Feedback Systems: An Introduction for
    Scientists and Engineers*, ch. 11 (PID control; windup).
    https://www.cds.caltech.edu/~murray/books/AM08/pdf/fbs-pid_17Aug2019.pdf
23. Kothare, M. V., Campo, P. J., Morari, M., & Nett, C. N. (1994). A unified
    framework for the study of anti-windup designs. *Automatica*, 30(12),
    1869–1883.
24. Gelb, A., & Vander Velde, W. E. (1968). *Multiple-Input Describing
    Functions and Nonlinear System Design*. McGraw-Hill.
25. Slotine, J.-J. E., & Li, W. (1991). *Applied Nonlinear Control*.
    Prentice Hall.
26. Frehse, G., et al. (2011). SpaceEx: scalable verification of hybrid
    systems. *CAV*, 379–395.
27. Verification and synthesis of discrete-time control barrier functions
    (arXiv:2509.18685).
28. Practical considerations for discrete-time implementations of
    continuous-time control barrier function-based safety filters
    (arXiv:2404.12329).
29. Ashby, W. R. (1956). *An Introduction to Cybernetics*. Chapman & Hall.
30. Allostatic control systems: goal governance in changing environments
    (arXiv:2607.21771).
31. Interoceptive machine framework: toward interoception-inspired regulatory
    architectures in artificial intelligence (arXiv:2604.24527).
32. Safety-constrained and runtime-assured LLM multi-agent decision making for
    intelligent vehicle systems (PMC13722150).
