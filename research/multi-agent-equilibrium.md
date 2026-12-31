# Multi-Agent Equilibrium: Research Findings

**Date**: 2026-12-31  
**Research Topic**: Research Direction 4 — Multi-Agent Equilibrium  
**Status**: Completed  
**Rating**: Publishability: ★★☆ | Contribution: ◆◆◇

---

## Summary

Research Direction 4 asked how several equilibrium-based agents coordinate without a
central controller, and whether tension axes can be shared for fleet-level
homeostasis. The literature answers the second question more sharply than the first:
**the colony-level integrator exists, but it does not live inside any agent's
controller — it lives in a shared saturable medium.** Schmickl & Karsai (PNAS 2018)
call this the "common stomach": a substance whose saturation level is simultaneously
the colony's information channel and its buffer, and whose quantity is regulated by
reallocating the workforce that produces and consumes it. This is an integral
controller located *at colony level*, and its properties (robustness to parameter
variation, insensitivity to N, fast recovery after supply or demand shocks) are
exactly the ones a fleet of isonome agents would need.

Key findings:

1. **The integrator is in the medium, not the agent.** Per-agent integral control
   (each agent's own `EquilibriumEngine`) has no way to distinguish "my axis is off"
   from "the shared resource is exhausted". Colony-level integral feedback requires
   a shared, saturable quantity that each agent reads and writes by doing its work.
2. **Observation is not coupling.** Yoshida & Man (2025) and the ReCoN follow-up
   (2026) both find that letting an agent *observe* a partner's homeostatic state
   produces no behavioural change; only *direct coupling* — putting the partner's
   deviation into one's own drive function — changes action selection. A dashboard
   panel that renders a peer's tension is therefore instrumentation, not coordination.
3. **Coupling changes the equilibrium landscape.** Blumenthal & Reddy (2026) show
   collective robustness is bought by flattening the equilibrium landscape and
   encoding the **slowly relaxing and frequently perturbed modes** into the shared
   signal. Flat is robust but slow: coupling trades individual accuracy for
   collective convergence, and a naive fleet-average reweights an agent whose own
   axis is off by another agent's good state.
4. **With limited bandwidth, share the slow modes, not the average.** When the
   communication budget `M` binds, the optimal signalling subspace preferentially
   encodes slow and frequently-perturbed directions; everything else is projected
   away (with a prior offset for unobserved directions).
5. **Shared signals are correlation devices.** The correct equilibrium concept for
   decentralised controllers is an approximate *correlated* equilibrium (Misra et al.
   2025), not a Nash equilibrium: the shared tension vector recommends an action
   profile and each agent plays its best response to it. Convergence is provable when controllers observe the system state only partially
   (discretised, privately updated strategies), which is the realistic fleet case.
6. **Single-agent control has a hard ceiling.** Yoon (2015) proves a connected
   multi-agent system can be collectively stabilised by controlling any single agent,
   *but* the steady-state tracking error of uncontrolled agents is fixed by their
   own dynamics a priori, independent of the controller. Coupling stabilises the
   fleet; it cannot repair heterogeneous setpoints. Heterogeneity needs per-agent
   offsets on top of the shared axis.
7. **Fleets need an outer viability envelope.** Wang et al. (2026, "Agent
   Cybernetics") distinguish *sanctioned local deviation* (one agent leaves its
   local viability region Ωᵢ in service of Ω_sys, and that is a feature) from *goal
   drift* (degradation of the task specification that no agent self-monitors). The
   two are indistinguishable from inside a single agent — only a collective monitor
   separates them.
8. **Scale is a communication problem.** Gossip substrates (Khan et al. 2025) give
   fault-tolerant diffusion but introduce semantic relevance, staleness and
   knowledge decay as open problems; collective energy homeostasis has been built in
   microrobot swarms (Kernbach 2011) and "artificial lymph node" architectures
   (SYMBRION) — both use local messages, not a global broadcast.

---

## Deep Analysis

### 1. What "coordination without central control" actually requires

A fleet of isonome agents is N private `EquilibriumEngine` instances. Each engine
maintains 8 axes with (position, default_position, damping, learning_rate, clip),
applies a restoring force toward `default_position`, and damps oscillations. There is
no shared state: `TensionSnapshot.agent_id` records *who* a snapshot belongs to, but
nothing aggregates snapshots across agents, and `LLMSwarm` is only parallel LLM
calls, not a multi-agent equilibrium structure.

Three coordination mechanisms appear in the literature, and they are not equivalent:

| Mechanism | What is shared | Integrator location | Empirically produces coordination? |
|---|---|---|---|
| Observation (dashboard feeds, peer broadcasts) | snapshot of other's state | none | **No** (Yoshida & Man 2025; ReCoN 2026) |
| Coupling (drive term includes partner deviation) | error channel | own engine, extended | **Yes** — prosociality, synchronisation |
| Shared medium (common stomach / shared budget) | a saturable resource | **colony level** | **Yes** — task allocation, scaling, robustness |

The framework currently implements the first (a dashboard) and none of the second or
third.

### 2. The common stomach: an integral controller at colony level

Schmickl & Karsai (PNAS 2018) found the same functional core in wasps, ants and
honey bees:

- `S` — a crucial shared substance; `Ω = S/S_max` its saturation (a normalised load).
- `F` — fraction of workers actively collecting/producing the substance.
- `U` — unemployed workers available for recruitment.

The reduced dynamics are

```
dF/dt = α(1 − Ω) U − β Ω F
dS/dt = influx(F) − outflux(S, Ω)
```

with Ω acting as **information centre and buffer simultaneously**: when the stomach
is empty (Ω low), idle workers are recruited into the foraging task; when it is full
(Ω high), they abandon it. Nobody measures the colony's needs; the saturation of the
medium is the error signal, and the workforce is the actuator. Reported properties:

- robust to environmental disturbance and **insensitive to parameter changes**;
- **scalable** — behaviour is preserved as N grows because the signal is a density;
- because the medium is a buffer, it **filters noise** and finds a new equilibrium
  after supply (influx) or demand (consumption) shocks.

The later "self-complexification" work (Schmickl & Karsai 2023) shows the same
material-flow mechanism generates the full diversity of observed task-partitioning
patterns across sociality levels, from two tuning knobs only: colony size and a
social-connectivity parameter. The circuit analogue (Hilbun & Karsai 2016) models
task groups as *mutual inductance* — i.e. the coupling is a flow, not a broadcast.

**What this means for isonome.** The direct analogue of `S` is a **shared attention
budget** (or shared delegation capacity). Iteration-025 already made attention budget
an explicit, enforced quantity per agent; the missing piece is that it is *private*.
A colony of agents drawing on one budget gets: (a) an error signal no agent can
compute locally (saturation), (b) noise filtering via the buffer, (c) a recruitment
signal — agents do not need to be told what to do, they need only see Ω.

### 3. Shared signals under a bandwidth budget

Blumenthal & Reddy (2026) build a tractable mean-field model: particles in state `x`
emit state-dependent signals `λ(x)`, which are pooled into a single shared scalar
(or low-dimensional) signal `φ`; each particle decodes an estimate `ζ̂` of the
collective state by projecting onto the signalling subspace and adding a prior offset
`g` for unobserved directions. The interaction structure is *meta-optimised*:

- the optimal response is a **Wasserstein gradient flow** toward an attractor in the
  space of collective states — i.e. homeostasis is a transport problem, not a
  point-attraction problem;
- **under a communication bottleneck `M`, the system preferentially encodes slowly
  relaxing modes and frequently perturbed modes.**
- robust collective states correspond to **flatter equilibrium landscapes**, and the
  model predicts a continuum of intermediate "reservoir states" — a population
  buffered between basins.

Three consequences that a design ignores at its peril:

1. **Shipping all 8 axes at every tick is the wasteful extreme.** If bandwidth is a
   concern, rank by relaxation time × perturbation frequency and send the top-k.
2. **Flat is robust and slow.** Robustness to perturbation *is* flatness; flatness
   *is* slow restoration. A fleet-wide controller will look great on survival metrics
   and mediocre on per-episode settling time. Both must be measured.
3. **An average is a projection.** `mean` over agents is a rank-1 projector; it
   destroys the very directions that distinguish an agent that is stuck from one that
   is fine. The mean is the right signal *only* for the common mode.

### 4. Coupling vs observation, quantified

Yoshida & Man (2025, `arXiv:2506.12894`) run MARL where each agent is a vulnerable
homeostat with drive `D(sᵢ) ≥ 0` (distance from setpoint) and reward
`r_{t+1} = β(D_t − D_{t+1})`. Two social mechanisms are compared:

- **cognitive empathy** — agent observes partner's internal state;
- **affective empathy** — agent's drive is directly coupled, `D = D_own + w·D_partner`
  (their default `w = 0.5`).

Result: prosocial behaviour (food sharing) **only** arises under coupling. Agents that
could observe but were not coupled failed to help — replicated in the 2026 ReCoN
study, which adds a sharp switch: a one-step FoodShareToy has an exact threshold
`λ* ≈ 0.91` above which the coupled agent switches Eat→Pass, and a multi-step
corridor world where *partner-state access without coupling leaves behaviour
unchanged while coupled agents fetch, carry, and pass food*. That study also reports
honestly that coupling creates a "low-load helping regime" but **does not guarantee
rescue under high metabolic load.**

Translated: the coupling weight `w` has a threshold and a failure regime at high load.
It is not a free parameter to set and forget — it needs a load sweep.

### 5. Equilibrium concepts for decentralised controllers

- **Approximate correlated equilibrium** (Misra, Wiśniewski, Kallesøe, IEEE LCSYS
  2025): controllers apply RL inside a Markov game with discretised states, update
  strategies privately, and converge (a.s.) to an ε-correlated equilibrium. The
  shared signal plays the role of the coordinator's recommendation; the theorem is a
  convergence result, not an optimality result.
- **Learning a correlated equilibrium by regret queries** (Fang, Deshwal, Yu 2025):
  a coordinator learns a CE in convex games by asking players their regret, without
  knowing their cost functions. Relevant because isonome's axes are convex-ish
  costs and the fleet cannot see inside each other's `default_position`.
- **Low interaction rank** (Zhan et al., ICLR 2025): if the reward interaction matrix
  is low-rank, decentralised, statistically efficient equilibrium learning in offline
  MARL becomes possible. Practical reading: interaction structure should be *sparse
  and structured*. Nothing in isonome's 8 axes suggests a shared interaction tensor —
  the natural structure is axis-wise (each axis shared independently), which is
  rank-diagonal.
- **Nonstationarity** is the default failure mode (Barreiro-Gomez 2025, experience-
  replay innovative dynamics; Ui 2025 variational stochastic games; unsynchronised
  decentralised Q-learning, SIAM 2025): standard MARL convergence proofs fail without
  a two-timescale or regularisation argument. For isonome this argues for *one*
  timescale separation: the fleet coupling should be slow relative to the per-agent
  tick loop, exactly the ratio the restoring force already encodes.

### 6. Hard limits (the negative results)

- **Yoon (2015, IET CTA 2016)**: a connected LTI multi-agent system can be
  collectively stabilised by an exogenous controller attached to *any single agent* —
  but the steady-state tracking error of the *uncontrolled* agents is determined by
  their own dynamics a priori and **cannot** be improved by the choice of controller.
  So: fleet coupling can stabilise, cannot homogenise. If the 8 axes' setpoints
  differ per agent (they do — `default_position` is per-agent and learning-driven),
  those offsets must be carried explicitly; a shared axis that overwrites them with
  the fleet mean will pin the fleet to the wrong target.
- **Utility heterogeneity** (Li et al. 2025, `arXiv:2511.08926`): under
  multi-objective heterogeneity, agents need an attention mechanism over *whose*
  utility matters — a scalar fleet objective hides the trade-off. So shared axes
  cannot be justified by a single scalar fleet reward; each agent's own axis set is a
  constraint.
- **Cross-coupling control** (adaptive SOSMC 2026): synchronisation terms are added
  to each agent's control loop so any agent's error is shared across all control
  loops. This *works*, and it is the same mechanism as affective coupling — but it
  requires instantaneous information exchange, which the gossip literature says is
  exactly what does not scale.

### 7. Viability envelope: sanctioned deviation vs goal drift

Wang et al. (`arXiv:2605.10754`, "Agent Cybernetics") map six cybernetic laws onto
agent design and are the only source that gets the *multi-agent* version of
homeostasis right at the architecture level: individual agents may **transiently
deviate from their local viability regions Ωᵢ in service of a shared system-level
objective Ω_sys**, and a system-level coordinator must *distinguish sanctioned local
deviation from inadvertent goal drift*, because a single agent cannot self-monitor
that distinction. Their concrete mechanism: a redundant verifier as a collective
homeostat, and debate / majority / LLM-as-judge as collective second-order
regulators. This is precisely isonome's `DelegationGate`: a fleet-level gate that
distinguishes a justified deviation (one agent carrying a spike) from drift.

### 8. Scaling and the network

- **Gossip** (Khan et al. 2025, `arXiv:2512.03285`): gossip is the natural
  decentralised substrate, fault-tolerant and O(log N) in depth; open problems are
  **semantic relevance, temporal staleness, and knowledge decay**. Those map one-to-
  one onto isonome: relevance = which axes to gossip, staleness = `TensionSnapshot`
  age, decay = forgetting of an old peer's state.
- **Collective energy homeostasis** (Kernbach 2011): microrobot swarms regulate a
  collective energy level through local transfers; no global controller.
- **Artificial lymph node** (SYMBRION, SASO 2008): a specialisation of the shared-
  medium idea — a subset of agents acts as the shared buffer/coordinator, and the
  rest interact with it. Cheaper than all-to-all, at the cost of a designated node
  set.
- **Deployment analogy** (`arXiv:2005.03153`): a decentralised adaptive controller on
  SE(3) explicitly interprets its coupling constants as *quorum-sensing analogue
  weights* — i.e. the coupling strength is a density, not a message.
- **Balancing conflicting needs** (1811.10033): a single robot already must arbitrate
  conflicting homeostatic needs; that is the intra-agent version of the same problem
  and the reason `default_position` exists per axis.

---

## Cross-Domain Impact — mapping to isonome-framework

| Research finding | isonome component | Impact |
|---|---|---|
| Integrator at colony level in a saturable medium | `equilibrium/__init__.py::EquilibriumEngine`, `cognition/attention.py` (attention budget, iter-025) | Attention budget must become **shareable**: a pool with saturation Ω read by all agents; currently private per agent |
| Observation ≠ coupling | `dashboard/` panels, `TensionSnapshot` | Peer panels are instrumentation only; no behavioural effect without a coupled error term |
| Slow/frequent modes enter shared signal; mean is a rank-1 projector | axis selection for any fleet signal | Share a *subset* of axes ranked by relaxation time × perturbation frequency; never fleet-mean all 8 |
| Flat landscape ⇒ robust but slow | `equilibrium/convergence.py`, oscillation counters | Fleet coupling needs both a recovery-time and a survival metric — expect a slow-down |
| Approximate correlated equilibrium; shared signal recommends | `praxis/delegation.py::DelegationGate` | A fleet gate is a correlation device; its decision should be *advisory* (escalation-only), matching iter-035's precedent |
| Single-agent control pins uncontrolled steady-state error | `TensionAxis.default_position` (per-agent, learned) | Coupling must not overwrite per-agent `default_position`; carry offsets |
| Sanctioned deviation vs goal drift | `safety/governor.py`, `cognition/metacognition.py` | A fleet-level monitor is required; the single-agent probe cannot see it |
| Gossip: relevance, staleness, decay | `TensionSnapshot.timestamp` | Any fleet signal must carry age; drop stale peers rather than averaging old state |
| Coupling threshold λ* and high-load failure | coupling weight `w` | Needs a load sweep; `w=0.5` is a research default, not a validated one |

**Detected gap (new)**: the framework has *no* multi-agent equilibrium surface at all
— no fleet view, no shared axis, no aggregation over `TensionSnapshot`s. This is
registered as **DEP-011** with a read-only first scope.

### Proposed design sketch: `FleetEquilibriumView` (read-only first)

```python
# isonome/equilibrium/fleet.py  (sketch — not implemented)
class FleetTensionView:
    """Aggregate N TensionSnapshots without writing to any controller.

    Deliberately splits the three things the literature says must not be conflated:
      - medium   : shared saturable resource (common stomach) -> saturation Omega
      - coupled  : per-axis fleet deviation fed back into a drive term with weight w
      - offsets  : per-agent default_position delta, carried not averaged
    """
    axis_weights: dict[TensionID, float]   # from slow-mode x perturbation ranking
    coupling_w: float = 0.0                # 0.0 == iter-036 single-agent behaviour
    envelope: float = 1.0                  # Omega_sys viability bound

    def medium_saturation(self) -> dict[TensionID, float]: ...
    def fleet_deviation(self) -> dict[TensionID, float]: ...   # weighted, not mean
    def aged(self, max_age_s: float) -> "FleetTensionView": ... # drop stale peers
    def reciprocal(self) -> dict[str, Any]: ...                 # #agents / N
```

Rules the sketch encodes, each traceable to a source:

- `coupling_w = 0.0` default → exact iter-036 behaviour, no flag day.
- Coupling term `drive_a = own_dev_a + w * fleet_dev_a` (`arXiv:2506.12894` form).
- `fleet_deviation` is a *weighted* aggregate over a selected axis subset, never a
  plain mean (`arXiv:2606.27626` §bottleneck).
- Per-agent `default_position` preserved as offsets (`Yoon 2015`).
- Signals carry age, stale peers dropped (`arXiv:2512.03285`).
- Envelope Ω_sys is checked before any escalation (Agent Cybernetics 2026).

**First falsifiable experiment** (2–4 agents, same perturbation schedule):
independent vs `coupling_w = 0.25/0.5/1.0`. Measure (a) ∫ fleet tension distance,
(b) oscillation events, (c) per-agent recovery time, (d) worst single-agent deviation.
Predictions from the literature, stated so they can be falsified:
- common-mode perturbation → coupling helps (faster fleet recovery, fewer oscillations);
- independent perturbation → coupling *hurts* per-agent accuracy (flat landscape);
- coupling `w` has a threshold below which nothing happens (ReCoN λ* analogue);
- at high load coupling stops helping (Yoshida & Man high-metabolic-load regime).

---

## Proposed integration roadmap

**Phase 1 — read-only observation (recommended, matches DEP-011 scope).** `FleetTensionView`
aggregating snapshots; no controller writes; expose `medium_saturation` and
`fleet_deviation` for measurement. Cost: O(N·8) per tick, no behaviour change.
Exit criterion: does the fleet view predict which agent will oscillate next better
than that agent's own health score?

**Phase 2 — shared attention budget as common stomach.** Make the iter-025 attention
budget poolable: saturation Ω visible to every agent; recruitment rule
`dF/dt = α(1−Ω)U − βΩF` analogue — idle agents take the restoring task when Ω low.
Still no change to `EquilibriumEngine` math.

**Phase 3 — coupled drive, gated.** `coupling_w > 0` behind a flag, applied to a
slow-mode subset only, offsets preserved, load sweep before default. Escalation-only
(advisory), following iter-035's precedent for the delegation channel.

**Phase 4 — fleet gate.** `DelegationGate` at fleet level, interpreting the shared
signal as a correlated-equilibrium recommendation; sanctioned-deviation detection.
Only after Phase 3 has a validated `w`.

---

## Open Questions

1. Does isonome's restoring force have a *slow-mode structure* worth sharing, or are
   the 8 axes already timescale-separated (in which case the answer is simply "share
   the slow axes")?
2. Is the fleet signal's correct aggregation a weighted mean or a Wasserstein-style
   transport of the fleet distribution? The mean-field result says transport; the
   practical question is whether the difference is measurable at N ≤ 8.
3. What is the analogue of "reservoir states" for a fleet of isonome agents — agents
   that are buffered between basins and only transiently active?
4. Does coupling's robustness-for-speed trade show up as a *worse* per-agent
   calibration (ECE) because individual deviations are under-corrected? This would
   connect Direction 4 to Direction 3 (metacognitive calibration) and is testable on
   the existing `ConfidenceCalibrator`.
5. Can `DelegationGate`'s severity grading (iter-036) serve as the collective
   second-order regulator the Agent Cybernetics paper calls for, or does it need its
   own envelope?

---

## Literature

| # | Source | Contribution | Quality |
|---|---|---|---|
| 1 | Schmickl & Karsai, PNAS 2018, "Integral feedback control is at the core of task allocation and resilience of insect societies" | Common stomach: colony-level integral feedback, saturable shared medium as information centre + buffer; scalable, parameter-insensitive | ★★★ |
| 2 | Schmickl & Karsai 2023, "Self-complexification through integral feedback…" (PubMed 37809477) | Material-flow coupling generates task-partitioning diversity from 2 knobs (N, connectivity) | ★★☆ |
| 3 | Hilbun & Karsai 2016, "Task Allocation of Wasps Governed by Common Stomach: electric circuits" | Task groups as mutual inductance — coupling is a flow | ★★☆ |
| 4 | Blumenthal & Reddy 2026, `arXiv:2606.27626`, "Self-organized robustness in mean-field interacting systems" | Pooled shared signal φ; bottleneck M ⇒ encode slow + frequently-perturbed modes; Wasserstein gradient flow; flat landscape = robust; reservoir states | ★★★ |
| 5 | Wang et al. 2026, `arXiv:2605.10754`, "Agent Cybernetics" | Goal homeostasis; sanctioned local deviation Ωᵢ vs Ω_sys; collective homeostat irreducible to individual monitors | ★★☆ |
| 6 | Misra, Wiśniewski, Kallesøe, IEEE LCSYS 2025, "Finding Approximate Correlated Equilibrium for Decentralized Control" | a.s. convergence to ε-correlated equilibrium for decentralised RL controllers | ★★★ |
| 7 | Fang, Deshwal, Yu 2025, `arXiv:2509.10989` | Learning CE in convex games from regret queries without knowing cost functions | ★★☆ |
| 8 | Zhan et al., ICLR 2025, "Exploiting Structure in Offline MARL: Low Interaction Rank" | Low-rank interaction ⇒ decentralised efficient equilibrium learning | ★★★ |
| 9 | Yoshida & Man 2025, `arXiv:2506.12894`, "Homeostatic Coupling for Prosocial Behavior" (also 2412.12103) | Cognitive (observe) vs affective (coupled drive D = D_own + w·D_partner) empathy; prosociality **only** under coupling; empathy can be learned | ★★★ |
| 10 | ReCoN study 2026, `arXiv:2604.10760` | Exact coupling threshold λ* ≈ 0.91; observation alone leaves behaviour unchanged; fails under high metabolic load | ★★☆ |
| 11 | Yoon 2015, IET Control Theory & Applications, "Collective stabilisation of multi-agent dynamical systems with single agent control" | Single-agent control stabilises the fleet; uncontrolled steady-state error fixed a priori | ★★★ |
| 12 | Adaptive second-order SMC, Results in Control and Optimization 2026 | Cross-coupling control: any agent's error shared across all loops; needs instantaneous exchange | ★★☆ |
| 13 | Khan, Habiba, Khan 2025, `arXiv:2512.03285`, gossip substrate | Gossip as decentralised agent substrate; open problems: semantic relevance, staleness, decay | ★★☆ |
| 14 | Li et al. 2025, `arXiv:2511.08926`, MAMORL utility heterogeneity | Agent-attention over heterogeneous objectives; scalar fleet objective hides trade-offs | ★★☆ |
| 15 | Barreiro-Gomez 2025, `arXiv:2501.12199`, experience-replay innovative dynamics | Replicator/evolutionary dynamics stabilise MARL under nonstationarity | ★★☆ |
| 16 | SIAM J. Control Optim. 2025, "Unsynchronized Decentralized Q-Learning: Two Timescale Analysis by Persistence" | Convergence requires timescale separation | ★★★ |
| 17 | TAG 2025, `arXiv:2502.15425` | Decentralised hierarchical MARL framework | ★★☆ |
| 18 | Kernbach 2011, "Collective energy homeostasis in a large-scale microrobotic swarm" | Physical swarm-level energy homeostasis, no global controller | ★★☆ |
| 19 | SASO 2008, "An Artificial Lymph Node Architecture for Homeostasis in Collective Robotic Systems" | Designated-node shared buffer (SYMBRION); cheaper than all-to-all | ★★☆ |
| 20 | `arXiv:2005.03153`, decentralised adaptive control on SE(3) | Coupling constants interpreted as quorum-sensing weights | ★★☆ |
| 21 | `arXiv:1811.10033`, cognition-inspired homeostasis in robots | Single-agent arbitration of conflicting homeostatic needs | ★★☆ |
| 22 | Zhang et al., "On Homeostasis in Collective Robotic Systems" (Springer 2010) | Position paper: collective homeostasis framing | ★☆☆ |

**Count**: 22 sources, 6 read at article level, 3 read in full (4, 9, 5), 13 at
abstract level. Claims in §2–§5 are traceable to sources read at abstract level or
better; the Schmickl ODEs are quoted from the published supplementary equations
(`dF/dt = α(1−Ω)U − βΩF`), not reconstructed.

---

## Quality Rating

- **Publishability**: ★★☆ (workshop). The interesting claim is a *synthesis*: colony-
  level integral feedback (insect societies), shared-signal bottleneck optimisation
  (mean-field), and drive-coupling (MARL) are three literatures describing the same
  mechanism with three different vocabularies, and nobody has unified them. That is
  a good workshop paper; it is not a top-conference result because no new theorem is
  proved here and the isonome experiment is a single-system evaluation.
- **Contribution**: ◆◆◇ (solid). It resolves Direction 4's two questions enough to
  build (integrator → medium; sharing → coupling, not observation), it produces one
  hard negative result (flat landscape ⇒ slow; single-agent control can't homogenise),
  and it converts the whole thing into a phased plan with a falsifiable first
  experiment. What it does not do: derive the threshold λ* for isonome's axes, or
  measure anything.
- **Confidence**: medium-high on §2 (PNAS, replicated across three species), medium
  on §3 (single recent paper, mathematically strong but no isonome analogue measured),
  medium on §6 (Yoon's result is for LTI agents; isonome's dynamics are nonlinear and
  the transfer argument is by analogy only).

---

## References

1. Schmickl, T., & Karsai, I. (2018). Integral feedback control is at the core of
   task allocation and resilience of insect societies. *PNAS*, 115(52), 13180–13185.
   https://doi.org/10.1073/pnas.1807684115
2. Schmickl, T., & Karsai, I. (2023). Self-complexification through integral feedback
   in eusocial paper wasps of various levels of sociality. PubMed 37809477.
3. Hilbun, A., & Karsai, I. (2016). Task Allocation of Wasps Governed by Common
   Stomach: A Model Based on Electric Circuits. PubMed 27861633.
4. Blumenthal, E., & Reddy, G. (2026). Self-organized robustness in mean-field
   interacting systems. arXiv:2606.27626.
5. Wang, X., Yang, C., Zhao, H., Lin, Z., & Hu, S. (2026). The Agent Use of Agent
   Beings: Agent Cybernetics Is the Missing Science of Foundation Agents.
   arXiv:2605.10754.
6. Misra, R., Wiśniewski, R., & Kallesøe, C. S. (2025). Finding Approximate Correlated
   Equilibrium for Decentralized Control. *IEEE Control Systems Letters*, 9, 414–419.
   doi:10.1109/LCSYS.2025.3573857
7. Fang, Z., Deshwal, A., & Yu, Y. (2025). Actively Learning to Coordinate in Convex
   Games via Approximate Correlated Equilibrium. arXiv:2509.10989.
8. Zhan, W., Fujimoto, S., Zhu, Z., Lee, J. D., Jiang, D. R., & Efroni, Y. (2025).
   Exploiting Structure in Offline Multi-Agent RL: The Benefits of Low Interaction
   Rank. ICLR 2025.
9. Yoshida, N., & Man, K. (2025). Homeostatic Coupling for Prosocial Behavior.
   arXiv:2506.12894 (also Empathic Coupling of Homeostatic States, arXiv:2412.12103).
10. Prosociality by Coupling, Not Mere Observation (2026). arXiv:2604.10760.
11. Yoon, M.-G. (2015). Collective stabilisation of multi-agent dynamical systems
    with single agent control. *IET Control Theory & Applications*, 9(8).
    doi:10.1049/iet-cta.2014.0667
12. Adaptive second-order sliding mode control for robust synchronization of
    multi-agent robotic systems (2026). *Results in Control and Optimization*.
    doi:10.1016/j.rico.2026.100825
13. Khan, N. I., Habiba, M., & Khan, R. (2025). A Gossip-Enhanced Communication
    Substrate for Agentic AI. arXiv:2512.03285.
14. Li, Z., Luo, C., Huang, L., Qi, L., & Min, G. (2025). Achieving Equilibrium under
    Utility Heterogeneity: An Agent-Attention Framework for MAMORL. arXiv:2511.08926.
15. Barreiro-Gomez, J. (2025). Experience-replay Innovative Dynamics. arXiv:2501.12199.
16. Unsynchronized Decentralized Q-Learning: Two Timescale Analysis by Persistence
    (2025). *SIAM J. Control Optim.*, 63(4). doi:10.1137/23M1592559
17. TAG: A Decentralized Framework for Multi-Agent Hierarchical Reinforcement
    Learning (2025). arXiv:2502.15425.
18. Kernbach, S., & Kernbach, O. (2011). Collective energy homeostasis in a
    large-scale microrobotic swarm. *Robotics and Autonomous Systems*.
    doi:10.1016/j.robot.2011.08.001
19. An Artificial Lymph Node Architecture for Homeostasis in Collective Robotic
    Systems (2008). SASO Workshops, IEEE. doi:10.1109/SASOW.2008.12
20. Decentralised adaptive control of a multi-agent system on SE(3) (2020).
    arXiv:2005.03153.
21. Cognition-inspired homeostasis can balance conflicting needs in robots (2018).
    arXiv:1811.10033.
22. On Homeostasis in Collective Robotic Systems (2010). Springer.
    doi:10.1007/978-3-642-14547-6_25
