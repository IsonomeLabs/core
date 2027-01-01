# Interference, Retrieval-Induced Forgetting, and Reconsolidation: Research Findings

**Direction**: 7 (active list) — *Interference, Retrieval-Induced Forgetting, and
Reconsolidation*
**Date**: 2027-01-01 · **Status**: complete · **Role**: C (research)
**Artifacts**: `examples/interference_probe.py` (read-only), DEP-022, DEP-023
**Quality**: 4/5 · **Publishability**: ★★☆ · **Contribution**: ◆◆◇

---

## Summary

Direction 5 established that Mneme's forgetting law is the wrong family
(exponential, not power-law) and that rehearsal is untimed. This direction asks
the next question: **is forgetting in Mneme decay, interference, or inference?**
The answer is *decay only* — and the finding is not a disappointment, it is a
model-class statement.

The empirical core of the literature is a single asymmetry. Retrieving A makes
related B harder to retrieve: in the original paradigm unpractised members of
practised categories recalled at **38%** against a **49%** baseline, while the
practised members rose to **74%** (Anderson, Bjork & Bjork 1994, as tabulated in
Anderson & Bjork's 1994 taxonomy chapter). Facilitation for the target is paired
with a *decrement* for the competitor, and that decrement is large enough to be
the mechanism, not a side effect. Bjork & Bjork's (1992) New Theory of Disuse
states the constraint that produces it as its Assumption 5: the decrement in an
item's retrieval strength due to the learning or retrieval of other items is
"greater the higher the item's current retrieval strength and the lower the
item's current storage strength", so that "any gain in retrieval strength for
items being studied or tested is offset by a corresponding loss in retrieval
strength summed across other items in memory". **That shared cap is the missing
object.** Mneme has no cap: `recall()` adds to the winners and writes nothing at
all to the candidates it did not return.

Measured on a retrieval-practice paradigm built from the framework's own API
(`examples/interference_probe.py`, defaults):

| cell | question | measurement |
|---|---|---|
| A | what does practice change? | Rp+ **+0.056126**, Rp− **0.0 exactly**, Nrp **0.0 exactly** (bit-identical) |
| B | the RIF signature | mean(Rp−) − mean(Nrp) = **+0.000000000000** at 0 h, 1 h and 24 h; at 7 d the whole episodic tier is pruned (0 of 12 alive) |
| C | blocking | practice on the weakest member of a 12-item cue set moves it from rank 11 to 0; the rival falls 1 → 2 with strength **0.943874 → 0.943874**; 12 candidates compete for one slot, max relative lift = **+5.95%** |
| D | saturation | at strength 1.0 the `access()` boost is clipped: Rp+ delta **0.0** |
| E | clock | `recall()` stamps the wall clock into `last_decayed`; on an injected clock the accessed entry stops decaying (**0.973874 vs 0.925875**, a spurious **+0.048** protection) |
| F | reconsolidation | a store after a reminder creates a new entry (12 → 13), the old trace never absorbs the new tokens: **0 intrusions** |

Three answers to the questions the direction posed:

1. **Decay, interference, or inference?** In Mneme, decay. Retrieval is a
   read-out plus a per-item boost; no item's history is a function of any other
   item's history. This is a *model class* difference, not a tuning difference:
   adding interference is adding a coupling term between entries, and the
   framework does not have one.
2. **Can retrieval-induced suppression implement the "Specific" half of
   `specific_general`?** Yes in principle, and the gap is precisely that
   `specific_general < 0` today multiplies Jaccard by 1.5 in `_relevance_score`
   — a *query-time ranking* bias. RIF is a *durability* bias: after practising
   A the store contains less B. That is the half Specific is missing.
3. **Does reconsolidation have an observable signature without synapses?** Yes,
   and it is nameable: **content blending / source confusion** — after a
   reminder, later recall of the old entry returns tokens of the new one, time-
   dependently and only in the same context (Hupbach et al. 2007, 2008). Mneme
   scores exactly zero on it, which is a measurable statement rather than a
   philosophical one.

Two defects surfaced and are registered: **DEP-022** (no interference term:
`recall()` supplies neither blocking nor suppression — the RIF signature is 0.0
by construction) and **DEP-023** (`recall()` takes no clock, so retrieval
practice cannot be run on the injected clock that DEP-015 introduced, and
mixing clocks manufactures a retrieval-protection effect of the exact size
reconsolidation would predict).

---

## Deep Analysis

### 1. What decay cannot explain

The 1994 paradigm is almost embarrassingly simple: study eight categories,
three exemplars each; repeatedly retrieve half the exemplars of half the
categories (`Fruit Or_____`); then take a surprise category-cued recall test on
everything. Practised items improve. Unpractised items **from the same
categories** get worse than unpractised items from untouched categories.

The two controls in the original paper are what make it a mechanism claim rather
than a curiosity:

- **Output interference** — recalling stronger items first can make later items
  unreachable within the test itself. Anderson et al. report the impairment
  "remains when output interference is controlled", which is the step that
  separates a *state of the trace* from an *order of report*. The tabulated
  magnitudes: practised **74%**, unpractised-in-practised-categories **38%**,
  baseline **49%** — an 11-point decrement, a 25-point facilitation, and a gap
  bigger than the effect most replication debates are about.
- **Frequency restriction** — "the impairment appears restricted to
  high-frequency members"; weak exemplars show little impairment "even in the
  presence of strong, practiced competitors". Competition strength gates the
  effect. This is the first reason to be careful about transplanting it into a
  live retrieval system: the effect is conditional on the cue being contested.

Decay cannot produce either signature. A decay law is a function of an entry's
own age and its own history of rehearsal; the 1994 manipulation never touches
the unpractised item. Any account of the decrease has to be relational.

Later work added the adaptive framing that makes this a design question rather
than a pathology. Wimber et al. (2015) tracked individual memory traces during
retrieval and found that repeatedly retrieving targets **suppressed cortical
patterns unique to the competitors**, that suppression tracked prefrontal
engagement, and — the load-bearing result — that suppression **predicted later
forgetting**. Bekinschtein et al. (2018) found the same signature in rats:
competition-dependent, cue-independent, prefrontal-dependent, still present
after 24 h. Retrieval-induced forgetting is therefore not "memory going wrong";
it is memory pruning the cue set it just had to fight through. Anderson &
Hulbert (2021) generalise this into *active forgetting*: the prefrontal cortex
solves a "memory adaptation problem" by promoting the forgetting of memories
whose persisting accessibility is disruptive.

That is the strongest possible motivation for a framework that claims to have a
Specific/General axis: **a store that never suppresses its losers is not
specific, it is merely ranked.**

### 2. Three theories of the same effect, and why a two-factor account won

The literature spent two decades arguing about *which* mechanism, and the answer
is now "both, in different test formats".

**(a) Inhibition (Anderson & Spellman 1995).** During selective retrieval,
competitors are suppressed item-specifically; the suppression outlives the
retrieval attempt. The diagnostic is **cue independence**: the forgotten item is
also worse when probed with a *new*, unstudied cue (their Experiment 2: practising
`Red–Blood` impaired `Red–Tomato` *and* `Food–Strawberry`, studied under a
different category). This is what an "independent probe" is for — if the
decrement were an associative link between the practised cue and its rivals, a
fresh cue would not see it.

**(b) Blocking / strength-dependent competition.** Nothing is suppressed; the
practised item simply outcompetes the rival at test. The rival is *less
accessible*, not *less represented*. Prediction: the decrement should be
invisible when the test removes the competition — i.e. in **item recognition**
(Grundgeiger 2014). Measured: cued-recall RIF after both competitive and
non-competitive practice; **recognition RIF only after competitive practice**,
absent after non-competitive practice. Exactly the dissociation the blocking
account requires, and it also shows the two mechanisms can be pulled apart
experimentally with one extra condition.

**(c) Two-factor (Rupprecht & Bäuml 2016; Bäuml, Aslan & Abel 2016).**
Inhibition operates *during practice* (retrieval-specific, shows up in any test
format including recognition); blocking operates *at test* (strength-based,
shows up only where item-specific cues are absent, e.g. category-cued or free
recall). This is the current consensus, and it has a practical consequence for
any implementation: *only the inhibition half is a memory write*. The blocking
half is a property of the retrieval rule, and you get it for free the moment the
cue set is forced to share a resource.

**(d) A network model that generates it (Norman, Newman & Detre 2007).** The
most useful single reference for an implementer. A learning rule that "leverages
regular oscillations in feedback inhibition to strengthen weak parts of target
memories and weaken competing memories" reproduces: why retrieval practice
forgets more than restudy of the same item; how RIF scales with competitor
strength and target strength; and why the effect sometimes generalises to
independent cues and sometimes does not. In other words, **competitor punishment
is a learning rule with a sign and a gain**, not an extra module:
`Δw ≈ +α(target)(target) − λ·(overlap)·(competitor)`.

**Which does Mneme need?** The framework's retrieval has no shared resource
(Assumption 5 is absent), so it cannot get (b) for free, and its scoring is
per-entry, so it cannot get (a) either. Both are missing; they are missing for
different reasons.

### 3. The formal statement: Assumption 5 is the missing object

Bjork & Bjork (1992) is worth quoting because the framework already borrows its
vocabulary without its coupling:

- **Assumption 1** — two strengths: storage strength (SS), "how well learned",
  and retrieval strength (RS), "current ease of access"; "the probability that an
  item can be recalled in response to a given cue is completely determined by
  its retrieval strength".
- **Assumption 3** — "**and on the retrieval strengths of other items in the set
  of items associated to that cue**".
- **Assumption 5** — "The decrement in an item's retrieval strength owing to the
  learning or retrieval of other items is, conversely, assumed to be greater the
  higher the item's current retrieval strength and the lower the item's current
  storage strength."
- The consequence they draw: "at some point, a kind of **dynamic equilibrium** is
  reached where any gain in retrieval strength for items being studied or tested
  is offset by a corresponding loss in retrieval strength summed across other
  items in memory."

Assumption 5 is a **conservation law on the cue set**. Everything in §1 follows
from it: gains are unbounded-ish, losses are mandatory, the losses fall hardest
on items that are nonetheless weakly stored (the RIF'd item is *releasable*:
Storm, Bjork & Bjork 2008 show it is relearned faster precisely because it was
forgotten — a decrement of RS, not SS).

Mneme has SS and RS *implicitly* and no conservation law: `strength` plays RS
(it multiplies the relevance score in `_relevance_score` and gates eviction at
`FORGET_THRESHOLD = 0.05`), while `base_half_life × 1.5^rehearsal_count` (times
the 24×/720× tier multiplier) plays SS (it is the retention parameter and is
only raised by rehearsal and promotion). What is missing is the in-between term:
a cue-set sum. Cell C shows what the absence looks like numerically — with 12
positive-score candidates for one cue and `max_results=1`, eleven of them get no
update at all, and the one that loses its slot loses it to a rank swap with its
strength bit-identical.

### 4. What "forgotten" means here: a decrement of RS, not of SS, and maybe not for long

Three results constrain what an implementation should even be trying to make:

- **It can be durable.** Tandoh & Naka (2007), four delays (none, 10 min, 1 h,
  1 week), 92 participants: RIF present at every interval, magnitude unchanged.
- **It can be transient.** MacLeod & Macrae (2001): a 24 h gap between practice
  and test abolishes RIF.
- **It can invert.** Meixensperger & Bäuml (2026) fitted power functions of time
  separately to Rp− and control recall: the effect was robust at 1 min and 4 h
  and **gone at 24 h and 7 d**, because the RIF'd items, though initially
  impaired, were then **forgotten more slowly** than controls. The two curves
  cross.

The reconciliation is that RIF is a *difference in rate*, not a permanent
decrement: the decrement is real, it is on RS, and it competes with a slower
decay whose parameters the impairment itself changes. For an agent store this
is the most uncomfortable of the three: **the damaged items are the ones that
survive longest.** A λ that lowers strength without also touching the decay
parameter would be a crude approximation of a mechanism that the literature
itself is still fitting.

The relearning result (Storm et al. 2008) is the one to hold on to for design:
"items that were relearned benefited more from that relearning if they had
previously been forgotten", and the RIF effect grew cumulatively across blocks of
practice — forgetting is "an enabler rather than a disabler of future learning".
If Mneme suppresses a competitor, the suppressed item should come back *faster*,
not slower. A model with one `strength` cannot express that: it would have to be
lower RS with SS untouched, which is exactly the two-strength split §3 describes.

### 5. Reconsolidation: what is established, what is contested

The claim: a reactivated memory becomes labile and must be restabilised; during
that window it can be updated (extinction, counterconditioning, interference),
or degraded (protein-synthesis blockade). Lee, Nader & Schiller (2017) is the
current review: reactivation → destabilisation → restabilisation, with the
different update routes and the "boundary parameters" that gate it, and with the
candid admission that those parameters vary by individual so the effective
procedure should be tailored.

The contested parts matter more for the framework than the settled parts:

- **Retrieval alone is not enough.** Kindt's group: "retrieval per se is not
  sufficient to trigger reconsolidation of human fear memory" (Sevenster,
  Beckers & Kindt 2012); a prediction error during reactivation is required
  (Kindt 2018).
- **Human reconsolidation does not replicate reliably.** Hardwicke, Taqi &
  Shanks (2016) ran four direct and three conceptual replications and found no
  relearning-based updating in procedural or declarative memory; "rather than
  inducing vulnerability to interference, memory retrieval appeared to aid the
  preservation of existing sequence knowledge relative to a no-retrieval
  control group". That sentence should be read next to cell E below.
- **Boundary conditions are not operationalisable.** Schroyens et al. (2022)
  show the field explains every failed replication by an unknown boundary
  condition, which makes the theory unfalsifiable as practised, and that the
  conditions "cannot be translated into specific criteria that can be used to
  make precise predictions".

The best-structured human evidence is episodic: Hupbach, Gomez, Hardt & Nadel
(2007). Day 1: list A. Day 2: a reminder (the study context), then list B.
Day 3: recall of list A. Reminded participants **intruded list-B items into
list-A recall**; the effect was time-dependent (not present immediately) and
specific to list A. Hupbach et al. (2008) then showed the context is doing the
work: being in the same spatial context at reminder and new learning is
"necessary and sufficient" for the incorporation; a novel context yields a new
memory instead. There is also a deflationary account worth knowing: the temporal
context model reproduces the same intrusion pattern from context drift without
any synaptic lability (Sederberg et al., *Psychon. Bull. Rev.* 2011).

So the answer to the direction's third question, stated carefully: **the
observable signature of reconsolidation in a text store is a merged trace** —
after a reminder and a new overlapping store, recall of the *old* entry returns
tokens that were only in the *new* one, with a time window and a context match.
It is a *content* signature, not a plasticity signature, and it is exactly what
cell F measures as zero (12 → 13 entries; 0 intrusions).

### 6. What Mneme actually does: the measurements

Code path, `isonome/mneme/hierarchical.py`:

- `recall()` (line 700) walks every entry in the selected tiers, calls
  `_relevance_score()`, keeps `score > 0`, sorts descending, and marks
  **only `candidates[:max_results]`** as accessed (line 754). Nothing is written
  back for the rest.
- `_relevance_score()` (line 1406): `(0.6 * text_score + 0.4 * tag_overlap) *
  entry.strength`, where `text_score` is Jaccard on token sets and is multiplied
  by 1.5 when `specific_bias < 0`. No denominator that includes other entries.
- `access()` (line 188): `strength = min(1.0, strength + 0.03)` and restarts the
  decay interval. `rehearse()` (line 157): `+0.15` and increments
  `rehearsal_count`, which extends the half-life by 1.5ₙ.
- The only decrease of `strength` anywhere in the module is the decay at line
  136 (`strength * exp(-elapsed·ln2/half_life)`). `grep` for strength
  subtraction finds nothing else. **There is no negative path.**

Probe results, re-derived end to end on the defaults (`--items 3 --repeats 6`):

**A — facilitation only.** Two practised categories (`fruit`, `tool`) and two
baseline categories (`animal`, `gem`), three items each, all promoted to episodic
at the same anchor; the store is placed three hours in the past (decay anchors
back-dated so the study sits at T−3 h) and consolidated, giving the common
pre-practice strength **0.943874**. After six retrievals per practised category:
Rp+ **+0.056126** (both categories); every Rp− **0.0**; every Nrp **0.0**; the
comparison is bit-identical, not "small". Note the size: 6 × 0.03 = 0.18 would
overshoot the ceiling, so the boost is clipped at 1.0 and the observed gain is
just `1.0 − 0.943874`.

**B — the RIF signature is zero at every delay.** mean(Rp−) − mean(Nrp) with each
item probed by its own category cue: **+0.000000000000** at 0 h, 1 h and 24 h,
with max |gap| exactly 0.0. The memory stores nothing that could carry a
difference: Rp− and Nrp have identical histories. At 7 days the row is `pruned`
(0 of 12 entries alive): the episodic half-life is 24 h, so 2⁻⁷ × 0.94 ≈ 0.007
is below `FORGET_THRESHOLD = 0.05` and `consolidate()` removes them. The
framework cannot even *represent* the 7-day test on which Tandoh & Naka (2007)
found RIF intact and on which Meixensperger & Bäuml (2026) found it gone.

**C — blocking exists, but only as a rank swap inside a 5.95% budget.** Twelve
entries in one category, cue `fruit`, `max_results=1`. Practise the *weakest*
member (`fruit item11`): it moves from rank 11 to rank 0; the rival at rank 1
falls to rank 2 with strength **0.943874 → 0.943874** (unchanged). All twelve
score positively, one is selected. The maximum relative lift available to a
practised item is `1.0 / 0.943874 − 1 = +5.95%`, because `access()` is clipped at
1.0 while everything else decays. That is the whole interference budget of the
current model: **an item that had decayed by more than ~6% cannot be rescued into
the top slot by practice, and an item that is in the top slot cannot be pushed
out except by that swap.**

**D — retrieval practice is a no-op on fresh entries.** At strength 1.0 (the
state right after study), six retrievals give Rp+ delta **0.0**. The retrieval
practice effect in Mneme is a ceiling artefact: it is only observable after decay.
This also means the framework's "retrieval practice" knob cannot be used as a
confound-free manipulation in a study run immediately after encoding.

**E — the clock confound (DEP-023).** `consolidate(now=…)` accepts an injected
clock (DEP-015); `recall()` does not — `entry.access()` falls through to
`time.time()`, and `forget()` stamps `last_decayed = max(anchor, t)`. Measured on
the injected clock `t0 = 1000.0` with the store anchored at `t0 + 3 h`: after one
`recall()`, the accessed entry's `last_decayed` is **1798784822** (wall clock),
not 11800 (t0 + 3 h). The next `consolidate(now = t0 + 4 h)` then charges the
accessed entry zero elapsed time while its peers are charged an hour: the accessed
entry stays at **0.973874** while its peers fall to **0.925875**, a **+0.048**
difference created by the harness, not by the mechanism. This is the exact
signature reconsolidation predicts (retrieval protects a trace), which makes it a
trap: any fake-clock retrieval-practice probe written the way DEP-015's tests
drive time will "confirm" retrieval protection on a store that has no such
mechanism. Fix is three lines — `recall(…, now=None)` → `entry.access(now)` — and
is registered as DEP-023 so it lands before any interference experiment.

**F — no reconsolidation window.** After a reminder (`recall`) a new store with
overlapping tokens creates a **new** entry (12 → 13) and the old trace's content
is unchanged; intrusions = 0. The framework has no update semantics for an
existing trace at all — consistent with direction 5's finding that `promote()` is
a *move* (×24/×720) with no gist trace.

### 7. Why "Specific" is the natural home, and what it would cost

`specific_general` is a two-sided tension (definition at
`isonome/equilibrium/__init__.py:998`); in Mneme it currently has exactly two
effects: the ×1.5 Jaccard multiplier in `_relevance_score`, and (per the
docstring at `hierarchical.py:334`) **no** effect on rehearsal timing. It is not
allowed to change the trace. Direction 5 already flagged this family of gap from
the retention side (importance should set the retention target, not the decay).
Interference supplies the missing channel from the *retrieval* side:

- **Selection (present).** `specific_bias < 0` re-ranks candidates toward exact
  token matches. This is query-time: two identical stores with different tension
  histories return different results and leave identical memories.
- **Suppression / blocking (absent).** In the literature, practising a specific
  item *reduces* the cue set: the store itself becomes more specific. That is the
  sense in which RIF is "specific" — it is a durability effect, measurable after
  the query is gone, and (the cue-independence result) not attributable to the
  practised cue's associations.

Mapping, in the framework's terms: cue = the query token set (for a tag query,
`recall_by_tags`, the tag set); the "set of items associated to that cue" =
`{e : _relevance_score(e, cue) > 0}` — the candidate list that already exists at
line 746 and is thrown away after the sort. Competitor strength = its score share
of that candidate list. That definition is the one design decision this research
cannot settle from the literature: Mneme has no stored cue→item association, so
"the cue set" has to be defined operationally as "the positive-score candidates
for this query at this tick", which makes it query-dependent and therefore
*closer to blocking than to inhibition*. Worth stating in any pre-registration.

Cost, to keep the proposal honest: 12 candidates, top-k = 1, so 11 writes per
retrieval that are not there today. DEP-017 measured `consolidate()` at 3,555 µs
against an equilibrium step of 7.8 µs at 1,000 entries — the tick is dominated by
consolidation, so 11 extra strength writes on the retrieval path are not the
budget problem. The *correctness* cost is the real one: a λ that suppresses the
wrong items is worse than no λ, and the two-factor account says an inhibition
term is only identifiable in a test that removes blocking (recognition / a
cue-independent probe). In a text store the closest thing to an independent probe
is **`recall_by_tags` on a tag that never appeared in the practice query** — the
same structural move as Anderson & Spellman's Experiment 2. That, plus the
recognition/cued-recall contrast, is the experiment a λ would have to survive.

### 8. What the literature settles, and what it does not

**Settled.** Retrieval changes memory in a way that depends on other memories in
the cue set (1994, and 30 years of replications). The effect is
competition-dependent — weak rivals are spared — and strongest for strong
competitors. Blocking and inhibition are separable by test format, and both are
real (two-factor accounts). The decrement falls on retrieval strength and spares
storage strength (accelerated relearning). It has an adaptive function (future
interference is reduced; Wimber et al. 2015's suppression predicted later
forgetting) and a prefrontal implementation.

**Not settled.** Whether cue independence is diagnostic (Huddleston & Anderson
2012 defend it; Weller et al. 2013 show covert cuing removes it; Rowland, Bates
& DeLosh 2014 failed to observe cue-independent RIF at all in their Experiment
3, and report that even the 1994 paradigm is sensitive to small deviations). How
long the effect lasts (one week in
Tandoh & Naka; gone at 24 h in MacLeod & Macrae; inverted by 24 h in
Meixensperger & Bäuml). Whether human reconsolidation exists at all
(Hardwicke et al. 2016), whether retrieval alone destabilises (Kindt's group:
no), and whether any boundary condition can be stated in advance (Schroyens et
al. 2022: they cannot, as used).

**What this means for the framework.** The settled part justifies the missing
term; the unsettled part forbids acting on it as if it were a law. A default-off
experiment with a pre-registered exit question is the only defensible shape.

---

## Cross-Domain Impact — mapping to isonome-framework

| Literature construct | Framework object | Status |
|---|---|---|
| Retrieval strength (RS) | `MemoryEntry.strength` (multiplies the score, gates eviction at 0.05) | present |
| Storage strength (SS) | `base_half_life × 1.5^rehearsal_count × tier_multiplier` | present, implicit |
| Cue | query token set / tag set | present, ephemeral |
| Cue set ("items associated to that cue") | `score > 0` candidates, line 746 | exists then discarded |
| Assumption 3 (recall depends on rival RS) | — | **absent** |
| Assumption 5 (shared cap; gains offset by losses) | — | **absent** (DEP-022) |
| Blocking at test | top-k selection | present, 1/DEP-023-free: rank only, 5.95% budget |
| Inhibition during practice | — | absent |
| Independent probe | `recall_by_tags` on a tag absent from the practice query | possible, unused |
| Recognition test (blocks blocking) | a query with a single item-specific token | possible, unused |
| Reconsolidation update window | — | absent (DEP-014's "promote() is a move") |
| Reconsolidation signature (intrusions) | — | absent, measurable (probe F) |

### Design sketch: read-only competition report (phase 1)

```python
# isonome/mneme/competition.py  (sketch — not implemented)
@dataclass(frozen=True)
class CompetitionReport:
    cue_size: int                # positive-score candidates
    selected: int                # len(recall(...))
    top1_share: float            # max score / sum(scores)
    hhi: float                   # sum of squared score shares (cue-set concentration)
    top1_margin: float           # (top1 - top2) / top1
    mean_strength: float
    suppressed_candidates: int   # candidates receiving no update today

def competition_report(mneme, query, *, max_results=10) -> CompetitionReport:
    """How contested is this cue?  Read-only; answers the precondition
    for any RIF-like mechanism (Anderson et al. 1994: weak rivals are spared)."""
```

The measurement that makes this worth having: `hhi` and `top1_margin` are the
quantities RIF is gated on in the literature, and neither exists in the framework
today. A cue with `cue_size = 12, top1_share = 0.12` is flat and maximally
competitive; one with `top1_share = 0.9` is a lookup and should be untouched by
any λ. Shipping this first means a later λ experiment has a gate derived from
the data rather than a constant.

### Design sketch: the suppression experiment (phase 2, default off)

```python
# after the top-k selection in recall(), only when λ > 0 (default 0.0)
for score, entry in candidates[max_results:]:
    share = score / candidates[0][0]
    if share >= competition_gate:            # RIF is competition-gated
        delta = lam * share * (1.0 - entry.strength)
        tiers[entry.tier][entry.id] = replace(entry, strength=entry.strength - delta)
```

Semantics chosen on purpose: the decrement is proportional to the rival's own
score share (Norman et al.'s competitor punishment is overlap-weighted), it is
gated (`competition_gate`) because the 1994 result spares weak rivals, it is
bounded by `(1 − s)` so it cannot cross zero, and it does **not** touch
`base_half_life` or `rehearsal_count` (SS untouched — Storm et al.'s relearning
result). Pre-registration that would falsify it:

- **Exit question**: at `λ = 0.01`, does an Rp− item's 24 h recall score fall by
  more than a pre-registered MDE relative to the unpractised baseline, while the
  same item's score on an independent tag probe falls by less than the MDE? If
  both fall equally it is blocking, not inhibition; if neither falls the gate is
  never open and that is the finding.
- **Do not**: change `FORGET_THRESHOLD`; reuse `significance`; touch
  `promote()`; add a second tunable (a λ without a gate is not a model of the
  finding).
- **Do first**: DEP-023. A λ experiment on the wall clock is confounded with the
  +0.048 protection above, which is bigger than any plausible λ effect.

### Proposed integration roadmap

| phase | scope | why |
|---|---|---|
| P0 | this doc + `examples/interference_probe.py` + DEP-022/023 | the mechanism is absent; say so with numbers |
| P0b | `recall(..., now=None)` → `access(now)`; tests for the injected clock | without it, retrieval practice cannot be measured (DEP-023) |
| P1 | `competition_report()`; measure `hhi`, `top1_margin`, `cue_size` on a 1,000-entry store | the RIF gate, derived not assumed |
| P2 | λ = 0.01 default-off experiment, pre-registered exit question | the only defensible first test of the mechanism |
| P3 | reconsolidation update window | not now: it needs trace transformation, which DEP-014 already shows the framework lacks in `promote()` |

---

## Open Questions

1. **What is a cue in this store?** Mneme stores no cue→item links; a "cue" is a
   query that exists for one call. So Assumption 3's "set of items associated to
   that cue" can only be operationalised as "the current candidates". Is that the
   right object, or does the framework need persisted cue→item association before
   interference means anything? (Blocking is defined over whatever the retrieval
   rule considers a cue; inhibition is not.)
2. **Is suppression *desirable* for an agent store?** The adaptive story for RIF
   presumes a retrieval system that must pick one answer. An agent memory that
   must *act* on the world may want the competing plan retained (the 49% baseline
   is the useful content). This is a design question the literature cannot
   answer, and it should be answered before λ > 0 ships.
3. **Does the imitation have to be of RIF, or of the conservation law?** The
   cleanest transplant of Bjork's Assumption 5 is not a per-item decrement but a
   normalisation of scores across the cue set (softmax-style, or a budget
   `Σ RS ≤ cap`). That would produce blocking without needing a λ, and would
   change the *ranking* everywhere — a much bigger behavioural change than
   suppression. Worth modelling before implementing either.
4. **What is the recognition analog?** A cue-independent probe exists only if a
   second, unpractised route to the item exists (a tag). Stores whose entries are
   untagged have no independent probe and no way to distinguish inhibition from
   blocking.
5. **Would the crossed decay curves (Meixensperger & Bäuml 2026) survive in an
   exponential store?** In a power-law store the impaired items' slower decay is
   an extra parameter; in an exponential store any decrement is permanent until
   rehearsal. The direction-5 finding (power-law) and this one (a decrement that
   alters the rate) may be the same requirement seen from two sides.

---

## Literature (annotated)

1. **Anderson, Bjork & Bjork (1994)**, *JEP:LMC* 20(5), 1063–1087 — the original;
   three experiments; impairment survives output-interference control and lasts
   20 min+; restricted to high-frequency exemplars.
   *Lands*: the two controls that make this a mechanism (§1) and the magnitude
   (38% vs 49%) that sets the bar for any analogue.
2. **Anderson & Spellman (1995)**, *Psychol. Rev.* 102, 68–100 — the independent
   probe; suppression is item-specific, not a weakened association.
   *Lands*: the cue-independence criterion; §7's `recall_by_tags` analogue.
3. **Bjork & Bjork (1992)**, in *From Learning Processes to Cognitive Processes*
   vol. 2, 35–67 — two strengths; Assumption 3 and 5; dynamic equilibrium.
   *Lands*: **the formal statement of what is missing** (§3); also the vocab the
   framework uses ("storage strength" is nowhere in Mneme but behaves like
   `base_half_life`).
4. **Norman, Newman & Detre (2007)**, *Psychol. Rev.* 114(4), 887–953 —
   oscillating feedback inhibition; competitor punishment as a learning rule;
   accounts for practice>restudy, strength dependence, and when cue independence
   appears. *Lands*: the implementable form (§2d, §7 sketch).
5. **Rupprecht & Bäuml (2016)**, *J. Mem. Lang.* 86, 97–118 — two-factor account;
   RIF in item recognition is retrieval-specific and inhibition-only.
   *Lands*: why the recognition contrast is the discriminator (§2c).
6. **Grundgeiger (2014)**, *Mem. Cognit.* 42(3), 400–408 — competitive vs
   non-competitive practice × cued recall vs recognition: recognition RIF only
   after competitive practice. *Lands*: the cheapest falsifier of a blocking-only
   implementation.
7. **Bäuml, Aslan & Abel (2016)**, *Psychol. Learn. Motiv.* — two faces of
   selective retrieval; inhibition + blocking + context reactivation.
8. **Wimber et al. (2015)**, *Nat. Neurosci.* 18, 582–589 — cortical pattern
   suppression of competitors during retrieval; predicts later forgetting; below-
   baseline forgetting correlated with intrusions (R=0.39, p=0.030).
   *Lands*: the adaptive/mechanistic case; "suppression predicts forgetting" is
   the standard a λ must meet.
9. **Bekinschtein et al. (2018)**, *Nat. Commun.* 9, 4660 — rat RIF:
   competition-dependent, cue-independent, mPFC-dependent, present at 24 h.
   *Lands*: cross-species generality (and the mPFC link to the framework's
   executive-control story).
10. **Anderson & Hulbert (2021)**, *Annu. Rev. Psychol.* 72, 1–36 — active
    forgetting by prefrontal control; the "memory adaptation problem".
11. **Storm, Bjork & Bjork (2008)**, *JEP:LMC* 34(1), 230–236 — RIF'd items are
    relearned faster; effect cumulative over practice blocks. *Lands*: §4's
    RS-not-SS requirement and the `(1 − s)` bound in the sketch.
12. **Tandoh & Naka (2007)**, *Shinrigaku Kenkyu* 78(3), 310–315 — RIF at no
    delay / 10 min / 1 h / 1 week; magnitude unchanged.
13. **MacLeod & Macrae (2001)**, *Psychol. Sci.* 12(2), 148–152 — 24 h between
    practice and test abolishes RIF.
14. **Meixensperger & Bäuml (2026)**, *Memory* 34(3), 302–314 — RIF robust at
    1 min/4 h, gone at 24 h/7 d; power-function fits show Rp− items forgotten
    more slowly; the curves cross. *Lands*: RIF is a rate difference (§4), and
    the exponential-vs-power-law link to direction 5 (§Open Q5).
15. **Lee, Nader & Schiller (2017)**, *Trends Cogn. Sci.* 21(7), 531–545 —
    reconsolidation updating review; update routes; boundary parameters.
16. **Hupbach, Gomez, Hardt & Nadel (2007)**, *Learn. Mem.* 14, 47–53 —
    episodic reconsolidation: reminder-triggered integration of list B into
    list A; time-dependent; list-A specific. *Lands*: the observable signature
    (intrusions) that probe F measures as 0.
17. **Hupbach, Hardt, Gomez & Nadel (2008)**, *Learn. Mem.* 15(8), 574–579 —
    the same spatial context is necessary and sufficient; a novel context makes
    a new memory. *Lands*: the "context match" gate in any update-window design.
18. **Hardwicke, Taqi & Shanks (2016)**, *PNAS* 113, 5206–5211 — four direct and
    three conceptual replications failed; retrieval *preserved* rather than
    weakened. *Lands*: the reason probe E's confound is dangerous — it would
    reproduce the failed effect on demand.
19. **Kindt (2018)**, *Phil. Trans. R. Soc. B* — "surprising subtleties";
    retrieval per se is not sufficient; prediction error is required. (Also
    Sevenster, Beckers & Kindt 2012, *Neurobiol. Learn. Mem.* 97, 338–345.)
20. **Schroyens et al. (2022)**, *Psychon. Bull. Rev.* — boundary conditions are
    not operationalisable; post-hoc attribution of every failure makes the theory
    unfalsifiable as practised.
21. **Sederberg et al. (2011)**, *Psychon. Bull. Rev.* — the temporal context
    model reproduces Hupbach's intrusions without reconsolidation. *Lands*: the
    deflationary account; context drift is a cheaper mechanism for the same
    signature.
22. **McClelland, McNaughton & O'Reilly (1995)**, *Psychol. Rev.* 102, 419–457 —
    catastrophic interference and complementary learning systems: fast episodic
    storage that does not overwrite, slow neocortical learning that is
    interleaved. *Lands*: the extrinsic reason a store should not have a shared
    cap (interleaving is the alternative to suppression); Mneme's three tiers are
    already this architecture, and its tiers do not interact through competition.

---

## Quality Rating

- **Quality**: 4/5 — the empirical core is directly measured on the framework
  rather than imported; 6 cells, all reproducible, all with numbers a third party
  can re-derive. Deductions: the cue-set definition is operational and somewhat
  arbitrary (Open Question 1); no measurement yet of the RIF *gate* (`hhi`,
  `top1_margin`) on a realistic 1,000-entry store, so the phase-2 experiment is
  roughly specified rather than fully pre-registered.
- **Publishability**: ★★☆ — the negative result ("an agent memory store with no
  interference term, and the measured size of the gap") is workshop-shaped; the
  constructive part (a λ gated on cue concentration, with a recognition analog
  built from tags) needs the phase-1 numbers before it is a paper.
- **Contribution**: ◆◆◇ — the framework-relevant contribution is the identification
  of Assumption 5 as the absent object, plus the observation that `specific`
  currently has a ranking channel and no durability channel.
- **Sources**: 25, all retrieved and read this session; primary data only in one
  case (the 74/49/38 tabulation, from the 1994 taxonomy chapter).

---

## References

- Anderson, M. C., & Bjork, R. A. (1994). Mechanisms of inhibition in long-term
  memory: A new taxonomy. In D. Dagenbach & T. H. Carr (Eds.), *Inhibitory
  processes in attention, memory, and language*. Academic Press.
- Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). Remembering can cause
  forgetting: Retrieval dynamics in long-term memory. *JEP:LMC*, 20(5),
  1063–1087. doi:10.1037/0278-7393.20.5.1063
- Anderson, M. C., & Hulbert, J. C. (2021). Active forgetting: Adaptation of
  memory by prefrontal control. *Annu. Rev. Psychol.*, 72, 1–36.
  doi:10.1146/annurev-psych-072720-094140
- Anderson, M. C., & Spellman, B. A. (1995). On the status of inhibitory
  mechanisms in cognition: Memory retrieval as a model case. *Psychol. Rev.*,
  102, 68–100.
- Bäuml, K.-H. T., Aslan, A., & Abel, M. (2016). The two faces of selective
  memory retrieval. *Psychol. Learn. Motiv.*, 64.
  doi:10.1016/bs.plm.2016.11.004
- Bekinschtein, P., Weisstaub, N. V., Gallo, F., Renner, M., & Anderson, M. C.
  (2018). A retrieval-specific mechanism of adaptive forgetting in the mammalian
  brain. *Nat. Commun.*, 9, 4660. doi:10.1038/s41467-018-07128-7
- Bjork, R. A., & Bjork, E. L. (1992). A new theory of disuse and an old theory
  of stimulus fluctuation. In A. Healy, S. Kosslyn, & R. Shiffrin (Eds.),
  *From learning processes to cognitive processes* (Vol. 2, pp. 35–67). Erlbaum.
- Grundgeiger, T. (2014). Noncompetitive retrieval practice causes
  retrieval-induced forgetting in cued recall but not in recognition.
  *Mem. Cognit.*, 42(3), 400–408. doi:10.3758/s13421-013-0372-z
- Huddleston, E., & Anderson, M. C. (2012). Reassessing critiques of the
  independent probe method for studying inhibition. *JEP:LMC*.
- Hardwicke, T. E., Taqi, M., & Shanks, D. R. (2016). Postretrieval new learning
  does not reliably induce human memory updating via reconsolidation. *PNAS*,
  113, 5206–5211.
- Hupbach, A., Gomez, R., Hardt, O., & Nadel, L. (2007). Reconsolidation of
  episodic memories: A subtle reminder triggers integration of new information.
  *Learn. Mem.*, 14, 47–53. doi:10.1101/lm.365707
- Hupbach, A., Hardt, O., Gomez, R., & Nadel, L. (2008). The dynamics of memory:
  Context-dependent updating. *Learn. Mem.*, 15(8), 574–579.
- Kindt, M. (2018). The surprising subtleties of changing fear memory: A
  challenge for translational science. *Phil. Trans. R. Soc. B*.
- Lee, J. L. C., Nader, K., & Schiller, D. (2017). An update on memory
  reconsolidation updating. *Trends Cogn. Sci.*, 21(7), 531–545.
  doi:10.1016/j.tics.2017.04.006
- MacLeod, M. D., & Macrae, C. N. (2001). Gone but not forgotten: The transient
  nature of retrieval-induced forgetting. *Psychol. Sci.*, 12(2), 148–152.
  doi:10.1111/1467-9280.00325
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are
  complementary learning systems in the hippocampus and neocortex. *Psychol.
  Rev.*, 102, 419–457.
- Meixensperger, S. R., & Bäuml, K.-H. T. (2026). Items that are subject to
  retrieval-induced forgetting show slowed forgetting over time. *Memory*,
  34(3), 302–314. doi:10.1080/09658211.2026.2615993
- Norman, K. A., Newman, E. L., & Detre, G. J. (2007). A neural network model of
  retrieval-induced forgetting. *Psychol. Rev.*, 114(4), 887–953.
  doi:10.1037/0033-295X.114.4.887
- Rowland, C. A., Bates, L. E., & DeLosh, E. L. (2014). On the reliability of
  retrieval-induced forgetting. *Front. Psychol.*, 5, 1343.
  doi:10.3389/fpsyg.2014.01343
- Rupprecht, J., & Bäuml, K.-H. T. (2016). Retrieval-induced forgetting in item
  recognition. *J. Mem. Lang.*, 86, 97–118.
- Schroyens, N., et al. (2022). Appraising reconsolidation theory and its
  empirical validation. *Psychon. Bull. Rev.* doi:10.3758/s13423-022-02173-2
- Sederberg, P. B., et al. (2011). Human memory reconsolidation can be explained
  using the temporal context model. *Psychon. Bull. Rev.*
  doi:10.3758/s13423-011-0086-9
- Sevenster, D., Beckers, T., & Kindt, M. (2012). Retrieval per se is not
  sufficient to trigger reconsolidation of human fear memory. *Neurobiol. Learn.
  Mem.*, 97, 338–345.
- Storm, B. C., Bjork, E. L., & Bjork, R. A. (2008). Accelerated relearning
  after retrieval-induced forgetting: The benefit of being forgotten.
  *JEP:LMC*, 34(1), 230–236. doi:10.1037/0278-7393.34.1.230
- Tandoh, K., & Naka, M. (2007). Durability of retrieval-induced forgetting.
  *Shinrigaku Kenkyu*, 78(3), 310–315. doi:10.4992/jjpsy.78.310
- Weller, J. A., Anderson, M. C., Gómez-Ariza, C. J., & Bajo, M. T. (2013). On
  the status of cue independence as a criterion for memory inhibition: Evidence
  against the covert blocking hypothesis. *JEP:LMC*.
- Wimber, M., Alink, A., Charest, I., Kriegeskorte, N., & Anderson, M. C.
  (2015). Retrieval induces adaptive forgetting of competing memories via
  cortical pattern suppression. *Nat. Neurosci.*, 18, 582–589.
  doi:10.1038/nn.3973
