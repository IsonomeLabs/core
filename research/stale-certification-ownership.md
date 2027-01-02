# Direction 14: Who owns a cached certification once it is stale?

**Status**: researched 2027-01-02
**Direction**: 14 of `research-directions.md` (who owns a cached certification once
it is stale — refresh, pin, or only report?)
**Probe**: `examples/stale_cert_probe.py` — 4 cells (A–D), read-only, ~6 s
**Tests**: `tests/test_stale_cert_probe.py` — 30 tests
**Builds on**: direction 12 (`research/cache-coherence-calibration.md` — the
cache has no link to the calibrator, DEP-056..059; its §4.2 named the anytime-valid
monitor as the precondition), direction 13 (`research/retention-regimes-calibrator.md`
— the calibrator's window is the authority channel, DEP-060/061), DEP-058
(write-once revisions), DEP-059 (wall-clock TTL), DEP-064 (a declaration nobody
consumes), DEP-065 (per-tool authority)
**Registers**: DEP-069, DEP-070, DEP-071

---

## 0. The question, in one line

> On disagreement between a cached snapshot's `success_rate` and the live
> calibrator's measured accuracy, does the framework **refresh** (re-run
> calibration), **pin** (refuse to promote until reviewed), or **only report**?

The direction also set its own gate: *"a direction only if a monitor (anytime-valid,
per Farran 2026) is built first."* This probe builds that monitor — a mixture
e-process over the claim's own outcome stream — and then measures what each
candidate owner can actually do today.

**Answer.** None of the three dispositions exists; and the ownership question
has a **split** answer, not a single owner:

| disposition | who could do it | can they, today? | measured |
|---|---|---|---|
| **report** | verifier (reader / CLI) | prints evidence, **not age** | `payload_has_age false`, `payload_has_created_at false` (meta has `created_at`) |
| **pin** | verifier (read path) | **no field, no predicate, no flag** | `owner_field_matches []`, `get(self, key, namespace, revision)`, `lookup_has_max_age false` |
| **refresh** | issuer (`CalibrationPipeline` / `calibrate`) | **operator only**, 2 write sites, 0 loop modules | `refresh_cost_s 1.38`, `loop_modules_with_cache_access []`, `put_call_site_count 2` |
| **monitor** (the gate) | — | **does not exist** before this probe | first e-process here: null false-alarm **0.025** at α=0.05 (Ville), median delay **4** outcomes at 0.70, **129** at 0.97 |

The institutional finding is the design answer: **the issuer owns the claim and
its expiry; the verifier owns the refusal; refresh is the issuer's alone.**
Pinning does not need write authority — it is a predicate computed at the read
path (`age_s > max_age  or  e-value >= 1/alpha`), which is why it can ship
before any refresh path exists. Refreshing from the reader would be a category
error: it would re-run calibration with a different episode count and a
different threshold, i.e. re-issue the certification it is supposed to check.

---

## 1. What was measured

### 1.1 The claim (cell A): a point estimate and a boolean, no age, no n, no owner

A certified artifact as the pipeline writes it (`manifest`, `sim_metrics`):

```
manifest_keys     [certified, iterations, success_rate, task_type, topology_hash, vla_version]
claim_fields      {certified: true, success_rate: 0.994, iterations: 2}
evidence          sim_metrics.validation = {episodes: 1000, successes: 994, success_rate: 0.994,
                                           certified: true, threshold: 0.99}
```

Measured properties:

- **The claim does not carry its own evidence count.** `claim_carries_episodes false`:
  `episodes`/`successes` live only in `sim_metrics.validation`, and the only module
  reading `sim_metrics` outside the writer and its exporter is
  `isonome/core/unified_calibration_cache.py` — the cache that is instantiated 0
  times in production (direction 12). So `n = 1000`, `successes = 994`,
  `threshold = 0.99` are written and never read by any reader of the claim.
- **No field can hold an owner, a pin, an expiry or a review date.**
  `owner_field_matches []` over `meta.json` ∪ `manifest` against
  `{owner, pin, lock, hold, freeze, review, deprecat, expire, expiry, max_age,
  stale, revok}`. `snapshot_has_age_field false`.
- **The meta does carry a wall clock — and the read path drops it.**
  `meta_keys [created_at, key, namespace, revision, topology_vector]`,
  `meta_created_at_present true`, but `payload_has_created_at false` and
  `payload_has_age false` (`get()` returns the package, not the meta). The age of
  a snapshot is computed nowhere.
- **Exactly one reader of the claim, and it only formats the uncertified refusal:
  `isonome/cli.py`** (`claim_reader_count 1`, `claim_readers ["isonome/cli.py"]`;
  the cache module itself records the value in `history.jsonl` as a writer).
- **No module of the live loop can reach the cache.** `cache_importers` are
  `cli.py`, `praxis/__init__.py`, `praxis/calibration/pipeline.py`;
  `loop_modules_with_cache_access []`. **No module imports both the praxis cache
  and the calibrator** (`modules_importing_both_count 0`), so there is no object in
  the framework in which the disagreement could even be formed.

### 1.2 The disagreement (cell B): the snapshot does not move, the stream does

Stream: 400 outcomes at predicted confidence 0.9, measured accuracy 0.70 (the
direction-12 stream). The snapshot says 0.994 certified throughout.

| outcomes | claim | window acc (last 200) | gap | window ECE | n_eff |
|---|---|---|---|---|---|
| 10 | 0.994 | 0.700 | 0.294 | 0.250 | 10 |
| 25 | 0.994 | 0.760 | 0.234 | 0.190 | 25 |
| 50 | 0.994 | 0.760 | 0.234 | 0.190 | 50 |
| 100 | 0.994 | 0.730 | 0.264 | 0.220 | 100 |
| 200 | 0.994 | 0.715 | 0.279 | 0.235 | 200 |
| 400 | 0.994 | 0.700 | 0.294 | 0.250 | 200 |

`snapshot_success_rate_after 0.994`, `snapshot_certified_after true`,
`snapshot_revision_after 1`, `cache_bytes_changed false`. The gap is **0.294** and
permanent: the only evidence channel (`calibration_state(window=True)`) says
`overconfident true`, `window_bias 0.25`, `n_eff 200` — and nothing reads it in the
same process as the snapshot. The framework's baseline behaviour on a stale
certification is **`report` nothing**: the claim the reader sees is the stale one.

### 1.3 The monitor (cell C): a mixture e-process, calibrated and fast

Design: for H0 `p >= p0` (composite; one-sided) versus `p < p0`, a mixture over
fixed alternatives `ALTS = (0.40, 0.55, 0.70, 0.85, 0.93, 0.97)`:
`E_t = (1/K) Σ_q (q/p0)^{S_t} ((1-q)/(1-p0))^{n-S_t}`. Each fixed-alternative
likelihood ratio is a martingale at `p = p0` and a supermartingale for every
`p > p0`, so the mixture is too; **Ville's inequality** gives
`P(ever alarm | H0) <= alpha` at threshold `1/alpha = 20` for an unbounded horizon.

**Null calibration (1000 streams × 2000 outcomes, α = 0.05):**

| p0 | ever-alarm rate | Ville bound | mean max log E |
|---|---|---|---|
| 0.994 (point claim) | **0.025** | 0.05 | 0.0216 |
| 0.99 (certifier contract) | **0.028** | 0.05 | 0.1646 |

**The trap it replaces (same null, one-sided z-test at 0.05 re-run after every
outcome, 600 streams × 2000):** `ever_alarm_rate 0.415` — the single final test
at the horizon fires 0.0617 of the time, but tested repeatedly it fires on **41.5%**
of perfectly stable streams, ~17× the e-process. (The z-approximation is itself
slightly anti-conservative at p0 = 0.994 because the binomial is skewed; the
e-process needs no approximation.)

**Detection delay (median outcomes to alarm, 200 streams each, horizon 3000; the
comparator is a 200-outcome rolling mean alarming when it drops 0.05 below p0):**

| true accuracy | e-process (p0=0.994) | window comparator | e-process (p0=0.99) | window comparator |
|---|---|---|---|---|
| 0.97 | **129** (p90 418) | 1080, fires on only 63% | **274** (p90 672) | 1166, 66% |
| 0.95 | **68** (155) | 267 | **72** (241) | 271 |
| 0.90 | **15** (53) | 200 | **24** (81) | 200 |
| 0.85 | **10** (28) | 200 | **11** (36) | 200 |
| 0.70 | **4** (10) | 200 | **5** (14) | 200 |

The window comparator cannot alarm before its own window (200) and has a blind
band: at 0.97 it misses 37% of streams by 3000 outcomes because a 0.05 gap
threshold is a 0.944 line that a 0.97 process sits above. The e-process has no
window floor and no blind band: its delay is 4–129 for the same drifts, at a
guaranteed false-alarm budget. On the cell-B stream (0.70 at 400 outcomes) it is
`log10 E = 160.5` (claim p0) / `134.3` (contract p0) — the gap has been
overwhelming evidence since outcome ~4.

### 1.4 The owner (cell D): what each disposition can touch

**Refresh — issuer only.** `put_call_sites` = `isonome/cli.py:644` (`cache put`),
`isonome/praxis/calibration/pipeline.py:391` (`CalibrationPipeline.run`), count 2.
CLI commands: `calibrate, deploy, init, list, lookup, put, run, sim` — `calibrate`
exists and is an operator command. A real pipeline run that caches a certified
artifact took **1.38 s** (mock validator, 10 episodes, 5 generations × 8). No module
of the agent loop imports the cache (`loop_modules_with_cache_access []`), so
nothing in the loop can trigger a refresh.

**Pin — nothing to pin with.** `get(self, key, namespace, revision)` — no `now`,
no `max_age`, no `max_evidence`, no stale predicate (`get_accepts_now_or_max_age
false`). `put(self, key, package, namespace, topology_vector, source)` — no pin.
`owner_field_matches []`. `cache lookup` options: `--namespace --revision
--include-uncertified --near-match/--no-near-match --epsilon --cache-root`
(`lookup_has_max_age false`; `lookup_has_json_flag false`). Its only refusal is
`is_certified_package` false — a boolean about the past, never a statement about
now.

**Report — evidence yes, age no.** One `get` call site: `isonome/cli.py:567`.
`lookup_payload_keys` includes `manifest`, `sim_metrics`, `revision`, `revisions`
(`payload_has_evidence true`) and no `age`, `measured_at` or `created_at`
(`payload_has_age false`, `payload_has_created_at false`) although `meta.json` has
`created_at`. So a reader can see how many episodes the claim came from and what
threshold it passed, and cannot see **when** it was measured.

---

## 2. Method

`examples/stale_cert_probe.py` — read-only, no framework file changed:

- **Cell A** writes one certified package through the real `CalibrationCache.put`
  into a temp root, reads `meta.json`, `manifest`, `sim_metrics`, `history.jsonl`
  back, scans field names for owner/pin/expiry tokens, and counts importers and
  readers by AST and regex over `isonome/**/*.py` (the cache module itself excluded
  from reader counts as the writer that logs `success_rate` to `history.jsonl`).
- **Cell B** feeds the framework's own `ConfidenceCalibrator` 400 outcomes (conf 0.9,
  accuracy 0.70) and reads `calibration_state(window=True)` alongside the snapshot
  at six checkpoints; hashes the cache tree before and after.
- **Cell C** implements the mixture e-process over `ALTS`; null calibration on
  1000 × 2000 Bernoulli streams at p0 ∈ {0.994, 0.99}; the repeated z-test trap on
  600 × 2000; delay table for five drift magnitudes against a 200-outcome rolling-mean
  comparator; e-value at outcome 400 for the 0.70 and 0.95 streams.
- **Cell D** inspects signatures, option names (AST of `cli.py`), call sites of
  `cache.put`/`cache.get` inside the cache's importers, the command list, and times
  one real `CalibrationPipeline.run` that writes a certified artifact.

Seeded RNG (11, 12, 13, 21, 22), chunked vectorised numpy; runtime ~6 s.

---

## 3. Deep analysis

### 3.1 "Who owns a stale certification" has no single answer, and that is the answer

Direction 12 established that the cache and the calibrator are unlinked (DEP-056).
This direction asked the institutional follow-up: when they *do* disagree, who
acts? Measured, the framework has three candidate owners and each is missing the
one thing its disposition needs:

- the **issuer** (`CalibrationPipeline` / `calibrate`) has the write authority
  (2 put sites, both external to the loop) and no trigger from the live evidence;
- the **calibrator** has the evidence (the 200-outcome window is the authority
  channel since DEP-060) and cannot see the cache (`modules_importing_both_count 0`);
- the **verifier** (CLI lookup, and any future consumer) has the read path and no
  age, no predicate, no evidence count in the claim.

This is the same shape as the MCP seam (DEP-062..068): the parts exist, the join
does not, and the missing join is where the ownership question lives. The
resolution is not "pick one owner" but **split the ownership along the boundary
that already exists**:

1. **Claim and expiry are the issuer's.** A certification is a statement about a
   measurement at a time (`measured_at`, `n`, `successes`, `threshold`). Only the
   issuer can say when it was true.
2. **Refusal is the verifier's.** A reader refuses on its own authority — it does
   not need to write to the issuer's store to refuse a snapshot. `pin` is a
   computed predicate, `age_s > max_age or E_t >= 1/alpha`, reproduced by every
   reader from the same inputs.
3. **Refresh is only the issuer's, and only on a cost rule.** Re-running
   calibration is re-issuing the certification (different episode count,
   different threshold, a validator, a VLA). A reader that refreshed would be
   grading its own exam.

The direction's three options are therefore not alternatives: **report is always
on (verifier), pin follows the monitor automatically (verifier, no write), refresh
is a separate issuer decision with a cost threshold.** Nothing in the loop writes
to the cache; the monitor is read-only.

### 3.2 What the monitor may test: the contract, not the point estimate

The snapshot carries `success_rate = 0.994` (1000 episodes, 994 successes) and the
certification was made against `threshold = 0.99`
(`ValidationReport.threshold`, default `CalibrationConfig.success_rate_threshold`).
Two different nulls are therefore available, and they are not the same test:

- H0 `p = 0.994` — "does the live agent still match the measured point?" This is
  stricter than the certification: a live rate of 0.992 is **still certified** and
  still alarms (median 129 outcomes at true 0.97 vs the contract's 274).
- H0 `p >= 0.99` — "is the certification still true?" This is the claim the
  framework actually made. It is a composite null and the mixture e-process
  handles it without extra work (supermartingale for every p ≥ p0, §1.3).

Measured cost of the two: the contract test is roughly **2× slower at mild drift**
(274 vs 129 at 0.97; 72 vs 68 at 0.95) and identical at severe drift (5 vs 4 at
0.70). The point test alarms on an agent the framework would still certify; the
contract test is the honest one. A monitor that tests the point estimate will
pin certified agents — a false alarm by the framework's own definition.

**Rule:** the claim to test is the threshold, and the threshold must be in the
claim. Today it is in `sim_metrics.validation.threshold`, which no reader of the
claim reads (DEP-071).

### 3.3 Why the monitor must be anytime-valid (the direction's gate, justified)

Farran (2026) states the trap: *any fixed-sample test applied repeatedly over an
unbounded stream will eventually raise a false alarm, even when the model remains
perfectly stable.* Measured here on the framework's own numbers: a one-sided
z-test at α = 0.05 re-run after every outcome fires on **41.5%** of stable streams
within 2000 outcomes (600 runs, p0 = 0.994), against **2.5%** for the e-process —
and the e-process's guarantee is not empirical, it is Ville's inequality: for any
stopping time `P(ever alarm) ≤ 1/threshold` (observed 0.025–0.028 at bound 0.05,
conservative as expected for a mixture dominated by far alternatives).

The alternative naive monitor is a **window mean with a gap threshold**: measured
in cell C, it cannot alarm before 200 outcomes (its window floor), misses 0.97
drift 37% of the time (a 0.05 gap threshold at p0 = 0.994 is a 0.944 line), and
at severe drift it is slower than the e-process by 40–50× (200 vs 4 outcomes at
0.70). It is also not a test: its "false alarm rate" depends on how often you
check. A monitor whose alarm feeds a pin decision must be a test with a stated
budget, or pinning becomes a function of window length.

The alarm also wants a changepoint rather than a level (Farran's second point:
conflating alarm time with changepoint location). This probe did not implement
the changepoint estimate; it reports the alarm time only (see §8).

### 3.4 The three dispositions are a decision order, not a menu

Read in the order the evidence arrives:

1. **Report (always).** The read path should return `age_s`, the claim's
   `(n, successes, threshold)`, and the current e-value — the `CoherenceReport`
   shape direction 12 proposed, with the monitor attached. Cost 0, no authority.
2. **Pin (on alarm, verifier-side).** Once `E_t >= 1/alpha` (or `age_s > max_age`
   with no fresh evidence), the snapshot is **stale**: a reader refuses to promote
   it unless a reviewer overrides. This needs no field in the issuer's store and
   no write. The framework's own precedent for this shape is
   `--include-uncertified` (refuse by default, override explicitly): a
   `--allow-stale` override on the same pattern is the pin channel.
3. **Refresh (on the cost rule, issuer-side).** Refreshing costs a calibration run
   (measured 1.38 s in the mock-validator setting; a real VLA ran ~1.4 s in the
   direction-12 probe too, but with 10 episodes — the number that scales is
   episodes × sim time). The direction-14 literature does not make the alarm
   the retrain threshold: RAR (2026) separates *retrain / alert / roll back* by
   cost, and the Bayesian retraining paper (2026) makes the rule explicit —
   retrain when the expected cost of a stale model exceeds the churn cost, i.e.
   when `P(stale) · bias cost > churn cost`. The e-value is the evidence term;
   the cost ratio is a policy parameter. The monitor does not decide to retrain;
   it decides that the claim is no longer supported.

So the answer to "refresh, pin, or report?" is: **report always; pin when the
anytime-valid monitor alarms; refresh only when the issuer's cost rule says so —
and today only the first exists, without age, and the other two have no
substrate at all.**

### 3.5 Staleness is not age: a TTL is the wrong predicate

Direction 12's R5 gave `age_s` as a read-time field, and DEP-059 fixed the clock
so age is computable (`meta.created_at` is wall-clock, `measured_at` on the core
entry). But age alone cannot decide staleness: a snapshot from a stable agent is
not stale at any age, and a snapshot from an agent whose population changed is
stale in a few outcomes — the clinical audit (PMC13871689, 2026) is exactly a
frozen model that stayed "young" while its calibration drifted. The e-process is
the predicate that reacts to the *stream*; age is the backstop for the case where
no stream exists (an idle fleet, a snapshot copied to another machine). A
two-term predicate `age_s > max_age  or  E_t >= 1/alpha` is the smallest honest
one, and both terms are read-only.

### 3.6 Where this sits next to the framework's other gates

The delegation gate decides *how much* authority an action gets from a windowed
ECE (DEP-060/061); the safety filter decides *whether* an action is allowed
(direction 6); the arbitration record decides *whose* push won (direction 11).
This monitor decides a **provenance** question: whether a stored claim about the
agent still describes the agent. It is the only one of the four whose object is
not the current tick but a *previous* measurement — which is why its natural
home is the read path (`CoherenceReport`), not the equilibrium loop.

---

## 4. Cross-Domain Impact

### 4.1 PKI: revocation is the issuer's act; refusal is the verifier's

The framework's problem is the certificate-staleness problem with different
names. A CA owns revocation (CRL, RFC 5280) and the verifier owns the check
(OCSP, RFC 6960; or short-lived certificates, where *"the trade-off is that the
signer must acquire new certificates frequently … the cost of round-trip times
to the certification authority is paid on the signer's side rather than the
verifier's side"* — draft-ietf-stir-certificates-shortlived-06). The CA/B Forum
now defines "short-lived" as ≤ 7 days and exempts such certificates from CRL/OCSP
requirements: **freshness became a property of the claim's lifetime, not of a
list**. The framework's cache has no lifetime at all (`ttl=None` is the default
for calibration entries), no revocation list, no responder, and one reader that
formats a refusal. The PKI lesson the framework can use today is the
asymmetry: the verifier's refusal costs nothing and needs no permission.

### 4.2 TUF: expiry is mandatory metadata, and the client MUST refuse

The Update Framework's specification makes the rule explicit: metadata carries
`EXPIRES`, and *"Clients MUST NOT trust an expired file"*; a freeze attack
(stale metadata served indefinitely) is a named check in the client workflow
(`theupdateframework.io/specification`). TUF's timestamp role expires in 1 day
precisely so that staleness is detectable by a verifier with no trust in the
repository's current state. The framework's snapshot has no expiry and its reader
has no check — so a frozen cache is not even an attack, it is the default. TUF
also shows the ownership split in detail: the repository must automate
re-signing or *"clients will (correctly) refuse stale metadata and updates
stall"* — i.e. expiry creates an obligation on the issuer, which is exactly the
refresh trigger the framework lacks.

### 4.3 Regulated ML: the change-control owner is written down in advance

FDA's Predetermined Change Control Plan (PCCP) guidance and the EU AI Act's
post-market surveillance provisions allocate monitoring and change-control
responsibility between provider and deployer explicitly, and the EU/MDR literature
notes the gap: a foundation model can be retrained upstream and change clinically
relevant behaviour *"without any action by the deployer"* (europepmc MED/42780652;
AEGIS, PMC13662203; JMIR 2025). The allocation these regimes force is the same
split this direction derives from the code: the **issuer** (manufacturer/provider)
owns updates through a pre-specified protocol and performance reference; the
**deployer** owns monitoring and reporting; neither may silently do the other's
job. "Substantial modification" is the regulatory name for "refresh without the
issuer's protocol" — the framework's `cache put` has a `source` label and nothing
else to distinguish an operator write from a pipeline write.

### 4.4 MLOps registries: immutability plus a write-back path

The registry convention (MLflow, 2026, cited in direction 12) already contains
the two missing fields this direction measured: `last_review_date` and
`deprecation_target`, plus "monitoring hooks write drift signals back into the
registry". The framework has revision history (DEP-058) and no review date, no
deprecation target, and no write-back path from monitoring — the three fields
that make "who owns a stale certification" answerable.

### 4.5 The framework's own prior: the same shape in three other seams

- Direction 12's `CoherenceReport` is the read-only object this monitor attaches
  to; this direction adds the e-value field and the two-term staleness predicate.
- DEP-064's finding (an annotation exists, has 0 consumers) is the same
  "declared, never read" pattern as `sim_metrics.validation.threshold` here.
- Direction 11's `ArbitrationRecord` and direction 6's `EnvelopeAudit` are the
  same discipline: make the missing fact visible outside the control path first.

---

## 5. Design sketch

### 5.1 Rules (each checkable)

- **R1** A certification claim is a **timestamped one-sided claim**:
  `(measured_at, n, successes, threshold, certified)`, all five in the claim, not in
  an unread `sim_metrics` sub-dict. The point estimate is a measurement, not the
  claim.
- **R2** Staleness is decided by an **anytime-valid test** of the threshold
  (`H0: p >= threshold`, mixture e-process, Ville bound α), not by a fixed-sample
  test repeated per outcome (measured 41.5% false alarms) and not by a window-mean
  gap (measured: 200-outcome floor, 37% miss at 0.97).
- **R3** The monitor is **read-only**; it emits an e-value and an alarm. No loop
  module gains a cache import, and no alarm writes to the cache.
- **R4** **Pin is a computed predicate at the read path**, not a mutation of the
  issuer's store: `stale = (age_s > max_age) or (E_t >= 1/alpha)`. Override is
  explicit (`--allow-stale`), mirroring `--include-uncertified`.
- **R5** **Refresh is issuer-side only.** The reader never re-runs calibration: a
  different episode count or threshold re-issues the certification. Refresh is a
  cost decision (expected bias cost > refresh cost) taken by the issuer;
  the monitor only removes support from the old claim.
- **R6** **One claim, one threshold, one test.** The monitor tests the threshold
  the certification used, never the reported point estimate (which would pin
  certified agents: 129 vs 274 outcomes at 0.97).
- **R7** **Undecidable is an output.** A snapshot with no `n`/`threshold`/`measured_at`
  yields `undecidable`, not `fresh`. Absence of evidence is not a clean bill.
- **R8** Age is the **backstop**, not the predicate: an idle fleet with no outcome
  stream is covered by `age_s > max_age`; a live agent is covered by the e-process.

### 5.2 The one read-only object worth adding first

`CertificationMonitor` + `StaleCertificationReport` (both pure reads, no writes):

```
{
 "key": "<sha256>", "revision": 1,
 "claim": {"certified": true, "success_rate": 0.994, "threshold": 0.99,
           "episodes": 1000, "successes": 994, "measured_at": 1798844080.0},
 "age_s": 12345.0,
 "monitor": {"p0": 0.99, "alternative_grid": [...], "n": 412, "successes": 289,
             "e_value": 3.4e134, "alpha": 0.05, "threshold_e": 20.0,
             "alarm": true, "alarm_at": 5},
 "stale": true, "stale_reason": "e_value >= 1/alpha",
 "disposition": {"report": true, "pin": true, "refresh": "issuer_only"}
}
```

It is the same strategy as `EnvelopeAudit` (DEP-019), `ArbitrationRecord`
(DEP-048) and `CoherenceReport` (direction 12): make the missing fact visible
outside the control path, measure the delay and the false-alarm budget, then let
the owner decide.

### 5.3 What not to do (and why)

- **Do not let the reader refresh.** A read path that runs `calibrate` re-issues
  the certification with its own episode count and threshold; it turns the
  verifier into the issuer.
- **Do not add a pin field to the issuer's store first.** A pin bit can be lost
  by a `put` (revision overwrite) and needs write authority; the computed
  predicate needs neither and is already reproducible by every reader.
- **Do not use a TTL as the staleness predicate.** DEP-059's clock makes age
  computable; age alone is blind to a population shift (clinical audit) and will
  pin stable agents purely on wall time.
- **Do not monitor the point estimate (0.994).** Test the contract (0.99): the
  point test alarms on an agent the framework would still certify.
- **Do not adopt a repeated fixed-sample z-test.** Measured 41.5% ever-alarm on
  stable streams against a 5% budget.
- **Do not let an alarm trigger refresh automatically.** The alarm is evidence;
  refresh is a cost decision by the issuer (RAR's separation of alert from
  retrain).

---

## 6. Registered defects

| ID | One line | Evidence (cell) |
|---|---|---|
| **DEP-069** | No stale-certification monitor and no join: the claim carries no `(measured_at, n, threshold)` at top level, 1 reader formats only the uncertified refusal, 0 loop modules import the cache, 0 modules import cache and calibrator together; the first monitor here is a mixture e-process (null 0.025 at α=0.05, delay 4–129 outcomes) | A, B, C, D |
| **DEP-070** | No pin channel: no field in meta∪manifest can hold an owner/pin/expiry, `get(key, namespace, revision)` has no `now`/`max_age`, `cache lookup` has no `--max-age` or `--json`, and its only refusal is `certified is False` (a statement about the past) | A, D |
| **DEP-071** | The claim's evidence (`episodes`, `successes`, `threshold`) is written to `sim_metrics.validation` and read only by the unwired unified cache; no reader of the claim can state its `n` or its threshold, so "still certified?" is undecidable from the claim alone | A, D |

Suggested first scope for DEP-069: read-only `CertificationMonitor` (mixture
e-process over the calibrator's `_predictions` window, `H0: p >= threshold`) and a
`StaleCertificationReport` joining claim + `created_at` + monitor; probe cells
already written (`examples/stale_cert_probe.py --cell C`), 30 tests. For DEP-070:
`age_s` + `stale` computed on read (`now=` injectable), CLI `--max-age`/`--json`
+ `--allow-stale` override; no store field. For DEP-071: copy `episodes`,
`successes`, `threshold` into the manifest at write time (the pipeline already has
them) and expose them in the lookup payload.

---

## 7. Roadmap

- **P0 (read-only, this direction's gate)**: `CertificationMonitor` (e-process on
  the contract threshold, `n_eff`-guarded, injectable clock) +
  `StaleCertificationReport`; `examples/stale_cert_probe.py --cell C` is the
  measurement, 30 tests pin it. No framework behaviour change.
- **P1 (claim fields)**: manifest carries `measured_at` (epoch, from the run),
  `episodes`, `successes`, `threshold`; `lookup` payload exposes `age_s`;
  regression pin: a snapshot with `n`/`threshold` absent reports `undecidable`.
- **P2 (pin at the read path)**: `--max-age` and `--allow-stale` on `cache lookup`;
  `get(..., now=, max_age=)` refuses a stale snapshot with a message naming the
  e-value, the age and the threshold; `--include-uncertified` and `--allow-stale`
  are the two explicit overrides.
- **P3 (refresh is a cost policy, issuer-side)**: a refresh trigger for the
  issuer that reads the monitor's alarm and the cost ratio (RAR / Bayesian
  retraining); the reader never calls it. Only after P0–P2.

---

## 8. What this probe did not do / negative results

- **No changepoint estimate.** Farran (2026) separates alarm time from
  changepoint location; this probe reports the alarm time only (the median delay
  is the statistic that matters for pin/refresh, and the changepoint is a
  separate estimator — a log-Bayes-factor scan over candidate splits).
- **No PIT/conformal monitor.** The stream here is binary success/failure at a
  single predicted confidence (0.9), so a Bernoulli mixture is the right test;
  Farran's PITMonitor is the general case for continuous probabilistic forecasts
  and would be the monitor for a calibrated-confidence stream, not for a binary
  success rate.
- **The mixture grid is fixed** (`ALTS = (0.40, 0.55, 0.70, 0.85, 0.93, 0.97)`,
  equal weights); no tuning, no per-horizon grid. A near-threshold alternative
  (0.98) would speed up the contract test at 0.97; it was left out because the
  contract test's 274-outcome median is already inside a 200-outcome window at
  worst case and the grid is the same for both p0 (fair comparison).
- **Delay is measured on synthetic Bernoulli streams**, not on the agent loop
  (which has no cache read path to drive — DEP-056, cell F of direction 12).
- **The repeated z-test's single-final rate is 0.0617 vs nominal 0.05** at
  p0 = 0.994 (600 runs): the normal approximation to the binomial is
  anti-conservative near p0 → 1 because the distribution is skewed. Reported as
  measured, not corrected — the e-process needs no approximation.
- **Negative result worth stating**: the e-process is *conservative* under H0
  (0.025 vs 0.05), as a mixture over far alternatives should be; "calibrating"
  the threshold to hit exactly 5% would trade away the worst-case guarantee
  (Ville) for power and is not recommended before a monitor has run for a while.
- **Refresh cost is the mock-validator cost** (1.38 s for 10 episodes, 5
  generations × 8); a real VLA run scales with episode sim time and was not
  re-measured.

---

## 9. Literature

1. Farran, T. (2026). *When Your Model Stops Working: Anytime-Valid Calibration
   Monitoring*. arXiv:2603.13156. https://arxiv.org/abs/2603.13156 — PITMonitor,
   mixture e-process, `P(ever alarm | H0) ≤ α` over an unbounded horizon, changepoint
   estimation; the trap of repeated fixed-sample testing.
2. Ville, J. (1939). *Étude critique de la notion de collectif*. Gauthier-Villars —
   Ville's inequality, the bound that makes the 1/α threshold anytime-valid.
3. Vovk, V., Wang, R. (2021). *E-values: Calibration, combination, and
   applications*. Annals of Statistics 49(3) — the e-value calculus used by the
   monitor; independence from optional stopping.
4. Ramdas, A., Grünwald, P., Vovk, V., Shafer, G. (2023). *Game-theoretic
   statistics and safe anytime-valid inference*. Statistical Science 38(4).
   https://arxiv.org/abs/2211.01910 — e-processes, supermartingales, the
   composite-null validity used for `H0: p >= threshold`.
5. Grünwald, P., de Heide, R., Koolen, W. (2024). *Safe testing*. JRSS-B —
   the general safety principle behind "never test repeatedly without a budget".
6. Page, E. S. (1954). *Continuous inspection schemes*. Biometrika 41(1/2) — CUSUM,
   the earlier sequential alternative; matched false-alarm control requires
   tuning, which is why the e-process is preferred here.
7. *Retrain, Alert, or Rollback? A Three-Response Decision Framework for Production
   ML Under Concept Drift* (RAR, 2026). arXiv:2611.02251.
   https://arxiv.org/html/2611.02251 — the same three dispositions (retrain /
   alert / rollback) with explicit costs; alert is separated from retrain.
8. *Retraining as Approximate Bayesian Inference* (2026). arXiv:2603.25480
   https://arxiv.org/pdf/2603.25480 — retrain when the expected cost of a stale
   model (weighted by the shift belief) exceeds the churn cost; the policy
   threshold is derived from costs, not a universal drift threshold.
9. *DARE: Multi-objective drift-aware MLOps agent for model retraining* (2026).
   arXiv:2611.10313. https://arxiv.org/html/2611.10313 — retraining as a
   sequential decision problem with operational cost and delayed labels.
10. *Drift-to-Action Controllers: Budgeted Interventions with Online Risk
    Certificates* (2026). arXiv:2603.08578 — action ladder (no-op, recalibrate,
    adapt, query labels, retrain, rollback, abstain) with costs; the alarm gates
    cheap actions before retraining.
11. The Update Framework (TUF) specification.
    https://theupdateframework.github.io/specification/latest/ — `EXPIRES` is
    mandatory metadata and "clients MUST NOT trust an expired file"; freeze-attack
    checks make staleness the verifier's refusal, and re-signing the issuer's
    obligation.
12. TUF FAQ. https://theupdateframework.io/docs/faq/ — "the more often the metadata
    changes, the sooner it should expire"; timestamp/snapshot 1 day, root/targets 1
    year.
13. *Short-Lived Certificates for Secure Telephone Identity*
    draft-ietf-stir-certificates-shortlived-06.
    https://www.ietf.org/archive/id/draft-ietf-stir-certificates-shortlived-06.html
    — freshness cost paid on the signer's side, not the verifier's; no revocation
    infrastructure for short-lived certs.
14. *Certificate Revocation Deep Dive: CRL, OCSP, OCSP Stapling, and Short-Lived
    Certs* (2026). https://axelspire.com/vault/operations/certificate-revocation-crl-ocsp/
    — CA/B Forum baseline: "short-lived" = ≤ 7 days (Dec 2026); issuer-driven
    revocation, verifier-driven checking.
15. FDA (2025). *Marketing Submission Recommendations for a Predetermined Change
    Control Plan for AI-Enabled Device Software Functions*.
    https://www.fda.gov/media/166704/download — PCCP: modification protocol,
    performance evaluation, update procedures, post-market monitoring — whose job
    each step is.
16. *Governing medical AI under the EU AI Act: an integrated compliance-by-design
    framework* (2026). europepmc MED/42780652 — allocation of monitoring and
    change-control responsibility between GPAI provider, downstream provider and
    deployer; upstream retraining changes behaviour with no deployer action.
17. *AEGIS: an operational infrastructure for post-market governance of adaptive
    medical AI under US and EU regulatory frameworks* (2026). PMC13662203 —
    "fixed performance reference comparison mechanism"; predetermined bounds for
    model updates.
18. *Predetermined Change Control Plans: Guiding Principles for Advancing Safe,
    Effective, and High-Quality AI-ML Technologies* (2025). JMIR.
    https://ai.jmir.org/2025/1/e76854/PDF — the provider/deployer split and the
    "substantial modification" line.
19. MLflow (2026). *AI Model Registry Management Checklist for MLOps Engineers*.
    https://mlflow.org/articles/ai-model-registry-management-checklist/ —
    `last_review_date`, `deprecation_target`, monitoring-hook write-back.
20. *Silent calibration drift in a frozen mortality prediction model after lung
    cancer surgery: a decade-long audit and an operational monitoring framework*
    (2026). PMC13871689 — a stable-looking frozen model whose calibration drifted
    under population change.
21. Direction 12: `research/cache-coherence-calibration.md` (isonome-framework) —
    the unlinked caches, `CoherenceReport`, the §4.2 statement that the monitor is
    the precondition for this direction.
22. Direction 13: `research/retention-regimes-calibrator.md` — the 200-outcome
    window as the authority channel (DEP-060), the estimator's floor (DEP-061).

Total sources: 22 (16 external + 2 prior directions + framework probes).

---

## 10. Reproducibility

```
python examples/stale_cert_probe.py --json            # ~6 s, read-only
python examples/stale_cert_probe.py --cell C          # the monitor only
pytest tests/test_stale_cert_probe.py -q              # 30 tests, ~6 s
```

Key pinned values (seed-stable): `claim_fields {certified true, success_rate
0.994, iterations 2}`, `claim_carries_episodes false`, `owner_field_matches []`,
`claim_readers ["isonome/cli.py"]`, `loop_modules_with_cache_access []`,
`modules_importing_both_count 0`, `cache_bytes_changed false`, `final_gap 0.294`,
`null_claim.ever_alarm_rate 0.025`, `null_contract.ever_alarm_rate 0.028`,
`repeated_fixed_test.ever_alarm_rate 0.415`, delay medians (0.97/0.95/0.90/0.85/0.70)
= 129/68/15/10/4 (claim p0) and 274/72/24/11/5 (contract p0),
`refresh_cost_s ~1.4`, `put_call_site_count 2`, `get_call_sites
["isonome/cli.py:567"]`.

---

## 11. Assessment

- **Quality: 4/5.** The direction was answered as an ownership split, grounded in
  four independent measurements (claim fields, disagreement, monitor calibration,
  authority map), and the gate the direction set ("only if a monitor is built
  first") is met — the monitor exists, is anytime-valid, and its null calibration
  is measured against Ville's bound. Two limitations keep it from 5: the changepoint
  estimator that Farran pairs with the alarm is not implemented, and refresh cost
  is the mock-validator number, not a real VLA run.
- **Publishability: ★★☆.** The negative result ("no single owner; pin is a
  verifier predicate, refresh the issuer's") and the measured contrast
  (41.5% repeated-fixed-test false alarms vs 2.5–2.8% e-process; 129 vs 274
  outcomes for point-vs-contract nulls) is a solid short note for the framework's
  own docs and a usable design note for anyone building certification caches for
  adaptive agents. The cross-domain material (PKI, TUF, PCCP) is borrowed, not new.
- **Contribution: ◆◆◇.** A design rule set (R1–R8), one read-only monitor design
  and three tracked blockers (DEP-069..071); no framework code changed.
