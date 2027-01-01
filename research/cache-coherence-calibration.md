# Direction 12: Cache coherence between the calibration caches and the live calibrator — three caches, one calibrator, no wire between them

**Status**: researched 2027-01-01
**Direction**: 12 of `research-directions.md` (cache coherence between the calibration caches and the live calibrator)
**Probe**: `examples/cache_coherence_probe.py` — 9 cells, read-only, ~4.5 s
**Tests**: `tests/test_cache_coherence_probe.py` — 43 tests
**Builds on**: direction 5 (`research/memory-consolidation-theory.md`, DEP-014/015),
direction 9 (`research/resume-fidelity.md`, DEP-033..037),
direction 10 (`research/credit-assignment-across-ticks.md`, DEP-041..043),
iteration-051 (calibration cache), iteration-052 (unified calibration cache)
**Registers**: DEP-056, DEP-057, DEP-058, DEP-059

---

## 0. The question, in one line

> `UnifiedCalibrationCache` / `CalibrationCache` have TTL, eviction and
> certification filters that the live `ConfidenceCalibrator` does not share.
> When the calibrator is fed outcomes in-process, what does the cache still
> report (and for how long)? Which consumer trusts the cache rather than the
> calibrator, and does a restart reset one but not the other?

The direction assumed a coherence problem between two stores of the same fact.
Measured, the assumption is wrong in the way that matters:

**There is no coherence problem because there is no connection.** The three
calibration caches and the live calibrator are two disjoint subsystems that
never read, write or reference each other. No function in `isonome/` passes a
calibrator into a cache, no cache entry mentions a calibrator, no calibrator has
a cache attribute, and no agent-loop module — pillar, agent, equilibrium — reads
a calibration cache at all (cells A, F). The cache stores a *certification
snapshot* taken when the pipeline ran; the calibrator stores a *rolling accuracy
estimate* updated by the loop. Nothing reconciles them, and nothing is asked to.

So the answer is:

- **What the cache still reports**: whatever the pipeline wrote — `0.994`
  success, `certified: true` — **forever**. 400 outcomes through the calibrator
  (700 ms of evidence, measured accuracy 0.70, ECE 0.25) move **0 bytes** of the
  cache; the gap between the cached snapshot and the live accuracy is **0.294**
  (cell B). The production cache (`praxis.calibration_cache`) has no TTL, no age
  field, no stats, and no invalidator; the store the pipeline writes is the
  store the CLI reads, unchanged.
- **Which consumer trusts the cache rather than the calibrator**: **only the
  CLI**. `isonome cache lookup` / `cache list` read the praxis cache and print
  the snapshot as JSON; `isonome calibrate` exits 1 on an uncertified result but
  has already written the package to the cache. (no pillar, no agent, no
  equilibrium component reads a cache).
- **Does a restart reset one but not the other**: **yes, in the worst
  direction**. The praxis cache lives on disk and survives a restart with 1 key;
  the calibrator lives in memory and comes back with 0 predictions and ECE 0.0
  (was 0.25) unless its `to_dict()` snapshot is carried (cell E). After a
  restart the only calibration evidence left is the *stale* one.
- **And the TTL that was supposed to bound the staleness is clocked on the wrong
  clock**: `cached_at` is `time.monotonic()` and it is persisted. An entry
  written on a previous boot loads with a `cached_at` *in the future* relative to
  a fresh monotonic, so `now − cached_at` is negative and the TTL **never
  fires** (measured reported age **−50 000 s**, entry treated as fresh; cell H).

Four blockers fall out: DEP-056 (no link, no invalidation, unbounded-age
snapshot), DEP-057 ("certified" has three incompatible definitions and the
unified cache's inference reads a key the pipeline never writes; a praxis
package handed to the unified cache raises `AttributeError`), DEP-058
(re-calibration overwrites a certified entry in place with no version, no
history, no event), DEP-059 (TTL clock is monotonic and persisted; expired-get
does not count an eviction).

---

## 1. Summary

**1. Three cache classes, three key classes, one digest — and only one of them
is wired.** `core.CalibrationCache`, `praxis.CalibrationCache` and
`core.UnifiedCalibrationCache` all hash `sha256(f"{topology_hash}:{task_type}:{vla_version}")`
and agree bit-for-bit on the digest (`c6f90c282cd86e6d` for the probe key; cell
G). The same logical entry therefore has the same address in all three stores,
which makes them look interchangeable. They are not: production code imports the
praxis cache from three modules (`cli.py`, `praxis/__init__.py`,
`pipeline.py`) and instantiates `UnifiedCalibrationCache` **zero times outside
tests** (cell A). There are exactly **2 put sites** (`cli.py::cache_put`,
`pipeline.py::run`) and **1 get site** (`cli.py::cache_lookup`).

**2. Outcomes cannot reach the cache.** 200 outcomes at predicted 0.9 and true
accuracy 0.7 into a fresh `ConfidenceCalibrator` produce `total_predictions=400`,
`ECE=0.25`, `bias=+0.25`. Before and after, the sha256 of every file under the
praxis cache root is identical (2 files unchanged); the cached manifest still
says `success_rate: 0.994, certified: true`; the cache entry's JSON contains no
substring `calibrat`. The snapshot/measurement gap is **0.294** (cell B). No
function passes a calibrator into a cache and the calibrator has no attribute
whose name contains `cache` (cell A) — there is no invalidator to miss.

**3. "Certified" means three different things in three classes.** `core` has an
explicit `bool` field that round-trips and an 8-site `certified_only=` filter.
`praxis` has **no** `certified` field on `CertifiedPolicyPackage` (9 fields,
`certified_only` appears **0** times in the module) — a package is whatever its
`manifest` dict says, and the cache stores an uncertified package and returns it
on an unfiltered `get`. `unified` has a filter (10 sites) whose predicate is
**inferred**: `certified = bool(entry.sim_metrics.get("success_rate", 0) >= 0.99)`
when a `CertifiedPolicyPackage` is converted on `put` (cell C). The pipeline
never writes that key — its `sim_metrics` has exactly two top-level keys,
`lighting` and `validation`, with the success rate nested at
`validation.success_rate` (cell I) — so the unified cache classifies a
pipeline-certified artifact as **uncertified**, and a `certified_only=True`
lookup misses it. A flat `{"success_rate": 0.995}` is correctly certified: the
predicate works, the pipeline's shape does not match it.

**4. The unified cache has a shadow package class, and the type check is
`isinstance` against it.** `CertifiedPolicyPackage` is defined **twice**
(`isonome/praxis/calibration_cache.py:76`,
`isonome/core/unified_calibration_cache.py:171`) with the same name and
different behaviour. `UnifiedCalibrationCache.put()` tests
`isinstance(entry, CertifiedPolicyPackage)` against the *local* class, so a
praxis package (the type the pipeline actually writes) falls into the
`UnifiedCacheEntry` branch, is stored as-is, and then `get()` raises
`AttributeError: 'CertifiedPolicyPackage' object has no attribute 'is_expired'`
(cells C, I). It is not a graceful type rejection; it is a crash on the first
read, in a store that is never instantiated in production — which is why nobody
has seen it.

**5. Only the core and unified caches have a TTL; the one production cache has
none.** `praxis` `meta.json` carries `created_at, key, namespace,
topology_vector` — no `ttl`, no expiry check on read, no `stats` attribute at
all. `core` and `unified` default to `ttl=None` (never expire) and only expire
when an entry is given a TTL; core's `get()` deletes an expired entry and counts
a miss, but does **not** count an eviction (`evictions: 0` after the expired
read; `evict_expired()` then finds 0 to remove because the read already deleted
it) (cells D, H).

**6. The TTL clock is `time.monotonic` and it is written to disk.** `cached_at`
is `time.monotonic()` in both `CalibrationCacheEntry` and `UnifiedCacheEntry`,
and both `to_dict()` methods serialize it. On a same boot, a 60 s-TTL entry aged
to −120 s expires on read as expected. Rewritten to a `cached_at` 50 000 s in
the future (what a previous, longer-lived boot would have written) it loads,
reports **age −50 000 s**, and is treated as fresh; a reboot that rewinds
monotonic therefore *extends* every TTL by the previous uptime instead of
expiring it. `from_dict` restores the stamp verbatim; core's
`is_expired` is `(time.monotonic() − cached_at) > ttl`, so a future stamp never
expires (cell H).

**7. The write path is unconditional and overwrite-in-place.** `CalibrationPipeline.run()`
caches the package whenever it produced one — before checking `certified` —
so an uncertified artifact (threshold 2.0 → `certified=False`) is still written
and still returned by `get()` (cell I). The praxis entry directory is exactly
`meta.json` + `package.json`; a second `put()` on the same key rewrites both in
the same directory, so a certified `0.994` package is replaced by an uncertified
`0.62` one with **no version, no history, no event** (cell G). The only trace
that anything changed is `meta.created_at` moving forward; the certified
artifact's identity is gone. This is the model-registry rule (write-once,
new version on change, deprecation target at registration) inverted.

**8. The calibrator has two retention regimes at once, and neither is a cache.**
`_predictions` is a `deque(maxlen=200)` (sliding window; len 200 after 255
records) while `_bins` accumulate **all-time** (count 255 after 255 records).
`compute_ece()` reads the bins; `to_dict()` restores both. So after 5 failures
and 250 successes the 200-window holds only successes but ECE is still computed
over all 255 pairs (`0.030392`, same as the all-time mixture). There is no
decay, no TTL and no periodic reset on either — the calibrator forgets by
overwriting a 200-slot window, the caches forget never, and nothing states which
one the framework considers "the current calibration" (cell H).

---

## 2. What was measured

| Cell | Question | Key measurements |
|---|---|---|
| A surface | who imports / instantiates / calls the caches and calibrator | 3 cache classes, 1 production cache, unified instantiated 0× outside tests, 2 put sites, 1 get site, 0 calibrator→cache calls |
| B feed | 400 outcomes into the calibrator; does any cache byte move? | bytes unchanged `true`; 400 predictions; ECE 0.25; cached 0.994 vs measured 0.70 → gap **0.294**; no `calibrat` in entry |
| C certified | same package, three caches | praxis: no flag, stores uncertified; core: explicit flag + filter; unified: inferred from flat `sim_metrics["success_rate"]`, **false** for pipeline shape; praxis pkg → `AttributeError` |
| D ttl | who can expire, what expiry does | praxis: no ttl, survives any age, no stats; core/unified: `ttl=None` default, expiry on read; on-read expiry not counted as eviction |
| E restart | cache on disk, calibrator in memory | cache survives (1 key); calibrator 200→0 predictions, ECE 0.25→0.0; `from_dict` restores 200 + ECE 0.25 + the window |
| F readers | production readers, loop reachability | agent/pillar/equilibrium modules referencing a cache: `[]`; praxis lookup returns an uncertified package |
| G identity | digests + re-calibration overwrite | three key classes agree; entry dir = 2 files before and after; certified 0.994 replaced by uncertified 0.62 |
| H ttl clock | what clock is TTL measured on, is it persisted | monotonic `cached_at` persisted; same-boot expiry works; reboot age **−50 000 s**, fresh; calibrator bins all-time vs 200-window |
| I pipeline | real pipeline artifact → praxis and unified caches | certified + uncertified both cached; `sim_metrics` keys `[lighting, validation]`; unified says uncertified, `certified_only` misses it |

Reproduction (all read-only):

```bash
python examples/cache_coherence_probe.py --json
python examples/cache_coherence_probe.py --cell C
python -m pytest tests/test_cache_coherence_probe.py -q     # 43 passed
```

---

## 3. Deep analysis

### 3.1 Three caches, one digest, three answers to "is it certified?"

The three classes exist because of how the framework grew: `core.CalibrationCache`
came first as an in-memory morphology-aware store with a `certified` flag (an
architecture "gap #6" note in its docstring says so); `praxis.CalibrationCache`
is the on-disk one the calibration pipeline actually uses (namespaces, near-match
by topology-vector L2, `manifest` proved whatever the caller put in it);
`core.UnifiedCalibrationCache` is the "unified" attempt that was never wired to
anything. The digest agrees everywhere, so an operator reasoning from the
architecture document — one key, one answer — gets three.

The consequence is not only confusion, it is an **asymmetry of filtering**:

| | certified flag | filter on read | read of a pipeline artifact |
|---|---|---|---|
| `core.CalibrationCache` | explicit `bool`, round-trips | `certified_only=` (8 sites) | new entry type, not the pipeline's |
| `praxis.CalibrationCache` | **none** (only `manifest["certified"]`) | **none** (0 sites) | uncertified packages returned as hits |
| `core.UnifiedCalibrationCache` | inferred `sim_metrics["success_rate"] >= 0.99` | `certified_only=` (10 sites) | certified artifact **classified uncertified** |

Measured, a single `praxis.CacheKey` digest addresses the same bucket in all
three, and `certified` is `False` in the unified one for the exact artifact the
pipeline exports with `manifest.certified = true` (cells C, I). If any caller
ever moves to the unified cache because it has the "better" filter, it will
silently hide every package the pipeline ever certified — and nothing in the
test suite would notice, because the unified class is instantiated 0 times
outside tests.

There is a second, smaller jag inside the pipeline itself: `CompositionValidator`
certifies on `success_rate >= threshold` with no floor, so with a threshold of
`0.0` a 0% success run is certified (`0.0 >= 0.0`; cell I). With the shipped
default `0.99` that is harmless; it is worth pinning because a config the user
can write (`success_rate_threshold: 0.0` is how the test suite gets a fast
"certified" run) produces a certified package with `success_rate: 0.0`.

### 3.2 There is no link: outcomes cannot reach the cache

The probe's AST scan (cell A) answers "is there any code that mentions both a
cache and the calibrator in one call": **no**. `put` sites are the CLI and the
pipeline; `get` sites are the CLI. None of them has a calibrator in scope. The
calibrator's only caches-in-the-sense-of-memory are its own bins and window.

So "when the calibrator is fed outcomes in-process, what does the cache still
report" has a trivial mechanism and a non-trivial consequence:

- mechanism: nothing happens;
- consequence: the cached `success_rate` is a **point-in-time measurement
  presented as a current property**. `cache lookup` returns
  `{"exact_match": {... "success_rate": 0.994 ...}}` with no age, no
  `measured_at`, no evidence count, no calibrator identifier. A reader cannot
  distinguish a snapshot from an hour ago from one from a different robot's boot.

This is the same shape as the credit-assignment defect (DEP-041): an old fact
replayed as if it were a new event. There, `last_report` was re-read every tick;
here, a stored certification is re-read on every lookup. The difference is that
nothing in the loop is the replayer — the CLI is.

### 3.3 What the cache reports, and for how long

For the production cache: **forever, or until the same key is overwritten.**

- no TTL field (`meta.json` = `created_at, key, namespace, topology_vector`),
- `get()` does not look at `created_at`,
- no `stats` attribute → no hit/miss/eviction observability at all,
- no namespace-level expiry or GC (`clear(namespace)` is the only removal).

The only thing that removes an entry is another `put()` for the same key or an
explicit `clear()`. Cell B aged the cache across 400 outcomes with the mtime
unchanged; a practical consequence is that an operator who re-runs calibration
with a broken validator can overwrite a good entry (see §3.6) or leave a bad one
in place indefinitely. The in-memory core cache at least tracks hits/misses, and
the unified cache tracks them plus TTL, but neither is the store the pipeline
writes.

### 3.4 Two retention regimes inside one calibrator

`ConfidenceCalibrator` keeps:

- `_predictions: deque(maxlen=200)` — **sliding window**, used by `to_dict()`
  (serialized as `predictions`),
- `_bins[i].count/correct` — **unbounded counters**, never decremented,
  read by `compute_ece()`, `compute_mce()`, `compute_bias()`, `is_overconfident`.

So `compute_ece()` is an all-time number that grows more confident as N grows
while the window says something else about the recent past. In cell H, 5
failures at 0.9 followed by 250 successes at 0.9 gives ECE `0.030392` over all
255 pairs while the 200-window contains only successes. `adjust_weights()` uses
`compute_bias()` (all-time) to decide, so weight adaptation is dominated by
history the window has already forgotten. Neither regime has a time constant: a
calibrator that stops receiving outcomes keeps its last ECE forever, exactly
like the cache. The difference is it lives in memory and a restart wipes it
(cell E).

This is direction 5's finding (decay must be a function of time and evidence, not
a fixed increment) reappearing in the calibration pillar: the calibrator has a
*count* window and an all-time accumulator, and no time-based decay at all.
DEP-056 is the coherence half; the retention-law half belongs to the calibration
pillar and is noted in the cross-domain section (§4.2) rather than registered
again.

### 3.5 The TTL clock: `monotonic` is the wrong clock to persist

`CalibrationCacheEntry.cached_at = field(default_factory=time.monotonic)` and
`UnifiedCacheEntry.cached_at` likewise; `to_dict()` writes it; `is_expired`
compares against `time.monotonic()` again. Monotonic is the right clock for an
in-process TTL (immune to NTP steps) and the wrong clock to put in a file: it is
defined relative to boot, not the epoch.

Measured (cell H):

- same boot: `cached_at = now − 120`, `ttl = 60` → `get()` returns `None`;
- "reboot" (a `cached_at` from a longer-lived boot, `now + 50 000`): loaded,
  `age = −50 000.0 s`, treated as fresh;
- core `from_dict(entry.to_dict()).cached_at == entry.cached_at`;
- a core entry with `cached_at = now + 50 000, ttl = 60` is `is_expired == False`.

Two smaller points in the same area: `core.get()` on an expired entry deletes it
and increments `misses` but not `evictions`, so `stats.evictions` under-counts
what was evicted, and `evict_expired()` after such a read returns 0 because the
entry is already gone (cell D). And `UnifiedCalibrationCache.from_dict`-style
disk loads re-insert a loaded entry into `_insertion_order` without de-duping
past `max_size`, but that is minor and not pinned.

### 3.6 The write path: unconditional, overwrite-in-place, no version

`CalibrationPipeline.run()` step 7 (lines ~373–395): if `best_result` and
`best_report` exist, build the `CertifiedPolicyPackage` and `cache.put(...)` it
— the `if certified:` check at line ~322 only breaks the optimization loop; it
is not a guard on the cache write. Cell I drove the real pipeline twice:

- threshold `0.0` → `certified=True`, manifest `certified: true`,
  `sim_metrics` keys `["lighting", "validation"]`, `validation.success_rate`
  nested;
- threshold `2.0` → `certified=False`, manifest `certified: false`,
  **still cached**, and `cache.get()` returns it.

And `put()` on an existing key rewrites `meta.json` and `package.json` in the
same `<root>/<namespace>/<sha256>/` directory. Cell G puts a certified `0.994`
package, then an uncertified `0.62` package for the same key: the directory
still holds two files, `get()` returns `0.62` / uncertified, and the `0.994`
object is unreachable through any API. There is no `version`, no `previous`,
no `deprecated_at`, no event, and no CLI command to list revisions. `cache list`
lists one key.

The registry checklist in the literature (§4.3) is the opposite convention:
*every artifact is write-once; changes produce a new version*; a registry entry
has `last_review_date` and `deprecation_target` set at registration, and drift
monitoring writes back into the registry. This cache is a mutable single slot
with no registry semantics at all.

### 3.7 Consumers: no loop reader, a CLI reader with no filter

Cell F: `agent.py`, every `pillar.py`, and `equilibrium/*.py` — none references
`calibration_cache`. `cli.py::cache_lookup` is the only read path; it prints
`exact.to_dict()` and, with `--near-match`, `(distance, package)` pairs. It has
no `--certified-only` flag and the praxis cache has no such parameter, so a
"lookup" can return the uncertified package written in §3.6. `cli.py::calibrate`
prints `result.to_dict()` (which includes `certified`) and exits 1 when
uncertified — after writing the entry.

So the coherence question "which consumer trusts the cache rather than the
calibrator" has an answer that is partly a relief and partly a warning:
**no component of the agent loop trusts the cache** — the loop's calibration is
the calibrator (delegation gate, metacognition, credit ledger). The warning is
that the only consumer is the one a human runs, it has no filter, and the thing
it reads is never invalidated. The calibration numbers a developer sees on the
CLI (`success_rate: 0.994`) and the numbers the loop sees (`ECE: 0.25`) are
about the same robot and cannot both be current.

### 3.8 Restart: the cache survives, the calibrator resets, the TTL clock rewinds

Cell E: a fresh cache object over the same directory returns the entry
(`list_keys() == 1`); a fresh calibrator has `0` predictions and `ECE 0.0`
(was 0.25). `ConfidenceCalibrator.to_dict()` carries ten keys — `bins`,
`child_weight`, `drift_threshold`, `ece_history`, `evidence_weight`, `num_bins`,
`predictions`, `total_adjustments`, `total_predictions`, `window_size` — and
`from_dict` restores both the predictions and the ECE exactly. Whether the
snapshot is actually taken depends on the owner: `CognitionPillar.serialize()`
writes `result["calibrator"] = self.reasoning.calibrator.to_dict()` and
`restore()` rebuilds from it, but direction 9 (DEP-034) measured that the
delegation gate's calibrator is not round-tripped (`DelegationGate.from_dict(data)`
is called with no `calibrator=`; OVERCONFIDENT → UNCALIBRATED).

The asymmetry after a restart is therefore: durable = the certification snapshot
(and, if persisted, the calibrator snapshot); volatile = everything the loop
learned about its own accuracy since the last checkpoint. A cold calibrator
returns ECE 0.0, which every gate reads as "perfectly calibrated" until enough
predictions accumulate (direction 10, DEP-043: the recording gate is
`total_predictions > 0`, so a cold calibrator receives 0 predictions forever
while its defaults drift). Restart plus cache is the worst pair: the stale claim
survives and the evidence that it is stale dies.

---

## 4. Cross-Domain Impact

### 4.1 Cache coherence: coherence is a protocol, not a datatype

The hardware term is apt in a way that should be uncomfortable. A coherence
protocol is a set of *obligations between writer and reader* — invalidate or
update, or carry a version/epoch the reader can check. The classic web-cache
literature is explicit that TTL is a **weak** consistency model and that its
correctness depends on the origin attaching an age: Cohen, Halperin & Kaplan
(2005) derive the miss behaviour of TTL caches from the rule that a copy served
through a cache has its elapsed age deducted from the lifetime, so a cache is
always *at least as stale as its source*. Yin et al. (2002) measure that
server-driven invalidation beats client polling by 1.5–3× in hit rate for
dynamic content — i.e. the mechanism is an invalidation channel and its absence
is measured in freshness, not in uptime.

Framework translation: the only coherence mechanism present is a key hash; the
only freshness mechanism is "never expires" (praxis) or a TTL on a clock that
does not survive boot (unified). There is no age propagation (no entry counts the
age of its source), no invalidation (no consumer of `put` is notified), no
version (no epoch to compare). Modern freshness work (Mao et al., 2024) argues
that fixed TTLs cannot meet tighter freshness bounds at all and proposes an
adaptive policy — which presumes a signal to adapt to; this framework has none.

### 4.2 Calibration drift is measured by an anytime-valid test, not a snapshot

If the calibrator is the live store, the question "how do we know the cache is
stale" is the drift-monitoring question. Farran (2026) states the trap precisely:
a fixed-sample test applied repeatedly over an unbounded outcome stream will
eventually alarm even when the model is stable; the remedy is an anytime-valid
monitor (an e-process over probability integral transforms) with valid Type I
error control over an unbounded horizon, plus a changepoint estimate separating
"alarm time" from "when it changed". The clinical literature supplies the
failure mode this framework has by construction: a frozen model whose calibration
silently drifts under a changed population, detected only by an audit
(PMC13871689, 2026).

Framework translation: nothing here can detect drift, because the loop's
accuracy estimate (`ConfidenceCalibrator`) is all-time-bin ECE over an unbounded
stream and its "record" trigger is `total_predictions > 0`; there is no
hypothesis test, no alarm, no changepoint, and therefore nothing to push into
the cache. DEP-056's read-only `CoherenceReport` is the pre-condition for any
such monitor: you cannot gate a refresh on drift until the snapshot carries an
age and an evidence count for the monitor to compare against.

### 4.3 The model registry convention is the opposite of §3.6

The MLOps registry checklist (MLflow 2026) makes immutability the first rule:
*every artifact is write-once; changes produce a new version*; a registered
entry carries `model_id, version, owner, dataset_fingerprint, training_commit,
evaluation_metrics, last_review_date, deprecation_target`; monitoring hooks write
drift signals back into the registry; retirement has a formal path. Read against
the framework: the praxis cache has no version (overwrite), no owner, no
evaluation provenance beyond the manifest it was handed, no `last_review_date`,
no deprecation field, and no write-back path. `certified` is a boolean in an
untyped dict, not a state machine.

### 4.4 Where the framework's own "cached calibration" idea should stop

The calibration cache is not really a cache of calibration: it is an
**artifact store** keyed by morphology. Its job is "which exported policy
package goes with this robot + task + VLA", a provenance question. The
calibration *metric* is the calibrator's job. Treating the same store as a
source of current accuracy is a category error and is the source of most of
what this probe measures. The design section below separates the two explicitly:
the artifact store keeps a snapshot, the snapshot carries its own measurement
metadata, and only the calibrator is authoritative for "now".

---

## 5. Design sketch

### 5.1 What a reader needs in order to be honest

Five fields on any stored certification snapshot, all derivable from what the
pipeline already has:

```
snapshot = {
    "source": "calibration_pipeline",          # what produced it
    "measured_at": 1798844080.0,               # wall clock (epoch), not monotonic
    "evidence": {"episodes": 1000, "successes": 994, "success_rate": 0.994},
    "certifier": {"threshold": 0.99, "criterion": "success_rate >= threshold",
                  "code_version": "0.2.0"},
    "age_s": <computed on read from measured_at>,
    "provenance": {"topology_hash": ..., "task_type": ..., "vla_version": ...},
    "revision": 1,                             # write-once increments
}
```

- `measured_at` in epoch seconds, so it survives a reboot (fixes DEP-059).
- `age_s` computed at read from an injected clock; `ttl` is a policy over
  `measured_at`, not a field stamped by `time.monotonic`.
- `evidence` is what makes staleness *decidable*: `n=10` episodes and `n=1000`
  are not the same claim even with the same `success_rate`.
- `revision` is a monotonic integer per key: `put()` of a different payload
  never destroys the previous one; it writes `revision: 2` beside it (or
  refuses while `pinned`), which is DEP-058's minimal fix.

### 5.2 Rules (each checkable)

- **R1** Every `put` that replaces an existing entry either increments a
  revision or raises; the previous revision stays readable by revision.
- **R2** `certified` has exactly one definition in one place
  (`isonome/core/certification.py` or the validator), and both filters read it;
  a pipeline artifact fed to any cache gets the same answer.
- **R3** Any timestamp persisted to disk is wall-clock (`time.time()`), never
  `time.monotonic()`; TTL is evaluated against an injectable clock.
- **R4** `get()` on an expired entry counts an eviction, not only a miss.
- **R5** A read that returns a snapshot returns it together with `age_s` and
  `evidence`; a CLI lookup prints both, and `--max-age` filters on `age_s`.
- **R6** Uncertified packages are stored only when an explicit
  `allow_uncertified=True` is passed (pipeline config opt-in), and the read path
  in the CLI defaults to certified-only.
- **R7** One `CertifiedPolicyPackage` class. If the unified cache is kept, it
  imports the praxis one; the shadow class is deleted. Adding a package type
  must not be expressible as an `isinstance` against a local duplicate.
- **R8** The unified cache is either wired to the pipeline (and tested that
  way) or marked deprecated in its docstring with a date. Today it is neither
  production code nor documented as unshipped.

### 5.3 The one read-only object worth adding first

`CoherenceReport(cache_root, calibrator=None, now=...)` — a read-only view that
answers the direction's question as a dict you can print:

```
{"keys": 3,
 "snapshots": [{"key": "...", "certified": true, "success_rate": 0.994,
                "measured_at": 1798844080.0, "age_s": 1234.5,
                "evidence_episodes": 1000}],
 "policy": {"ttl_s": null, "certified_only": false},
 "calibrator": {"ece": 0.25, "bias": 0.25, "predictions": 400} or null,
 "disagreement": [{"key": "...", "snapshot": 0.994, "live": 0.70,
                   "gap": 0.294}]}
```

It adds an `age_s`/`measured_at` channel without changing the store, and gives
every later intervention (drift gate, refresh, deprecation) something to compare
against. It is the same strategy as DEP-019's `EnvelopeAudit` and DEP-048's
`ArbitrationRecord`: make the missing fact visible outside the control path
first, measure the decision-relevant rate, and only then touch the path.

### 5.4 What not to do (and why)

- **Do not add `cache.invalidate()` calls into the calibrator.** There is no
  shared object and no owner; an invalidator would be a cache call from a
  belief-update path, making the calibrator's latency depend on fsync and
  coupling two subsystems that are cleanly separate today.
- **Do not make the calibrator's window the cache's TTL.** 200 predictions is
  not a time; the framework has no rate guarantee to convert one into the other
  (direction 10: the tick is not a clock for the controllers either).
- **Do not replace the praxis cache with the unified cache in this pass.** That
  would import DEP-057's misclassification and DEP-059's TTL bug into the one
  wired store.
- **Do not add a drift detector yet.** It needs an age/evidence field to compare
  against (R5) and a decision about who owns refresh; neither exists.

---

## 6. Registered defects

| ID | One line | Evidence (cell) |
|---|---|---|
| DEP-056 | No link between calibration caches and the live calibrator; snapshot has no age/provenance and no invalidation; praxis cache unbounded-age | A, B, D, E, F |
| DEP-057 | "certified" has three incompatible definitions; unified inference reads `sim_metrics["success_rate"]` the pipeline never writes; shadow `CertifiedPolicyPackage` makes a praxis package raise `AttributeError: is_expired` on get | C, I |
| DEP-058 | Re-calibration overwrites a certified entry in place: no version, no history, no event; uncertified re-run replaces the certified slot | G, I |
| DEP-059 | TTL clock is `time.monotonic` and persisted: reboot rewinds it (age −50 000 s → never expires); core on-read expiry not counted as eviction | D, H |

Suggested first scope for each is in `dependency-tracker.md`; all four are
read-only or small-local, and none of them requires the unified cache to be
wired first.

---

## 7. Roadmap

- **P0 (read-only, no code change)**: ship `CoherenceReport` +
  `examples/coherence_probe.py` (or extend this probe's cell F); add a CLI
  `cache lookup --json` field `age_s` computed from `meta.created_at` (the
  praxis cache already stores wall-clock `created_at` — it just never reads it).
- **P1 (correctness, small)**: R1 revision + R4 eviction accounting; put
  `cached_at` of core/unified on wall clock and evaluate TTL against an injected
  clock; tests that a stored stamp from `t0 − 2·ttl` is expired after a fresh
  object load.
- **P2 (one definition)**: R2/R7 — single `certified` predicate, single
  package class; delete the shadow; make `UnifiedCalibrationCache.put` reject a
  wrong type with a clear error rather than storing and crashing on get.
- **P3 (policy)**: R5/R6 — CLI prints age + evidence; `--certified-only`
  default; `--max-age`; uncertified writes opt-in.
- **P4 (only after a monitor exists)**: drift-gated refresh — the anytime-valid
  monitor of Farran (2026) over the calibrator's stream emitting "the cached
  snapshot's evidence no longer describes this agent"; then a refresh/pin
  decision. No controller writes before P0–P3.

---

## 8. What this probe did not do / negative results

- **Did not measure the agent loop against a cache** — there is no read path to
  measure; that absence is cell F's finding.
- **Did not exercise `UnifiedCalibrationCache` with `max_size` eviction** — it
  is not production-reachable; noted but not pinned as a defect.
- **Did not test `find_near_matches`** distance semantics (topology-vector L2);
  the CLI synthesizes a 32-D vector from the hash for demos, which is a separate
  oddity (direction 6/CLI surface) and not in scope here.
- **Did not measure the calibration pipeline's wall time at realistic sizes** —
  two mock runs at ~1.4 s each were used only to obtain real artifacts.
- **Negative result worth stating**: the one cache that does carry a TTL
  (`UnifiedCalibrationCache`) expires correctly *within a boot* — the bug is
  not in `is_expired` but in the clock it reads, and the same holds for core.

---

## 9. Literature

1. Yin, J., Alvisi, L., Dahlin, M., Iyengar, A. (2002). *Engineering Web Cache
   Consistency*. ACM TOIT. https://www.cs.cornell.edu/lorenzo/papers/toit.pdf —
   server-driven invalidation vs client polling; measured 1.5–3× hit-rate gain
   for dynamic content; consistency is a protocol between writer and reader.
2. Cohen, E., Halperin, E., Kaplan, H. (2005). *Performance aspects of
   distributed caches using TTL-based consistency*. Theoretical Computer Science
   331(1):73–96. https://www.sciencedirect.com/science/article/pii/S0304397504006693
   — TTL is weak consistency; a cached copy must deduct its age from the
   lifetime handed to it (age propagation).
3. Mao, Z. et al. (2024). *Revisiting Cache Freshness for Emerging Real-Time
   Applications*. arXiv:2412.20221. https://arxiv.org/abs/2412.20221 — fixed
   TTLs cannot meet tight freshness; adaptive policy needs a freshness signal.
4. Farran, T. (2026). *When Your Model Stops Working: Anytime-Valid Calibration
   Monitoring*. arXiv:2603.13156. https://arxiv.org/abs/2603.13156 — repeated
   fixed-sample tests on an unbounded stream over-alarm; e-process monitor with
   Type I control and changepoint estimation.
5. *Silent calibration drift in a frozen mortality prediction model after lung
   cancer surgery: a decade-long audit and an operational monitoring framework*
   (2026). PMC13871689. https://pmc.ncbi.nlm.nih.gov/articles/PMC13871689/ —
   calibration drift under population change with no visible failure.
6. MLflow (2026). *AI Model Registry Management Checklist for MLOps Engineers*.
   https://mlflow.org/articles/ai-model-registry-management-checklist/ —
   write-once artifacts, versioning, `last_review_date`, `deprecation_target`,
   monitoring hooks writing back into the registry.
7. Lamport, L. (1979). *How to Make a Multiprocessor Computer That Correctly
   Executes Multiprocess Programs*. IEEE TC — sequential consistency; the
   baseline the word "coherence" implies and which no mechanism here provides.
8. Herlihy, M., Wing, J. (1990). *Linearizability: A Correctness Condition for
   Concurrent Objects*. TOPLAS — a single-object correctness condition against
   which "the cache returned 0.994 while the calibrator says 0.25" is simply a
   stale read with no version to check.

Total sources: 8 (plus the framework's own probe and prior directions 5, 9, 10).

---

## 10. Reproducibility

```bash
# from /root/isonome-framework
python examples/cache_coherence_probe.py --json            # all 9 cells, ~4.5 s
python examples/cache_coherence_probe.py --cell B          # one cell
python -m pytest tests/test_cache_coherence_probe.py -q    # 43 tests, ~4.5 s
```

The probe mutates only temporary directories it creates and one small in-process
dummy package; it never touches `~/.isonome/cache`. Cell I runs the real
`CalibrationPipeline` against the stdlib mock objective with a 2-link URDF, at
`max_generations=5, population_size=8, episodes=10` (≈1.4 s per run).

---

## 11. Assessment

- **Quality**: 4/5 — every finding is a number pinned by a test; the probe is
  read-only and deterministic; the weak point is that three of the four defects
  live in a class (`UnifiedCalibrationCache`) with zero production reachability,
  so their urgency is governance, not behaviour. The one that is on the shipped
  path is DEP-056/058 through the praxis cache.
- **Contribution**: ◆◆◇ — coherence as a *protocol obligation* rather than a
  datatype is not new in systems, but the agent-framework version of it (a
  certificate snapshot with no age coexisting with a live accuracy estimate,
  after a restart that deletes the evidence and keeps the claim) is a clean,
  citable pathology.
- **Publishability**: ★★☆ (workshop) — "Certification snapshots outlive the
  evidence that produced them: a coherence audit of an equilibrium agent's
  calibration store" fits an MLSys/agent-infrastructure workshop, with the
  probe as the artifact. A systems venue would require the drift-gated refresh
  result (P4), which this direction does not yet have.
