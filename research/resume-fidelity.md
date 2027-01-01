# Direction 9: Resume fidelity — what a checkpoint silently resets

**Status**: researched 2027-01-01
**Direction**: 9 of `research-directions.md` (resume fidelity: what survives `to_dict()` → `from_dict()`)
**Probe**: `examples/resume_probe.py` — 6 cells, ~0.4 s, read-only
**Tests**: `tests/test_resume_fidelity.py` — 28 tests
**Builds on**: direction 5 (`research/memory-consolidation-theory.md`, DEP-015 decay anchor),
direction 8 (`research/liveness-monitors-adaptive-components.md`, counters vs. the thing they count),
iteration-037 (DEP-010 metacognition window restored), iteration-049 (DEP-023 injected clock),
iteration-051 (DEP-025 event ordinal restored)
**Registers**: DEP-033, DEP-034, DEP-035, DEP-036, DEP-037

---

## Summary

The direction asks: *`IsonomeAgent.to_dict()` promises "the agent can be reconstructed
with identical state". After a JSON round-trip, what is actually still there — and
does what is missing change what the agent does on its next tick?*

**1. The counters survive; the state they count is gone.** A `CognitionPillar` with
**9 chunks / 87 tokens** (`utilization 0.169922`) serializes `chunks_active: 9` and
restores with **0 chunks, 0 tokens, utilization 0.0**. Five of the 26
`attention.stats` keys differ across the round-trip — `chunks_active`, `tokens_used`,
`utilization`, `entropy_estimate` and `enforcement.auto_gc_triggered` — and every
one of them is a *count* whose object was dropped. The payload names the number of
chunks it does not carry and never carries the token count at all
(`payload_has_tokens_used: False`). A payload that says "9 chunks" and cannot be
asked "which 9" is not a snapshot; it is a receipt.

**2. The model the scores are computed from is reset, so the same input scores
differently after a restart.** Surprisal is a unigram model over
`self._token_frequencies` with Laplace smoothing; `_compute_surprisal` returns a
constant **3.0** while `_total_tokens_seen == 0`. After a resume on a 30-chunk
context, the frequency table goes **42 keys / 1230 tokens seen → 0 / 0**, the
entropy estimate **3.782608 → 0.0**, and an *identical* probe string scores
**3.793484 → 3.0** (×0.7908). A cold model assigns the same 3.0 to every chunk,
so the surprisal term — one of four weights in `attention_score` — becomes a
constant until the new session has re-learned a vocabulary.

**3. The difference is behavioural on the very next tick, not just cosmetic.**
Two agents fed the same 40-token chunk per tick for 12 ticks from the same
checkpoint (capacity 512): the live agent's first tick after the checkpoint
diverges from the resumed one at **tick 9 — the first tick after the checkpoint** —
and by tick 20 the live agent has run **5 GC cycles and pruned 9 chunks
(utilization 0.164)** while the resumed agent has run **4 GC cycles and pruned 0
(utilization 0.721)**. It is not a delayed or attenuated resumption; it is a
different policy path (an empty window refills from zero, and nothing in the refill
is old enough to prune).

**4. A serializer that exists and is never called: the reasoning ledger is zeroed
although `RecursiveReasoningEngine.to_dict()` carries it.** After one
`reason()` call the pillar reports `sessions 1, total_nodes 94, total_branches 93,
total_evidence 93, avg_confidence 0.8515, avg_depth 5.0`. The payload key
`cognition.reasoning` contains **only** `tension_profile` — the pillar's
`serialize()` never calls the engine's own `to_dict()`, whose keys are
`['calibrator', 'stats', 'tension_profile']`. After restore **7 of 8 ledger
fields are 0** (test counts `lost_count: 7`, `avg_duration_ms` excluded as wall
clock), while `_tasks_reasoned` (the pillar's own counter) is still 1. A grep over
`isonome/` finds **zero** production callers of `RecursiveReasoningEngine.to_dict`
or `from_dict`; the only callers are three tests.

**5. `restore()` recovers the state and `start()` deletes it again.** `restore()`
rebuilds `AttentionEquilibriumSystem` and `RecursiveReasoningEngine` itself but
leaves the pillar's `_initialized` flag `False`, so the documented lifecycle
entry point re-runs `_on_initialize` and replaces both objects with fresh ones.
Measured: checkpoint `gc_cycles 2, attention ECE 0.42, calibrator predictions 25`
→ after restore **2 / 0.42 / 25** → after `restored.start()` **0 / 0.0 / 0**. The
lifecycle is not in the payload at all (`payload_has_lifecycle: False`), so a
restored agent reports `created` where the live one reported `idle`. This is the
second wipe, and it is the one a caller is most likely to trigger, because
`restore() → start() → tick()` is the natural sequence.

**6. The delegation gate comes back knowing its thresholds and not its
calibrator.** `ActionOrchestrator.to_dict()` writes `delegation_gate`;
`from_dict()` rebuilds it with `DelegationGate.from_dict(data)` and no
`calibrator=` argument, and the restored `PraxisPillar` has none to give. Measured:
a gate whose calibrator reports ECE 0.65 is `OVERCONFIDENT` before the round-trip
and `UNCALIBRATED` after; the thresholds survive untouched (`ece_threshold 0.15`,
risk cutoff 2.0). Attaching the calibrator by hand restores `OVERCONFIDENT`, so the
gap is purely the reference — a *referenced* field that neither side of the
serializer owns. The same round-trip loses `ticks_without_gc` (3 → 0) and 11 of
77 flat stat keys in total.

**What the framework does well matters for the comparison.** Mneme is the one
pillar that round-trips its *contents*: all three tiers, `last_decayed`,
`last_rehearsed`, `base_half_life`, the rehearsal scheduler, calibration state and
the consolidation log. Directions 5–7 fixed exactly that (DEP-015, DEP-023). The
defect reported here is not "isonome serializes badly"; it is that the attention
registry — the context window, the thing the budget is about — was never given
the same treatment, and the payload kept reporting its counters as if it had been.
The unit the framework persists is *the ledger*, not *the object*.

---

## 1. The claim and the question

### 1.1 What is claimed

| site | claim |
|---|---|
| `isonome/agent.py:453` (`to_dict`) | "The agent can be reconstructed with identical state." |
| `isonome/agent.py:510` (`from_dict` docstring) | "reconstructs the agent with all three pillars and equilibrium engine in their saved state" |
| `isonome/equilibrium/__init__.py:2104` (`EquilibriumEngine.to_dict`) | "The agent can be resumed with identical equilibrium state — no learning lost." |
| `isonome/mneme/pillar.py::serialize` | "Includes both the mneme system state and the pillar configuration … so that restore() can faithfully reconstruct the full pillar." |
| `isonome/cognition/pillar.py::serialize` | "Includes all data needed for a faithful round-trip restore()." |

Three of those are true. The cognition pillar's is the one to test.

### 1.2 The question, stated so it can fail

An equality test on the payload ("does `from_dict(to_dict(x))` equal x?") cannot
fail here: it compares a dict to itself. The claims above are about *the agent*,
so the only tests that can fail are

1. **content** — is the object a counter describes still there after the round-trip?
2. **model** — do the scores computed from that object come out the same?
3. **behaviour** — does a resumed agent, fed the same inputs, take the same path?
4. **lifecycle** — is the object a caller can legally call (`start()`, `tick()`)
   after restore the object that was restored?

(1) and (2) are cell A/B; (3) is cell C; (4) is cell E. Each is measured against a
live twin that saw the same inputs, so no absolute claim about "right behaviour"
is needed — only that *resuming is not a fork*.

### 1.3 Hard state, soft state, derived state

The distributed-systems vocabulary separates **hard state** (lost on a crash → the
interaction must be re-initialised) from **soft state** (lost → can be
reconstructed, a hint that improves performance) — and, in the Porcupine
taxonomy, from state that *can be recomputed* from existing hard state. Candea &
Fox's crash-only argument (`stop = crash`, `start = recover`) goes further and
asks for the design to be *tested by crashing it*: a system that cannot be
restarted into a valid state is not crash-safe no matter how gracefully it shuts
down.

Read against this vocabulary, the framework's payload is a mix, and the mixing is
the bug:

| state | class | what the payload does |
|---|---|---|
| tension positions, defaults, calibration bins, metacognition trials, mneme entries | hard | round-trips (fixed in iter-040/049/051) |
| attention chunk registry (content, scores, tokens) | hard *by the budget's own definition* — the utilization bound is a statement about this object | **dropped**, counter kept |
| `_token_frequencies`, `_total_tokens_seen` | hard for the score, soft for the policy | **dropped**, no flag |
| attention `_gc_cycles`, `_total_pruned`, `calibration` | derived counters | restored — and then **wiped by `start()`** |
| reasoning `_stats` ledger | hard (it is the only record of work done) | **dropped** although a serializer exists |
| delegation gate's calibrator | *referenced* — a pointer, not a value | **dropped**, nothing re-attaches it |
| lifecycle enum | bookkeeping | **dropped** |

The field's rule of thumb (Azure's event-sourcing guidance; Fowler) is that a
snapshot is an *optimisation* over a log, and the log stays the source of truth
"and can regenerate snapshots from it at any time". Porcupine's rule is the
complement: state that cannot be regenerated *must* be persisted. By either rule,
a snapshot that keeps the counters and drops the object is in the one quadrant
nobody wants — it is neither a faithful snapshot nor an honest cache miss.

---

## 2. What the adjacent fields do with this exact problem

### 2.1 Durable execution: record the nondeterminism, replay the code

Temporal's Event History design is the cleanest statement of the problem this
direction is about. A worker crash does not restore memory; the worker re-executes
the workflow code against the recorded event history, and the design's entire
difficulty is that *"given the same inputs and recorded results, the workflow must
follow the same control flow and invoke the same steps in the same order"*.
Temporal's own documentation names the failure mode with a worked example: a
workflow that draws a random number gets 84 on the first run and 14 on replay,
issues a different command than the history expects, and "the Workflow Execution
cannot be replayed" — non-determinism is the thing that makes recovery impossible.

DBOS states the corollary plainly: reading the clock, drawing a random number, or
querying mutable data "should run inside checkpointed steps … so their results can
be reused consistently during recovery". The checkpoint is not the program state;
it is the *list of outcomes of the non-deterministic operations*.

Isonome's opposite choice explains the shape of the defect: it snapshots state
instead of replaying events. That is a legitimate design — but it makes the
snapshot responsible for **every** piece of state that the next tick reads, not
just the ones that fit in the schema. The `TensionEventLog` exists (and DEP-025
gave events identity), but `enable_event_log` is `False` by default and the log
is not a rebuildable source of truth: feedback events are the *inputs*, not the
state transitions, so replay is not currently possible even with the log on.

### 2.2 Checkpoint/restore in the OS: the dump is all-or-nothing

CRIU's "What cannot be checkpointed" page is a catalogue of state that lives
*outside* the address space: open device files, held locks, X-server state,
connections. CRIU's response is to **refuse the dump** rather than emit an image
that silently omits it — the page's rule is "is something was dumped, it should
be restored", and "note that there is no 'What cannot be restored' article, and
never will be". The engineering lesson is not that everything must be
serializable; it is that *the parts that are not must be excluded loudly at dump
time*, because a checkpoint that succeeds while missing state produces a
restored process that is wrong in a way nothing downstream can detect.

The closest analogue in the framework: `_token_frequencies` is a mutable dict on
a live object with no "excluded" annotation anywhere; there is no place in the
payload where "this is a cache; a fresh model is expected" could be written, and
so the fresh model looks like the old one to every consumer.

### 2.3 RL checkpointing: name what you leave out

Stable Baselines3 is the same problem in a neighbouring community, and its
documentation names the gap explicitly rather than hiding it: *"the replay buffer
is not saved when calling `model.save()`, in order to save space on the disk"*,
with `save_replay_buffer()` / `load_replay_buffer()` provided separately, a
`truncate_last_traj` flag because the buffer's last trajectory is ambiguous at a
boundary, and a recommendation to load the buffer for off-policy algorithms
because learning is unstable without it. The practice is: **a checkpoint has a
declared, documented boundary**; what falls outside is a named method the caller
can choose to call, not an implicit omission.

In isonome the equivalent of the replay buffer is the attention registry
(and, in the RL vocabulary, the frequency table is the normaliser). Nothing names
it. The `serialize()` docstring says "all data needed for a faithful round-trip".

### 2.4 LLM-agent frameworks: checkpoint per super-step, restore per thread

LangGraph's checkpointer stores the graph's channel values at each super-step,
keyed by `thread_id`; pending writes from successful nodes in a failed super-step
are kept so a resume does not re-run them; `getState()` returns a `StateSnapshot`
the caller can inspect before resuming. The documentation also carries the
crash-only reminder: with `InMemorySaver`, "when the process restarts, all
checkpoints are lost" — a checkpointer that only lives in memory is a test
fixture, not a durability story.

Two things carry over. First, the snapshot is per *step*, not per *process*: the
unit of resumption is a consistent cut, not an arbitrary instant. Second, the
snapshot is **inspectable** — a caller can ask what the agent's state is and get
an object that describes the same state the resume will use. In isonome,
`IsonomeAgent.stats` is that inspection surface, and after a resume it reports
`chunks_active: 0` while `cognition.attention.chunks_active` was `9` in the
payload: the inspectable view and the resumed view agree, but neither agrees with
the checkpoint.

### 2.5 Schema evolution: a default is indistinguishable from a measurement

The serialization literature is blunt about what a missing field costs. Avro and
Protobuf make a missing optional field read as its default, and Confluent's
compatibility documentation says the quiet part: consumers "can read wrong values
with no error" when a field is absent but the reader has a default. Hazelcast's
guidance is that "readers must be tolerant of missing fields and have
deterministic fallbacks" — which is only safe if the fallback *is* the right
semantics for an absent value, not merely the same type.

Isonome's `restore()` is exactly a reader tolerant of missing fields: every
`data.get(key, default)` in the cognition `restore()` falls back to the
constructor default. That makes the payload forward-compatible (good) and makes
every omission indistinguishable from a legitimate zero (bad): `chunks_active: 0`
is what a fresh pillar has *and* what a restored pillar that lost its context has,
and nothing in the schema — not a flag, not a count of dropped fields — separates
the two. `_schema_version` is bumped by the format, not by the omission.

---

## 3. Measured audit

### 3.0 Method

`examples/resume_probe.py` builds a real `IsonomeAgent`, drives it through the
public API, round-trips it through `json.dumps(json.loads(...))` (so the payload
must be JSON-safe, the way a checkpoint file is), rebuilds with
`IsonomeAgent.from_dict`, and compares specific quantities. It never mutates a
live agent's private state except through the framework's own methods; the only
private reads are for measurement. The probe is deterministic: two consecutive
runs produce identical JSON (`avg_duration_ms`, a wall-clock field, is excluded
from the comparison and reported separately).

```
python examples/resume_probe.py --json | python -c "import json,sys; d=json.load(sys.stdin); print(d['C_trajectory']['first_divergent_tick'])"
```

### 3.1 Cell A — the context window is not in the payload

Setup: `CognitionPillar(token_capacity=512)`, 9 chunks of 40 tokens, one
`agent.tick()`, then a JSON round-trip.

| quantity | before | payload | after restore |
|---|---|---|---|
| chunks | 9 | `chunks_active: 9` | **0** |
| tokens used | 87 | *(field absent)* | **0** |
| utilization | 0.169922 | *(derived)* | **0.0** |
| entropy estimate | 3.740006 | *(derived)* | **0.0** |
| `enforcement.auto_gc_triggered` | 1 | *(derived)* | **0** |

The payload's entire attention block, verbatim from the probe:

```json
{"token_capacity": 512, "compress_ratio": 0.2, "chunks_active": 9,
 "gc_cycles": 2, "total_pruned": 0, "total_compressed": 14, "total_kept": 0,
 "calibration": {"ece": 0.0, "bias": 0.0, "overconfident": false,
                 "underconfident": false, "predictions": 0, "active": false}}
```

8 keys; none of them is content or tokens. `chunks_active` is a *number written by
the pillar that owns the chunks*, not a computed property of a restored object:
after restore the same field reads 0. 5 of the 26 flattened `attention.stats` keys
differ; the other 21 are counters that were restored from the payload and now
describe a window that is empty.

Also pinned by test: the chunk contents are not in the payload string at all
(`test_chunk_contents_are_not_recoverable`) — a distinctive sentence added via
`add_context` appears nowhere in `json.dumps(payload)`.

### 3.2 Cell B — the surprisal model is reset

Setup: `CognitionPillar(token_capacity=128_000)`, 30 chunks (the shape of a
working context), then score the same probe string before and after.

| quantity | before | after |
|---|---|---|
| `_token_frequencies` keys | 42 | **0** |
| `_total_tokens_seen` | 1230 | **0** |
| entropy estimate | 3.782608 | **0.0** |
| `_compute_surprisal(probe)` | 3.793484 | **3.0** |
| ratio | — | **0.7908** |

The mechanism is three lines: `_compute_surprisal` returns the constant `3.0` at
`if self._total_tokens_seen == 0` (`isonome/cognition/attention.py:1652`), and
`_token_frequencies` / `_total_tokens_seen` are initialised to `{}` / `0` at
:806–807 and are not in any payload. With the Laplace-smoothed unigram restored,
the same tokens get probability `(freq+1)/(N+vocab+1)`; with it cold, every
chunk gets the same 3.0, so the surprisal term in `attention_score` stops
discriminating between an expected token and a novel one — the term is
*worse than missing*: it is constant, and a constant is a weight of 0 with a
constant offset.

Pinned: a cold model returns exactly 3.0 for any string, and any string once one
chunk has been added does not (`test_a_cold_model_scores_everything_at_the_constant`).

### 3.3 Cell C — the trajectory diverges on the first tick after the checkpoint

Setup: capacity 512, 9 warm chunks, one tick, checkpoint, then both agents fed one
40-token chunk and one `tick()` for 12 ticks (`i = 9 … 20`).

| | checkpoint | live at i=20 | resumed at i=20 |
|---|---|---|---|
| chunks | 9 | 12 | 12 |
| tokens used | 87 | — | — |
| GC cycles | 2 | **5** | **4** |
| pruned | 0 | **9** | **0** |
| compressed | 14 | 51 | 28 |
| utilization | 0.170 | **0.164** | **0.721** |

`first_divergent_tick` is **9** — the first tick after the checkpoint. The two
trajectories never re-converge in the window: the live agent reaches its 80%
enforcement threshold at tick 12 with 12 chunks present and prunes on the next
GC; the resumed agent is at 72% at tick 20 with the same 12 chunks and has
pruned nothing, because its 12 chunks were all created after the checkpoint and
carry maximal recency. The difference is not noise: it is one agent with a full
context and one with an empty one, and both report `chunks: 12` at the end.

This is the cell that turns the direction from bookkeeping into behaviour. The
budget bound itself is not violated — `tokens_used <= token_capacity` holds at
every tick in both runs, because the registry is empty after restore. What is
violated is the *contract* a caller reads off `agent.stats`: same tick_count, same
task queue, same tension, different GC counts.

### 3.4 Cell D — the reasoning ledger, and the serializer nobody calls

Setup: `cog.reason("decide whether to delegate the action")` once, then the
round-trip.

| ledger field | before | after |
|---|---|---|
| sessions | 1 | 0 |
| total_nodes | 94 | 0 |
| total_actions | 1 | 0 |
| total_branches | 93 | 0 |
| branches_pruned | 0 | 0 |
| total_evidence | 93 | 0 |
| avg_confidence | 0.8515 | 0.0 |
| avg_depth | 5.0 | 0.0 |
| avg_duration_ms | 1.5 (wall clock) | 0.0 |

`lost_count: 7` (the eighth, `avg_duration_ms`, is wall clock and is excluded).
Payload keys for `cognition.reasoning` = `['tension_profile']`. The engine's own
`to_dict()` returns `['calibrator', 'stats', 'tension_profile']` — it knows about
the ledger. `RecursiveReasoningEngine.from_dict` would restore it: a test that
round-trips the engine directly gets `sessions 1`, `total_nodes_created > 0` and
the same `avg_plan_confidence` back (`test_round_trip_of_the_engine_itself_preserves_the_ledger`).

So the loss is not "the ledger is unserializable"; it is that **the pillar's
`serialize()` writes a two-key summary instead of calling existin code**. The
`cognition.serialize()` block stores `{"tension_profile": ...}` plus a top-level
`calibrator` (a third path that duplicates what the engine dict already contains),
and the census over `isonome/` finds no production caller of the engine's
`to_dict`/`from_dict` — `tests/test_cross_pillar_integration.py` has three. This is
the same shape as the `content_hash()` finding in direction 8 (0 call sites): an
API that exists, passes its own tests, and is not on the path.

### 3.5 Cell E — lifecycle regresses, and `start()` deletes the restore

Setup: calibrator with 25 predictions, attention calibration ECE 0.42, 5 chunks,
one `collect_garbage()`, checkpoint, restore, then `restored.start()`.

| | checkpoint | after restore | after `start()` on the restored agent |
|---|---|---|---|
| lifecycle | idle | **created** | idle |
| `attention._gc_cycles` | 2 | 2 | **0** |
| `attention._calibration_ece` | 0.42 | 0.42 | **0.0** |
| `calibrator.total_predictions` | 25 | 25 | **0** |
| pillar `initialized` | True | **False** | True |

Three separate facts in one table. (a) `payload_has_lifecycle: False`: the
lifecycle enum is bookkeeping that does not round-trip; a restored agent that was
`idle` reports `created`. (b) `restore()` reconstructs the attention system and the
reasoning engine directly from the data and never marks the pillar initialized, so
`initialized` is `False` after a successful restore. (c) `BasePillar.initialize`
guards on `if self._initialized: return`, so calling `start()` on the restored
agent is not a no-op: `_on_initialize` runs, builds a *new*
`AttentionEquilibriumSystem` and a *new* `RecursiveReasoningEngine` (with a
default calibrator), and the restored `gc_cycles`, attention calibration state and
calibrator — all recovered correctly by (b) — are gone. The sequence
`from_dict(...) → start()` therefore loses strictly more than `from_dict(...)`
alone, which is the opposite of what a lifecycle method is for.

The second wipe is invisible in `agent.stats` (the pillar counters like
`_context_added` are restored scalars and stay at 20), so the only trace is in the
sub-objects. Pinned twice: once through the probe cell
(`test_start_on_restored_agent_wipes_attention_and_calibrator`) and once as a
minimal reproduction without the probe.

### 3.6 Cell F — inventory, and the delegation gate's absent calibrator

Setup: a three-pillar agent (cognition 2048 tokens, 9 chunks, one `reason()`, one
`mneme.store()`, three ticks), then a full round-trip and a flat diff over
`agent.stats` and `cognition.stats`.

**77 flat keys; 11 differ**, in three groups:

| group | keys |
|---|---|
| lifecycle | `agent.lifecycle` (idle → created) |
| attention | `chunks_active` (9→0), `tokens_used` (843→0), `utilization` (0.4116→0.0), `entropy_estimate` (3.74→0.0) |
| cognition clock | `ticks_without_gc` (3→0) |
| reasoning | `sessions` (1→0), `total_nodes` (1→0), `total_actions` (1→0), `total_evidence` (5→0), `avg_confidence` (0.85→0.0) |

Note what is *not* in the diff: tension axes, oscillation history, health,
cooldown, adaptive damping, velocity, policy filter, convergence detector, task
type homeostasis, metacognition trials, mneme tiers, rehearsals, the event log
ordinal and attribution. The engine-side work of directions 5–8 has made the
*controller* state round-trip properly. This direction's target is the *content*
state — the thing the controllers regulate.

**Delegation gate.** A separate check, because the gate is the one serialized
component whose state is a *reference*:

| | live | after round-trip |
|---|---|---|
| gate present in orchestrator payload | yes | yes |
| `compute_mode()` | OVERCONFIDENT | **UNCALIBRATED** |
| calibrator attached | yes (ECE 0.65) | **no** |
| `ece_threshold` | 0.15 | 0.15 |
| `overconfident_risk_threshold` | 2.0 | 2.0 |

`ActionOrchestrator.to_dict()` writes `delegation_gate` (:840–841);
`from_dict()` rebuilds it as `DelegationGate.from_dict(del_data)` (:921–923) with
no `calibrator=` argument, and `DelegationGate.from_dict` takes one keyword
argument (`calibrator=None`, :978–980) precisely because a calibrator cannot be
serialized. `iteration-006` already recorded "from `from_dict()`, the restored
orchestrator has `_confidence_calibrator = None`" as a known limitation — six
months later the gate still has nothing to rebuild the reference from, and the
restored `PraxisPillar` is constructed as `PraxisPillar(name="executor")` with no
calibrator to pass. Attaching the same calibrator by hand brings the mode back
(`test_gate_from_dict_accepts_a_calibrator_but_nobody_passes_one`).

The thresholds and records survive, so this is the cheapest of the five defects to
fix and the most confusing to a caller: a gate that has recorded 60 outcomes and
learned its cutoff comes back `UNCALIBRATED`, which is also the state of a gate
that has never seen a prediction.

---

## 4. The resume contract to build

### 4.1 Three classes, one per failure mode

| class | rule | examples measured here |
|---|---|---|
| **durable** | must round-trip in full, or the restore must fail loudly | attention registry (content), reasoning ledger, lifecycle |
| **derived** | may be dropped, but every counter must be recomputed or explicitly zeroed *with a reported count* | `_token_frequencies`, `entropy_estimate`, `utilization`, `ticks_without_gc` |
| **referenced** | must be re-bound on the other side, or the component must report itself unbound | delegation gate's calibrator, attention ECE calibration state after `start()` |

The current payload mixes all three under one field name and one docstring. The
smallest useful artifact is a **read-only manifest** that says, per component,
which class its fields are, what was written, and what was dropped — a
`ResumeReport`:

```python
# isonome/agent.py (proposal; read-only, additive, no behaviour change)
@dataclass(frozen=True)
class ResumeReport:
    """What a to_dict/from_dict round-trip kept, dropped, and still misses."""
    written: dict[str, list[str]]     # component -> field names in the payload
    dropped: dict[str, list[str]]     # component -> fields known but not written
    unbound: list[str]                # references that must be re-attached
    context_lost: int                 # chunks that existed at serialize time
    lifecycle_before: str | None      # None if the payload never carried one
```

`IsonomeAgent.to_dict()` would write `resume_report` alongside the payload, and
`from_dict()` would return it (on the agent, not in the state) so a caller can
`assert report.context_lost == 0` or log it. This is the CRIU move — make the
exclusion loud at dump time — and the SB3 move — name the buffer you did not
save — at the price of a read-only dict.

### 4.2 Minimal fixes, in the order the measurements justify them

**F1 (cheapest, highest confusion): make `restore()` leave the pillar usable
without a second `initialize()`.** DEP-035. Either set `_initialized = True` at
the end of `restore()` (and have `start()` treat an initialized pillar as a
no-op, which `BasePillar.initialize` already does), or make `start()` idempotent
for restored pillars. The test is the one in §3.5: after `restored.start()`,
`gc_cycles` must still be 2 and the calibrator must still have 25 predictions.
Do **not** fix this by removing the `_initialized` guard (it protects double
initialisation) or by hiding the state on the agent.

**F2 (one call): wire the reasoning ledger.** DEP-034. In
`CognitionPillar.serialize()`, add the engine's `to_dict()` under a key that
cannot collide (`"reasoning_state"`), and in `restore()` rebuild via
`RecursiveReasoningEngine.from_dict` after rebinding the attention system and the
callables. This is additive and forward-compatible: an old payload without the key
restores as today (ledger 0). Keep `tension_profile` where it is — it is a live
view, not history.

**F3 (the one that needs a decision): the attention registry.** DEP-033. Two
defensible designs, and the direction does not have to pick:
- *(durable)* serialize chunks — content hash, tokens, mutual_info, task_relevance,
  importance tags, recency anchor, timestamps and the frequency table. Has a real
  cost: a 128k-token window is ~1 MB of JSON per checkpoint, and DEP-023 showed
  every timestamp has to honour the injected clock or a restore re-creates the
  wall-clock bug.
- *(declared-ephemeral)* leave the content out but stop pretending: write
  `tokens_used` and `chunks_active` as *before* values, write a `context_lost`
  count, and on restore zero the derived counters rather than restoring them, so
  `gc_cycles: 14` does not sit next to `chunks: 0` with no explanation. This is the
  crash-only option: a restored agent is honestly a new session with a restored
  ledger.

Either way the invariant to encode is: *if the payload carries a count, the restore
must be able to answer what the count counts* — or the payload must say that it
cannot.

**F4 (one keyword argument): re-attach the gate's calibrator.** DEP-036. The
cognition pillar owns the calibrator; `IsonomeAgent.from_dict` already re-wires
`_cognition._mneme_pillar`; it can equally call
`praxis.orchestrator._delegation_gate.set_calibrator(cognition.reasoning.calibrator)`
when both exist. The gate's `from_dict` signature already anticipates it.

**F5 (metadata): carry the lifecycle.** DEP-037. Two lines in `to_dict`/`from_dict`
(`"lifecycle": self.state.lifecycle.value`), with an explicit mapping for
`TERMINATED` → `IDLE` on restore (a terminated agent that is deserialised is
being resumed, not terminated). Alternatively, decide that a restored agent is
always `created` and remove the discrepancy from `stats` by reporting a
`restored: true` flag instead. What must not stand is `idle` before and
`created` after with no signal.

### 4.3 What not to do

- **Do not zero the counters instead of restoring them.** `gc_cycles: 0` next to
  `total_pruned: 0` would make the loss invisible; the current mismatch is the
  evidence.
- **Do not silence it with a `schema_version` bump.** The schema version is a
  format number; the reader is already tolerant of every missing key, so a new
  version changes nothing about `data.get("chunks", [])`.
- **Do not restore the attention registry by re-adding fake chunks.** A chunk
  scored with a cold frequency model has a different score than one scored warm;
  the restore would be worse than the empty window because it would look full.
- **Do not make `from_dict` call `start()`.** It would quietly destroy the
  restored attention state (F1) for every caller, including the ones that never
  call `start()` deliberately.
- **Do not put the manifest inside the model payload as a field the reader
  ignores.** It has to reach the caller or it is another counter nobody reads.

---

## 5. Falsifiable questions (exit questions)

**Q1 (F1).** After `restore()`, is a pillar `initialized`, and does `start()`
leave the restored `gc_cycles`, `attention._calibration_ece` and
`calibrator.total_predictions` unchanged? Predicted: setting `_initialized = True`
in `restore()` makes `start()` a no-op and all three survive. If instead `start()`
is required for some other setup (e.g. `MetacognitiveProbe`), the fix is to split
the "construct" phase from the "mark ready" phase — and the question is then
whether anything besides `_on_initialize` reads `initialized`.

**Q2 (F2).** Does adding `reasoning_state` to `cognition.serialize()` make
`cognition.reasoning.sessions`, `total_nodes` and `avg_confidence` survive a
round-trip, with old payloads (no key) restoring to 0 as today? Predicted: yes,
with one caveat — `RecursiveReasoningEngine.from_dict` rebuilds a fresh engine
whose `_decomposer_fn` / `_evidence_fn` / `_attention_system` are gone; the
pillar must re-attach them or a restored pillar reasons with default hooks.

**Q3 (F3).** For the declared-ephemeral design: after a resume, is the
(resumed-live) divergence in cell C *caused* by the empty window and not by the
cold frequency table? Predicted: the window is sufficient — feeding both agents
the same 12 chunks and checking `total_pruned` separates them, and the probe
already shows the resumed agent prunes 0 at 72% utilization. The cold table
matters to *which* chunk is pruned, not to *whether* one is.

**Q4 (F4).** With the calibrator re-attached on restore, does a gate that was
`OVERCONFIDENT` come back `OVERCONFIDENT` and make the same DELEGATE decision on a
risk-3 action as before the checkpoint? Predicted: yes — the records, thresholds
and `_outcomes` window all round-trip; only the reference is missing.

**Q5 (cross-direction).** Directions 6 and 8 both argued that a statistic computed
inside a controller cannot be trusted to describe the controller's own state.
Is a `ResumeReport` computed by `to_dict()` the same kind of circular statistic?
Not quite: the report is a *diff against a manifest* (declared fields vs written
keys), not a self-assessment — the manifest is static code, so a field added to
the class but not to the manifest shows up as an unaccounted attribute, which is
the check this direction recommends adding (a `dir()`-based coverage count, in the
style of direction 8's inventory cell).

---

## 6. Cross-Domain Impact

**Dashboard (role B).** The dashboard reads the agent's `stats` and the engine's
descriptor; after a resume those now disagree with the checkpoint (`chunks_active:
0` vs `9` in the payload). Any dashboard panel that shows a restored agent's
context panel will show an empty window with a non-empty `gc_cycles` history — which
is at least honest — but the delegation panel will read `ece_threshold 0.15`
beside a mode of `UNCALIBRATED` and cannot explain it. If the `ResumeReport` of
§4.1 exists, the panel's job is to print `context_lost` next to `chunks_active`,
the way the fleet-cut panel prints `skew`.

**Fleet (direction 4, DEP-026).** `FleetTensionView` cuts over descriptors whose
tick counts are now trustworthy (DEP-026). It has no way to see that one member's
attention window is empty after a restart: the descriptor's tension position is
identical either way. A resumed member is a member with a different history and the
same description — the same "the cut cannot tell" argument DEP-026 made about
logical time, applied to a dimension the cut does not carry at all.

**Safety (direction 6).** The safety filter and the damping latch round-trip
correctly (verified in direction 6: the latch persists; direction 8's DEP-029
asked for an authority ledger that survives a restore). This direction's finding
is the complement: the *envelope* survives while the *content* it was protecting
is gone. A restored agent re-enters the band with a clean utilization, so the
first thing it does after a restore is accept context at full headroom — the one
moment where an adaptive GC's learned thresholds (which did survive, as
`gc_cycles: 2`) have nothing to reason about.

**Mneme (directions 5 and 7).** The contrast is the lesson. Mneme is the only
pillar whose `serialize()` is a `to_dict()` delegation (`return self.mneme.to_dict()`)
and whose round-trip is tested for *contents* (`test_store_and_restore_entry`,
`test_multiple_tiers_survive`). Cognition's `serialize()` is a hand-written
two-key summary plus a duplicate calibrator block — and its round-trip tests
assert only the counters (`test_cognition_pillar_attention_counters_serialize_restore`
checks `_gc_cycles` and `_total_pruned`, never `chunk_count`). The direction's
practical recommendation is therefore a **test-shape rule**, in the same family as
the one direction 8 derived for authority: *a round-trip test that only compares
counters cannot fail when the object behind them is dropped.* The mneme tests
are the template.

**VLA / bridge (`isonome/vla`).** A robot policy checkpoint that resumes with the
attention histogram empty and the calibration ECE at 0 does not re-learn the
object — it re-learns the scoring function, and will behave differently on the
same observation until the window refills. Whether that is acceptable is a
policy question; the measurement here says the current design does not even tell
you it happened.

**TOPIC_RESEARCH (durable execution / workflow engines).** Direction 9's
literature overlaps heavily with durable-execution (Temporal, DBOS), which the
TOPIC_RESEARCH portfolio already covers in part under distributed systems
(topic 4.1). A natural follow-up there: *"checkpoint granularity vs. replay cost:
per-super-step snapshots (LangGraph) vs. step-journal replay (Temporal) for
stateful agent loops"* — the present direction provides the failure case a
comparison would need.

---

## 7. Literature

**Crash-only and restartability**
1. Candea, G. & Fox, A. (2003). *Crash-Only Software.* HotOS IX, USENIX.
   https://www.usenix.org/legacy/events/hotos03/tech/full_papers/candea/candea_html/index.html
   — stop = crash, start = recover; recovery is the only start path.
2. Candea, G. (2005). *Crash-Only Software and Microreboot.* PhD dissertation,
   EPFL. https://dslab.epfl.ch/pubs/phd-candea.pdf — "stateless components that
   keep all important state in application-independent state stores".

**Hard state / soft state**
3. Porcupine (Saito, Bershad, Levy, 1996), as quoted in *Manageability,
   Availability and Performance in Porcupine*: hard state cannot be lost; soft
   state can be reconstructed from hard state. ETH Zürich seminar PDF.
4. *CIS 307, Introduction to Distributed Systems* (Temple Univ.):
   hard-state vs soft-state, "if lost, the state can be recomputed".
5. Microsoft Research (2008). *PRS: A Reusable Abstraction for Scaling Out Middle
   Tiers* — defines soft state as state that can be *automatically* recreated.

**Durable execution**
6. Temporal. *Event History walkthrough with the Python SDK.*
   https://docs.temporal.io/encyclopedia/event-history/event-history-python
   — replay of a deterministic workflow; the RNG example where replay diverges
   (84 vs 14) and the execution "cannot be replayed".
7. DBOS. *What Is Durable Execution?*
   https://www.dbos.dev/durable-execution — persist workflow, checkpoint each
   step; clock/RNG/mutable reads must be inside checkpointed steps.
8. Pydantic AI. *Durable Execution.*
   https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/ — state
   functions re-run on every replay and must be deterministic.
9. Morling, G. *Building a Durable Execution Engine With SQLite.*
   https://www.morling.dev/blog/building-durable-execution-engine-with-sqlite/

**Checkpoint/restore in operating systems**
10. CRIU. *What cannot be checkpointed.*
    https://criu.org/What_cannot_be_checkpointed — external resources, held locks,
    devices; "there is no 'What cannot be restored' article".
11. CRIU. *Checkpoint/Restore design.* https://criu.org/Checkpoint/Restore
12. CRIUgpu (2025). *Transparent Checkpointing of GPU-Accelerated Workloads.*
    arXiv:2502.16631 — state that lives in a driver, not in the process.

**RL checkpointing**
13. Stable Baselines3. *Base RL Class* and *On saving and loading.*
    https://stable-baselines3.readthedocs.io/en/master/guide/save_format.html
    and .../modules/base.html — "the replay buffer is not saved when calling
    `model.save()`"; `save_replay_buffer`/`load_replay_buffer`;
    `truncate_last_traj`; `print_system_info` for load-time diagnosis.

**Agent state persistence**
14. LangGraph. *Checkpointers* and *Persistence.*
    https://docs.langchain.com/oss/python/langgraph/checkpointers — per-super-step
    checkpoints, threads, pending writes, time travel; "when the process
    restarts, all checkpoints are lost" (in-memory saver).

**Event sourcing and snapshots**
15. Fowler, M. *Event Sourcing* (2005).
16. Microsoft Azure Architecture Center. *Event Sourcing pattern.*
    https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing
    — rehydration; snapshots are an optimisation, the stream stays the source of
    truth.

**Schema evolution and defaults**
17. Confluent. *Schema Evolution and Compatibility.*
    https://docs.confluent.io/platform/current/schema-registry/fundamentals/schema-evolution.html
    — backward compatibility via defaults; "consumers … can read wrong values with
    no error".
18. Hazelcast. *Schema Evolution.*
    https://docs.hazelcast.com/hazelcast/6.0-snapshot/serialization/schema-evolution-full
    — "readers must be tolerant of missing fields and have deterministic
    fallbacks".

**In-framework prior work**
19. `research/memory-consolidation-theory.md` (direction 5) — DEP-015 decay anchor;
    the round-trip of `last_decayed`/`last_rehearsed` is the fix this direction
    asks for on the attention side.
20. `research/interference-reconsolidation.md` (direction 7) — DEP-023: `recall()`
    taking an injected clock so a retrieval probe is a probe and not a wall-clock
    artefact. Any attention snapshot timestamp must honour the same clock.
21. `research/safety-constrained-autonomy.md` (direction 6) — durability of the
    latch across restart; §"durability of a claim across restart".
22. `research/liveness-monitors-adaptive-components.md` (direction 8) — authority
    inventory; the "counters vs. the thing they count" argument this direction
    re-measures on the serialization boundary.
23. `iteration-037` (DEP-010) — the metacognitive probe window restored because
    "a restored pillar with an empty window reports None for every dimension".
    The same sentence is true of the attention window today, and no iteration has
    said it.
24. `iteration-006` — "from `from_dict()`, the restored orchestrator has
    `_confidence_calibrator = None`" recorded as a limitation; the gate's
    calibrator is still that limitation.

---

## 8. Rating

**Quality: 4/5. Publishability: ★★☆. Contribution: ◆◆◇.**

The direction produces one sharp, reproducible result — a resume empties the
context window, resets the surprisal model, zeroes the reasoning ledger, and
`start()` then wipes what restore had recovered; the trajectory diverges on the
first tick after the checkpoint — and it produces it with a probe and 28 tests
rather than with an argument. Its contribution to the framework is a **contract**
(durable / derived / referenced, with a `ResumeReport` in front), and five small
blockers whose fixes are one call each except DEP-033, which needs a decision. Its
limitation is that the "right" answer for the attention registry is a design
choice (persist the window, or declare it ephemeral and stop advertising its
counters) and this document motivates both without choosing; a follow-up iteration
should pick, and the criterion it should pick by is cost per checkpoint against
whether the window is content or cache. Publishability is modest: the finding is
an instance of a well-understood rule (the snapshot must carry what the next tick
reads) rather than a new rule, though the "a completed round-trip test that only
compares counters cannot fail" test-shape rule is a quotable one.
