# Direction 16: Who owns the frames the policy saw?

**Date**: 2027-01-02
**Role**: Research (cron role C, framework branch)
**Opened from**: `architecture-gaps.md` §9 — VLA Inference Contexts & Shared World State
**Probe**: `examples/vla_context_probe.py` (3 cells A–C, read-only, ~3.9 s) ·
`tests/test_vla_context_probe.py` (21 tests)
**Registers**: DEP-077, DEP-078, DEP-079
**Quality**: 4/5 · **Publishability**: ★★☆ (workshop) · **Contribution**: ◆◆◇

## 0. The question, in one line

The architecture claims **N inference contexts (one per agent)**, **observation
ring buffers (size 10)** and a **shared world state (lock-free dict @ 200 Hz)**.
What does a policy actually see of its own past, who owns those frames, and
could the loop that exists carry a 200 Hz publisher at all?

## 1. What was measured

### 1.1 The observation buffer (cell A): a depth-10 history of discrepancies that aliases the live frame

`JEPALayer` keeps **no history**: `jepa_history_attrs []` — one
`RawSensorState` per tick, fresh object each time (14 ticks → 14 distinct
objects held by the probe). The only object in the framework that retains past
observations is `CortexLayer.buffer`, a `DiscrepancyBuffer(max_size=10)`
(`isonome/core/layers/cortex.py`, the sole owner). Three properties of it
matter:

- **It is the only history, and it isn't the policy's.** It stores
  `Discrepancy(intended, actual, raw_state)` for `advise()` — the observations
  are a by-product of a buffer built for discrepancy analysis. After 14 ticks:
  `retained_entries 10`, `raw_states_seen_by_policy 14`.
- **It stores the producer's tensor by reference.** `DiscrepancyBuffer.add`
  assigns `raw_state=raw_state` with no clone (`tests` pins: no `clone`/`copy`
  in the source). A driver that reuses one frame buffer — the normal camera
  path — yields **ten entries, one distinct frame sum**: `retained_frame_sums
  [2688.0 × 10]`, `live_frame_sum 2688.0`,
  `history_collapsed_to_live_frame true`. The frame was `fill_(n)` in place each
  tick; every retained entry reads the newest frame. The "size 10" history is
  ten aliases, not ten samples.
- **It is a list with `pop(0)`, not a ring.** `buffer_is_list true`,
  `eviction_is_pop0_hit true`. With depth 10 the shift is free; the point is
  that nothing about the object is a ring buffer (no head index, no overwrite
  in place, no capacity contract), so calling it "Observation Ring Buffer
  (size 10)" would be a claim about the number only.

### 1.2 The inference context (cell B): one attribute, no context, serialized on the loop

- **One policy slot per agent, no context object.** `policy_slots_per_agent 1`,
  `context_attrs_on_jepa []` (no `context`, `pool`, `workers`, `queue`, `lock`),
  `context_fields_in_config []`; the source has no `inference_context` and no
  `contexts` hits anywhere under `isonome/`.
- **N agents are N loads, not N contexts over one policy.** With two agents
  booted: `load_vla_calls_for_two_agents 2`,
  `shared_policy_between_agents false`. There is no model cache, no refcount,
  no shared weights — a 4-agent deployment loads the policy four times
  (OpenVLA-7B at bf16 ≈ 14 GB each → ~56 GB for four agents; arithmetic, not a
  measurement here).
- **The call is synchronous on the event loop.** `deliberate()` is `async` but
  the policy call sits inside `with torch.no_grad():` with no `to_thread`, no
  `run_in_executor`, no lock (pinned against the source). Measured: a 25 ms
  policy → `one_tick_ms 30.0`, a 2 ms heartbeat starved to
  `heartbeat_max_gap_ms 30.1`, `loop_blocked_by_policy true`. Two agents ticked
  together on one loop: `two_agents_same_loop_ms 55.2`,
  `two_agents_serialized true` — N contexts would not be N concurrent
  inferences; they would be N × 25 ms of serial work.

### 1.3 The shared world state (cell C): one object, three readers, 100 Hz ceiling

- **One producer, three readers, by identity.** Per tick the observation is
  produced once and reaches `build_prompt`, `deliberate` and `buffer.add` as the
  *same* object: `readers_per_tick {build_prompt 1, deliberate 1, buffer_add 1}`,
  `one_object_three_readers true`, `producers_per_tick 1`.
- **There is no world object and no world vocabulary.** `world_attrs_on_agent []`,
  `layer_world_attrs []`; source hits for `world_state`, `shared_world`,
  `ring_buffer`, `observation_buffer` are all `[]`.
- **The publish ceiling is the tick period, not 200 Hz.** `tick_period_s 0.01`
  → `max_publish_hz 100.0`, `can_publish_at_200_hz false`; a 20-tick `run()`-style
  loop measured `loop_effective_hz 85.2` (the remainder is work). A 200 Hz
  publisher needs a 5 ms period — half the sleep of the only loop in the
  system, which is also the loop direction 15 already measured collapsing to
  23.5–25.1 Hz under a 25 ms policy.

### 1.4 Claim vs measured

| Architecture claim | Measured | Status |
|---|---|---|
| N Inference Contexts (one per agent) | 1 `_policy` attribute per agent; 2 agents → 2 `load_vla` calls, no sharing; policy blocks the loop ~30 ms | named concept absent |
| Observation Ring Buffers (size 10) | `DiscrepancyBuffer(max_size=10)` in cortex only; list + `pop(0)`; 10 entries alias 1 live frame; JEPA keeps none | count met, object different |
| Shared World State (lock-free dict @ 200 Hz) | no world dict; 1 object / 3 readers per tick; 100 Hz ceiling (85 Hz measured) | absent; rate unreachable |

## 2. Method

`examples/vla_context_probe.py`, three cells, all read-only against a real
`Agent` (`SomaConfig(urdf_path=examples/robot_arm.urdf)`,
`BridgeConfig(engine="none")`), `logging` disabled, `torch` CPU:

- **A** — replaces `soma.perceive` with a driver that reuses one `(3, 8, 8)`
  frame tensor and `fill_`s it with the tick number, ticks the real
  `Agent.tick()` 14 times, wraps `jepa.deliberate` to hold every
  `RawSensorState`, then reads `cortex.buffer` (depth, retained sums, identity
  against the policy's input, owner grep, eviction source).
- **B** — monkeypatches `isonome.core.layers.jepa.load_vla` with a counter
  returning a `_SlowPolicy` (synchronous `time.sleep(25 ms)`, 1×14 zeros),
  boots two agents, runs a 2 ms heartbeat task concurrently with one tick and
  then ticks both agents with `asyncio.gather`.
- **C** — wraps `cortex.build_prompt`, `cortex.buffer.add` and
  `jepa.deliberate` to record `id(raw_state)` (and holds the objects, see §8),
  checks attributes on the agent and its layers, greps the source for the
  world/ring vocabulary, and runs 20 ticks of the `run()` schedule to measure
  the achievable rate.

No behaviour is changed; nothing is written; no model is loaded (the `openvla`
backend fails its import and the layer falls back to zeros, as in direction 15).

## 3. Deep analysis

### 3.1 A history that aliases the live frame is not a history

Pydantic's `RawSensorState` validates `camera_frames` with
`torch.as_tensor(item)`, which returns the *same* tensor for a tensor input —
no copy at the boundary. The buffer then stores the model object. So the
retention chain is `driver buffer → RawSensorState.camera_frames[i] → Discrepancy.raw_state`,
all references. If any consumer ever reads `raw_state.camera_frames` out of the
buffer (a replay, a training sample, a dashboard), it reads whichever frame the
driver has most recently written, not the frame at tick *t*. Measured: ten
entries, one distinct sum. The failure is silent — nothing errors, the data just
looks like ten equal frames.

Two consequences:

1. **For any future consumer, the fix is a copy at `add()` or a copy at the
   producer**, and the choice is a policy: copying every frame at 100 Hz for a
   480×640×3 float32 camera is 3.7 MB × 100 = 369 MB/s (arithmetic), which is the
   real reason not to copy inside the tick; the honest alternative is a
   driver-owned double buffer plus an explicit `detach()/clone()` at the
   sampling point, taken as a decision, not as a default.
2. **`Discrepancy.raw_state` is currently write-only.** `advise()` reads
   `intended.actions` and `actual.final_proprioception` only; `build_prompt`
   reads the *current* `raw_state` argument, not the buffer's. The retained
   frames therefore buy nothing today and cost up to 37 MB per agent at depth 10
   and 480×640 (arithmetic). A direction that later reads them inherits the
   aliasing above.

### 3.2 "One context per agent" is a sentence about a number, not about a mechanism

An inference context, in the serving sense, is the per-stream state an inference
engine keeps: a KV cache / slot, a stream, a device placement, a queue. The
framework's analogue is a single `_policy` attribute on a per-agent layer, and
the *only* thing the architecture's "N contexts" could be pointing at is that a
layer instance is per agent. Measured, that part is true (one slot each). What
the claim implies and the code does not have:

- **no sharing**: two agents load twice; four agents load four times; memory is
  O(N) in weights, not O(N) in KV;
- **no isolation**: a per-agent context is normally what lets one slow agent
  not delay another; here the event loop is the shared resource — two agents
  measured 55.2 ms together, i.e. the sum. An "N contexts" design without an
  executor, a thread per context or a batching server is N serial calls;
- **no batch**: a real serving engine batches N contexts into one forward pass
  (vLLM / PagedAttention, §4.2); the framework has no request queue, so N agents
  are N independent forward passes.

### 3.3 The world state is a parameter, not a place

`Agent.tick` step 1 produces `raw_state` locally; step 2–3 and step 7 pass it
by reference. There is no object with the properties the diagram names: no
shared namespace, no lock (single asyncio thread — a lock would be vacuous), no
publication rate, no reader registry. Two agents cannot see each other's
observations at all: nothing in `Agent.__init__` holds a reference to another
agent or to a module-level store (pinned: no `world`/`shared`/`ring` attributes
on the agent or any layer).

So the honest form of the claim is not "implement a lock-free dict" — it is
"decide whether agents are meant to see one another's observations, and if so
the loop that would publish them is the loop that already cannot keep its own
period (§1.3)." A 200 Hz world state and a 100 Hz (measured 85 Hz) loop cannot
live in the same `await tick(); await sleep(tick_period)` body; the publisher
would have to be the thing direction 15 deferred to P4 — a separate cadence
with its own deadline accounting.

### 3.4 Where this sits next to the other directions

- **Direction 15 (reflex deadline)**: gives the rate algebra. A shared world at
  200 Hz is one more thing that cannot be carried by `work + sleep`; the
  watchdog now armed around `reflex.process` (DEP-075, iteration-077) is the
  only deadline instrument, and it measures latency of one step, not a publish
  cadence.
- **Direction 14 (stale certification) and direction 12 (cache coherence)**: the
  same question about *ownership* of a stored claim. Here it is the ownership of
  a stored *frame*: who may read it, how long, and is it a copy.
- **Direction 7 (retrieval-induced forgetting)**: the interplay of a bounded
  history and its eviction. The buffer is depth 10 with `pop(0)`; nothing
  degrades gracefully and pruning removes exactly the oldest entry.

## 4. Cross-Domain Impact

### 4.1 Robot learning: observation history is a design choice, not a default

Action-chunking policies are usually conditioned on one frame (π0, OpenVLA,
ACT) or a short observation horizon (Diffusion Policy's `obs_horizon = 2`), and
the temporal ensembling / real-time chunking literature is about *when* a new
plan replaces an old one rather than *which* frames the policy sees. A framework
whose only observation history is a side-effect of the discrepancy buffer
cannot express "policy sees the last k frames" without adding a buffer the
policy owns. That is a design decision worth making explicitly in the
architecture doc (per-direction: `observation_horizon`, default 1) rather than
by accident through `DiscrepancyBuffer`.

### 4.2 Inference serving: contexts, slots, batching

The serving literature is clear that "one context per agent" is a statement
about a *slot in a shared engine*: vLLM's PagedAttention manages KV blocks per
sequence so N sequences share one model and one forward pass; a naive
implementation loads the model per sequence. Measured here: the framework is
the naive one (N loads, N serial passes). A minimal middle ground is a
process-level policy registry (one load, N references) plus a single worker
thread per agent, which is the smallest change that makes "N contexts" true in
the serving sense.

### 4.3 Data plane: ring buffers and zero-copy

The ring-buffer idiom (LMAX Disruptor; Lamport's bounded register) is: a
pre-allocated array, a head/tail index, publish by advancing the index, and a
consumer that detects overwrite. The framework has none of those — a `list`, a
`pop(0)`, and the producer's tensor stored by reference. The camera path adds
the V4L2-style constraint that drivers reuse mmap'd buffers, which is exactly
why every serious pipeline copies or hands off ownership at the sample point
(V4L2 `MMAP` + `memcpy` to a free buffer, ROS 2 intra-process with
`unique_ptr`-style ownership transfer to avoid a copy while still giving the
consumer a stable object). The measured aliasing is the failure mode those
patterns exist to prevent.

### 4.4 Concurrency: the event loop is the shared resource

Python's asyncio is cooperative: a synchronous 25 ms call inside a coroutine
starves every other task (measured: a 2 ms heartbeat waited 30.1 ms). So the
"N agents" scaling story is not the model's throughput, it is the loop's;
`to_thread` (or a process pool) per policy call is the only way the measured
serialization goes away, and it trades the loop block for GIL contention and a
thread per context — which is why it belongs with direction 15's P4, not before.

### 4.5 The framework's own seams

`CortexLayer.buffer` is the single place observation history exists; it is
typed for discrepancies, read only by `advise()`, and its third field
(`raw_state`) is dead weight. The cheapest honest move is to name the buffer for
what it is (a discrepancy log) and document that the retained `raw_state` is a
reference, not a copy — or drop the field. Both are one-line changes in an
iteration; the direction's value is that we now know which one we are choosing.

## 5. Design sketch

Rules (each checkable):

- **R1** An observation history is a declared object with an owner, a depth and
  a copy policy; a side-effect of another buffer is not a history.
- **R2** A stored tensor is either owned (cloned at the sampling point) or
  explicitly borrowed with a documented lifetime. Aliasing must be a sentence in
  the docstring, not a discovery.
- **R3** "N contexts" means N slots over shared weights, not N loads; state the
  weight-memory model (O(1) shared + O(N) state) or do not use the word.
- **R4** A context that cannot run concurrently is a queue position, not a
  context. A synchronous policy call inside `async def` blocks the whole loop;
  measure the stall before claiming N agents.
- **R5** A publication rate is bounded by the loop that publishes. Do not claim
  200 Hz for anything carried by `Agent.run` (`1 / tick_period` is the ceiling,
  measured 85 Hz).
- **R6** A ring buffer has a head, a capacity and an overwrite policy; a `list`
  with `pop(0)` is bounded retention, not a ring.
- **R7** Cross-agent state is a decision, not a default: nothing shares
  observations today, and enabling it needs a publisher with its own cadence.
- **R8** Do not add threads/processes for contexts before P0–P2 exist
  (direction 15 R7 applies verbatim).

Phases (smallest first, each read-only or additive):

- **P0 (read-only):** `ObservationRetentionReport` — for a given agent: buffer
  class, depth, retained count, distinct vs. total frames, aliasing flag, the
  policy's own history depth (0 today), and the driver's "were any retained
  frames mutated since add" predicate using a frame `_version` counter.
  Exit question: after 14 ticks with a reused frame, does the report say
  `retained 10, distinct 1, aliased true`? Predicted yes (2688 × 10 measured).
- **P1 (additive):** an ownership decision on `Discrepancy.raw_state` — either
  `drop` (remove the field; `advise()` does not read it) or `borrow` (keep, with
  a docstring and a `frame_aliased` flag on the report). Exit question: does the
  existing suite stay green and does the probe's `history_collapsed` flag
  become an asserted, documented property rather than an accident?
- **P2 (additive):** a process-level policy registry — `load_vla` cached by
  `(backend, model_id)`, N JEPA layers holding references to one policy object;
  measured: two agents → `load_vla_calls 1`, `shared_policy_between_agents true`.
  Exit question: do two agents share one policy object while their own
  `_policy` attributes remain per-agent writable (tests override them)?
- **P3 (additive, only after P2):** a policy call off the loop (`to_thread`),
  measured by the heartbeat gap: 30.1 ms → < 5 ms with the same 25 ms policy;
  two agents on one loop becomes ~25 ms wall instead of 55.2 ms. Exit question:
  does the heartbeat gap drop below one tick period?
- **P4 (not now):** a world-state publisher with its own cadence, and only if a
  consumer is named. 200 Hz is unreachable from `Agent.run` (100 Hz ceiling).

Do not do: do not clone frames inside `Agent.tick` (3.7 MB/frame at 100 Hz);
do not add a lock for a single-threaded loop; do not call
`DiscrepancyBuffer` a ring buffer; do not add a thread per agent to make
"contexts" true before the registry exists; do not change `CortexConfig`
defaults.

## 6. Registered defects

- **DEP-077** — no observation history owned by the policy: `JEPALayer` keeps 0
  frames; the only history is `CortexLayer.buffer` (`DiscrepancyBuffer`,
  depth 10), a list with `pop(0)`, whose `raw_state` is stored by reference so
  ten entries alias one live driver frame (measured: 10 entries, 1 distinct
  frame sum); `Discrepancy.raw_state` is write-only (`advise()` never reads it).
- **DEP-078** — no inference-context abstraction: 1 `_policy` slot per agent,
  no context/pool/queue/lock attribute, no config field, no policy registry —
  2 agents → 2 `load_vla` calls, weights O(N); `deliberate()` calls the policy
  synchronously on the event loop (25 ms policy → 30.1 ms heartbeat gap; two
  agents 55.2 ms on one loop).
- **DEP-079** — no shared world state and no publication point: no world/ring
  object anywhere, `world_state`/`shared_world`/`ring_buffer`/`observation_buffer`
  have 0 source hits; one `RawSensorState` per tick read by three consumers by
  identity; the publish ceiling is `1 / tick_period` = 100 Hz (measured 85.2 Hz),
  so the claimed 200 Hz publisher cannot be carried by `Agent.run`.

## 7. Roadmap and exit question

The direction's own exit question was: *does a policy see a history, who owns
those frames, and can a 200 Hz world state be published?* **Answered**:
the policy sees one fresh frame per tick and no history; the only retention is
the discrepancy buffer's depth-10 window, owned by cortex, referencing the
driver's live tensor (10 entries → 1 distinct frame); no world state exists and
the loop ceiling is 100 Hz (85 Hz measured), so 200 Hz is not reachable.

The question left for the implementation is P0's (does the report say
`retained 10, distinct 1, aliased true` on a reused frame?) and P2's (two agents
→ one `load_vla` call and one shared policy object) and P3's (heartbeat gap
below one tick period with a 25 ms policy).

## 8. What this probe did not do / negative results

- **No real VLA and no GPU.** No weights are loaded; `_SlowPolicy` is a `sleep`
  and a zeros tensor. The 25 ms is a placeholder, and no claim is made about
  real inference latency, VRAM, or batching throughput.
- **No timing precision claim.** `one_tick_ms 30.0`, `heartbeat_max_gap_ms 30.1`,
  `two_agents_same_loop_ms 55.2` and `loop_effective_hz 85.2` are single-machine,
  containerised, CPU-torch numbers; the tests assert lower bounds (≥ 12.5 ms
  gap, ≥ 37.5 ms for two agents, 50–110 Hz) and never equalities.
- **A measurement pitfall found in this run**: an `id()`-based distinctness
  count on unheld `RawSensorState` objects reported 12 of 14 — CPython recycles
  addresses of freed instances. The probe holds the objects (`seen.append`)
  before counting; any later id-based probe must hold a reference or count a
  sequence number.
- **No ROS 2 / V4L2 measurement.** The zero-copy and buffer-reuse discussion is
  literature-level; the aliasing measurement is on one synthetic `(3, 8, 8)`
  tensor with a reused buffer, not on a camera driver.
- **No cross-agent observation sharing implemented, none attempted.** The probe
  only establishes that nothing shares today.
- **`Discrepancy.raw_state` is not read by anything today**, so the aliasing is a
  latent defect, not an active corruption; the probe reports it as latent.
- **Memory figures (3.7 MB/frame, 37 MB per depth-10 buffer, 14 GB per
  OpenVLA-7B at bf16, 369 MB/s at 100 Hz) are arithmetic**, not measured.

## 9. Literature

Cited for the shape of the answer, not fetched live in this run.

1. **Black et al. 2024** — π0: A Vision-Language-Action Flow Model for General
   Robot Control, arXiv:2410.24164. One frame at the policy rate; no policy-side
   observation history.
2. **Kim et al. 2024** — OpenVLA, arXiv:2406.09246. Single-image conditioning;
   the model this repo's `openvla` backend names.
3. **Shukor et al. 2025** — SmolVLA, arXiv:2506.01844. Compact VLA; the
   latency regime where a 25 ms policy is not a placeholder but a target.
4. **Wen et al. 2024** — TinyVLA, arXiv:2409.12514. Latency-driven VLA design;
   constrains what a "context" can afford.
5. **Kim et al. 2025** — OpenVLA-OFT, arXiv:2502.19645. Throughput-oriented
   action decoding; the serving-side counterpart of §3.2.
6. **Zhao et al. 2023** — ACT: Learning Fine-Grained Bimanual Manipulation with
   Low-Cost Hardware (ALOHA), arXiv:2304.13705. Action chunking; where the
   chunk/cursor design in direction 15 comes from.
7. **Chi et al. 2023** — Diffusion Policy, arXiv:2303.04137. Explicit
   observation horizon (`obs_horizon`) — history as a declared design choice.
8. **Kwon et al. 2023** — Efficient Memory Management for Large Language Model
   Serving with PagedAttention (vLLM), arXiv:2309.06180. Contexts as slots in a
   shared engine; per-sequence KV blocks.
9. **Fowler 2011** — The LMAX Architecture / the Disruptor. The ring-buffer
   idiom: pre-allocated slots, a sequence index, a slowest-consumer barrier.
10. **Lamport 1977** — Proving the Correctness of Multiprocess Programs,
    IEEE TSE. The single-writer bounded register; the minimum contract a shared
    world state would need.
11. **ROS 2 Design: Intra-process Communications** (design.ros2.org). Ownership
    transfer to avoid a copy; the "stable object handed to a consumer" pattern.
12. **Linux V4L2 documentation, `VIDIOC_REQBUFS` / mmap streaming**. Drivers
    reuse a small set of buffers; consumers must copy or hand off — the source
    of the aliasing pattern measured in cell A.
13. **Python `asyncio` documentation — "Blocking the event loop"**. A
    synchronous call inside a coroutine stalls every other task; the 30.1 ms
    heartbeat gap.
14. **CPython object lifetime / `id()`**. Addresses are reused once an object is
    freed; §8's measurement pitfall.
15. **Direction 15, `research/reflex-deadline.md`** — the rate algebra
    (`period = work + sleep`, 25 ms → 23.5–25.1 Hz) this direction reuses, and
    the P4 "separate cadence" that a 200 Hz publisher would need.
16. **Direction 14, `research/stale-certification-ownership.md`** — ownership of
    a stored claim (age, pin, monitor) as the analogue of ownership of a stored
    frame.

## 10. Reproducibility

```
python examples/vla_context_probe.py            # all cells, ~3.9 s
python examples/vla_context_probe.py --json     # machine-readable
python examples/vla_context_probe.py --cell A   # one cell
python -m pytest tests/test_vla_context_probe.py -q   # 21 tests, ~5 s
```

Key readings to compare against after P1–P3 land: `retained_entries 10`,
`retained_distinct_frame_sums 1`, `history_collapsed_to_live_frame true`,
`jepa_history_attrs []`, `load_vla_calls_for_two_agents 2`,
`shared_policy_between_agents false`, `heartbeat_max_gap_ms 30.1`,
`two_agents_same_loop_ms 55.2`, `readers_per_tick {build_prompt 1, deliberate 1,
buffer_add 1}`, `max_publish_hz 100.0`, `loop_effective_hz 85.2`,
`can_publish_at_200_hz false`.

## 11. Assessment

**What the direction buys**: the gap §9 was a two-line claim in a diagram; it is
now three measurable statements with a latent defect attached — a depth-10
"observation" buffer that is really a discrepancy log aliasing the live frame
(DEP-077), an "inference context" that is one attribute plus N model loads and a
blocking call on the event loop (DEP-078), and a "shared world state @ 200 Hz"
that has no object and no reachable rate because the loop's ceiling is its tick
period (DEP-079). It also hands direction 15's rate algebra a new user, which is
how a research program should accumulate.

**Where it is weak**: the "inference context" and "world state" halves are
negative results — the framework does not have the thing, and the measurement
is of absence plus arithmetic about what it would cost. That is honest but less
interesting than a measured failure; the aliasing finding (cell A) is the only
one where something exists and misbehaves. The literature is thin on the
serving side (no fetched benchmarks; vLLM cited for structure, not numbers), and
the cross-domain section argues from idiom rather than measurement. 4/5 as a
framework-research note; ★★☆ as a workshop paper; ◆◆◇ because the design rules
generalise (R2–R5 apply to any Python agent loop) but the strongest result is a
single measured defect.

**Next**: P0 read-only report (small), P1 the ownership decision on
`Discrepancy.raw_state` (one line, either way), P2 the policy registry (a cache
keyed by `(backend, model_id)` — the smallest change that makes "N contexts"
mean something), and P3 off-loop inference with the heartbeat gap as its exit
question. P4 (world state / 200 Hz) stays closed until a consumer exists.
