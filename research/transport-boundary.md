# Direction 17: Who carries the command plane?

**Researched**: 2027-01-02 · **Direction**: 17 (architecture-gaps §7 — "ROS2 Runtime Topology")
**Probe**: `examples/transport_probe.py` — 4 cells, read-only, ~2.5 s · 35 tests in
`tests/test_transport_probe.py`
**Registers**: DEP-081, DEP-082, DEP-083, DEP-084, DEP-085
**Quality**: 4/5 · **Publishability**: ★★☆ · **Contribution**: ◆◆◇

---

## 0. The question, in one line

The architecture draws a ROS 2 topic graph — `partial_action` per agent,
`coordinator/full_action`, `reflex/safe_action`, `fsm/phase`, per-agent VLA
publishing at 200 Hz — and the code has none of it. The useful question is not
"where is the ROS 2 code" (there is none) but *what carries a command between
two components today, what would have to be true for a message to cross a
process boundary, and who owns the actuator?* The answer is shorter than the
diagram: a command crosses by **reading a private tensor attribute**, the
"message" has **no stamp and cannot be rebuilt from its own dump**, and when a
body bridge is attached **three writes land per coordinator tick, the last one
zeros** — because the fused action is built from a field that only exists when
there is no body. And `Coordinator.run()` never ticks its sub-agents at all.

---

## 1. What was measured

### 1.1 Cell A — the plane that isn't there

| token in `isonome/**.py` | hits |
|---|---|
| `rclpy` | 0 |
| `DDS` | 0 |
| `ros2` | 3 (all in `isonome/cli.py`: the `Protocol.ros2` enum member, its use as the `deploy` default, a docstring) |
| `partial_action` | 1 (a docstring in `coordinator.py`) |
| `safe_action` | 0 |
| `fsm/phase` | 0 |

`ros2_files == ["isonome/cli.py"]` — the entire ROS 2 surface of the framework
is a string written into a deployment manifest. Neither `Agent` nor
`Coordinator` has an attribute matching
`publish|subscribe|topic|transport|node|rclpy|ros`.

The only transport-shaped object in the package is `isonome/core/bus.py`
(`MessageBus`). It has **zero production importers** (`message_bus_importers
== []`; the only importer is `tests/test_core.py`) and its six channels are
layers, not topics: `sensors, reflex_output, jepa_adjustment, cortex_advice,
plasticity_patches, error` — none named `partial|full|safe|phase`.

What actually crosses today is a reference: `Coordinator._extract_command`
reads `agent.soma._last_command` — a private tensor attribute — and builds a
`PartialAction` around it. In-process that works because both components share
the object graph; there is no value to put on a wire.

### 1.2 Cell B — the message has no stamp and cannot be rebuilt from its dump

The command plane has five types. None of the four command types carries a
tick, a clock, a sequence number or a phase:

| type | fields | stamp fields |
|---|---|---|
| `PartialAction` | `agent_id, commands, dof_slice, priority, weight, active` | — |
| `FullAction` | `commands, source_map, merged_from, strategy` | — |
| `CorrectedMotorCommand` | `commands, robot_hash` | — |
| `SafeMotorCommand` | `command, was_clamped, emergency_stop, clamp_reason` | — |
| `FSMStateSnapshot` | `current_state, previous_state, tick_count, event, data` | `tick_count` |

`types_with_a_stamp == ["FSMStateSnapshot"]` — and the FSM snapshot has **no
production caller** (`FSMExecutor.snapshot()` is called only from
`tests/test_coordination.py`), so even the one counter never leaves the
object. Note also that `SafeMotorCommand` carries `was_clamped`,
`emergency_stop` and `clamp_reason` (DEP-074) — the reflex's output is already
the richest message in the system and still has no age.

The dump is one-way. `PartialAction.model_dump()` hand-encodes the two
non-JSON fields (`commands → list`, `dof_slice → [start, stop, step]`), and:

```
PartialAction(**json.loads(json.dumps(partial.model_dump())))
→ ValidationError: dof_slice — Input should be an instance of slice
```

`roundtrip_ok == False`. There is no parser, no `from_dict`, and no validator
that accepts the encoded form; `FullAction` has the same hand-rolled encoder
for its `source_map`. So "serialisation" is a one-way debug format, not a
schema.

Payload size (JSON, float32 widened to Python float repr):

| dof | bytes | zeros |
|---|---|---|
| 7 | 257 | 145 |
| 14 | 405 | — |
| 32 | 783 | — |

Two consecutive ticks carrying the same command produce **byte-identical
payloads** (`consecutive_payloads_identical == True`) and
`sequence_observable == False`. A receiver cannot tell a repeat from a resend,
a drop from a hold, or a stale command from a fresh one.

### 1.3 Cell C — the write path: nobody is ticked, and the merge is zeros

Three arms, one fleet (two mock-bridged agents at 0.5 on every joint, a
priority merger, `total_dof 7`, the coordinator writing to agent a's bridge —
one body, two writers):

**Arm 1 — as booted.** `Coordinator.boot()` re-boots its sub-agents, and
`Agent.boot()` sets mode `idle`; `_safe_agent_tick` promotes a sub-agent only
when its mode is **not** in `("runtime", "idle")`, so IDLE is left alone and
`Agent.tick()` returns at `safety.can_execute()` (false in IDLE). Measured:

```
modes_after_coordinator_boot ["idle", "idle"]
sub_agents_that_executed_as_booted 0
as_booted_acts 1   labels ["coord"]   norm 0.0
merged_from ["b", "a"]
```

One act per tick — the coordinator's own zero command. The fleet loop writes a
zero to the body and asks its agents for nothing.

**Arm 2 — forced RUNTIME.** Set both sub-agents to `runtime` and tick again:

```
forced_acts 3   labels ["a", "b", "coord"]
forced_act_norms {a: 0.5, b: 0.5, coord: 0.0}
writers_on_the_shared_bridge 2
last_write_norm 0.0   last_write_is_zero true
coordinator_full_action_norm 0.0
soma_last_command_after_tick null
extracted_partial_is_zeros true
```

The sub-agents' writes are real (0.5 each). The coordinator's merged write is
zeros, and it is last, so it overwrites them. Why: `_extract_command` reads
`soma._last_command`, and `SomaLayer.act()` — the only writer of that field —
is called **only on the no-bridge path** (`Agent._async_act` calls
`self._body_bridge.act(cmd)` when a bridge is connected and never touches
`soma.act`). Contrast arm 3 (`engine="none"`, the only configuration where
the merge works):

```
no_bridge_soma_last_command 0.5
no_bridge_full_action_norm 0.5
no_bridge_full_commands [0.5 × 7]
```

So the coordinator's merge is correct exactly when there is no body to send it
to.

**Arm 2b — the stop latch.** A sub-agent in `SAFE_STOP` (DEP-076/080) is
promoted back to `runtime` by one coordinator tick
(`mode_before_coordinator_tick safe_stop` → `mode_after_coordinator_tick
runtime`, `stop_latch_survives_coordinator_tick false`), because SAFE_STOP is
not in the exempt tuple either. The fleet loop re-arms what the safety layer
latched.

**Arm 3 of cell D — `Coordinator.run()` as shipped.** 0.064 s of the real
loop: `acts 10`, `acts_per_second 157.4`, `sub_agent_acts 0`, `zero_acts 10`.
A 200 Hz-declared fleet loop that runs at ~157 Hz and writes only zeros.

### 1.4 Cell D — rate, queue, QoS

| quantity | measured |
|---|---|
| coordinator default | 200 Hz (`frequency_hz=200.0`), tick period 5.0 ms |
| agent tick | 100 Hz, 10.0 ms |
| coordinator tick cost (2 mock agents) | 0.34 ms median → 2,939 Hz ceiling |
| sub-agent tick rate under the coordinator | 143.1 Hz — **1.43× its declared 100 Hz** |
| messages per agent tick if the 4 topics existed | 5 (2 partial, full, safe, phase) |
| message rate at 100 Hz | 500 msg/s |
| the architecture's per-agent VLA publish | 200 Hz — not reachable from a 10 ms tick |
| `MessageBus.publish` | 4.0 µs, 150 published |
| queue depth | 100 (maxsize) → 50 dropped, no counter (`bus_has_drop_counter false`) |
| subscriber callbacks | 100 of 150 — a **dropped message also skips the subscriber** (publish returns before `create_task`) |
| tasks spawned by publish | 100 — one per delivered message, never awaited |
| QoS attributes on the bus | `[]` |
| buffer horizon | 100 messages at 500 msg/s = **0.2 s** |
| loopback pipe round trip (56 B) | 0.9 µs = **0.019 % of a 5 ms budget** |

Two rate facts are worth separating. The coordinator's **merge** is cheap
(0.34 ms, 14× the 5 ms budget); the ceiling is not compute. It is that the
coordinator's 5 ms loop **drives** the sub-agent's `tick()` on every
iteration, so the sub-agent runs at the caller's period rather than at
`config.reflex.frequency_hz`. Under DEP-073's chunk cursor that is a
behavioural change: a 1 Hz policy's 100-sample chunk is 100 control ticks =
1.0 s at the declared 100 Hz, and 0.70 s at the measured 143 Hz. The agent's
frequency is a comment, not a contract.

### 1.5 Claim vs measured

| architecture (diagram 8 / gap §7) | measured |
|---|---|
| `/isonome/agents/{id}/partial_action` | no topic; `PartialAction` exists as an in-process object built from `soma._last_command`; no stamp, dump not reversible |
| `/isonome/coordinator/full_action` | `FullAction` exists; built from `soma._last_command` which is `None` whenever a bridge is attached → zeros |
| `/isonome/reflex/safe_action` | no object, no topic; `ReflexLayer.process` returns a list of `SafeMotorCommand` (richest message, no age) |
| `/isonome/fsm/phase` | `FSMStateSnapshot` exists; `snapshot()` has 0 production callers; `PartialAction` has no phase field |
| per-agent VLA at 200 Hz | 100 Hz tick ceiling; under the coordinator the agent is driven at 143 Hz; the policy call blocks the loop (direction 16) |
| "no ROS2 integration anywhere" | confirmed: 0 imports, 0 attributes, `ros2` is a manifest string |

---

## 2. Method

- **Cell A** statically scans `isonome/**.py` for the token set above, counts
  hits and files, and enumerates transport-like attributes on a live `Agent`
  and on `Coordinator`.
- **Cell B** builds real `PartialAction`s at three dof widths, dumps them,
  serialises to JSON, measures bytes, and tries to reconstruct one from its own
  dump. The five message types are inspected through `model_fields`.
- **Cell C** boots a real two-agent fleet on `MockBridgeAdapter` with a
  deterministic nonzero policy (`0.5` on all 14 canonical dims, installed
  after `boot()` because `on_boot()` resets `_policy` to `None`), instruments
  `bridge.act` on each adapter, and attributes calls by `robot_hash`
  (`"coordinator"` is stamped by `_execute_full_action`). Three arms: as
  booted, forced RUNTIME, no-bridge contrast. The stop-latch arm sets
  `SAFE_STOP` and ticks once.
- **Cell D** times 20 coordinator iterations at the coordinator's own period,
  counts sub-agent ticks through a wrapped `tick`, runs `Coordinator.run()` for
  64 ms, exercises `MessageBus` with a recording subscriber (150 publishes,
  no `receive()`), and measures an `os.pipe` round trip of a 56-byte payload.
- `logging` is disabled so the `channel_full` warnings do not mask counts; all
  four cells are read-only.

---

## 3. Deep analysis

### 3.1 A topic is a contract in three parts; the framework has none of them

A pub/sub topic, as ROS 2 defines it, is an address, a value **with a header**,
and a **QoS profile**; the profile is a contract that gates the connection
("for any messages to pass between two communication objects, their QoS
policies must be compatible" — History, Depth, Reliability, Durability,
Deadline, Lifespan, Liveliness, LeaseDuration). ROS 2 also gives the
application an *event* when the contract fails: `Incompatible QoS`,
`Deadline Missed`, `Liveliness Changed`, `Message Lost` are per-RMW callback
events (Fast DDS supports all four; Cyclone DDS reports everything but
message-lost).

The framework's command plane has **zero of the three parts**. The address is
an object identity, the value has no header (cell B: no stamp on any command
type), and there is no QoS: `MessageBus` exposes `[]` for
`reliab|durab|deadline|liveliness|history|qos|depth` and a hard `maxsize=100`.
Losing a message is not an event, it is a log line and a silent `return`
(`bus_dropped 50`, `bus_has_drop_counter false`).

The FSM phase is the sharpest example of why the third part matters. A phase
is **state**, not an event: a late-joining subscriber must learn the current
phase, which in ROS 2 is the `transient_local` durability profile. The ecosystem
does exactly this: `ros2_control`'s controller manager publishes its lifecycle
topic `~/activity` with transient-local QoS so that subscribers can join late.
`FSMStateSnapshot` is the right type for that message (it has `current_state`,
`previous_state`, `tick_count`, `event`) and has no publisher; and a
`PartialAction` does not carry the phase it was computed under, so a consumer
of the topic graph could not tell which plan a partial belongs to.

### 3.2 The command plane has two writers and no owner

`Agent._async_act` writes one `CorrectedMotorCommand` to the agent's bridge.
`Coordinator._execute_full_action` writes one merged `CorrectedMotorCommand`
to the coordinator's bridge with `robot_hash="coordinator"`. When the two
share a body — the only configuration that has a single robot — the agent's
write is followed by the coordinator's, and the last one is zeros because the
merge read a field that only the no-bridge path writes. Measured order
`["a", "b", "coord"]`, `writers_on_the_shared_bridge 2`, `last_write_is_zero
true`.

This is not a merge bug to patch locally; it is an ownership question the
framework never answers. `PartialAction` has `priority` and `weight` (who
wins the *merge*) but nothing about who may *write*: no epoch, no ticket, no
sequence, no "this agent is the sole writer in this phase". Three candidate
answers, in increasing cost:

1. **The coordinator is the only writer** when it has a bridge: sub-agents
   compute and hand over, the coordinator's `act` is the single call. Requires
   the merge to read the agent's *intent*, not a retrofitted snapshot field —
   i.e. `Agent.tick()` should return its command, or publish it on a buffer
   the coordinator owns.
2. **The agents own the body** and the coordinator only arbitrates DOF slices
   (`source_map` exists for this): then the coordinator must not call
   `act` at all — it would be a router, not an actuator.
3. **A transport** (the ROS 2 answer): both write to a topic and a body
   driver subscribes to one; the graph's fan-in is the arbiter. This is only
   safe with a stamp and a sequence (see 3.3), because the driver then needs a
   rule for "which of the two is newer".

`source_map: dict[str, slice]` is the type that already says "this DOF came
from that agent"; nothing in the code reads it outside the merger's own
bookkeeping.

The stop-latch arm belongs here too: the same `_safe_agent_tick` condition
that leaves IDLE alone promotes SAFE_STOP to RUNTIME. The mode table is being
read as "not runtime ⇒ make it runtime", when the two states in the exempt
tuple mean opposite things: IDLE is "not running yet", SAFE_STOP is "must not
run". A safety latch that a caller clears on the next tick is not a latch; the
coordinator needs to route through `Agent.clear_stop()` if it ever re-arms.

### 3.3 The serialization seam is one-way, and the wire format is a debug format

`model_dump` is a hand-written encoder in both `PartialAction` and `FullAction`
(the `slice → [start, stop, step]` conversion can only live there, since
Pydantic cannot serialise a `slice`). Nothing decodes it: the round-trip raises
on `dof_slice`, `source_map` has the same shape and would raise the same way.
The consequence is not cosmetic:

- the "schema" is whatever the dump happens to print, so it can drift silently
  between versions (a field added to `PartialAction` changes the payload but
  there is no consumer to notice);
- `commands` leaves as a Python list of `float64` reprs of `float32` values —
  `0.1` becomes `0.10000000149011612`, so a 7-dof partial is 257 bytes where
  CDR would carry 7 × 4 = 28 bytes of payload. Throughput at 500 msg/s is
  ≈ 130 KB/s of JSON for 28 bytes of command — a real cost, though a small one
  on a LAN;
- the first receiver written against this format will invent its own decoder,
  and that decoder will be the schema.

The deeper point is the missing header. A command with no tick or clock cannot
be aged. The literature's answer is old and simple: Lamport's happens-before
ordering says a distributed system agrees on order only through explicit
logical clocks; the ROS 2 idiom is a message header with `stamp` and
`frame_id` on every message. Direction 14's `Claim` tuple and the
`event_id`/`agent_tick`/`dropped_before` identity added to tension events
(DEP-025) are the framework's own precedent: **when an event leaves its
owner, it gets an identity and a counter.** The command plane never left its
owner, so it never got one.

### 3.4 The rate is answered by the loop, not the middleware

The architecture's "per-agent VLA instances publishing at 200 Hz" is not a
middleware question. The agent's tick period is 10 ms (100 Hz), `Agent.run` is
`tick(); sleep(period)` — i.e. `work + sleep` (direction 15) — and a 25 ms
policy call takes the loop to ~24 Hz (direction 15/16 measured 23.5–25.1 Hz).
A 200 Hz per-agent publish needs a 5 ms tick that the loop does not have.
Two independent directions have now measured the same ceiling from different
sides: direction 16 measured `max_publish_hz 100` from the tick period, and
this probe measures the coordinator **exceeding** it — 143 Hz driven from a
5 ms loop.

That is worse than a missed target, because the chunk cursor counts ticks.
DEP-073 made the refilled chunk play "one command per control tick"; 100
samples at 1 Hz = 100 ticks. Drive those ticks at 143 Hz and the plan finishes
in 0.70 s instead of 1.0 s, and the DEP-080 delivery policy (which counts
*observations*, i.e. chunk loads) shortens by the same factor. A rate contract
is therefore not a performance tuning knob; **it is an input to every
timed behaviour built on top of it.**

`ros2_control` is the useful comparison: the controller manager's real-time
update loop has `update_rate` default 100 Hz, is documented as "reads states
from hardware, updates controllers and writes commands to hardware", and
publishes its own execution-time and periodicity statistics on `~/statistics`.
A control stack that expects a 1 kHz loop configures the loop; it does not
let a caller's loop drive it. The framework's equivalent of `~/statistics` is
`ReflexDeadlineMonitor` (DEP-072) — read-only, on the agent, and correct — but
a sub-agent driven by a coordinator reports work against a period it is not
actually running at.

### 3.5 Where this sits next to the other directions

- **Direction 15 (reflex deadline)** established that the loop's period is
  `work + sleep` and that the deadline is measured in ticks. This direction
  adds the second driver of that period: a caller can tick a sub-agent faster
  than its declared frequency.
- **Direction 16 (frames)** established that an "inference context" is one
  attribute and that a 25 ms policy blocks the event loop. A shared policy
  with N contexts (16's P2) and "N topics" pull in opposite directions:
  intra-process zero-copy requires shared memory and `unique_ptr` handoff, a
  topic requires a serialised copy. Composition (which is how ROS 2 gets
  zero-copy) is the middle path: N contexts over shared weights *in one
  process* is composition, not a topic graph.
- **Direction 14 (stale certification)** asked who owns a cached claim; this
  asks who owns a command's *validity*. Both are answered by an owner plus an
  age; neither has one.
- **Direction 4 (fleet equilibrium)** proposed a read-only `FleetTensionView`
  with `coupling_w = 0.0`. That is the correct posture: a fleet surface is
  read-only until coupling is measured. The command plane is the place where
  the framework already couples (one body, two writers) and has measured
  nothing.
- **architecture-gaps §7 was the last unpaired section.** §1, §2, §4, §5, §6,
  §10 are closed; §3 is partially closed (Isaac Lab backend pending); §8 and
  §9 were paired with directions 15 and 16. This direction closes the research
  pairing for §7. The summary table can now say §7 is *understood*: the gap is
  not "a bridge to ROS 2", it is "the command plane has no message, no owner
  and no rate contract".

### 3.6 Negative results

- **A crossing is cheap.** A 56-byte loopback pipe round trip is 0.9–1.8 µs,
  0.019 % of a 5 ms budget. "Transport is expensive" is false at command
  sizes; the costs are the header you did not write and the owner you did not
  name. The DDS path is heavier (Kronauer et al. measure up to ~50 % latency
  overhead for ROS 2 over raw DDS; discovery precedes any data and can storm
  on a wireless channel), but that is a different order of magnitude from the
  serialisation cost measured here.
- **The merge is not a bottleneck.** 0.34 ms per coordinator tick with two
  mock agents is a 2,939 Hz ceiling; the 200 Hz default is not limited by
  compute. The measured rate ceiling is the agent's own tick period and the
  policy call.
- **`MessageBus`'s defects are hypothetical.** It has zero callers; nothing
  in the fleet path uses it, so the drop-without-counter and task-per-message
  findings are "what the only candidate would do", not a live incident. They
  are still the reason not to adopt it as the transport without P0 first.
- **The probe cannot measure ROS 2.** There is no rclpy, no DDS, no ROS 2
  distribution on the image. Every ROS 2 number in this report is quoted from
  documentation and papers; every number under §1 is measured here.

---

## 4. Cross-Domain Impact

### 4.1 Middleware: QoS is the part of ROS 2 that would do the work

The reusable result is that **the QoS profile is the contract, not the
transport**. If the framework ever publishes these four topics, the profile
would be the design:

| topic | required profile | why |
|---|---|---|
| `agents/{id}/partial_action` | best-effort, keep-last 1 | a command is superseded by the next one; a queue of stale commands is a hazard, not a service |
| `coordinator/full_action` | best-effort, keep-last 1 | same; one writer must be chosen (3.2) |
| `reflex/safe_action` | reliable, keep-last 1, deadline = the reflex budget | a dropped safe command is a safety event, and the deadline is the DEP-072 budget |
| `fsm/phase` | reliable, **transient-local**, keep-last 1 | it is state; a late joiner must learn it |

The deadline/liveliness policies would also give `ReflexDeadlineMonitor` a
counterpart on the other side of a process boundary, which no in-process
monitor can provide: a watchdog can only tell that *it* is late, not that its
consumer has stopped.

### 4.2 Control stacks: the industrial default is the same 100 Hz

`ros2_control`'s controller manager defaults `update_rate` to 100 Hz, allows
different hardware components at different rates, and publishes execution-time
and periodicity statistics. Three transferable practices: a declared loop
rate that the loop actually honours; per-component rates (rather than one
loop driving everything); and loop statistics as data. The framework has the
third (DEP-072) and neither of the first two.

### 4.3 Data plane: zero-copy is a same-process property

ROS 2's zero-copy exists only for intra-process communication between nodes
in one process (and for loaned messages through shared memory). Across
processes, a topic copies or loans. So "N inference contexts over shared
weights" (direction 16, P2) and "a topic per agent" are not complementary
optimisations — they are alternatives. The cheapest architecture is probably
composition (one process, N contexts, shared weights) with a *single*
process boundary where the body bridge is, and the topic graph only where a
second process genuinely exists (the body driver).

### 4.4 Determinism and clocks: the header is the missing object

The ROS 2 message header (`stamp`, `frame_id`) and the framework's event
identity (DEP-025: `event_id`, `agent_tick`, `dropped_before`) are the same
solution to the same problem. Concretely, a command message needs at least
`tick` (the producer's tick counter) plus, if it ever crosses a process, a
monotonic timestamp and `seq`. `tick_count` already exists on
`FSMStateSnapshot` and is unused; `agent_tick` already exists on events. The
cheapest fix is additive: give `PartialAction`, `FullAction` and
`SafeMotorCommand` an optional `tick: int | None = None` and set it at the
producer (which knows its tick).

### 4.5 The framework's own seams: layer bus vs command plane

`Channel` is an `Enum` of *layers* (`sensors`, `reflex_output`,
`jepa_adjustment`, `cortex_advice`, `plasticity_patches`, `error`) — a
channel identifies a producer's stage, not a typed contract between a producer
and a consumer. The four architecture topics identify a **producer and an
audience**: a partial is for the coordinator, a full action for the body, a
safe action for the body (or for a monitor), a phase for everyone. That is
why the two cannot be unified by renaming: publishing `cortex_advice` on a
topic would let anyone subscribe to an untyped advice object, while
`partial_action` is a typed message with a DOF slice and a priority. The
message-bus documentation already presents it as "async inter-layer message
bus with typed channels"; the finding is that the type is the channel, and a
channel is a layer name.

---

## 5. Design sketch

Sequenced so that each phase is independently useful and the transport last,
because a transport built on an unstamped, ownerless, one-way message is a
faster way to lose commands.

**P0 — a read-only `CommandPlaneReport`** (the DEP-072 pattern: measure
before changing anything). Per tick, record: the number of `act` calls per
bridge, the writer labels, the norm of the last write, whether the merged
action was built from a value or from the zero fallback, and whether each
partial came from a `tick()` that actually executed. One class, one
`summarize()`, an injectable clock; exit question in §7.

**P1 — a stamp.** Additive: `tick: int | None = None` (and `seq` if the
producer has one) on `PartialAction`, `FullAction`, `SafeMotorCommand`,
`CorrectedMotorCommand`; set at the producer (the coordinator's tick loop
counts its own tick; each agent counts its own). Default `None` keeps every
existing payload byte-identical. A receiver can then compute age and
duplicate, which is what a "lost message" event needs.

**P2 — a decoder.** `PartialAction.from_dict` (or a `model_validator(mode="before")`
that accepts `[start, stop, step]` and a float list), so the dump round-trips;
one test asserting `PartialAction.from_dict(json.loads(json.dumps(p.model_dump())))
== p` for the five types. This turns the debug format into a schema and is
the precondition for any consumer.

**P3 — one writer.** When the coordinator has a bridge, it is the only writer:
sub-agents do not call `act` (they leave their command where the coordinator
can read it — ideally `Agent.tick()` returns it); when sub-agents own their
bodies, the coordinator does not call `act`. Alongside, fix `_safe_agent_tick`:
promote IDLE → RUNTIME when a tick is about to run, and never promote
SAFE_STOP (route re-arming through `clear_stop()`, which is the DEP-080 path).

**P4 — the rate contract.** A sub-agent's period is its own: the coordinator
skips `tick()` for a slot whose period has not elapsed (one field:
`slot.due(clock)`), or the coordinator's frequency is set to
`min(slot.frequency)` at construction. Then a 143 Hz fleet becomes the 100 Hz
the configs declare, and the chunk cursor's tick count means seconds again.

**P5 — the transport.** One publisher per topic, four topics, the QoS table in
§4.1, the same `BodyBridge` port, and a body driver that subscribes to
`full_action`/`safe_action` and enforces "one writer" by construction. Only
now is the ROS 2 graph in the architecture implementable; it is not a
prerequisite for P0–P4.

**Rules**

- **R1 — a message is a value plus a header plus a profile.** If two
  components need the same thing, they need all three parts, not the object.
- **R2 — a dump that cannot be loaded is not a schema.** Every message type
  that crosses a boundary gets a round-trip test.
- **R3 — one body, one writer per DOF.** Arbitration is a design decision
  (owner, epoch), not the last call in the tick.
- **R4 — a declared frequency is a contract the loop must honour**; if a
  caller drives a component, the caller owns the difference.
- **R5 — a state topic is latched, an event topic is not.** FSM phase is
  transient-local; a partial is keep-last-1 best-effort.
- **R6 — a drop is an event.** Any queue that can drop counts its drops and
  exposes the count (the ROS 2 "message lost" callback event is the model).
- **R7 — re-arming a safety latch goes through the safety layer's own API**
  (`clear_stop()`), never by writing a mode.

---

## 6. Registered defects

| id | one line |
|---|---|
| **DEP-081** | `Coordinator.boot()` leaves sub-agents IDLE and `_safe_agent_tick` promotes only modes outside `("runtime","idle")` — "not runtime ⇒ runtime": IDLE is never ticked (0 sub-agent acts), SAFE_STOP is re-armed to RUNTIME; `Coordinator.run()` writes one zero per tick to the body (157/s measured, 0 sub-agent acts) |
| **DEP-082** | `_extract_command` reads `soma._last_command`, which only the no-bridge `soma.act()` path writes: with a body bridge attached every partial is zeros, the merged `FullAction` is zeros, and the coordinator writes it last to the shared bridge — 3 acts per tick, last write 0.0, sub-agents' 0.5 overwritten |
| **DEP-083** | no command message carries a tick, clock, sequence or phase (only `FSMStateSnapshot.tick_count`, whose `snapshot()` has 0 production callers), and `model_dump()` is one-way — `PartialAction(**json.loads(json.dumps(dump)))` raises on `dof_slice`; identical ticks are byte-identical payloads, so a drop cannot be distinguished from a repeat |
| **DEP-084** | `MessageBus` is the only transport object, has 0 production importers, no QoS attribute, drops at depth 100 with no counter (`50/150` dropped) and skips the subscriber for a dropped message, and spawns one un-awaited task per delivered message per subscriber |
| **DEP-085** | the coordinator's 5 ms loop drives sub-agents at 143 Hz (1.43× their declared 100 Hz) — `config.reflex.frequency_hz` is not honoured by the caller; under DEP-073's tick-counted chunk cursor the 1 Hz plan lasts 0.70 s instead of 1.0 s |

---

## 7. Roadmap and exit question

- **Exit question for P0**: on one coordinator tick with both sub-agents
  forced to RUNTIME and a bridge attached, does `CommandPlaneReport` show
  `writers 2`, `act_calls 3`, `last_write_norm 0.0`, `partials_from_ticks 0`,
  `merged_from_fallback true`? Predicted yes (measured in cell C: 3, 0.0).
  And on a tick where both sub-agents are IDLE: `act_calls 1`, `executed 0`.
- **Exit question for P3**: with the coordinator as sole writer, does one tick
  produce exactly one `act` on the body bridge, carrying the concatenation of
  the sub-agents' 0.5 commands (`full_action_norm 0.5`)? Predicted yes, and it
  is the first configuration in which the merge and the body agree.
- **Exit question for P4**: after the period check, is a sub-agent's measured
  tick rate within 10 % of 100 Hz under a 200 Hz coordinator? Predicted yes.

---

## 8. What this probe did not do / negative results

- No ROS 2, no DDS, no rclpy on the image: the QoS table and the latency
  claims are sourced, not measured. Replacing the pipe with a real DDS
  round trip would add discovery, CDR and thread hops; the pipe is a *floor*
  for the crossing cost, not the DDS cost.
- The fleet uses `MockBridgeAdapter` (cheap, in-process). The 0.34 ms tick
  cost is a floor; with a real bridge the tick cost would be dominated by
  `perceive`/`act` I/O, not the merge.
- The stop-latch arm sets the mode directly rather than through
  `SafetyGovernor.emergency_stop()`; the mode is what `_safe_agent_tick`
  reads, so the result is the same, but the governor's own latch state was
  not exercised.
- Only the `PRIORITY` merger was exercised; weighted-average and nullspace
  build their `FullAction` the same way (`_extract_command` is shared), so
  the zeros finding is merger-independent, but it was not measured for all
  three.
- No multi-host anything. No attempt to measure the 200 Hz VLA claim under a
  real policy; direction 16 already measured a 25 ms policy taking the loop to
  24 Hz.
- The "drop is not an event" finding is about `MessageBus`, which nothing
  calls. It is a warning about the candidate, not a live bug.

---

## 9. Literature

1. **OMG, Data Distribution Service (DDS) v1.4** — the DCPS model: reliability
   (best-effort/reliable), history (keep-last N / keep-all), durability,
   deadline, liveliness. The vocabulary the framework's bus lacks.
2. **ROS 2 Documentation, "Quality of Service settings" (Humble)** —
   https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html —
   the policy list and the compatibility rule (a publisher's offer must be at
   least the subscriber's request, or no connection is made).
3. **MathWorks ROS Toolbox, "Manage Quality of Service Policies in ROS 2"** —
   the eight policies (History, Depth, Reliability, Durability, Deadline,
   Lifespan, Liveliness, LeaseDuration) and the per-RMW callback events
   (Incompatible QoS, Deadline Missed, Liveliness Changed, **Message Lost**);
   Fast DDS supports all four, Cyclone DDS not Message Lost. The event table
   is the contrast with `MessageBus`'s silent drop.
4. **ROS 2 Design, "Zero Copy via Loaned Messages" (2020)** —
   https://design.ros2.org/articles/zero_copy.html — zero-copy needs the
   client library to loan message memory; cross-process zero-copy is
   shared-memory middleware (RTI Connext Micro, iceoryx).
5. **ROS 2 Documentation, "Setting up efficient intra-process communication"**
   — zero-copy only between nodes in one process, with `unique_ptr` handoff;
   a `ConstSharedPtr` subscriber promotes to a shared immutable object; across
   processes the copy returns.
6. **Macenski, Soragna, Carroll, Ge, "Impact of ROS 2 Node Composition in
   Robotic Systems"** (arXiv:2305.09933, 2023) — composition into one process
   is the performance lever (CPU, latency, goodput on Humble); the
   composition-vs-topic trade is the same one as "N contexts over shared
   weights".
7. **Kronauer, Pohlmann, Matthé, Smejkal, Fettweis, "Latency Analysis of ROS2
   Multi-Node Systems"** (arXiv:2101.02074, 2021) — end-to-end latency depends
   strongly on the DDS middleware; ROS 2 adds up to **50 % latency overhead**
   over raw DDS; localhost may use shared memory and intra-process comms.
8. **Zhang, Yu, Ha, Peña Queralta, Westerlund, "Comparison of Middlewares in
   Edge-to-Edge and Edge-to-Cloud Communication for Distributed ROS 2
   Systems"** (J Intell Robot Syst 110, 162, 2024; arXiv:2309.07496) —
   CycloneDDS wins on Ethernet, Zenoh on Wi-Fi/4G; CPU cost and security
   overhead discussed. Middleware choice is a deployment variable.
9. **Casini, Blaß, Lütkebohle, Brandenburg, "Response-Time Analysis of ROS 2
   Processing Chains Under Reservation-Based Scheduling"** (ECRTS 2019,
   LIPIcs vol. 133) — the timing of a ROS 2 chain is analysable only with the
   executor model and the callback graph; a topic is a scheduling constraint.
10. **Blaß, Casini, Bozhko, Brandenburg, "A ROS 2 Response-Time Analysis
    Exploiting Starvation Freedom and Execution-Time Variance"** (RTSS 2021,
    pp. 41–53) — tighter analysis; the same point: rates and executors, not
    the wire, decide whether deadlines hold.
11. **ros2_control, "Controller Manager" documentation** —
    `update_rate` default **100 Hz**, described as the real-time loop that
    "reads states from hardware, updates controllers and writes commands to
    hardware"; publishes execution-time/periodicity statistics on
    `~/statistics`; lifecycle `~/activity` published with **transient local**
    QoS. The three practices in §4.2.
12. **ros2_control, "Different update rates for Hardware Components"** —
    per-component rates are supported and documented; the alternative to one
    loop driving everything.
13. **Choi, Lee, Park, "When Discovery Becomes a Storm: A ROS 2 Discovery
    Model for Wireless Robotic Networks"** (arXiv:2608.02242, 2026) — DDS
    participants must discover each other *before* data flows; delay-triggered
    retransmission is self-reinforcing; 1,350 runs over 90 topologies; a
    response-aware discovery policy cuts mean completion time 25.3–39.7 %.
    Startup is a separate phase from the loop.
14. **ros2probe (arXiv:2606.10746)** — non-intrusive observability of the
    discovery graph (within 0.5 % of unobserved); the monitoring layer a
    separate process boundary needs.
15. **Lamport, "Time, Clocks, and the Ordering of Events in a Distributed
    System"** (CACM 21(8), 1977) — order across a boundary is only as good as
    the explicit logical clock you carry.
16. **Hoare, "Communicating Sequential Processes"** (CACM 21(8), 1978) —
    "do not communicate by sharing memory; share memory by communicating":
    the design rule the framework violates by reading `soma._last_command`.
17. **ROS 2 message header design** (`std_msgs/msg/Header`: `stamp`,
    `frame_id`) — the idiom: every message that can be delayed carries its
    own time and its frame.
18. **Directions 15 and 16 of this research programme** — the loop's period is
    `work + sleep`; the tick ceiling is the tick period; a 25 ms policy blocks
    the loop. The measured rate ceiling this direction re-derives from the
    coordinator side.

---

## 10. Reproducibility

```bash
python examples/transport_probe.py                 # all four cells, ~2.5 s
python examples/transport_probe.py --json          # machine-readable
python examples/transport_probe.py --cell C        # one cell
python -m pytest tests/test_transport_probe.py -q  # 35 tests, ~2 s
```

Key readings to compare against after P0–P4 land: `message_bus_importers []`,
`ros2_files ["isonome/cli.py"]`, `types_with_a_stamp ["FSMStateSnapshot"]`,
`roundtrip_ok false`, `payload_bytes {"dof_7": 257, "dof_14": 405,
"dof_32": 783}`, `modes_after_coordinator_boot ["idle","idle"]`,
`sub_agents_that_executed_as_booted 0`, `forced_acts 3`,
`forced_act_norms {a: 0.5, b: 0.5, coord: 0.0}`, `last_write_is_zero true`,
`stop_latch_survives_coordinator_tick false`, `no_bridge_full_action_norm
0.5`, `sub_agent_tick_hz_under_coordinator 143.1`, `bus_dropped 50`,
`bus_has_drop_counter false`, `bus_qos_attrs []`, `pipe_roundtrip_us 0.9`.

---

## 11. Assessment

**What the direction buys.** Gap §7 was one sentence — "No ROS2 integration
anywhere" — and the obvious conclusion was "write a ROS 2 node". The
measurement says the node is not the problem. The command plane has no
message (no stamp, no decoder: DEP-083), no owner (two writers, the last one
zeros: DEP-082), no rate contract (a 200 Hz coordinator drives 100 Hz agents
at 143 Hz: DEP-085), and its fleet loop does not tick its agents at all
(DEP-081) — and the only transport object has no caller and cannot report a
drop (DEP-084). That ordering matters: a ROS 2 bridge built on the current
objects would publish zeros at 143 Hz with no header and no drop counter.
It also produces a clean negative result: the crossing itself costs
microseconds.

**Where it is weak.** The strongest results (DEP-081, DEP-082) are defects in
the existing `Coordinator` reachable only with a bridge attached and modes
forced — i.e. a path the framework's own tests do not exercise, so they are
true but on the edge of the shipped surface. There is no ROS 2 measurement
anywhere in this report: every middleware number is quoted. Cell D's
sub-agent rate (143 Hz) is noisy (140–143 across runs) because it is a
`sleep(5 ms)` loop; the ratio > 1 is robust, the exact figure is not. The
payload-size argument is minor. And the design sketch's P3 has a real design
choice inside it (coordinator-owned vs agent-owned actuation) that the
research cannot make — it can only name the candidates and their measurements.

**Rating.** 4/5 as a framework research note — it closes the last pairing of
`architecture-gaps`, turns a one-line claim into five registered defects, and
each defect is reachable from a single probe cell. ★★☆ as a workshop paper —
the transferable claim ("a command plane needs a header, an owner and a rate
contract, and here are the three ways a fleet loop gets them wrong") is real
but the evidence is one Python codebase; the ROS 2 numbers are quoted, not
measured. ◆◆◇ — rules R1–R7 generalise to any in-process multi-writer command
plane, and the negative result (crossing is cheap) is a useful correction for
anyone who assumes the transport is the expensive part.

**Next**: P0 `CommandPlaneReport` (read-only, one class, the DEP-072 pattern),
then P3's ownership decision and the `_safe_agent_tick` mode fix, then P1's
`tick` field and P2's decoder. P4 and P5 after that. The transport stays last
on purpose.
