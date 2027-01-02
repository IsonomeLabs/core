# Direction 15: Does the reflex path have a deadline?

- **Date**: 2027-01-02 (role C, framework research branch)
- **Probe**: `examples/reflex_deadline_probe.py` (5 cells, read-only, ~1.8 s)
- **Tests**: `tests/test_reflex_deadline_probe.py` (34)
- **Registered**: DEP-072 … DEP-076
- **Quality**: 4/5 · **Publishability**: ★★☆ · **Contribution**: ◆◆◇

## 0. The question, in one line

The architecture claims a reflex layer at **1 kHz on a dedicated CPU thread** with
joint-limit clamping, velocity limits and an emergency stance
(`architecture-gaps.md` §8). The code has a `ReflexLayer` with a 100 Hz
`tick_period` and a `SafetyEnforcer` that clamps positions. So: **what deadline
does the reflex path actually have, who measures it, and what happens on a
miss?** The answer measured here is: no deadline is declared anywhere that a
running component reads, no counter records a miss, the interpolated stream the
reflex layer produces is thrown away except for its first command, there is no
rate bound, and the one device designed to watch the deadline has no caller and
cannot actuate its stop.

## 1. What was measured

### 1.1 The loop (cell A): the period is work + sleep, and nothing counts the slip

`Agent.run` is a `while` loop of `await self.tick(); await asyncio.sleep(self.reflex.tick_period)`.
`tick_period` is `1 / 100.0 = 0.01 s`. The sleep is **unconditional and
post-hoc**, so the real period is `T = W + 0.01`, where `W` is everything the
tick did, including `await self.jepa.deliberate(...)` — the VLA inference.

Measured on this machine (`Agent` with `bridge=engine:"none"`, URDF
`examples/robot_arm.urdf`, fallback policy):

| quantity | value |
|---|---|
| declared tick period | 0.01 s (100 Hz) |
| idle tick work (fallback zero policy) | 1.3–1.8 ms |
| JEPA `deliberate()` made to take | 25.0 ms |
| tick work with slow JEPA | 26.4–33.7 ms |
| loop period | 37.4–47.6 ms |
| effective rate | **23.5–25.1 Hz** (target 100 Hz) |
| slip per period | ~30 ms |
| counters named deadline/overrun/miss/slip/latency/budget on `Agent` or `ReflexLayer` | **[]** |

There is no `tick_period` arithmetic in `run()` (a source check in the tests
asserts `deadline`, `overrun` and `slip` do not appear). A tick that takes longer
than its period does not produce an overrun event, a skip, a logged warning or a
changed cadence: it simply lengthens the next period by the amount of the
overrun, forever.

### 1.2 Interpolation and execution (cell B): 400 commands computed, 1 executed

`ReflexLayer.process()` runs `ActionInterpolator(control_freq=100, policy_freq=1)`
(`ratio = 100`) and then `SafetyEnforcer.enforce` on every interpolated command.
For a 5-waypoint chunk:

| quantity | value |
|---|---|
| ratio | 100 |
| emitted commands | **400** |
| flat expectation (`chunk_len × ratio`) | 500 |
| missing | 100 |
| last emitted command | **3.99** (waypoint 4 of 5: `[0,1,2,3,4]`) |
| reaches the last waypoint | **false** |
| interpolation cost, 5-waypoint chunk | 4.2–5.5 ms (median) |
| interpolation cost, 16-waypoint chunk at default 1 Hz policy | **14.6–15.4 ms** (1500 commands) |
| same 16-waypoint chunk at 10 Hz policy | 1.4 ms (ratio 10, 150 commands) |
| `act()` calls per tick | 1 |
| commands executed per tick | **1** of 400 (0.25 %) |

Two separate things are wrong here:

1. **`ActionInterpolator` never emits the end of a segment.** The loop is
   `for i in range(n-1): for step in range(ratio): alpha = step/ratio`, so
   `alpha ∈ [0, 1)`; the last waypoint is never produced and each chunk emits
   `(n-1)·ratio` commands, not `n·ratio`. A 5-waypoint chunk's final command is
   lost; the next waypoint is only reached at `alpha = 0` of the following
   segment. (Measured: values 0.00 … 3.99, never 4.00.)
2. **The stream is computed and discarded.** `Agent._async_act` executes
   `safe_commands[0]` only ("For now, execute the first command in the
   interpolated chunk. In a real system, this would stream at control frequency"
   — the comment is in the source). There is no cursor, no buffer, no index.
   Every tick re-interpolates `(n-1)·100` commands and sends the first one: the
   `alpha = 0` sample of the current chunk, i.e. the chunk's **first waypoint**.
   Action chunking therefore does not do anything in the running loop: the plan
   is re-derived every tick and only its first action is ever commanded.

### 1.3 Rate limit (cell C): the clamp is a box, not a bound on change

`SafetyEnforcer.enforce()` clones the command, `torch.clamp`s it to
`JointLimits` **only if `command.shape == lower.shape`**, and returns
`SafeMotorCommand(was_clamped=…)`. Measured:

| quantity | value |
|---|---|
| consecutive commands `[-1,-1]` → `[+1,+1]` (limits ±1) | both pass, delta **2.0** |
| `was_clamped` on both | `[false, false]` |
| state on the enforcer instance (`__dict__`) | empty — stateless, no previous command |
| command with mismatched dof (4 × 5.0, limits 2-wide) | passes **unclamped**, `was_clamped false` |
| `ReflexConfig` fields | `frequency_hz`, `max_latency_ms`, `control_freq_hz`, `policy_freq_hz` |
| any velocity/rate bound in config | **none** |
| files in `isonome/` mentioning `velocity_limit`/`max_velocity`/`rate_limit`/`max_delta`/`joint_velocity` | **0** |
| interpolated stream step (before it is discarded) | 0.02 per control step |

The interpolated stream is smooth by construction (0.02 per step), which is the
part of the reflex design that works. But it is discarded (§1.2): the executed
stream is `chunk[0]` from successive ticks, and two successive ticks may differ
by the full range with no rate check and `was_clamped false`. The position box
is also skipped **silently** when the dof does not match — the failure mode is
"no clamp, no flag", which is worse than the missing velocity limit because the
safety function does not report that it did not run.

### 1.4 The watchdog (cell D): zero readers, zero callers, wrong interval, broken stop

`ReflexConfig.max_latency_ms = 10.0` is declared. `isonome/safety/reflex_watchdog.py`
implements `ReflexWatchdog(max_latency_ms=10.0)` with `record_tick()`, `check()`
and `emergency_stop()`. Measured:

| quantity | value |
|---|---|
| `max_latency_ms` mentioned in `isonome/` outside `core/config.py` | only `isonome/safety/reflex_watchdog.py` (its own constructor default) |
| callers of `ReflexWatchdog` in the package | **[]** (only the re-export in the deprecated `isonome/safety/__init__.py`) |
| `check()` immediately after `record_tick()` | `true` |
| `check()` 20 ms after `record_tick()` | `false` |
| `emergency_stop()` | raises **`ValidationError: 1 validation error for MotorCommand`** (field `command` required) |
| `is_emergency` after the failed call | `true` (the flag is set before the raise) |

`check()` computes `time.monotonic() - self._last_reflex_time`, i.e. **the time
since the last `record_tick()`** — an interval, not the latency of a tick. If
`record_tick()` is called at the start of a tick and `check()` at the end, it
measures work time (latency); if `record_tick()` is called at the end of a tick
and `check()` later (the more natural reading of a watchdog in a loop), a healthy
100 Hz loop has a 10 ms interval and would be at or over the 10 ms budget by
construction. The API does not say which one it is, and nothing calls either
method, so the ambiguity has never had to be resolved.

`emergency_stop()` calls `MotorCommand(emergency_stop=True)`; `MotorCommand` has
one field (`command`) and no `emergency_stop` (that field exists only on the
deprecated `LegacyMotorCommand`). So the only actuator a deadline miss would
use raises on construction. The module also lives in `isonome.safety`, which
emits `DeprecationWarning: isonome.safety is deprecated in v0.2` on import.

### 1.5 E-stop (cell E): two classes with one name; the governor's stop does not stop

`isonome/core/layers/reflex.py` defines `EmergencyStop(Exception)`;
`isonome/core/safety.py` defines a second `EmergencyStop(Exception)`.
`Agent.run` imports the `safety` one and catches `except EmergencyStop:`.
Measured:

| quantity | value |
|---|---|
| `reflex.EmergencyStop is safety.EmergencyStop` | **false** |
| `issubclass(reflex.EmergencyStop, safety.EmergencyStop)` | **false** |
| `reflex.kill(); reflex.process(...)` | raises `EmergencyStop` (reflex module) |
| caught by `Agent.run`'s handler (isinstance of safety class) | **false** — the exception escapes `run()` |
| `SafetyGovernor.emergency_stop()` (mode → `SAFE_STOP`, `reflex.kill()`) during a 0.12 s `run()` at tick 2 | loop made **11 tick calls**, **0 acts after the stop**, **no zero command sent**, mode during run `safe_stop` |
| mode after `run()` returns | **`idle`** (the `finally: shutdown()` overwrites `SAFE_STOP`) |
| loop stopped | **false** |

A reflex kill raises an exception the loop does not catch: the `finally` shuts
down and `run()` re-raises to its caller, ending in mode `idle` — indistinguishable
from a clean shutdown. The governor's path is quieter and worse in its own way:
the loop keeps calling `tick()` at 100 Hz; `tick()` returns immediately because
`can_execute()` is false; no command is sent to the body; the mode is reset to
`idle` when the loop ends. An emergency stop neither sends a zero command nor
stops the loop — it makes the loop idle instead of acting.

### 1.6 Claim vs measured

| Architecture claim (§8/§9) | Measured |
|---|---|
| Reflex at 1 kHz on a dedicated thread | 100 Hz nominal, single asyncio loop, effective 25 Hz with a 25 ms policy |
| Joint-limit clamping | Yes, but stateless, position-only, silently skipped on dof mismatch |
| Velocity limits | None (0 tokens, no config field) |
| Emergency stance | None; `EmergencyStop` is an exception class that the loop does not catch |
| Deadline / watchdog | `max_latency_ms` has no reader; `ReflexWatchdog` has no caller and a broken stop |
| Stream at control frequency | 400 interpolated, 1 executed; last waypoint never emitted |

## 2. Method

`examples/reflex_deadline_probe.py` runs five cells and prints JSON:

- **A** builds the real `Agent` with `bridge=BridgeConfig(engine="none")` and
  `examples/robot_arm.urdf`, boots it, measures one idle tick, then replaces
  `jepa.deliberate` with a 25 ms sleep wrapper and measures five
  `tick(); sleep(tick_period)` iterations (the exact `Agent.run` body), plus
  scans `dir(agent)` / `dir(agent.reflex)` for deadline-ish counters;
- **B** drives `ReflexLayer.process` on a 5-waypoint chunk, checks the emitted
  values, the cost at 5- and 16-waypoint chunks (policy 1 Hz and 10 Hz), and
  counts what a real `Agent.tick()` sends to `soma.act` when `jepa.deliberate`
  returns a 5-waypoint chunk;
- **C** calls `SafetyEnforcer.enforce` on consecutive commands and on a
  dof-mismatched command, and greps the package for velocity-bound tokens;
- **D** reads the config field's mentions, the watchdog's callers, exercises
  `record_tick`/`check` at 0 and 20 ms, and calls `emergency_stop()`;
- **E** compares the two exception classes, triggers `reflex.kill()`, and runs
  the real `Agent.run(duration_s=0.12)` while calling
  `agent.safety.emergency_stop()` on the second tick, counting ticks, acts and
  the mode.

All checks are read-only. Counts are exact; timing values are single-machine
medians and are used only where a bound is obvious (25 ms sleep ≥ 25 ms work).
The probe is ~1.8 s.

## 3. Deep analysis

### 3.1 A period that is work plus sleep has no overrun, by construction

The fixed-priority periodic task model (Liu & Layland 1973) assumes each task's
worst-case execution time `C` is bounded and `C < T`; utilisation `C/T` then
determines schedulability and response time. `Agent.run` makes no such
assumption available: the period is defined as `W + T_nominal`, so `C < T` is
true whenever the loop terminates, and yet the rate is entirely determined by
`W`. The controller sees a sampling interval that varies with the time the
policy took, `T_k = W_k + 0.01`.

This is not a small style point. A fixed-gain discrete controller designed for
100 Hz is, at 25 Hz with a varying interval, a different controller: the
sampling-time jitter literature treats execution-time error as scaling the
discrete dynamics (Schwarzmann & Käser 2025, "jitter effectively scales the
system matrices"), and the jitter-margin result (Cervin et al. 2004) shows that
the tolerable jitter is a function of the deadline and the delay — you cannot
compute a margin without a declared deadline and WCET. Here there is neither:
`max_latency_ms` is not read, the loop does not measure `W`, and the only
"deadline" in the system is the nominal period, which the sleep makes
tautological.

The systematic consequence is that **any slow tick is invisible**. In the
probe, `deliberate()` takes 25 ms and the loop runs at 25 Hz; if it took 250 ms
the loop would run at ~3.8 Hz and nothing in the framework would record, log or
react to that. The architecture's "1 kHz dedicated thread" is not a target that
has been missed; it is a target that was never implemented, and the code has no
place where missing it would be visible.

### 3.2 Chunking without a cursor: the plan is computed and thrown away

Action chunking (ACT, Zhao et al. 2023; Diffusion Policy, Chi et al. 2023) is a
contract between two clocks: a policy produces a horizon of `n` waypoints at a
low frequency, and an executor plays those waypoints at a high control frequency
and re-plans when the chunk runs out or when new observations arrive. The
crucial object in the contract is **the cursor** — some state remembering which
waypoint is next and how much of the chunk's time has elapsed. That object is
what lets a 1 Hz policy drive a 100 Hz controller without pausing at chunk
boundaries (the latencies at chunk boundaries are exactly what RTC, Black et al.
2025, addresses by generating the next chunk while executing the current one).

The framework has the interpolator (the producer of a 100× stream) and no
cursor. `Agent._async_act` picks `safe_commands[0]` — always the first sample,
`alpha = 0`, of the current chunk. So:

- the interpolated stream never reaches the body: 400 computed, 1 sent (0.25 %),
  and the source comment says so ("In a real system, this would stream at
  control frequency");
- the executed command is the chunk's first waypoint, re-computed every tick: if
  the policy is deterministic, it repeats the same first action; if the policy is
  stochastic, the agent samples a fresh plan and takes one step of it — i.e.
  behaviour is a sequence of independent first steps, with no temporal
  consistency. "Chunking" contributes nothing;
- the interpolator's last-waypoint omission is a second, smaller bug that would
  matter once a cursor exists: a 5-waypoint chunk ends at command 3.99 on waypoint
  4 and never commands 4.0.

The cost side is measurable: the interpolator emits `ratio·(n-1)` commands and
runs `SafetyEnforcer` on each. At the default 1 Hz policy / 100 Hz control ratio
a 16-waypoint chunk is 1500 commands, 14.6–15.4 ms of pure interpolation in a
tick whose declared budget is 10 ms — and 1499 of those commands are then
discarded. The work is proportional to the horizon, not to the horizon actually
used. Budgeting this work (or streaming from a cursor at control rate, one
interpolated step per tick) turns `O(ratio·n)` per tick into `O(1)`.

### 3.3 A box is not a rate bound

`torch.clamp` enforces `lower ≤ q ≤ upper` on each sample. That is a
**state-constraint** check: it says the command is inside the joint range, not
that the motion is admissible. Two consecutive commands `-1` and `+1` are both
inside the box and the sample-to-sample change is 2.0 in one control step —
which at 100 Hz is a 200 rad/s command, i.e. an unbounded velocity. Because the
enforcer holds no previous command (`__dict__` is empty), it cannot see the step:
`was_clamped` is false on both.

Real robot safety treats position limits, speed limits and force limits as
different functions with different sensors and different standards (ISO 10218-1
speed limits; ISO/TS 15066 power and force limiting). A position clamp is a
sanity bound on the *set-point*, not a velocity limit; a controller that can
jump inside the box is unconstrained in exactly the dimension that hurts.

The dof-mismatch finding is the sharper one: the clamp has a guard
`if command.shape == lower.shape` with no else and no flag. A 4-dof command
against 2-wide limits passes at 5.0 with `was_clamped false`. A safety function
that fails open and reports success is worse than an absent one; the probe pins
this behaviour, and the fix is small (compare dof, raise or refuse rather than
skip).

### 3.4 A safety device that is not connected, measures the wrong quantity, and cannot actuate

`ReflexWatchdog` is the framework's only deadline device. It fails in three
independent ways, and any one would be enough to disable it:

1. **Unreached.** No module imports it; `ReflexConfig.max_latency_ms` appears
   only in its own constructor default. The config field is a declaration about a
   check that does not exist.
2. **Wrong quantity.** `check()` measures `now - last_reflex_time`, the interval
   since `record_tick()` — a period if `record_tick()` is at the end of a tick, a
   latency if it is at the start. Both are defensible APIs; the class does not
   distinguish them, and its docstring says "If Reflex misses its deadline" as if
   the two were the same. In the probe, `check()` returns True 0 ms after
   `record_tick()` and False after 20 ms — consistent with a period monitor and
   with an interval monitor, and the difference is the whole question.
3. **Broken actuation.** `emergency_stop()` constructs `MotorCommand(emergency_stop=True)`;
   `MotorCommand` requires `command` and has no `emergency_stop` field. It raises
   `ValidationError` — after setting `_emergency = True`. So a deadline miss
   would (if wired) flip the flag and crash the watchdog.

The module is also in the deprecated `isonome.safety` package (import warns). A
deadline device must be armed by the thing it watches — a start/end pair around
the work, with an explicit budget from the config — not an optional object that
callers may or may not use. The design principle: **a monitor that no component
is required to call is documentation, not a monitor.**

### 3.5 Two classes named `EmergencyStop`, one `except` clause

Python matches `except E` by class identity/subclass. `reflex.py` defines
`EmergencyStop(Exception)`; `safety.py` defines another. `Agent.run` imports
`EmergencyStop` from `isonome.core.safety` and catches that. When `reflex.kill()`
has been called, `reflex.process()` raises the reflex class: `isinstance(e, safety.EmergencyStop)`
is False, the handler does not run, and the exception leaves `run()` (after the
`finally` shuts layers down and resets the mode to `idle`). So the reflex-level
kill — the one path that actually stops commands — is the path the loop cannot
catch.

The governor path is the opposite failure: `SafetyGovernor.emergency_stop()`
sets mode `SAFE_STOP` and calls `reflex.kill()`. Then `tick()` returns early
(`can_execute()` false) and the loop keeps spinning: 11 tick calls in 0.12 s,
0 `act()` calls after the stop, no zero command ever sent, and mode reset to
`idle` by `shutdown()` at the end. An e-stop in this framework does not stop the
loop and does not command a safe state; it stops *doing* while the loop keeps
running. In functional-safety terms (ISO 13850, ISO 13849-1) an emergency stop
is a safety function with a required response time and a defined safe state; an
exception class is neither. The safe state here is "no command", which is only
safe if the body bridge fails to safe on silence — there is no such contract
anywhere in the tree.

### 3.6 Where this sits next to the other directions

- Direction 6 (safety-constrained autonomy) measured the equilibrium axis: a
  saturating integrator with a deadband relay and no Lyapunov function. This
  direction is the same question one layer down: the last loop before the body
  has no deadline, no rate bound and no safe state.
- Direction 14 (stale certification) established that a monitor must have a
  stated budget (`P(ever alarm | H0) ≤ α`) and a reader. The reflex deadline has
  neither: no budget is read, no reader exists, and no one is told.
- DEP-017 measured the equilibrium tick's plane separation (`consolidate` 99.5 %
  of a 1,000-entry tick). That is the *slow* loop's latency; the *fast* loop
  has the same problem in a more urgent form, because the policy call sits
  inside it: `tick()` awaits `jepa.deliberate()` before reflex, so the slowest
  operation is in series with the reflex path.

## 4. Cross-Domain Impact

### 4.1 Real-time scheduling

- **Fixed-priority / RM response-time analysis** (Liu & Layland 1973; Buttazzo,
  *Hard Real-Time Computing Systems*) assumes `C_i < T_i` and computes response
  time from `C` and the interference of higher-priority tasks. `Agent.run` is a
  self-suspending task whose period is defined as its own execution plus an idle
  delay, so its utilisation is `C/(C + T_nominal)` and never exceeds 1 — a
  property that hides every overrun by construction.
- **Overrun handling** (Buttazzo; the overload-characterisation literature)
  distinguishes skipping, aborting, and mode changes. The framework does none:
  it lengthens the period, which is the "let it slip" policy with no record.
- **Mixed-criticality** (Vestal 2007) separates tasks by criticality so that a
  low-criticality overrun does not starve a high-criticality task. Here the
  highest-criticality work (reflex) and the lowest (VLA inference) share one
  sequential loop and a single `await`, so the low-criticality call sets the
  high-criticality task's response time. A one-line `await` in the wrong place
  is the boundary violation.

### 4.2 Sampled-data control and jitter

- **Sampling-time jitter** acts like a scaling of the discretised dynamics
  (Schwarzmann & Käser 2025) and enters the Laplace-domain analysis as a
  frequency scaling. A loop whose period equals its own work has jitter
  proportional to work; a policy call whose latency varies with input length or
  batching makes the period input-dependent.
- **Jitter margin** (Cervin et al. 2004) defines how much time-varying delay is
  tolerable as a function of constant delay, and uses it to assign deadlines to
  control tasks. The framework has no deadline to assign and no measured
  constant delay, so the margin is undefined — this is the quantity to add, not
  to tune.
- **Zero-order hold vs linear interpolation**: the interpolator is the right
  shape (it produces a smooth stream at control rate), but it is a producer with
  no consumer. In sampled-data terms the framework computes the high-rate
  reference and then samples it at the low rate again (one sample per policy
  tick).

### 4.3 Action-chunking execution in robot learning

- **ACT** (Zhao et al. 2023) introduced action chunking with a transformer policy
  at 50 Hz and a controller playing chunks; **Diffusion Policy** (Chi et al.
  2023) re-plans at chunk boundaries. Both assume an executor that plays the
  chunk.
- **Real-Time Chunking** (Black, Galliker & Levine 2025, arXiv:2506.07339)
  addresses the pauses and out-of-distribution jerks at chunk boundaries caused
  by VLA latency: it generates the next chunk while executing the current one,
  freezing actions guaranteed to execute and inpainting the rest.
- **RRTC** (2026, arXiv:2612.44153) extends this to relative-action policies,
  where consecutive chunks have different anchor poses.
- The framework's gap is one level below all three: there is no executor that
  plays a chunk at all. Its interpolator is the "high-frequency" half without
  the cursor that RTC assumes; before freezing or inpainting a chunk, the loop
  first has to have a chunk cursor.

### 4.4 Functional safety

- **ISO 13850** (emergency stop) requires a stop function with a defined
  response time and safe state; **ISO 13849-1** assigns a performance level to
  a safety function from its structure and its response time relative to the
  machine's stopping time; **IEC 61508** is the general SIL framework. An
  exception class raised inside the control code is not a safety function: it
  can be swallowed, it has no monitored output, and it does not command the safe
  state.
- **ISO 10218-1** (industrial robots) has explicit speed limits; **ISO/TS 15066**
  (collaborative) has power-and-force limits. Position clamping is neither.
- The watchdog's structure — a separate monitor that can command a stop — is the
  right shape (a watchdog timer is a standard safety pattern) and fails here on
  wiring and actuation, not on architecture. That is the encouraging half: the
  fix is small and local.

### 4.5 ROS 2 real-time work

- A single asyncio loop is a single-threaded executor with one blocking
  callback. The ROS 2 real-time literature (Sobhani, Choi & Kim 2024,
  arXiv:2408.08440; the 2026 ROS 2 real-time survey, arXiv:2601.10722) is
  largely about exactly this: a priority-driven, multi-threaded executor with
  separate callback groups, so a slow callback cannot delay a fast one.
  `Agent.tick()` is the single callback group containing both.
- ROS 2 also supplies the missing vocabulary (`rclcpp` timers with a period and
  a callback that may overrun, `RCLCPP_WARN` on overrun, deadline QoS). The
  framework's architecture §7 already claims the ROS 2 topic graph; the real-time
  semantics of that graph are absent as well.

### 4.6 The framework's own seams

- `--cell A` numbers are the same shape as DEP-017's plane-separation finding
  (equilibrium 7.8 µs vs Mneme 3,555 µs), but in the layer that has the hardest
  deadline. The two should be fixed with the same primitives: an injected clock,
  a measured work time, a declared budget, and a report.
- Direction 13/14 fixed the calibrator's monitor and the read-path pin; the
  reflex path is where a monitor's output would have to matter most, and has
  the least instrumentation of the three.

## 5. Design sketch

Rules (each checkable):

- **R1** A period is not a deadline. A component that claims a deadline declares
  `(budget, measured work, overrun policy)` and exposes a counter.
- **R2** The loop's period is a schedule, not a remainder: sleep until the next
  deadline (absolute time), never `work + period`, and count the misses.
- **R3** A chunk is played by a cursor (`index`, `elapsed`), not sampled by
  `[0]`; the interpolator emits exactly `n·ratio` samples and includes the last
  waypoint.
- **R4** Safety functions are separate from the control arithmetic: a position
  clamp is not a rate limit; a rate limit is stateful (needs the previous
  command); a failed check must fail closed and say so (`was_clamped`, reason).
- **R5** A monitor must be armed by what it watches. A watchdog not called by
  the loop is documentation. The armed form is a start/end pair around the work
  with the budget from config.
- **R6** An emergency stop is one class, caught by the loop, which breaks the
  loop and commands the safe state (zero/brake) and reports the stop. It is not
  an exception that resets the mode to `idle`.
- **R7** Do not add threads or processes until R1–R6 exist; a dedicated 1 kHz
  thread with no deadline accounting is a second place to miss a deadline
  invisibly.
- **R8** Do not put the policy call in the reflex path; the slow loop must be
  able to be late without lengthening the fast loop's period.

Phases (smallest first, each read-only or additive):

- **P0 (read-only):** `ReflexDeadlineReport` — per tick `{tick, work_s, period_s,
  budget_s, overrun}` with an injectable clock, `overrun_count`,
  `max_work_s`; built from the existing loop without changing behaviour;
  `ReflexConfig.max_latency_ms` acquires its first reader. Exit question: with a
  25 ms JEPA and a 10 ms budget, does the report show `overrun true` on every
  slow tick and `overrun false` on idle ticks? Predicted yes (26.4–33.7 ms vs
  1.3–1.8 ms measured).
- **P1 (additive):** `ChunkCursor` — `next(chunk)` returning one command per
  control tick, `remaining`, `reset`; `_async_act` uses `cursor.next()` instead
  of `safe_commands[0]`; interpolator emits `n·ratio` including `alpha = 1`.
  Exit question: does a 5-waypoint chunk at 1 Hz / 100 Hz produce 500 executed
  commands over 500 control ticks ending at waypoint 4.0? Predicted yes.
- **P2 (additive, stateful):** `JointLimits` or `ReflexConfig` gains
  `max_velocity` (rad/s → per-tick delta); `SafetyEnforcer` keeps the previous
  command and clamps the delta; a dof mismatch raises/refuses instead of
  returning unclamped. Exit question: does a −1 → +1 step at 100 Hz clamp to the
  per-tick delta with `was_clamped true`? Predicted yes; and the 4-dof/2-limit
  case must not return `was_clamped false`.
- **P3 (behaviour):** one `EmergencyStop`; `run()` handles `SAFE_STOP` by
  breaking the loop and sending the zero command; watchdog armed around the
  reflex work (`record_tick()` start, `check()` end, budget from config); fix
  `ReflexWatchdog.emergency_stop()` to return a valid zero `MotorCommand` (or
  delete it in favour of the governor).
- **P4 (only after P0–P3):** a separate reflex cadence or thread, with its own
  deadline accounting from P0. Do not do P4 first.

Do not do: no threads for "1 kHz" before R1–R6; do not make the equilibrium
engine the deadline keeper; do not change `frequency_hz` defaults to hide the
overrun (raising the sleep makes the loop slower, not more periodic); do not fix
the interpolation by changing `ratio` to 1 (it would remove the interpolator);
do not use `max_latency_ms` as a TTL for the chunk cache (different object, DEP-070).

## 6. Registered defects

- **DEP-072** — `Agent.run` period is `work + sleep`, no deadline/overrun
  accounting; 25 ms JEPA → 25 Hz vs 100 Hz target; 0 deadline counters.
- **DEP-073** — interpolated stream discarded: 400 interpolated, 1 executed
  (0.25 %); last waypoint never emitted (`alpha ∈ [0,1)`); no chunk cursor;
  16-waypoint chunk costs 15 ms per tick.
- **DEP-074** — `SafetyEnforcer` has no velocity/rate bound (stateless; −1 → +1
  passes unclamped) and silently skips the clamp on dof mismatch (`was_clamped
  false`, command 5.0).
- **DEP-075** — `ReflexWatchdog`: 0 callers, in deprecated `isonome.safety`,
  `check()` measures an interval not a latency, `emergency_stop()` raises
  `ValidationError`; `ReflexConfig.max_latency_ms` has no reader outside it.
- **DEP-076** — `reflex.EmergencyStop` is not `safety.EmergencyStop`: a reflex
  kill escapes `Agent.run`; the governor's `SAFE_STOP` leaves the loop spinning
  (11 ticks in 0.12 s), sends no zero command, and `shutdown()` resets the mode
  to `idle`.

## 7. Roadmap and exit question

The direction's own exit question was: with a 25 ms policy, does the loop report
25 Hz rather than 100 Hz, and is there no counter? **Answered yes**: effective
23.5–25.1 Hz, period 37.4–47.6 ms, `deadline_counters_on_agent []`,
`deadline_counters_on_reflex []`.

The question the direction leaves for the implementation:
P0's exit question above (report alarms on slow ticks, silent on idle),
P1's (500 commands over 500 control ticks ending at 4.0), P2's (step clamped),
P3's (one class, loop breaks, zero command sent).

## 8. What this probe did not do / negative results

- **No real VLA.** The 25 ms JEPA is a `sleep` wrapper around the fallback
  `deliberate()` (which returns zeros). A real VLA's latency distribution
  (per-token, batched, GPU) was not measured; the 25 ms is a placeholder chosen
  to be obviously over the 10 ms budget. The finding is about the loop algebra,
  not about 25 ms.
- **No timing precision claim.** `idle_tick_ms`, `process_ms_*` and the loop
  periods are single-machine, containerised, CPU-torch numbers; they vary by a
  few ms with load. The tests pin counts and orderings, not timing tolerances
  beyond "work ≥ sleep" and "period ≥ work + 9 ms".
- **No ROS 2 executor.** No transport, no threads, no priority; the comparison
  to ROS 2 is literature-level, not measured here.
- **No motor/plant model.** The "rate limit" finding is about the command
  pipeline; there is no dynamic model in this probe, so we do not claim a
  stability consequence — only that the command may change by the full range in
  one step and that no component bounds it.
- **The interpolation cost at 16 waypoints (15 ms) is measured once**, on this
  machine, in one call; the 5-waypoint median is 3 runs. Treat the crossing of
  the 10 ms budget as "same order", not a precise threshold.
- **Negative result worth stating:** the pieces of a correct design are mostly
  present — an interpolator that produces a smooth control-rate stream, a
  config field for latency, a watchdog class with a stop action, a governor that
  sets `SAFE_STOP`. The failure is in the joins (no cursor, no reader, no
  caller, one wrong field, one wrong class). That makes the fix cheap, but it
  also means the architecture document's claim of hard real-time reflex is
  currently a claim about intentions.

## 9. Literature

1. Liu, C. L., Layland, J. W. (1973). *Scheduling algorithms for
   multiprogramming in a hard-real-time environment*. Journal of the ACM 20(1),
   46–61. — the periodic task model (`C < T`, utilisation), which `Agent.run`
   does not satisfy as a model (its period is defined from `C`).
2. Buttazzo, G. C. (2011). *Hard Real-Time Computing Systems: Predictable
   Scheduling Algorithms and Applications* (3rd ed.). Springer. — response-time
   analysis, overrun handling (skip/abort/mode change), the vocabulary this loop
   lacks.
3. Vestal, S. (2007). *Preemptive scheduling of multi-criticality systems with
   varying degrees of execution time assurance*. RTSS 2007. — criticality as a
   partition; the policy call and the reflex share one sequential loop here.
4. Cervin, A., Lincoln, B., Eker, J., Årzén, K.-E., Buttazzo, G. (2004). *The
   jitter margin and its application in the design of real-time control
   systems*. RTCSA 2004.
   https://retis.santannapisa.it/~giorgio/paps/2004/rtcsa04.pdf — the jitter
   margin as a function of constant delay; a deadline is a precondition for
   assigning it.
5. Schwarzmann, D., Käser, S. (2025). *On the effect of sampling-time jitter*.
   arXiv:2509.04199. https://arxiv.org/abs/2509.04199 — jitter as an affine
   scaling of the system matrices / a frequency scaling; execution-time
   inaccuracy changes the perceived plant.
6. Zhao, T. Z., Kumar, V., Levine, S., Finn, C. (2023). *Learning fine-grained
   bimanual manipulation with low-cost hardware* (ACT). arXiv:2304.13705.
   https://arxiv.org/abs/2304.13705 — action chunking with a transformer policy;
   the chunk is assumed to be played.
7. Chi, C. et al. (2023). *Diffusion Policy: Visuomotor policy learning via
   action diffusion*. arXiv:2303.04137. https://arxiv.org/abs/2303.04137 —
   re-planning at chunk boundaries, horizon as a design variable.
8. Black, K., Galliker, M. Y., Levine, S. (2025). *Real-time execution of action
   chunking flow policies*. arXiv:2506.07339.
   https://arxiv.org/abs/2506.07339 — RTC: VLA latency causes pauses and jerky
   chunk boundaries; generate the next chunk while executing the current one
   (freeze + inpaint). The executor-with-cursor this framework lacks.
9. Yu, A. et al. (2026). *Real-time action chunking for relative-action robot
   policies*. arXiv:2612.44153. https://arxiv.org/abs/2612.44153 — RRTC:
   anchor-pose inconsistency across chunks; assumes real-time execution exists.
10. Sobhani, H., Choi, H., Kim, H. (2024). *Timing analysis and priority-driven
    enhancements of ROS 2 multi-threaded executors*. arXiv:2408.08440.
    https://arxiv.org/abs/2408.08440 — executors, callback groups and
    priority-driven timing; one callback group per criticality.
11. *A survey of real-time support, analysis, and advancements in ROS 2*
    (2026). arXiv:2601.10722. https://arxiv.org/abs/2601.10722 — real-time
    executor and deadline-QoS context for the architecture's ROS 2 claim.
12. ISO 13850:2015 — *Safety of machinery — Emergency stop function — Principles
    for design* — a stop function with a defined response time and safe state.
13. ISO 13849-1:2023 — *Safety of machinery — Safety-related parts of control
    systems — Part 1: General principles for design* — performance level (PL)
    from structure and response time; a safety function must be able to complete
    within the machine's stopping time.
14. IEC 61508 (all parts) — *Functional safety of electrical/electronic/
    programmable electronic safety-related systems* — SIL, safe state, response
    time.
15. ISO 10218-1:2011 — *Robots and robotic devices — Safety requirements for
    industrial robots — Part 1: Robots* — explicit speed limits (separate from
    position limits).
16. ISO/TS 15066:2016 — *Robots and robotic devices — Collaborative robots* —
    power and force limiting; the class of limit a position clamp does not
    provide.

## 10. Reproducibility

```
cd /root/isonome-framework
python examples/reflex_deadline_probe.py --json          # 5 cells, ~1.8 s
python examples/reflex_deadline_probe.py --cell A        # one cell
python -m pytest tests/test_reflex_deadline_probe.py -q  # 34 passed
```

Reference values on the probe run (2027-01-02, python 3.11, torch 2.16.0+cpu,
container):

- A: `tick_period_s 0.01`, `idle_tick_ms 1.3–1.8`, `effective_hz 23.5–25.1`,
  `deadline_counters_on_agent []`, `deadline_counters_on_reflex []`
- B: `ratio 100`, `emitted 400`, `flat_expected 500`, `missing 100`,
  `last_emitted 3.99`, `reaches_last_waypoint false`, `process_ms_chunk16
  14.6–15.4`, `policy10hz.emitted 150`, `commands_executed_per_tick 1`,
  `executed_fraction 0.0025`
- C: `enforcer_step_delta 2.0`, `enforcer_was_clamped [false, false]`,
  `dof_mismatch_clamped false`, `dof_mismatch_command [5.0×4]`, `limits_dof 2`,
  `enforcer_has_previous_state false`, `velocity_limit_tokens []`
- D: `config_max_latency_ms 10.0`, `config_readers
  ["isonome/safety/reflex_watchdog.py"]`, `watchdog_callers []`,
  `check_immediately_after_record true`, `check_after_20ms_interval false`,
  `emergency_stop_error "ValidationError: ..."`, `is_emergency_after_failed_estop
  true`
- E: `same_class false`, `reflex_stop_is_safety_stop false`,
  `kill_raised "EmergencyStop"`, `caught_by_agent_run_handler false`,
  `safe_stop.tick_calls 11`, `acts_after_estop 0`,
  `zero_command_sent_after_estop false`, `mode_during_run_after_estop
  ["safe_stop"]`, `mode_after_run "idle"`, `stopped false`

## 11. Assessment

- **Quality: 4/5.** Five cells, all read-only, one of them a live e-stop
  exercise on the real loop; each finding is pinned by a test and has a named
  consumer (DEP-072 … DEP-076). The weakness is that the timing measurements
  are single-machine and the VLA latency is a sleep, not a model.
- **Publishability: ★★☆.** This is a systems/robotics engineering finding, not
  a new method: an architecture that claims a 1 kHz reflex thread and has a
  25 Hz single-loop default, no rate bound, and a watchdog with no caller. It
  would make a credible workshop/tooling note ("the joins of a real-time agent
  loop: five ways the deadline disappears"), not a main-track paper.
- **Contribution: ◆◆◇.** The value is the names: per-tick deadline versus
  nominal period, a chunk cursor as the missing object between a policy chunk
  and a control stream, rate vs position as different safety functions, and a
  monitor that must be armed by the loop it watches. All four generalise beyond
  this codebase, which is what makes them worth writing down.
- **What would raise it to 4/5:** a measured end-to-end latency budget on the
  real loop with a real VLA (P0), and a control experiment showing the executed
  stream before/after P1 (the cursor) on a plant.
