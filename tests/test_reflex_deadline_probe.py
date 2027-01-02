"""Tests pinning the measurements in ``examples/reflex_deadline_probe.py``.

Research direction 15 (does the reflex path have a deadline?): the layered
kernel claims a 1 kHz reflex layer on a dedicated thread with joint clamping,
velocity limits and an emergency stance.  The probe asks what deadline the
reflex path actually has, who measures it, and what happens on a miss.

These tests pin:

* the loop: ``await tick(); await sleep(tick_period)`` — period = work + sleep,
  a 25 ms JEPA turns the 100 Hz loop into ~25 Hz and no counter records it;
* interpolation: a 5-waypoint chunk emits 500 of 500 commands and reaches the
  last waypoint; the ``ChunkCursor`` plays one command per tick — 500 executed
  over 500 ticks ending on the last waypoint (DEP-073);
* rate limit: the default is still a stateless position box (−1 → +1 passes
  with ``was_clamped False``); ``JointLimits.max_velocity`` adds a stateful
  per-tick delta bound and a dof mismatch now raises ``DofMismatchError``
  (DEP-074);
* the watchdog: the class lives in ``isonome.core.safety``, ``Agent.tick``
  arms it around ``reflex.process`` against the 10 ms budget, the measured
  quantity is a latency, a healthy check is quiet, and a 20 ms reflex work
  fires once with a valid zero ``MotorCommand`` (DEP-075);
* e-stop: ``reflex.EmergencyStop`` is a different class from
  ``safety.EmergencyStop`` and ``Agent.run`` catches only the latter.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from examples.reflex_deadline_probe import (
    estop_cell,
    interpolation_cell,
    loop_cell,
    rate_limit_cell,
    watchdog_cell,
)

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def loop() -> dict:
    return loop_cell()


@pytest.fixture(scope="module")
def interp() -> dict:
    return interpolation_cell()


@pytest.fixture(scope="module")
def rate() -> dict:
    return rate_limit_cell()


@pytest.fixture(scope="module")
def watchdog() -> dict:
    return watchdog_cell()


@pytest.fixture(scope="module")
def estop() -> dict:
    return estop_cell()


# ---------------------------------------------------------------------------
# cell A — the loop
# ---------------------------------------------------------------------------


class TestLoop:
    def test_tick_period_is_10ms(self, loop: dict) -> None:
        assert loop["tick_period_s"] == pytest.approx(0.01)
        assert loop["target_hz"] == pytest.approx(100.0)

    def test_slow_jepa_enters_the_work_time(self, loop: dict) -> None:
        assert loop["slow_jepa_ms"] == pytest.approx(25.0)
        assert all(w >= 25.0 for w in loop["work_ms"])

    def test_period_is_work_plus_sleep(self, loop: dict) -> None:
        assert loop["period_exceeds_sleep_s"] is True
        for work, period in zip(loop["work_ms"], loop["periods_ms"]):
            # measured seconds are ~ work + 10 ms sleep, with scheduler slop.
            # The upper bound is loose on purpose: one GC pause or a busy host
            # adds tens of ms to a single period (measured 56.86 ms for a
            # 31.34 ms work tick on a loaded sandbox).  The pin is that the
            # period tracks the work — not a hard deadline.
            assert period >= work + 9.0
            assert period <= work + 40.0

    def test_effective_rate_collapses(self, loop: dict) -> None:
        assert loop["effective_hz"] < 40.0
        assert loop["effective_hz"] > 15.0
        assert loop["slip_ms_over_period"] > 10.0

    def test_deadline_counter_exists(self, loop: dict) -> None:
        assert loop["deadline_counters_on_agent"] == ["deadline"]
        assert loop["deadline_counters_on_reflex"] == []

    def test_report_flags_every_slow_tick_as_overrun(self, loop: dict) -> None:
        assert loop["budget_s"] == pytest.approx(0.01)
        assert loop["slow_ticks"] == 5
        assert loop["slow_overrun_flags"] == [True] * 5
        assert loop["slow_overrun_count"] == 5
        assert loop["overrun_count"] == 5
        assert loop["max_work_s"] >= 0.025

    def test_idle_tick_is_not_an_overrun(self, loop: dict) -> None:
        assert loop["idle_overrun"] is False
        idle = loop["idle_report"]
        assert idle["overrun"] is False
        assert idle["period_s"] is None  # first tick has no previous start
        assert idle["budget_s"] == pytest.approx(0.01)
        assert idle["work_s"] < 0.01

    def test_cold_first_tick_is_recorded_separately(self, loop: dict) -> None:
        # DEP-080: the first tick of a fresh process pays one-time warm-up and
        # can exceed the 10 ms budget; cell A records it and resets the monitor
        # so the idle tick is measured steady-state (the summary holds 6 ticks).
        assert loop["cold_first_tick_ms"] > 0.0
        assert loop["cold_first_overrun"] in (True, False)
        assert loop["summary"]["ticks"] == 6
        assert loop["idle_tick_ms"] < loop["slow_jepa_ms"]

    def test_summary_reads_the_counters(self, loop: dict) -> None:
        summary = loop["summary"]
        assert summary["ticks"] == 6
        assert summary["overrun_count"] == 5
        assert summary["overrun_fraction"] == pytest.approx(5 / 6)
        assert summary["budget_s"] == pytest.approx(0.01)
        assert summary["effective_hz"] == pytest.approx(1.0 / summary["mean_period_s"])

    def test_agent_run_sleeps_after_every_tick(self) -> None:
        from isonome.core.agent import Agent

        src = inspect.getsource(Agent.run)
        assert "await self.tick()" in src
        assert "await asyncio.sleep(self.reflex.tick_period)" in src
        # the schedule is unchanged: run() still has no deadline arithmetic,
        # the report is recorded inside tick()
        for token in ("deadline", "overrun", "slip"):
            assert token not in src

    def test_tick_records_the_deadline_report(self) -> None:
        from isonome.core.agent import Agent

        src = inspect.getsource(Agent.tick)
        assert "self.deadline.begin()" in src
        assert "self.deadline.end()" in src
        assert src.index("self.deadline.begin()") < src.index("self.deadline.end()")


# ---------------------------------------------------------------------------
# cell B — interpolation
# ---------------------------------------------------------------------------


class TestInterpolation:
    def test_ratio_defaults(self, interp: dict) -> None:
        assert interp["ratio"] == 100

    def test_emits_the_flat_command_count(self, interp: dict) -> None:
        # DEP-073 fixed: n * ratio samples, no missing sample
        assert interp["emitted"] == 500
        assert interp["flat_expected"] == 500
        assert interp["missing"] == 0

    def test_last_waypoint_is_emitted(self, interp: dict) -> None:
        assert interp["last_waypoint"] == 4.0
        assert interp["last_emitted"] == pytest.approx(4.0)
        assert interp["reaches_last_waypoint"] is True

    def test_one_command_per_tick_of_the_stream(self, interp: dict) -> None:
        ex = interp["execution"]
        assert ex["act_calls_per_tick"] == 1
        assert ex["commands_executed_per_tick"] == 1
        assert ex["commands_interpolated_per_tick"] == 500
        assert ex["executed_fraction"] == pytest.approx(0.002)

    def test_cursor_plays_the_chunk_to_its_last_waypoint(self, interp: dict) -> None:
        # DEP-073 exit question: 5 waypoints, 1 Hz policy, 100 Hz control
        cursor = interp["cursor"]
        assert cursor["interpolated_stream_len"] == 500
        assert cursor["ticks"] == 500
        assert cursor["act_calls"] == 500
        assert cursor["commands_executed"] == 500
        assert cursor["commands_per_tick"] == 1
        assert cursor["first"] == pytest.approx(0.0)
        assert cursor["last"] == pytest.approx(cursor["last_waypoint"])
        assert cursor["reaches_last_waypoint"] is True
        assert cursor["waypoints_hit"] == cursor["waypoints_expected"] == 5

    def test_stream_is_interpolated_once_per_chunk(self, interp: dict) -> None:
        cursor = interp["cursor"]
        assert cursor["interpolations_for_chunk"] == 1
        assert cursor["cursor_remaining_after_chunk"] == 0
        assert cursor["cursor_refilled_on_next_tick"] is True
        assert cursor["refilled_first"] == pytest.approx(0.0)

    def test_policy_at_10hz_emits_ratio_samples_per_waypoint(
        self, interp: dict
    ) -> None:
        assert interp["policy10hz"]["ratio"] == 10
        assert interp["policy10hz"]["emitted"] == 160

    def test_interpolation_cost_scales_with_emitted_commands(
        self, interp: dict
    ) -> None:
        assert interp["process_ms_median"] > 0.0
        assert interp["process_ms_chunk16"] > interp["process_ms_median"]
        assert interp["policy10hz"]["process_ms"] < interp["process_ms_chunk16"]

    def test_declared_budget_is_10ms_and_can_be_exceeded(self, interp: dict) -> None:
        assert interp["declared_budget_ms"] == 10.0
        assert interp["process_exceeds_declared_budget"] is True

    def test_async_act_streams_from_the_chunk_cursor(self) -> None:
        from isonome.core.agent import Agent

        src = inspect.getsource(Agent._async_act)
        assert "self.chunk_cursor.next(" in src
        assert "safe_commands[0]" not in src
        tick_src = inspect.getsource(Agent.tick)
        assert "if self.chunk_cursor.exhausted:" in tick_src


# ---------------------------------------------------------------------------
# cell C — rate limit
# ---------------------------------------------------------------------------


class TestRateLimit:
    def test_enforcer_passes_a_full_range_step(self, rate: dict) -> None:
        # the legacy arm: no max_velocity -> no rate bound, no state,
        # bit-identical to the pre-074 enforcer
        assert rate["enforcer_step_delta"] == pytest.approx(2.0)
        assert rate["enforcer_was_clamped"] == [False, False]
        assert rate["enforcer_clamp_reason"] == [None, None]
        assert rate["first_command"] == [-1.0, -1.0]
        assert rate["second_command"] == [1.0, 1.0]

    def test_enforcer_is_stateless_by_default(self, rate: dict) -> None:
        assert rate["enforcer_has_previous_state"] is False

    def test_dof_mismatch_is_refused_not_returned_unclamped(self, rate: dict) -> None:
        # DEP-074: fail closed.  The old behaviour returned 5.0 x4 with
        # was_clamped False; the refusal names both dof counts.
        assert rate["limits_dof"] == 2
        assert rate["dof_mismatch_refused"] is True
        assert rate["dof_mismatch_command"] is None
        assert rate["dof_mismatch_error"].startswith("DofMismatchError:")
        assert "4 joints" in rate["dof_mismatch_error"]
        assert "2" in rate["dof_mismatch_error"]

    def test_the_bound_lives_on_joint_limits(self, rate: dict) -> None:
        # max_velocity is per joint (on JointLimits), not a global ReflexConfig
        # field -- a per-joint rate needs a per-joint tensor
        assert rate["limits_fields"] == ["lower", "max_velocity", "upper"]
        assert rate["limits_has_velocity_bound"] is True
        assert rate["velocity_limit_tokens"] == [
            "isonome/core/layers/reflex.py",
            "isonome/core/state.py",
        ]

    def test_reflex_config_has_no_velocity_bound(self, rate: dict) -> None:
        assert rate["reflex_config_fields"] == [
            "control_freq_hz",
            "frequency_hz",
            "max_latency_ms",
            "policy_freq_hz",
        ]
        assert rate["config_has_velocity_bound"] is False

    def test_exit_question_bounded_step_clamps_to_the_per_tick_delta(
        self, rate: dict
    ) -> None:
        # 1 unit/s at 100 Hz -> 0.01 per tick: -1 -> +1 becomes -0.99
        bounded = rate["bounded"]
        assert bounded["max_delta"] == pytest.approx(0.01)
        assert bounded["first_command"] == [-1.0, -1.0]
        assert bounded["first_was_clamped"] is False  # reference only
        assert bounded["step_command"] == [-0.99, -0.99]
        assert bounded["step_was_clamped"] is True
        assert bounded["step_clamp_reason"] == "rate"
        assert bounded["step_delta"] == pytest.approx(0.01)
        assert bounded["back_command"] == [-1.0, -1.0]
        assert bounded["back_delta"] == pytest.approx(0.01)
        assert bounded["max_step_delta"] == pytest.approx(0.01)
        assert bounded["keeps_previous_state"] is True

    def test_bound_is_per_joint(self, rate: dict) -> None:
        # joint 0: 0.5/s -> 0.005/tick; joint 1: 2.0/s -> 0.02/tick
        assert rate["per_joint"]["step_command"] == [-0.995, -0.98]
        assert rate["per_joint"]["reasons"] == "rate"

    def test_rate_and_position_both_bind(self, rate: dict) -> None:
        both = rate["both_bounds"]
        assert both["command"] == [1.0, 1.0]
        assert both["was_clamped"] is True
        assert both["clamp_reason"] == "rate+position"

    def test_a_bound_without_dt_is_refused(self, rate: dict) -> None:
        assert rate["no_dt_error"].startswith("ValueError:")
        assert "pass dt" in rate["no_dt_error"]

    def test_layer_passes_its_control_period(self, rate: dict) -> None:
        # the bounded layer stream steps at max_velocity / control_freq and
        # therefore cannot finish the ramp inside one chunk
        limited = rate["layer_rate_limited"]
        assert limited["emitted"] == 200
        assert limited["max_step_delta"] == pytest.approx(0.01)
        assert limited["clamped_count"] == 199
        assert limited["first"] == pytest.approx(-1.0)
        assert limited["last"] == pytest.approx(-1.0 + 199 * 0.01, abs=1e-5)

    def test_unbounded_layer_stream_is_unchanged(self, rate: dict) -> None:
        legacy = rate["layer_legacy"]
        assert legacy["emitted"] == 200
        assert legacy["max_step_delta"] == pytest.approx(0.02)
        assert legacy["clamped_count"] == 0
        assert legacy["last"] == pytest.approx(1.0)

    def test_interpolated_stream_is_smooth_and_ends_at_the_waypoint(
        self, rate: dict
    ) -> None:
        # interpolated steps are 0.02 apart; the stream now reaches the last
        # waypoint and is played by the cursor (DEP-073)
        assert rate["interpolated_emitted"] == 200
        assert rate["interpolated_step_delta_max"] == pytest.approx(0.02)
        assert rate["interpolated_last_emitted"] == pytest.approx(1.0)
        assert rate["interpolated_reaches_end"] is True


# ---------------------------------------------------------------------------
# cell D — the watchdog
# ---------------------------------------------------------------------------


class TestWatchdog:
    def test_config_declares_10ms(self, watchdog: dict) -> None:
        assert watchdog["config_max_latency_ms"] == 10.0

    def test_the_budget_has_three_readers(self, watchdog: dict) -> None:
        # DEP-072: ReflexDeadlineMonitor reads max_latency_ms as its budget.
        # DEP-075: the watchdog's own default and Agent.tick's constructor call.
        assert watchdog["config_readers"] == [
            "isonome/core/agent.py",
            "isonome/core/reflex_deadline.py",
            "isonome/core/safety.py",
        ]

    def test_the_tick_arms_the_watchdog(self, watchdog: dict) -> None:
        assert watchdog["watchdog_callers"] == ["isonome/core/agent.py"]

    def test_class_lives_in_core_safety(self, watchdog: dict) -> None:
        assert watchdog["watchdog_module"] == "isonome.core.safety"

    def test_check_measures_a_latency(self, watchdog: dict) -> None:
        assert watchdog["check_immediately_after_record"] is True
        assert watchdog["check_after_20ms_interval"] is False
        assert "latency" in watchdog["measured_quantity"]
        assert watchdog["latency_after_20ms_ms"] == pytest.approx(20.0, abs=5.0)

    def test_a_healthy_check_is_quiet(self, watchdog: dict) -> None:
        healthy = watchdog["healthy"]
        assert healthy["tripped"] is False
        assert healthy["fires"] == 0
        assert healthy["misses"] == 0
        assert healthy["stop_command"] is None
        assert healthy["latency_ms"] < 10.0

    def test_first_miss_fires_exactly_once(self, watchdog: dict) -> None:
        assert watchdog["fire_once"] == {"fires": 1, "misses": 1, "tripped": True}
        second = watchdog["second_check"]
        assert second["healthy"] is False
        assert second["fires"] == 1  # the same overrun does not fire again
        assert second["misses"] == 2

    def test_emergency_stop_returns_a_zero_motor_command(self, watchdog: dict) -> None:
        assert watchdog["emergency_stop_returned"] == "MotorCommand"
        assert watchdog["emergency_stop_error"] == ""
        assert watchdog["emergency_stop_idempotent"] is True
        assert watchdog["stop_command"] == [0.0, 0.0]
        assert watchdog["is_emergency_after_failed_estop"] is True

    def test_the_agent_tick_is_armed(self, watchdog: dict) -> None:
        tick = watchdog["agent_tick"]
        assert tick["budget_from_config_ms"] == 10.0
        assert tick["dof_from_urdf"] == 7
        first = tick["first_observation"]
        assert first["latency_ms"] > 10.0
        assert first["tripped"] is True
        assert first["fires"] == 1
        assert first["misses"] == 1

    def test_the_first_miss_is_warmup_and_does_not_deliver(self, watchdog: dict) -> None:
        # DEP-080: one slow tick is the delivery policy's warm-up — the stop is
        # latched on the watchdog, the planned command is played, mode RUNTIME.
        first = watchdog["agent_tick"]["first_observation"]
        assert first["policy_observations"] == 1
        assert first["policy_consecutive"] == 0
        assert first["stop_delivered"] is False
        assert first["mode_after_tick"] == "runtime"
        assert first["acts"] == 1

    def test_the_second_consecutive_miss_delivers_one_zero_command(
        self, watchdog: dict
    ) -> None:
        tick = watchdog["agent_tick"]
        delivery = tick["delivery"]
        assert delivery["observations_until_stop"] == 3
        assert delivery["policy_observations"] == 3
        assert delivery["policy_consecutive"] == 2
        assert delivery["policy_delivered"] is True
        assert delivery["stop_delivered"] is True
        assert delivery["mode_after_tick"] == "safe_stop"
        assert delivery["misses"] == 3
        assert delivery["fires"] == 1  # still one latch, one stop
        assert delivery["stop_command_len"] == 7
        # three ticks: two planned commands played, then the stop alone
        assert delivery["acts_total"] == 3
        assert delivery["acts_in_delivery_tick"] == 1

    def test_clear_stop_rearms_the_tick(self, watchdog: dict) -> None:
        rearm = watchdog["agent_tick"]["rearm"]
        assert rearm["cleared"] is True
        assert rearm["mode_after_clear"] == "runtime"
        assert rearm["tick_after_clear_acts"] == 1
        assert rearm["mode_after_rearm_tick"] == "runtime"
        assert rearm["watchdog_tripped"] is False
        assert rearm["stop_delivered_latch"] is False
        assert rearm["policy_delivered"] is False
        assert rearm["policy_observations"] == 1  # a fresh warm-up

    def test_the_delivery_policy_defaults_and_wiring(self, watchdog: dict) -> None:
        tick = watchdog["agent_tick"]
        assert tick["policy_type"] == "DeliveryPolicy"
        assert tick["policy_module"] == "isonome.core.safety"
        assert watchdog["delivery_policy"] == {
            "consecutive_misses": 2,
            "warmup_ticks": 1,
            "observations": 0,
            "consecutive": 0,
            "warmup_remaining": 1,
            "delivered": False,
            "delivered_at": None,
        }
        assert watchdog["delivery_policy_hits"] == [
            "isonome/core/agent.py",
            "isonome/core/safety.py",
        ]

    def test_motor_command_has_no_emergency_stop_field(self) -> None:
        from isonome.core.state import MotorCommand

        assert "emergency_stop" not in MotorCommand.model_fields

    def test_watchdog_is_exported_from_the_deprecated_shim(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from isonome.safety import ReflexWatchdog
            from isonome.safety.reflex_watchdog import ReflexWatchdog as Direct

        assert ReflexWatchdog is Direct


# ---------------------------------------------------------------------------
# cell E — e-stop
# ---------------------------------------------------------------------------


class TestEmergencyStop:
    def test_one_estop_class(self, estop: dict) -> None:
        assert estop["same_class"] is True
        assert estop["reflex_stop_is_safety_stop"] is True
        assert estop["reflex_stop_module"] == "isonome.core.safety"
        assert estop["safety_stop_module"] == "isonome.core.safety"

    def test_reflex_kill_raises_the_one_class(self, estop: dict) -> None:
        assert estop["kill_raised"] == "EmergencyStop"
        assert estop["caught_by_agent_run_handler"] is True

    def test_safe_stop_ends_the_loop(self, estop: dict) -> None:
        ss = estop["safe_stop"]
        assert ss["mode_during_run_after_estop"] == ["safe_stop"]
        assert ss["tick_calls"] == 2
        assert ss["stopped"] is True

    def test_safe_stop_sends_exactly_one_zero_command(self, estop: dict) -> None:
        ss = estop["safe_stop"]
        assert ss["acts_total"] == 2
        assert ss["acts_after_estop"] == 1
        assert ss["zero_commands_after_estop"] == 1
        assert ss["zero_command_sent_after_estop"] is True
        assert ss["stop_delivered_latch"] is True

    def test_safe_stop_mode_survives_shutdown(self, estop: dict) -> None:
        assert estop["safe_stop"]["mode_after_run"] == "safe_stop"

    def test_reflex_kill_is_caught_and_stops_the_body(self, estop: dict) -> None:
        rk = estop["reflex_kill"]
        assert rk["escaped_run"] is None
        assert rk["tick_calls"] == 1
        assert rk["stopped"] is True
        assert rk["zero_command_sent"] is True
        assert rk["mode_after_run"] == "safe_stop"

    def test_run_catches_the_unified_class(self) -> None:
        from isonome.core.agent import Agent

        src = inspect.getsource(Agent.run)
        assert "except EmergencyStop:" in src
        assert "_deliver_stop" in src
        # the handler is bound to isonome.core.safety.EmergencyStop, the class
        # reflex.py now re-exports
        agent_src = (REPO / "isonome" / "core" / "agent.py").read_text()
        assert "from isonome.core.safety import" in agent_src
        reflex_src = (REPO / "isonome" / "core" / "layers" / "reflex.py").read_text()
        assert "from isonome.core.safety import EmergencyStop" in reflex_src
