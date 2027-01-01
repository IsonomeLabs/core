"""Tests pinning the measurements in ``examples/credit_assignment_probe.py``.

Research direction 10 (temporal credit assignment across ticks).  Each test
pins one number the probe measured about what credits one execution outcome,
at which tick, how many times, and against which prediction.
"""

from __future__ import annotations

import math

import pytest

from examples.credit_assignment_probe import (
    clocks_cell,
    identity_cell,
    label_cell,
    ledger_cell,
    ordering_cell,
    replay_cell,
    tasktype_cell,
)


@pytest.fixture(scope="module")
def ordering() -> dict:
    return ordering_cell()


@pytest.fixture(scope="module")
def replay() -> dict:
    return replay_cell()


@pytest.fixture(scope="module")
def label() -> dict:
    return label_cell()


@pytest.fixture(scope="module")
def clocks() -> dict:
    return clocks_cell()


@pytest.fixture(scope="module")
def tasktype() -> dict:
    return tasktype_cell()


@pytest.fixture(scope="module")
def ledger() -> dict:
    return ledger_cell()


@pytest.fixture(scope="module")
def identity() -> dict:
    return identity_cell()


# ── A: ordering — the outcome and the set point move on different ticks ──


def test_position_lags_the_outcome_by_one_tick(ordering: dict) -> None:
    assert ordering["tick_executed"] == 1
    assert ordering["tick_position_moved"] == 2
    assert ordering["position_lag_ticks"] == 1


def test_default_moves_on_the_execution_tick(ordering: dict) -> None:
    """The set-point channel has zero lag, the position channel has one."""
    assert ordering["tick_default_moved"] == 1
    assert ordering["default_lag_ticks"] == 0
    assert ordering["returned_snapshot_shows_position_at_tick"] == 2


def test_returned_snapshot_is_stale_for_the_set_point(ordering: dict) -> None:
    """tick() snapshots in step 2; the set-point write is step 5."""
    snap = ordering["snapshot_vs_engine_after_exec_tick"]
    assert snap["snapshot_default_autonomy"] == pytest.approx(-0.4)
    assert snap["engine_default_autonomy"] == pytest.approx(-0.391)


def test_calibrator_writes_on_the_exec_tick(ordering: dict) -> None:
    assert ordering["prediction_records_on_exec_tick"] == 2


# ── B: replay — one outcome, K idle ticks ────────────────────────────────
# DEP-041 (resolved): the report carries an identity, so one outcome is
# credited once.  The pre-fix numbers (2 predictions + 1 task-type
# observation per idle tick, 21x credit multiplier, clip at idle tick 55)
# are pinned in tests/test_report_consumption.py legacy path, which drives a
# report with ``report_id == 0``.


def test_one_outcome_is_credited_once_not_replayed(replay: dict) -> None:
    assert replay["predictions_per_idle_tick"] == pytest.approx(0.0)
    assert replay["tt_observations_per_idle_tick"] == pytest.approx(0.0)
    assert replay["credit_multiplier"] == pytest.approx(1.0)
    assert replay["channel_credit_multipliers"] == {
        "default_adjustments": 1.0,
        "calibrator_records": 1.0,
        "task_type_observations": 1.0,
    }
    assert replay["predictions_after_idle"] == 5
    assert replay["tt_observations_after_idle"] == 1
    assert replay["report_id_after_exec"] == 1


def test_set_points_hold_after_one_outcome(replay: dict) -> None:
    drift = replay["default_drift_total"]
    assert drift["autonomy_safety"] == pytest.approx(0.0, abs=1e-6)
    assert drift["verify_execute"] == pytest.approx(0.0, abs=1e-6)
    assert drift["explore_exploit"] == pytest.approx(0.0, abs=1e-6)


def test_defaults_after_20_idle_ticks(replay: dict) -> None:
    """The single execution-tick step: −0.400 → −0.391, 0 → 0.018, 0.1575."""
    d = replay["defaults_after_idle"]
    assert d["autonomy_safety"] == pytest.approx(-0.391)
    assert d["verify_execute"] == pytest.approx(0.018)
    assert d["explore_exploit"] == pytest.approx(0.1575)


def test_one_success_holds_verify_execute_short_of_the_clip(replay: dict) -> None:
    assert replay["idle_ticks_until_verify_execute_at_clip"] is None
    assert replay["no_new_execution_during_replay"] is True


# ── C: label — the prediction is the outcome ─────────────────────────────


def test_success_batch_records_two_pairs_and_ece_falls(label: dict) -> None:
    s = label["success_batch"]
    assert s["records_on_exec_tick"] == 2
    assert s["ece_before"] == pytest.approx(0.15)
    assert s["ece_after"] == pytest.approx(0.11)


def test_failing_batch_records_contradictory_zero_bin(label: dict) -> None:
    f = label["all_fail_batch"]
    assert f["report_success_rate"] == 0.0
    assert f["records_on_exec_tick"] == 7
    assert f["ece_after"] == pytest.approx(0.47)
    assert f["bias_after"] == pytest.approx(0.29)
    bins = {b["bin"]: b for b in f["bins_after"]}
    assert bins[0.0]["count"] == 2
    assert bins[0.0]["accuracy"] == pytest.approx(0.5)
    assert bins[0.8]["count"] == 8
    assert bins[0.8]["accuracy"] == pytest.approx(0.375)
    assert f["report_has_predicted_confidence_field"] is False


def test_same_outcome_writes_opposite_labels_at_rate_zero(label: dict) -> None:
    c = label["controlled_fail_pairs"]
    assert c["same_rate_gets_opposite_labels"] is True
    assert [0.0, True] in c["pairs"]
    assert [0.0, False] in c["pairs"]
    assert c["ece"] == pytest.approx(0.625)
    assert c["bias"] == pytest.approx(0.4)


def test_the_honest_channel_has_no_production_emitter(label: dict) -> None:
    h = label["honest_channel"]
    assert len(h["consumers"]) == 1
    assert h["production_emitters"] == []
    assert "tests/test_reasoning.py" in h["test_senders"]


def test_cold_calibrator_never_learns_from_execution(label: dict) -> None:
    """Execution only feeds a calibrator that already has predictions.

    DEP-042 is still open: the gate ``total_predictions > 0`` means a cold
    calibrator gets 0 predictions no matter how many batches run.  The default
    no longer drifts because DEP-041 caps one outcome at one credit.
    """
    cold = label["cold_start"]
    assert cold["calibrator_predictions_after_3_ticks"] == 0
    assert cold["autonomy_default_after_3_ticks"] == pytest.approx(-0.391)


# ── D: clocks — feedback events, not ticks ───────────────────────────────


def test_silence_does_not_decay_damping(clocks: dict) -> None:
    d = clocks["damping"]
    assert d["effective_after_boost"] == pytest.approx(0.95)
    assert d["effective_after_50_silent_ticks"] == pytest.approx(0.95)
    assert d["silent_ticks_changed_state"] is False
    assert d["stable_feedback_events_to_base"] == 22


def test_cooldown_window_never_expires_on_silence(clocks: dict) -> None:
    c = clocks["cooldown"]
    assert c["multiplier_pinned_at_floor"] == pytest.approx(0.01)
    assert c["multiplier_after_silence"] == pytest.approx(0.01)
    assert c["window_expires_on_silence"] is False
    assert c["multiplier_after_6_other_axis_events"] == pytest.approx(1.0)


# ── E: task-type profile — one observation per outcome after DEP-041 ────


def test_task_type_profile_gets_one_observation_per_outcome(tasktype: dict) -> None:
    assert tasktype["observations_from_one_outcome"] == 1
    assert tasktype["observations_added_by_idle_ticks"] == 0
    assert tasktype["idle_tick_first_converged"] is None
    assert tasktype["idle_tick_unconverged_again"] is None


def test_convergence_ratio_is_a_drift_meter(tasktype: dict) -> None:
    """The ratio still tracks drift — it just has nothing to track now.

    With one observation (DEP-041) the profile never leaves its starting
    value, so the ratio is constant and the profile never converges.  The
    drift-meter behaviour itself is pinned in
    ``tests/test_report_consumption.py::test_convergence_ratio_rises_on_a_drifting_profile``
    by feeding drifting defaults directly.
    """
    rows = {r["tick"]: r for r in tasktype["rows"]}
    assert rows[2]["observations"] == 1
    assert all(r["observations"] == 1 for r in tasktype["rows"])
    # One observation has nothing to compare against: the ratio is +inf,
    # i.e. "no drift measurable yet", and the profile never converges.
    assert math.isinf(rows[40]["convergence_ratio"])
    assert rows[40]["is_converged"] is False


# ── F: ledger ────────────────────────────────────────────────────────────


def test_ledger_every_channel_is_idempotent(ledger: dict) -> None:
    ch = ledger["channels"]
    assert ch["default_adjustments"]["on_exec_tick"] == 3
    assert ch["default_adjustments"]["per_idle_tick"] == pytest.approx(0.0)
    assert ch["default_adjustments"]["after_idle"] == 3
    assert ch["calibrator_records"]["on_exec_tick"] == 2
    assert ch["calibrator_records"]["per_idle_tick"] == pytest.approx(0.0)
    assert ch["calibrator_records"]["after_idle"] == 2
    assert ch["task_type_observations"]["on_exec_tick"] == 1
    assert ch["task_type_observations"]["per_idle_tick"] == pytest.approx(0.0)
    assert ch["task_type_observations"]["after_idle"] == 1
    assert ledger["idempotent_channels"] == 3
    assert ledger["total_credit_multiplier"] == pytest.approx(1.0)


# ── G: identity — one report, one credit ─────────────────────────────────


def test_report_id_is_the_batch_ordinal(identity: dict) -> None:
    assert identity["report_id_is_batch_ordinal"] is True
    assert identity["report_ids"] == [1, 2]


def test_second_batch_is_credited_again(identity: dict) -> None:
    added = identity["second_batch_added"]
    assert added["predictions"] == 2
    assert added["tt_observations"] == 1
    assert added["default_adjustments"] > 0


def test_idle_ticks_credit_nothing(identity: dict) -> None:
    assert identity["idle_replay_credits"] == {
        "default_adjustments": 0, "predictions": 0, "tt_observations": 0,
    }


def test_restored_agent_does_not_recredit_the_last_report(identity: dict) -> None:
    assert identity["resume_predictions_added"] == 0
    assert identity["resume_tt_observations_added"] == 0
    assert identity["restored_consumed_id"] == 2


def test_report_without_identity_keeps_the_legacy_replay(identity: dict) -> None:
    """``report_id == 0`` is "no identity" — the pre-fix path, by contract."""
    assert identity["legacy_report_id_zero_predictions_after_1_tick"] == 5
    assert identity["legacy_report_id_zero_predictions_after_6_ticks"] == 15
    assert identity["legacy_replays"] is True
