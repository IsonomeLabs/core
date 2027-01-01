"""Tests pinning the measurements in ``examples/credit_assignment_probe.py``.

Research direction 10 (temporal credit assignment across ticks).  Each test
pins one number the probe measured about what credits one execution outcome,
at which tick, how many times, and against which prediction.
"""

from __future__ import annotations

import pytest

from examples.credit_assignment_probe import (
    clocks_cell,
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


def test_one_outcome_is_replayed_every_idle_tick(replay: dict) -> None:
    assert replay["predictions_per_idle_tick"] == pytest.approx(2.0)
    assert replay["tt_observations_per_idle_tick"] == pytest.approx(1.0)
    assert replay["credit_multiplier"] == 21
    assert replay["predictions_after_idle"] == 45
    assert replay["tt_observations_after_idle"] == 21


def test_set_points_drift_on_every_idle_tick(replay: dict) -> None:
    drift = replay["default_drift_total"]
    assert drift["autonomy_safety"] == pytest.approx(0.18, abs=1e-6)
    assert drift["verify_execute"] == pytest.approx(0.36, abs=1e-6)
    assert drift["explore_exploit"] == pytest.approx(0.15, abs=1e-6)


def test_defaults_after_20_idle_ticks(replay: dict) -> None:
    d = replay["defaults_after_idle"]
    assert d["autonomy_safety"] == pytest.approx(-0.211)
    assert d["verify_execute"] == pytest.approx(0.378)
    assert d["explore_exploit"] == pytest.approx(0.3075)


def test_one_success_drives_verify_execute_to_the_clip(replay: dict) -> None:
    assert replay["idle_ticks_until_verify_execute_at_clip"] == 55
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
    """Execution only feeds a calibrator that already has predictions."""
    cold = label["cold_start"]
    assert cold["calibrator_predictions_after_3_ticks"] == 0
    assert cold["autonomy_default_after_3_ticks"] == pytest.approx(-0.373)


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


# ── E: task-type profile converges then un-converges on a moving target ──


def test_task_type_profile_converges_after_two_idle_ticks(tasktype: dict) -> None:
    assert tasktype["observations_from_one_outcome"] == 41
    assert tasktype["idle_tick_first_converged"] == 2
    assert tasktype["idle_tick_unconverged_again"] == 13


def test_convergence_ratio_is_a_drift_meter(tasktype: dict) -> None:
    rows = {r["tick"]: r for r in tasktype["rows"]}
    assert rows[2]["convergence_ratio"] == pytest.approx(0.01139, abs=1e-5)
    assert rows[2]["is_converged"] is True
    assert rows[14]["convergence_ratio"] == pytest.approx(0.056949, abs=1e-5)
    assert rows[14]["is_converged"] is False
    assert rows[40]["convergence_ratio"] == pytest.approx(0.15566, abs=1e-4)


# ── F: ledger ────────────────────────────────────────────────────────────


def test_ledger_shows_every_channel_repeating_each_tick(ledger: dict) -> None:
    ch = ledger["channels"]
    assert ch["default_adjustments"]["on_exec_tick"] == 3
    assert ch["default_adjustments"]["per_idle_tick"] == pytest.approx(3.0)
    assert ch["default_adjustments"]["after_idle"] == 63
    assert ch["calibrator_records"]["on_exec_tick"] == 2
    assert ch["calibrator_records"]["per_idle_tick"] == pytest.approx(2.0)
    assert ch["calibrator_records"]["after_idle"] == 42
    assert ch["task_type_observations"]["on_exec_tick"] == 1
    assert ch["task_type_observations"]["per_idle_tick"] == pytest.approx(1.0)
    assert ledger["idempotent_channels"] == 0
    assert ledger["total_credit_multiplier"] == 21
