"""Tests pinning the measurements in ``examples/calibrator_retention_probe.py``.

Research direction 13 (retention regimes in ``ConfidenceCalibrator``): the
calibrator keeps an unbounded, never-decayed histogram (``_bins``) and a
200-outcome deque (``_predictions``) that no metric reads.  These tests pin the
laziness of the window, the linear detection delay of the all-time estimator,
what a windowed / decayed estimator would do instead, and the histogram-midpoint
floor of the ECE estimator itself.
"""

from __future__ import annotations

import pytest

from examples.calibrator_retention_probe import (
    delay_cell,
    drift_cell,
    gate_cell,
    quantization_cell,
    recovery_cell,
    restart_cell,
    surface_cell,
    window_behaviour_cell,
)


@pytest.fixture(scope="module")
def surface() -> dict:
    return surface_cell()


@pytest.fixture(scope="module")
def window() -> dict:
    return window_behaviour_cell()


@pytest.fixture(scope="module")
def drift() -> dict:
    return drift_cell()


@pytest.fixture(scope="module")
def delay() -> dict:
    return delay_cell()


@pytest.fixture(scope="module")
def gate() -> dict:
    return gate_cell()


@pytest.fixture(scope="module")
def recovery() -> dict:
    return recovery_cell()


@pytest.fixture(scope="module")
def restart() -> dict:
    return restart_cell()


@pytest.fixture(scope="module")
def quant() -> dict:
    return quantization_cell()


class TestSurface:
    """A: which store each metric reads."""

    def test_window_default_is_200_and_bins_are_10(self, surface: dict) -> None:
        assert surface["window_size_default"] == 200
        assert surface["bins"] == 10

    def test_every_metric_reads_bins(self, surface: dict) -> None:
        for name, reads in surface["metrics"].items():
            assert reads["reads_bins"] is True, name
        assert surface["reliability_diagram_reads_bins"] is True

    def test_ece_and_bias_reach_the_window_through_the_helper(
        self, surface: dict
    ) -> None:
        # DEP-060 fix: compute_ece/compute_bias take `window=` and build the
        # windowed histogram in `_window_bins`; compute_mce and
        # calibrate_confidence are still lifetime-only (reliability map).
        for name in ("compute_ece", "compute_bias"):
            assert surface["metrics"][name]["calls_window_helper"] is True, name
        for name in ("compute_mce", "calibrate_confidence"):
            assert surface["metrics"][name]["calls_window_helper"] is False, name

    def test_the_prediction_window_is_now_read(self, surface: dict) -> None:
        assert surface["window_is_read_by_any_metric"] is True

    def test_the_window_readers_are_the_helper_n_eff_and_serialization(
        self, surface: dict
    ) -> None:
        assert surface["methods_reading_predictions"] == [
            "__init__",
            "_window_bins",
            "from_dict",
            "n_eff",
            "record",
            "to_dict",
            "window_size",
        ]
        # the substring trap: `_total_predictions` must not count as the window
        assert "adjust_weights" not in surface["methods_reading_predictions"]
        assert "summary" not in surface["methods_reading_predictions"]

    def test_bins_carry_no_time_and_no_decay(self, surface: dict) -> None:
        assert surface["bins_have_no_time_field"] is True
        assert surface["bins_have_no_decay"] is True
        assert surface["bin_fields"] == ["correct", "count", "lower", "upper"]

    def test_both_stores_are_serialized(self, surface: dict) -> None:
        assert "predictions" in surface["serialized_keys"]
        assert "bins" in surface["serialized_keys"]
        assert surface["serialized_predictions_len"] == 10


class TestWindow:
    """A_window: the windowed estimator the DEP-060 fix added."""

    def test_window_scores_the_recent_window_not_the_lifetime(
        self, window: dict
    ) -> None:
        # 5 failures then 250 successes: the lifetime histogram keeps the
        # failures, the 200-window holds only successes.
        assert window["stream_window_len"] == 200
        assert window["stream_total_predictions"] == 255
        assert window["lifetime_ece_5fail_250ok"] == 0.030392
        assert window["window_ece_5fail_250ok"] == 0.05
        assert window["lifetime_bias_5fail_250ok"] == -0.030392
        assert window["window_bias_5fail_250ok"] == -0.05
        assert window["window_differs_from_lifetime"] is True

    def test_the_midpoint_convention_is_unchanged(self, window: dict) -> None:
        # same convention as the lifetime path == the probe's own estimator
        assert window["window_ece_equals_probe_estimator"] is True
        assert window["window_bias_equals_probe_estimator"] is True

    def test_below_one_window_the_two_paths_agree_exactly(self, window: dict) -> None:
        assert window["short_window_equals_lifetime"] is True
        assert window["short_bias_equals_lifetime"] is True
        assert window["n_eff_short"] == 10

    def test_n_eff_is_the_window_length_not_the_lifetime_count(
        self, window: dict
    ) -> None:
        assert window["n_eff_caps_at_window"] == 50
        assert window["window_size_of_capped"] == 50
        assert window["n_eff_is_not_total_predictions"] is True

    def test_calibration_state_reads_one_store(self, window: dict) -> None:
        assert window["state_window_n_eff"] == 200
        assert window["state_window_ece"] == 0.05
        assert window["state_window_bias"] == -0.05
        assert window["state_lifetime_n_eff"] == 255
        assert window["state_matches_metrics"] is True

    def test_window_k_reads_the_last_k_outcomes(self, window: dict) -> None:
        assert window["window_k_reads_last_k"] is True


class TestDrift:
    """B: 5 failures then 250 successes (direction 12's cell H)."""

    def test_all_time_ece_reproduces_direction_12(self, drift: dict) -> None:
        assert drift["all_time_ece"] == pytest.approx(0.030392, abs=1e-6)
        assert drift["bin_total"] == 255
        assert drift["total_predictions"] == 255

    def test_the_window_holds_only_successes(self, drift: dict) -> None:
        assert drift["window_len"] == 200
        assert drift["window_all_successes"] is True

    def test_the_two_stores_disagree_about_direction(self, drift: dict) -> None:
        assert drift["all_time_bias"] == pytest.approx(-0.030392, abs=1e-6)
        assert drift["window_mean_bias"] == pytest.approx(-0.1, abs=1e-6)
        assert drift["two_stores_disagree_about_bias"] is True
        assert drift["window_says_underconfident"] is True
        assert drift["all_time_underconfident"] is False

    def test_the_midpoint_convention_hides_the_window_bias_at_the_threshold(
        self, drift: dict
    ) -> None:
        # the window says -0.1 under the mean-confidence convention but only
        # -0.05 under the midpoint convention: |bias| == 0.05 is not > 0.05
        assert drift["window_mid_bias"] == pytest.approx(-0.05, abs=1e-9)
        assert drift["window_mid_ece"] == pytest.approx(0.05, abs=1e-9)
        assert drift["window_mid_ece_repr"] == "0.050000000000000044"
        assert drift["window_mid_declares_well_calibrated"] is False

    def test_all_time_says_well_calibrated_and_the_window_does_not(
        self, drift: dict
    ) -> None:
        assert drift["all_time_declares_well_calibrated"] is True
        assert drift["window_mean_declares_well_calibrated"] is False


class TestDelay:
    """C: outcomes until ECE > 0.15 after a regime change, per estimator."""

    def test_all_time_delay_is_pinned(self, delay: dict) -> None:
        assert delay["rows"]["N50"]["delay"]["all_time_ece"] == 7
        assert delay["rows"]["N200"]["delay"]["all_time_ece"] == 26
        assert delay["rows"]["N1000"]["delay"]["all_time_ece"] == 126
        assert delay["rows"]["N5000"]["delay"]["all_time_ece"] == 626

    def test_all_time_delay_is_a_fraction_of_lifetime(self, delay: dict) -> None:
        fractions = delay["all_time_delay_fraction_of_lifetime"]
        assert fractions["N200"] == pytest.approx(0.13, abs=1e-4)
        assert fractions["N1000"] == pytest.approx(0.126, abs=1e-4)
        assert fractions["N5000"] == pytest.approx(0.1252, abs=1e-4)
        # the fraction approaches 1/8 as lifetime grows (0.2·N outcomes of failures
        # on a 0.9-accurate stream crosses |acc − midpoint| = 0.15 after N/8)
        assert max(fractions.values()) - min(fractions.values()) < 0.02

    def test_window_and_decayed_delays_do_not_grow_with_lifetime(
        self, delay: dict
    ) -> None:
        rows = delay["rows"]
        assert rows["N1000"]["delay"]["window_mid_ece"] == 23
        assert rows["N5000"]["delay"]["window_mid_ece"] == 23
        assert rows["N5000"]["delay"]["window_mean_ece"] == 33
        assert rows["N5000"]["delay"]["decayed_mean_ece"] == 36
        flat = set(delay["flat_delay_estimators"])
        assert "window_mid_ece" in flat
        assert "decayed_mean_ece" in flat
        assert "all_time_ece" not in flat

    def test_all_time_bias_flips_on_the_first_failure(self, delay: dict) -> None:
        for row in delay["rows"].values():
            assert row["delay"]["all_time_bias"] == 1

    def test_cusum_alarm_fires_in_two_outcomes(self, delay: dict) -> None:
        for row in delay["rows"].values():
            assert row["delay"]["cusum"] == 2

    def test_decayed_effective_sample_size_is_400(self, delay: dict) -> None:
        for row in delay["rows"].values():
            assert row["decayed_effective_sample_size"] == 400.0

    def test_all_time_delay_is_24x_the_window_delay_at_5000(self, delay: dict) -> None:
        assert delay["delay_growth_N200_to_N5000"]["all_time_ece"] == pytest.approx(
            24.08, abs=0.01
        )
        assert delay["delay_growth_N200_to_N5000"]["window_mid_ece"] == 1.0


class TestGate:
    """D: the delegation gate's regime transitions under each estimator.

    The control arm is ``LifetimeCalibrator`` (the pre-fix estimator: lifetime
    histogram, lifetime guard). The production arm is ``ConfidenceCalibrator``
    as fixed for DEP-060: windowed ECE/bias, guard on ``n_eff``.
    """

    def test_legacy_gate_flips_after_126_outcomes(self, gate: dict) -> None:
        row = gate["legacy_estimator_gate"]
        assert row["before"] == {
            "mode": "WELL_CALIBRATED",
            "decision": "EXECUTE",
            "ece": 0.05,
        }
        assert row["outcomes_to_mode_flip"] == 126
        assert row["outcomes_to_decision_flip"] == 126
        assert row["after"]["mode"] == "OVERCONFIDENT"
        assert row["after"]["decision"] == "DELEGATE"
        assert row["outcomes_to_risk_threshold_move"] is None

    def test_production_gate_flips_after_23_outcomes(self, gate: dict) -> None:
        row = gate["production_gate"]
        assert row["before"] == {
            "mode": "WELL_CALIBRATED",
            "decision": "EXECUTE",
            "ece": 0.05,
        }
        assert row["outcomes_to_ece_over_threshold"] == 126
        assert row["outcomes_to_mode_flip"] == 23
        assert row["outcomes_to_decision_flip"] == 23
        assert row["after"]["mode"] == "OVERCONFIDENT"
        assert row["after"]["decision"] == "DELEGATE"

    def test_swapping_the_estimator_changes_the_flip_point(self, gate: dict) -> None:
        assert gate["decision_flip_ratio"] == 5.5

    def test_the_production_delay_no_longer_grows_with_lifetime(
        self, gate: dict
    ) -> None:
        assert gate["outcomes_to_mode_flip_by_lifetime"] == {
            "N200": 23,
            "N1000": 23,
            "N5000": 23,
        }

    def test_the_legacy_guard_is_lifetime_counted(self, gate: dict) -> None:
        guard = gate["lifetime_guard_ignores_window"]
        assert guard["legacy_passes_guard"] is True
        assert guard["total_predictions"] == 500
        assert guard["window_len"] == 0

    def test_the_legacy_guard_still_reads_an_empty_window_as_calibrated(
        self, gate: dict
    ) -> None:
        guard = gate["lifetime_guard_ignores_window"]
        assert guard["legacy_mode"] == "WELL_CALIBRATED"
        assert guard["legacy_lifetime_ece"] == 0.05

    def test_the_production_guard_reads_n_eff(self, gate: dict) -> None:
        guard = gate["lifetime_guard_ignores_window"]
        assert guard["window_len"] == 0
        assert guard["production_passes_guard"] is False
        assert guard["production_mode"] == "UNCALIBRATED"
        assert guard["windowed_ece_on_empty_window"] == 0.0


class TestRecovery:
    """E: outcomes until ECE <= 0.05 once the bad regime ends."""

    def test_window_recovers_in_one_window(self, recovery: dict) -> None:
        for row in recovery.values():
            assert row["outcomes_to_well_calibrated"]["window"] == 200

    def test_all_time_does_not_recover_within_2000_outcomes(
        self, recovery: dict
    ) -> None:
        for row in recovery.values():
            assert row["outcomes_to_well_calibrated"]["all_time"] is None

    def test_all_time_is_still_over_the_gate_boundary_at_the_horizon(
        self, recovery: dict
    ) -> None:
        row = recovery["N1000"]
        assert row["all_time_ece_at_2000"] == pytest.approx(0.155882, abs=1e-6)
        assert row["horizon_outcomes"] == 4000
        assert row["all_time_ece_at_horizon"] == pytest.approx(0.116667, abs=1e-6)
        assert row["all_time_ece_at_horizon"] > 0.05

    def test_decayed_recovery(self, recovery: dict) -> None:
        assert recovery["N200"]["outcomes_to_well_calibrated"]["decayed"] == 1178

    def test_recovery_cost_tracks_how_slowly_poison_was_added(
        self, recovery: dict
    ) -> None:
        assert recovery["N200"]["poisoned"]["all_time_ece"] == pytest.approx(
            0.65, abs=1e-6
        )
        assert recovery["N1000"]["poisoned"]["all_time_ece"] == pytest.approx(
            0.307143, abs=1e-6
        )


class TestRestart:
    """F: both stores survive a restart, so the poison does."""

    def test_ece_and_bins_survive_restart(self, restart: dict) -> None:
        assert restart["bins_survive_restart"] is True
        assert restart["window_survives_restart"] is True
        assert restart["ece_survives_restart"] is True
        assert restart["after_restart"]["total_predictions"] == 1300

    def test_the_poisoned_mode_survives_restart(self, restart: dict) -> None:
        assert restart["before"]["overconfident"] is True
        assert restart["after_restart"]["mode"] == "OVERCONFIDENT"
        assert restart["after_restart"]["decision_moderate"] == "DELEGATE"
        assert restart["poison_survives_restart"] is True
        assert restart["after_restart"]["ece"] == pytest.approx(0.257692, abs=1e-6)

    def test_n_eff_and_the_windowed_ece_survive_restart(self, restart: dict) -> None:
        assert restart["n_eff_before_restart"] == 200
        assert restart["n_eff_after_restart"] == 200
        assert restart["window_ece_survives_restart"] is True


class TestQuantization:
    """G: the ECE estimator is a histogram of midpoints, and it has a floor."""

    def test_a_perfect_predictor_at_0_9_reports_ece_0_05(self, quant: dict) -> None:
        perfect = quant["perfect_at_0.9"]
        assert perfect["ece"] == pytest.approx(0.05, abs=1e-9)
        assert perfect["mce"] == pytest.approx(0.05, abs=1e-9)
        assert perfect["bias"] == pytest.approx(0.05, abs=1e-9)
        assert perfect["mode"] == "WELL_CALIBRATED"

    def test_one_failure_leaves_well_calibrated(self, quant: dict) -> None:
        assert quant["outcomes_to_leave_WELL_CALIBRATED"] == 1
        assert quant["after_extra_failures"]["mode"] == "MODERATE"
        assert quant["after_extra_failures"]["decision_moderate"] == "EXECUTE"

    def test_ece_is_zero_only_at_the_bin_midpoint(self, quant: dict) -> None:
        assert quant["accuracy_at_bin_midpoint"]["ece"] == 0.0
        sweep = quant["ece_sweep_perfectly_calibrated"]
        assert sweep["0.55"] == 0.0
        assert sweep["0.60"] == 0.05
        assert sweep["0.90"] == 0.05
        assert sweep["0.95"] == 0.0

    def test_the_well_calibrated_boundary_is_a_float_knife_edge(
        self, quant: dict
    ) -> None:
        edge = quant["perfect_ece_float_knife_edge"]
        assert edge["ece_repr"] == "0.04999999999999993"
        assert edge["equal_to_0_05"] is False
        assert edge["well_calibrated"] is True

    def test_the_floor_is_half_a_bin_width(self, quant: dict) -> None:
        assert quant["max_ece_of_a_perfect_predictor"] == 0.05
        assert quant["floor_equals_half_bin_width"] == 1
        assert quant["well_calibrated_boundary"] == 0.05
        assert quant["gate_ece_threshold"] == 0.15
