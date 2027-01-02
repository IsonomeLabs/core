"""DEP-060 P1: the authority channel reads the prediction window.

The calibrator keeps two stores: the lifetime histogram (``_bins``) and the
prediction window (``_predictions``, ``window_size`` outcomes).  Direction 13
measured that the window was written, serialized, restored and read by no
metric, that the gate's detection delay grew as N/8 with lifetime, and that
the UNCALIBRATED guard counted lifetime predictions.  This file pins the fix:

1. ``compute_ece(window=True)`` / ``compute_bias(window=True)`` score the
   stored window (same midpoint convention) and ``n_eff`` is its size;
   ``calibration_state(window=True)`` reports ece, bias and n_eff from that
   one store (rule R4).
2. Below one window the windowed path equals the lifetime path exactly, so no
   stream shorter than a window changes mode.
3. ``DelegationGate`` guards on ``n_eff`` and reads the windowed pair: a
   lifetime history with an empty window is UNCALIBRATED (was WELL_CALIBRATED).
4. The mode flip after a 0.9 -> 0.2 accuracy drop is 23 outcomes at N = 200,
   1000 and 5000 — flat, was 126 at N=1000 (N/8).
5. Restart keeps ``n_eff`` and the windowed mode (payload unchanged).
6. The scope boundary: ``is_overconfident``, ``adjust_weights``,
   ``calibrate_confidence`` and ``compute_mce`` still read the lifetime
   histogram (DEP-061 / the pillar+mneme consumers are a separate change).
"""

from __future__ import annotations

import pytest

from isonome.cognition.reasoning import ConfidenceCalibrator
from isonome.praxis.delegation import DelegationGate, DelegationMode

CONF = 0.9


def _feed(
    cal: ConfidenceCalibrator, n: int, accuracy: float, conf: float = CONF
) -> None:
    hits = round(accuracy * 10)
    for i in range(n):
        cal.record(conf, (i % 10) < hits)


def _action(risk: int = 2):
    from isonome.praxis.orchestrator import Action, ActionRisk

    return Action(description="window test", tool_name="probe", risk=ActionRisk(risk))


def _delegate_after(cal: ConfidenceCalibrator, max_outcomes: int = 400) -> int | None:
    """Outcomes of failure until a MODERATE-risk action is delegated."""
    gate = DelegationGate(calibrator=cal)
    action = _action(2)
    for k in range(1, max_outcomes + 1):
        cal.record(CONF, False)
        if gate.check(action).name == "DELEGATE":
            return k
    return None


# ── 1. the windowed metrics exist and read the window ────────────────────


class TestWindowedMetrics:
    def test_the_window_is_what_the_windowed_metrics_read(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 5, accuracy=0.0)
        _feed(cal, 250, accuracy=1.0)

        assert cal.total_predictions == 255
        assert cal.n_eff == 200
        # the lifetime histogram still holds the five failures
        assert cal.compute_ece() == pytest.approx(0.030392, abs=1e-6)
        # the window holds only the last 200 outcomes, all correct
        assert cal.compute_ece(window=True) == pytest.approx(0.05, abs=1e-9)
        assert cal.compute_bias(window=True) == pytest.approx(-0.05, abs=1e-9)

    def test_n_eff_is_the_window_length_and_caps_at_window_size(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=50)
        assert cal.n_eff == 0
        _feed(cal, 10, accuracy=0.9)
        assert cal.n_eff == 10
        _feed(cal, 190, accuracy=0.9)
        assert cal.total_predictions == 200
        assert cal.n_eff == 50
        assert cal.window_size == 50

    def test_window_k_reads_only_the_last_k_outcomes(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 200, accuracy=0.0)
        _feed(cal, 10, accuracy=1.0)
        assert cal.compute_ece(window=10) == pytest.approx(0.05, abs=1e-9)
        assert cal.compute_bias(window=10) == pytest.approx(-0.05, abs=1e-9)
        assert cal.compute_ece(window=200) > 0.05

    def test_an_invalid_window_is_refused(self) -> None:
        cal = ConfidenceCalibrator()
        _feed(cal, 3, accuracy=0.9)
        for bad in (0, -5, False, "200"):
            with pytest.raises(ValueError):
                cal.compute_ece(window=bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                cal.compute_bias(window=bad)  # type: ignore[arg-type]

    def test_an_empty_window_scores_zero_with_zero_sample_size(self) -> None:
        cal = ConfidenceCalibrator()
        assert cal.compute_ece(window=True) == 0.0
        assert cal.compute_bias(window=True) == 0.0
        assert cal.calibration_state(window=True)["n_eff"] == 0


# ── 2. below one window nothing changes ──────────────────────────────────


class TestBelowOneWindow:
    @pytest.mark.parametrize("n", [1, 9, 10, 55, 199, 200])
    def test_windowed_equals_lifetime_exactly(self, n: int) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, n, accuracy=0.85)
        assert cal.n_eff == n
        assert cal.compute_ece(window=True) == cal.compute_ece()
        assert cal.compute_bias(window=True) == cal.compute_bias()

    def test_confidence_one_goes_in_the_last_bin_on_both_paths(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        for i in range(40):
            cal.record(1.0, i % 2 == 0)
        assert cal.compute_ece(window=True) == cal.compute_ece()
        assert cal.compute_bias(window=True) == cal.compute_bias()


# ── 3. the gate guards on n_eff and reads the windowed pair ──────────────


class TestGateOnTheWindow:
    def test_lifetime_history_with_an_empty_window_is_uncalibrated(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 500, accuracy=0.9)
        assert cal.total_predictions == 500
        cal._predictions.clear()
        gate = DelegationGate(calibrator=cal)

        assert cal.n_eff == 0
        assert cal.total_predictions >= gate.min_predictions  # the old guard
        assert gate.compute_calibration_mode() is DelegationMode.UNCALIBRATED
        assert gate.check(_action(2)).name == "EXECUTE"
        assert gate.stats["calibrator_n_eff"] == 0
        assert gate.stats["calibrator_predictions"] == 500

    def test_a_window_shorter_than_min_predictions_is_uncalibrated(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=5)
        _feed(cal, 100, accuracy=0.9)
        assert cal.total_predictions == 100
        assert cal.n_eff == 5
        gate = DelegationGate(calibrator=cal, min_predictions=10)
        assert gate.compute_calibration_mode() is DelegationMode.UNCALIBRATED

    def test_one_clean_window_heals_a_poisoned_lifetime(self) -> None:
        # 600 outcomes at 60% accuracy -> lifetime ECE far above 0.15
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 600, accuracy=0.6)
        assert cal.compute_ece() > 0.3
        assert cal.is_overconfident is True
        # then one clean window: 200 outcomes calibrated at conf 0.9
        _feed(cal, 200, accuracy=0.9)
        gate = DelegationGate(calibrator=cal)
        assert cal.n_eff == 200
        assert cal.compute_ece() > 0.15  # the lifetime histogram still remembers
        assert gate.compute_calibration_mode() is DelegationMode.WELL_CALIBRATED
        assert gate.check(_action(3)).name == "EXECUTE"

    def test_direction_is_read_from_the_same_window_as_the_magnitude(self) -> None:
        # lifetime: 600 outcomes at conf 0.9, 60% right -> over-confident (+0.35)
        # window:   200 outcomes at conf 0.6, always right -> under-confident
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 600, accuracy=0.6)
        _feed(cal, 200, accuracy=1.0, conf=0.6)
        gate = DelegationGate(calibrator=cal)
        assert cal.compute_bias() > cal.drift_threshold  # lifetime: over
        assert cal.is_overconfident is True
        state = cal.calibration_state(window=True)
        assert state["bias"] == pytest.approx(-0.35, abs=1e-9)
        assert state["ece"] == pytest.approx(0.35, abs=1e-9)
        assert state["underconfident"] is True
        assert state["overconfident"] is False
        # magnitude (0.35 > 0.15) and direction (window bias < 0) agree
        assert gate.compute_calibration_mode() is DelegationMode.UNDERCONFIDENT
        assert gate.check(_action(2)).name == "EXECUTE"  # under-conf needs HIGH
        assert gate.check(_action(3)).name == "DELEGATE"

    def test_calibration_state_is_one_clock(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 5, accuracy=0.0)
        _feed(cal, 250, accuracy=1.0)
        state = cal.calibration_state(window=True)
        assert set(state) == {
            "window",
            "n_eff",
            "ece",
            "bias",
            "overconfident",
            "underconfident",
        }
        assert state["window"] is True
        assert state["n_eff"] == 200
        assert state["ece"] == cal.compute_ece(window=True)
        assert state["bias"] == cal.compute_bias(window=True)
        assert state["overconfident"] == (state["bias"] > cal.drift_threshold)
        assert state["underconfident"] == (state["bias"] < -cal.drift_threshold)
        lifetime = cal.calibration_state()
        assert lifetime["n_eff"] == 255
        assert lifetime["ece"] == cal.compute_ece()


# ── 4. the flip point is flat in lifetime ────────────────────────────────


class TestFlipPoint:
    @pytest.mark.parametrize("lifetime", [200, 1000, 5000])
    def test_mode_flip_is_23_outcomes_at_every_lifetime(self, lifetime: int) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, lifetime, accuracy=0.9)
        assert cal.compute_ece() <= 0.05  # lifetime says well calibrated
        assert _delegate_after(cal) == 23

    def test_the_mode_moves_to_overconfident_and_delegates_moderate(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 1000, accuracy=0.9)
        gate = DelegationGate(calibrator=cal)
        assert gate.compute_calibration_mode() is DelegationMode.WELL_CALIBRATED
        assert gate.check(_action(2)).name == "EXECUTE"
        for _ in range(23):
            cal.record(CONF, False)
        assert gate.compute_calibration_mode() is DelegationMode.OVERCONFIDENT
        assert gate.check(_action(2)).name == "DELEGATE"


# ── 5. restart keeps the window's evidence count ─────────────────────────


class TestRestart:
    def test_n_eff_and_the_windowed_mode_survive_a_round_trip(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 1000, accuracy=0.9)
        _feed(cal, 300, accuracy=0.0)
        restored = ConfidenceCalibrator.from_dict(cal.to_dict())

        assert restored.n_eff == 200 == cal.n_eff
        assert restored.compute_ece(window=True) == cal.compute_ece(window=True)
        assert restored.compute_bias(window=True) == cal.compute_bias(window=True)
        assert (
            DelegationGate(calibrator=restored).compute_calibration_mode()
            is DelegationMode.OVERCONFIDENT
        )

    def test_a_legacy_payload_without_predictions_is_uncalibrated_not_well(
        self,
    ) -> None:
        # a payload that recorded lifetime counters but no window: the guard
        # must refuse it rather than reading an empty window as ECE 0.0
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 100, accuracy=0.9)
        payload = cal.to_dict()
        payload["predictions"] = []
        restored = ConfidenceCalibrator.from_dict(payload)
        assert restored.total_predictions == 100
        assert restored.n_eff == 0
        assert (
            DelegationGate(calibrator=restored).compute_calibration_mode()
            is DelegationMode.UNCALIBRATED
        )


# ── 6. scope boundary: the lifetime consumers are untouched ──────────────


class TestScopeBoundary:
    def test_summary_reports_both_clocks(self) -> None:
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 5, accuracy=0.0)
        _feed(cal, 250, accuracy=1.0)
        s = cal.summary()
        assert s["ece"] == round(cal.compute_ece(), 4)
        assert s["n_eff"] == 200
        assert s["window_size"] == 200
        assert s["window_ece"] == round(cal.compute_ece(window=True), 4)
        assert s["window_bias"] == round(cal.compute_bias(window=True), 4)
        assert s["window_overconfident"] is False
        assert s["total_predictions"] == 255

    def test_is_overconfident_and_adjust_weights_stay_lifetime(self) -> None:
        # documented boundary of this change: these readers were NOT re-based
        cal = ConfidenceCalibrator(num_bins=10, window_size=200)
        _feed(cal, 600, accuracy=0.6)  # lifetime overconfident
        _feed(cal, 200, accuracy=0.9)  # window clean
        assert cal.is_overconfident == (cal.compute_bias() > cal.drift_threshold)
        assert cal.is_overconfident is True
        assert cal.calibration_state(window=True)["overconfident"] is False
        assert cal.adjust_weights() is True  # lifetime bias > threshold

    def test_the_gate_tolerates_a_calibrator_without_n_eff_or_window(self) -> None:
        class Double:
            """Old-style double: lifetime counters, no window argument."""

            total_predictions = 50
            bias = 0.2

            def compute_ece(self) -> float:
                return 0.3

            @property
            def is_overconfident(self) -> bool:
                return True

        gate = DelegationGate(calibrator=Double())
        assert gate.compute_calibration_mode() is DelegationMode.OVERCONFIDENT
        assert gate.stats["calibrator_n_eff"] == 50
