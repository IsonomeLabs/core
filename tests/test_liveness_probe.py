"""Tests pinning the measurements in ``examples/liveness_probe.py``.

Research direction 8 (liveness monitors for adaptive components).  Each test
pins one number the probe measured about what an adaptive component gives up
and whether anything reports it.  The doc's claims — "the spend outlives the
cause", "the cooldown is refreshed by the traffic it suppresses", "no
component exposes an authority" — are only true as long as these numbers hold.
"""

from __future__ import annotations

import pytest

from examples.liveness_probe import (
    attention_cell,
    cooldown_cell,
    damping_cell,
    delegation_cell,
    inventory_cell,
    rehearsal_cell,
)


@pytest.fixture(scope="module")
def damping() -> dict:
    return damping_cell()


@pytest.fixture(scope="module")
def attention() -> dict:
    return attention_cell()


@pytest.fixture(scope="module")
def delegation() -> dict:
    return delegation_cell()


@pytest.fixture(scope="module")
def rehearsal() -> dict:
    return rehearsal_cell()


@pytest.fixture(scope="module")
def cooldown() -> dict:
    return cooldown_cell()


@pytest.fixture(scope="module")
def inventory() -> dict:
    return inventory_cell()


# ── A: damping — the spend outlives the cause ─────────────────────────────


def test_burst_spends_more_than_half_the_gain_of_the_worst_axis(damping: dict) -> None:
    peak = damping["peak"]
    assert peak["worst_axis"] == "sequential_parallel"
    assert peak["worst_authority"] == pytest.approx(0.5286, abs=5e-4)
    assert peak["worst_base_damping"] == pytest.approx(0.3)
    assert peak["worst_effective_damping"] == pytest.approx(0.63, abs=5e-3)
    assert peak["axes_below_0_9"] == 7


def test_cause_is_no_longer_binding_when_the_spend_is_at_its_peak(
    damping: dict,
) -> None:
    """The controller's own trigger (severity > 1.0) is satisfied at the end of
    the burst while 42% of the 1.0-gain is gone: the cut suppresses the
    statistic that justified it."""
    peak = damping["peak"]
    assert peak["max_severity_at_end"] == pytest.approx(0.7051, abs=5e-3)
    assert peak["cause_binding_at_end"] is False
    assert peak["last_trigger_tick"] == 186


def test_authority_returns_after_nine_quiet_ticks(damping: dict) -> None:
    assert damping["quiet_ticks_to_full_authority"] == 9
    # 13 ticks of burst after the last trigger + 9 quiet ticks
    assert damping["ticks_from_last_trigger_to_full_authority"] == 22


def test_iid_noise_spends_nothing(damping: dict) -> None:
    assert damping["iid_noise_min_authority"] == 1.0
    assert damping["iid_noise_min_authority_mean"] == 1.0


# ── B: attention threshold — one observation is the whole evidence ────────


def test_one_gc_observation_moves_the_threshold(attention: dict) -> None:
    assert attention["base_threshold"] == 0.85
    assert attention["after_one_ineffective_gc"] == pytest.approx(0.79)
    assert attention["after_one_effective_gc"] == pytest.approx(0.89)
    assert attention["after_one_fully_effective_gc"] == pytest.approx(0.98)
    assert attention["swing_per_observation"] == pytest.approx(0.10)


def test_evidence_guard_is_a_single_sample(attention: dict) -> None:
    assert attention["evidence_samples_required"] == 1
    assert attention["alternating_trace"][0] == pytest.approx(0.79)
    assert attention["alternating_trace"][1] == pytest.approx(0.84)


def test_the_reachable_range_is_narrow_but_not_empty(attention: dict) -> None:
    assert (attention["min_threshold"], attention["max_threshold"]) == (0.6, 0.98)
    # with a 0.85 base the reachable band is [0.79, 0.98], not the full clamp
    assert attention["after_one_ineffective_gc"] > attention["min_threshold"]


def test_silence_points_toward_the_floor_if_the_tick_is_called(attention: dict) -> None:
    assert attention["silence_before_tick"] == pytest.approx(0.89)
    assert attention["silence_after_50_ticks_of_decay"] < attention["silence_before_tick"]


# ── C: delegation — a weak dimension is critical, and it clears in 68 trials ──


def test_weak_vigilance_escalates_a_moderate_gate(delegation: dict) -> None:
    assert delegation["calibration_mode"] == "MODERATE"
    assert delegation["mode_with_weak_dimension"] == "METACOGNITIVELY_BLIND"
    assert delegation["weak_dimensions"] == ["epistemic_vigilance"]
    assert delegation["severity"] == "critical"


def test_critical_severity_delegates_even_low_risk(delegation: dict) -> None:
    assert delegation["effective_risk_threshold"] == 1
    assert delegation["decision_on_risk_2"] == "DELEGATE"
    assert delegation["decision_on_risk_1"] == "DELEGATE"


def test_weak_dimension_clears_68_trials_after_the_stream_improves(
    delegation: dict,
) -> None:
    assert delegation["weak_dimension_evidence_window"] == 200
    assert delegation["trials_to_clear_weak_dimension"] == 68


def test_outcomes_walk_the_risk_threshold_never_the_ece_boundary(
    delegation: dict,
) -> None:
    """DEP-030 fix (iter-053): 300 successful outcomes drive the decision knob
    to its CRITICAL ceiling; the ECE regime boundary does not move."""
    assert delegation["ece_threshold_start"] == pytest.approx(0.15)
    assert delegation["ece_threshold_after_walk"] == pytest.approx(0.15)
    assert delegation["risk_threshold_start"] == pytest.approx(2.0)
    assert delegation["risk_threshold_after_walk"] == pytest.approx(4.0)
    assert delegation["outcomes_to_risk_ceiling"] == 38


def test_successful_outcomes_no_longer_flip_the_gate_toward_delegating(
    delegation: dict,
) -> None:
    """The DEP-030 inversion is gone: 49 successful outcomes leave a
    borderline MODERATE gate in MODERATE/EXECUTE with the ECE boundary at
    0.15.  Previously 3 successes flipped it to OVERCONFIDENT/DELEGATE."""
    inv = delegation["adapt_direction"]
    assert inv["before"] == {
        "ece": 0.15,
        "ece_threshold": 0.15,
        "risk_threshold": 2.0,
        "mode": "MODERATE",
        "decision": "EXECUTE",
    }
    assert inv["outcomes_to_flip"] is None
    assert inv["probed_outcomes"] == 49
    assert inv["after"] == {
        "ece_threshold": 0.15,
        "risk_threshold": 4.0,
        "mode": "MODERATE",
        "decision": "EXECUTE",
    }
    assert inv["adapt_rule_guard_outcomes"] == 3


def test_high_accuracy_narrows_an_overconfident_gate(delegation: dict) -> None:
    """Direction matches the docstring: high accuracy -> fewer delegations.
    On an OVERCONFIDENT gate, 3 successes raise the risk cutoff to 2.04 and a
    risk-2 action flips DELEGATE -> EXECUTE while HIGH-risk still delegates."""
    hi = delegation["adapt_direction"]["high_accuracy"]
    assert hi["before"] == {
        "mode": "OVERCONFIDENT",
        "risk_threshold": 2.0,
        "decision_on_risk_2": "DELEGATE",
        "decision_on_risk_3": "DELEGATE",
    }
    assert hi["outcomes_to_narrow"] == 3
    assert hi["after"] == {
        "mode": "OVERCONFIDENT",
        "risk_threshold": 2.04,
        "decision_on_risk_2": "EXECUTE",
        "decision_on_risk_3": "DELEGATE",
    }


def test_low_accuracy_widens_the_overconfident_gate(delegation: dict) -> None:
    """Failed delegation lowers the cutoff to the LOW floor (1.0), at which
    point a LOW-risk action is delegated too (37 outcomes)."""
    lo = delegation["adapt_direction"]["low_accuracy"]
    assert lo["before"] == {"risk_threshold": 2.0, "decision_on_risk_1": "EXECUTE"}
    assert lo["outcomes_to_delegate_low"] == 37
    assert lo["after"] == {"risk_threshold": 1.0, "decision_on_risk_1": "DELEGATE"}


# ── D: rehearsal scheduler — the ceiling absorbs the spacing law ──────────


def test_half_the_grid_is_on_the_ceiling(rehearsal: dict) -> None:
    assert rehearsal["grid_points"] == 25
    assert rehearsal["grid_clamped_at_max"] == 13
    assert rehearsal["grid_clamped_at_min"] == 0


def test_the_ceiling_binds_by_rehearsal_seven_to_ten(rehearsal: dict) -> None:
    assert rehearsal["first_rehearsal_count_at_ceiling"] == {
        "0.0": 10,
        "0.5": 8,
        "1.0": 7,
    }


def test_the_half_life_outruns_the_ceiling_by_two_orders_of_magnitude(
    rehearsal: dict,
) -> None:
    assert rehearsal["max_interval"] == 86400.0
    assert rehearsal["min_interval"] == 300.0
    assert rehearsal["effective_half_life_at_rc20"] == pytest.approx(11970924.2, rel=1e-3)
    assert rehearsal["half_life_over_ceiling_at_rc20"] == pytest.approx(138.6, abs=0.2)


# ── E: cooldown — the window is refreshed by the traffic it suppresses ────


def test_a_one_per_tick_source_is_pinned_at_the_floor(cooldown: dict) -> None:
    assert cooldown["first_ten_multipliers"] == [
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.0312,
        0.0156,
        0.01,
        0.01,
        0.01,
    ]
    assert cooldown["floor_hit_index"] == 7
    assert cooldown["hits_at_floor"] == 43
    assert cooldown["mean_authority_after_floor"] == pytest.approx(0.01)


def test_the_only_exit_is_silence(cooldown: dict) -> None:
    assert cooldown["silent_ticks_needed_to_reset"] == 6
    assert cooldown["multiplier_after_6_silent_ticks"] == pytest.approx(1.0)
    assert cooldown["mean_authority_over_run"] == pytest.approx(0.0483, abs=1e-3)


# ── F: inventory — nothing exposes a liveness quantity ────────────────────


def test_no_component_exposes_a_liveness_name(inventory: dict) -> None:
    assert inventory["any_liveness_name"] is False
    for name, surface in inventory["components"].items():
        assert surface["liveness_names"] == [], f"{name} grew a liveness name"


def test_nothing_adaptive_is_on_in_a_default_engine(inventory: dict) -> None:
    assert inventory["default_engine_enabled"] == {
        "adaptive_damping": False,
        "feedback_cooldown": False,
        "safety_filter": False,
    }


def test_four_of_five_can_be_reset_but_only_behind_reset(inventory: dict) -> None:
    comps = inventory["components"]
    assert comps["AdaptiveDampingController"]["has_reset"] is True
    assert comps["FeedbackCooldownManager"]["has_reset"] is True
    assert comps["RehearsalScheduler"]["has_reset"] is False
