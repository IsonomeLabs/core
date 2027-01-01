"""Tests pinning the measurements in ``examples/arbitration_probe.py``.

Research direction 11 (cross-pillar arbitration on a shared tension axis).  Each
test pins one number the probe measured about what happens when more than one
Feedback lands on the same axis in one ``apply_feedback_batch`` call.
"""

from __future__ import annotations

import pytest

from examples.arbitration_probe import (
    log_cell,
    menu_cell,
    order_cell,
    invariants_cell,
    reachable_cell,
    rule_cell,
    shadow_cell,
)


@pytest.fixture(scope="module")
def rule() -> dict:
    return rule_cell()


@pytest.fixture(scope="module")
def menu() -> dict:
    return menu_cell()


@pytest.fixture(scope="module")
def order() -> dict:
    return order_cell()


@pytest.fixture(scope="module")
def log() -> dict:
    return log_cell()


@pytest.fixture(scope="module")
def reachable() -> dict:
    return reachable_cell()


@pytest.fixture(scope="module")
def shadow() -> dict:
    return shadow_cell()


@pytest.fixture(scope="module")
def invariants() -> dict:
    return invariants_cell()


# ── A: the composition rule is last-writer-wins ──────────────────────────────


def test_same_sign_pair(rule: dict) -> None:
    same = rule["same_sign"]
    assert same["batch"] == -0.1385
    assert same["sequential"] == -0.1605
    assert same["batch_reversed"] == -0.122


def test_batch_matches_last_writer_only(rule: dict) -> None:
    same = rule["same_sign"]
    assert same["matches_last_writer"] is True
    assert same["matches_sum"] is False
    assert same["rules"]["last_writer"] == same["batch"]


def test_batch_is_not_sequential(rule: dict) -> None:
    for key in ("same_sign", "opposite_sign", "high_conf_then_low_conf"):
        assert rule[key]["batch_equals_sequential"] is False
        assert rule[key]["order_changes_result"] is True


def test_opposite_signs_do_not_cancel(rule: dict) -> None:
    """-0.10 and +0.30 cancel to -0.023 under sum; the batch takes the +0.30."""
    opp = rule["opposite_sign"]
    assert opp["batch"] == 0.0155
    assert opp["sequential"] == -0.023
    assert opp["batch_reversed"] == -0.1385
    assert opp["rules"]["sum"] == -0.023


def test_confidence_is_not_priority(rule: dict) -> None:
    """A confidence-0.1 push arriving last overrides a confidence-0.9 push."""
    hlc = rule["high_conf_then_low_conf"]
    assert hlc["batch"] == -0.111
    assert hlc["batch_reversed"] == 0.098
    assert hlc["rules"]["max_confidence"] == 0.098
    assert hlc["rules"]["last_writer"] == hlc["batch"]


def test_start_position_and_damping(rule: dict) -> None:
    assert rule["start_position"] == -0.1
    assert rule["damping"] == 0.45


# ── B: the rule menu and the spread ──────────────────────────────────────────


def test_rule_menu_positions(menu: dict) -> None:
    assert menu["rule_positions"] == {
        "sum": -0.002375,
        "last_writer": -0.122,
        "first_writer": -0.145375,
        "max_confidence": 0.065,
        "confidence_weighted_mean": -0.051226,
        "mean": -0.067458,
    }


def test_engine_is_last_writer_on_the_menu(menu: dict) -> None:
    assert menu["engine_actual"] == -0.122
    assert menu["engine_matches"] == ["last_writer"]


def test_menu_spread_and_conflict(menu: dict) -> None:
    assert menu["spread"] == 0.210375
    assert menu["conflict_ratio"] == 0.579882
    assert menu["signed_total"] == 0.1775
    assert menu["total_magnitude"] == 0.4225


def test_aggregate_flips_sign_against_the_sum(menu: dict) -> None:
    assert menu["sign_flip_vs_sum"] is True
    assert menu["sum_rule_position"] == -0.002375


# ── C: order dependence and tick boundaries ──────────────────────────────────


def test_three_feedbacks_give_three_end_positions(order: dict) -> None:
    assert order["distinct_count"] == 3
    assert order["distinct_end_positions"] == [-0.1396, -0.0868, 0.01]
    assert order["all_permutations_equal"] is False


def test_permutation_table(order: dict) -> None:
    assert order["permutations"] == {
        "012": -0.0868,
        "021": 0.01,
        "102": -0.0868,
        "120": -0.1396,
        "201": 0.01,
        "210": -0.1396,
    }


def test_splitting_a_batch_across_ticks_changes_the_result(order: dict) -> None:
    assert order["single_batch"] == -0.0868
    assert order["split_2_then_1"] == 0.0232
    assert order["split_equals_batch"] is False
    assert order["sequential_any_order"] == -0.0164


def test_weakest_feedback_wins_when_it_is_last(order: dict) -> None:
    assert order["weakest_last"] == -0.10275
    assert order["weakest_first"] == 0.16125
    assert order["weakest_wins_when_last"] is True
    assert order["confidence_decides_priority"] is False


# ── D: what the event log records ────────────────────────────────────────────


def test_single_feedback_logged_delta_is_not_the_movement(log: dict) -> None:
    base = log["single_feedback_baseline"]
    assert base["actual_change"] == -0.0385
    assert base["logged_delta"] == -0.07
    assert base["before_plus_delta_equals_after"] is False


def test_collision_writes_two_events_for_one_transition(log: dict) -> None:
    col = log["collision"]
    assert col["feedback_count"] == 2
    assert col["feedback_applied_events"] == 2
    assert col["actual_change"] == 0.1155
    assert col["log_chain_continuous"] is False


def test_dropped_feedback_gets_an_event_claiming_the_move(log: dict) -> None:
    events = log["collision"]["events"]
    cog = events[0]
    assert cog["pillar"] == "cognition"
    assert cog["position_before"] == 0.054
    assert cog["position_after"] == 0.0155
    assert log["collision"]["dropped_feedback_still_has_event"] is True


def test_log_does_not_reconstruct_the_position(log: dict) -> None:
    col = log["collision"]
    assert col["sum_logged_delta"] == 0.14
    assert col["sum_abs_logged_delta"] == 0.28
    assert col["log_reconstructs_position"] is False


def test_clipped_collision_reconstructs_a_wrong_before(log: dict) -> None:
    clip = log["clip_case"]
    assert clip["position_at_clip"] == 1.0
    assert clip["end"] == 1.0
    befores = [
        (e["type"], e["pillar"], e["position_before"]) for e in clip["events"]
    ]
    assert ("feedback_applied", "cognition", 0.67) in befores
    assert ("feedback_applied", "praxis", 0.615) in befores


def test_clipped_events_are_logged_with_the_overshoot(log: dict) -> None:
    clipped = [e for e in log["clip_case"]["events"] if e["type"] == "clipped"]
    assert [(e["pillar"], e["delta"]) for e in clipped] == [
        ("cognition", -0.33),
        ("praxis", -0.385),
    ]


def test_no_event_type_records_a_superseded_feedback(log: dict) -> None:
    assert log["has_superseded_event_type"] is False
    assert "superseded" not in log["event_types"]
    assert len(log["event_types"]) == 8


def test_conflict_detector_reports_the_collision(log: dict) -> None:
    det = log["conflict_detector"]
    axis, pillars, intensity, deltas = det["after_collision"][0]
    assert axis == "consolidate_prune"
    assert pillars == ["cognition", "mneme"]
    assert intensity == 0.14
    assert deltas == {"cognition": -0.07, "mneme": 0.21}


def test_conflict_detector_ignores_same_sign_collisions(log: dict) -> None:
    assert log["conflict_detector"]["same_sign_collision_reports"] == []


# ── E: reachable collisions ──────────────────────────────────────────────────


def test_static_feedback_sites(reachable: dict) -> None:
    assert reachable["site_count"] == 10
    assert set(reachable["axes_written_by_more_than_one_package"]) == {
        "shallow_deep",
        "consolidate_prune",
        "explore_exploit",
    }


def test_exactly_one_cross_pillar_write(reachable: dict) -> None:
    cross = reachable["cross_pillar_sites"]
    assert len(cross) == 1
    assert cross[0]["axis"] == "consolidate_prune"
    assert cross[0]["axis_owner"] == "mneme"
    assert cross[0]["emitting_package"] == "cognition"


def test_real_tick_produces_a_collision(reachable: dict) -> None:
    tick = reachable["real_tick"]
    assert tick["cognition_emitted"] == [["cognition", "consolidate_prune", -0.08, 0.5]]
    assert tick["mneme_emitted"] == [["mneme", "consolidate_prune", -0.1, 0.7]]
    assert tick["batch_size"] == 2
    assert tick["before"] == -0.1
    assert tick["after"] == -0.1385
    assert tick["applied_winner"] == "mneme"


def test_real_tick_counterfactual_rules(reachable: dict) -> None:
    cf = reachable["real_tick"]["counterfactual_rules"]
    assert cf["sum"] == -0.1605
    assert cf["last_writer"] == -0.1385
    assert cf["confidence_weighted_mean"] == -0.131625
    assert cf["mean"] == -0.13025
    assert reachable["real_tick"]["engine_equals"] == ["last_writer", "max_confidence"]


def test_batch_order_is_fixed_by_pillar_order(reachable: dict) -> None:
    bo = reachable["batch_order"]
    assert bo["pillar_map_keys_default"] == ["cognition", "mneme"]
    assert bo["pillar_map_keys_mneme_first_kwarg"] == ["cognition", "mneme"]
    assert bo["order_fixed_regardless_of_kwargs"] is True
    assert bo["after_default_order"] == -0.1385
    assert bo["after_reversed_batch"] == -0.122
    assert bo["reversed_would_change_result"] is True


# ── F: what a dropped feedback still does ────────────────────────────────────


def test_dropped_feedbacks_consume_cooldown_budget(shadow: dict) -> None:
    cd = shadow["cooldown"]
    assert cd["feedbacks_offered"] == 3
    assert cd["actual_steps"] == 1
    assert cd["axis_start"] == -0.1
    assert cd["axis_after_batch"] == -0.067
    assert cd["state_after"]["hit_count"] == 3
    assert cd["state_after"]["current_multiplier"] == 0.25
    assert cd["next_push_multiplier"] == 0.125


def test_engine_counts_one_step_where_the_batch_had_two(shadow: dict) -> None:
    assert shadow["engine_counters"] == {
        "engine_total_feedback_received": 1,
        "engine_feedback_count": 1,
        "batch_len": 2,
    }


def test_agent_counter_overstates_what_the_engine_applied(shadow: dict) -> None:
    ac = shadow["agent_counters_after_collision_tick"]
    assert ac["agent_feedback_applied"] == 2
    assert ac["engine_total_feedback_received"] == 1
    assert shadow["agent_counts_more_than_engine"] is True


# ── G: the invariant checklist ───────────────────────────────────────────────


def test_invariants(invariants: dict) -> None:
    assert invariants == {
        "commutative": False,
        "batch_equals_sequential": False,
        "associative_across_ticks": False,
        "log_chain_continuous": False,
        "every_feedback_has_its_own_transition": False,
        "distinct_event_position_before": 3,
        "conservation_logged_delta": False,
        "deterministic_repeat_same_input": True,
        "result_depends_on_batch_order": True,
        "winner_is_last_in_batch": True,
    }
