"""Tests pinning the measurements in ``examples/distributed_semantics_probe.py``.

Research direction 4.1 (distributed systems architecture).  Each test pins one
contract the probe found *absent* in an isonome fleet, so that the research
doc's four gaps cannot silently close (or widen) without the probe agreeing.
"""

from __future__ import annotations

import pytest

from examples.distributed_semantics_probe import (
    _bus,
    cell_cut,
    cell_event_log,
    cell_idempotency,
)


@pytest.fixture(scope="module")
def cut() -> dict:
    return cell_cut()


@pytest.fixture(scope="module")
def events() -> dict:
    return cell_event_log()


@pytest.fixture(scope="module")
def bus() -> dict:
    import asyncio

    return asyncio.run(_bus())


@pytest.fixture(scope="module")
def ident() -> dict:
    return cell_idempotency()


# ── A: cut (DEP-026) ──────────────────────────────────────────────────────


def test_snapshot_carries_a_tick(cut: dict) -> None:
    """DEP-026: the snapshot can be labelled with the agent tick."""
    assert cut["snapshot_fields"] == ["agent_id", "axes", "tick", "timestamp", "trigger"]
    assert cut["snapshot_has_tick"] is True
    assert cut["member_snapshot_ticks"] == [12, 10, 4]


def test_fleet_view_names_the_ticks_it_mixes(cut: dict) -> None:
    assert cut["cut_can_name_a_tick"] is True
    assert {"min_tick", "max_tick", "missing_tick"} <= set(cut["view_summary_tick_keys"])


def test_cut_reports_skew_min_max_and_mixed(cut: dict) -> None:
    """The exit question: 12/10/4 → min 4, max 12, skew 8, mixed True."""
    c = cut["cut"]
    assert (c["min_tick"], c["max_tick"], c["skew"]) == (4, 12, 8)
    assert c["mixed"] is True
    assert c["complete"] is True
    assert c["unit"] == "agent_tick"
    assert sorted(c["members"].values()) == [4, 10, 12]
    assert cut["cut_skew_matches_tick_skew"] is True


def test_cut_is_on_the_summary_and_agrees_with_the_descriptor_path(cut: dict) -> None:
    assert cut["summary_cut_present"] is True
    assert cut["descriptor_cut_agrees"] is True


def test_evenly_ticked_fleet_is_not_mixed(cut: dict) -> None:
    ec = cut["even_cut"]
    assert (ec["min_tick"], ec["max_tick"], ec["skew"]) == (6, 6, 0)
    assert ec["mixed"] is False
    assert ec["complete"] is True


def test_bare_engine_snapshot_has_no_tick_and_is_an_incomplete_cut(cut: dict) -> None:
    """An engine cannot know the agent tick: its own counter is the ordinal."""
    assert cut["bare_snapshot_tick"] is None
    bc = cut["bare_cut"]
    assert bc["skew"] is None
    assert bc["mixed"] is False
    assert bc["complete"] is False
    assert len(bc["missing_tick"]) == 1
    assert list(bc["members"].values()) == [None]


def test_members_of_a_view_are_at_different_ticks(cut: dict) -> None:
    assert cut["member_tick_counts"] == [12, 10, 4]
    assert cut["tick_skew"] == 8


def test_descriptor_carries_the_agent_tick(cut: dict) -> None:
    assert cut["descriptor_ticks"] == cut["member_tick_counts"]
    assert cut["descriptor_carries_tick"] is True


def test_engine_event_counter_is_zero_without_a_log(cut: dict) -> None:
    # ``EquilibriumEngine._tick`` is the event-sequence counter, not a step
    # counter: it only advances when an event is recorded.
    assert cut["engine_ticks"] == [0, 0, 0]


# ── B: event log ──────────────────────────────────────────────────────────


def test_event_carries_an_identity_and_its_recorder(events: dict) -> None:
    """DEP-025: event_id, agent_id and agent_tick are on the event."""
    assert events["has_event_id"] is True
    assert events["has_agent_id"] is True
    assert events["has_agent_tick"] is True
    assert "tick" in events["event_fields"]
    assert events["event_ids_monotone"] is True
    assert events["agent_id_matches_recorder"] is True


def test_agent_does_not_enable_an_event_log_by_default(events: dict) -> None:
    assert events["agent_has_event_log_by_default"] is True


def test_agent_can_ask_for_a_log(events: dict) -> None:
    """``IsonomeAgent(enable_event_log=True)`` — the flag is opt-in."""
    assert events["agent_enables_log_on_request"] is True
    # ...and without it the ordinal never moves
    assert events["plain_ordinal_before_after_walk"] == [0, 0]


def test_event_tick_is_still_not_the_agent_tick(events: dict) -> None:
    assert events["agent_ticks"] == [10, 10, 10]
    assert events["event_counter_ticks"] == [80, 80, 80]
    assert events["event_tick_equals_agent_tick"] is False
    # hand-applied feedback lands *before* the tick that counts it, so those
    # events carry the tick count at that moment: 0…9, never 10.
    assert events["hand_applied_agent_ticks"] == list(range(10))
    assert events["hand_applied_agent_tick_max"] == 9


def test_tick_driven_agent_tick_reads_ten_while_the_ordinal_reads_eighty(
    events: dict,
) -> None:
    """The DEP-025 exit question, on the real path (feedback inside tick())."""
    td = events["tick_driven"]
    assert td["agent_ticks"] == 10
    assert td["feedback_events"] == 80
    assert td["ordinal"] >= 80
    assert td["agent_tick_values"] == list(range(1, 11))
    assert td["agent_tick_max"] == 10
    assert td["agent_tick_equals_ordinal"] is False
    assert td["agent_id_ok"] is True
    assert td["event_ids_monotone"] is True


def test_tick_numbers_collide_across_agents(events: dict) -> None:
    assert events["ticks_present_in_every_agent"] == 80
    assert events["tick_is_global"] is False


def test_merged_log_keeps_agent_attribution(events: dict) -> None:
    """Two logs merged: ordinals still collide, agent_id still separates."""
    mg = events["merged"]
    assert mg["events"] == 160
    assert mg["by_agent"] == [80, 80]
    assert mg["attribution_kept"] is True
    assert mg["distinct_agent_ids"] == 2
    assert mg["ordinals_collide"] is True
    assert mg["ids_unique_per_agent"] is True


def test_bounded_log_evicts_oldest_and_reports_dropped_before(events: dict) -> None:
    assert events["bounded_log_keeps"] == 5
    assert events["bounded_log_total"] == 8
    assert events["bounded_log_evicts_oldest"] is True
    # ids are never reused: after 8 records with max 5, the front is id 3
    assert events["bounded_log_dropped_before"] == 3
    assert events["bounded_log_first_event_id"] == 3


# ── C: bus ────────────────────────────────────────────────────────────────


def test_publish_drops_past_capacity_silently(bus: dict) -> None:
    assert bus["published"] == 8
    assert bus["delivered"] == 5
    assert bus["dropped"] == 3
    assert bus["publish_returns"] == "NoneType"


def test_publish_before_start_delivers_nothing(bus: dict) -> None:
    assert bus["publish_before_start_delivers"] is False


def test_subscribers_may_complete_out_of_order(bus: dict) -> None:
    assert bus["subscriber_completion_order"] == [4, 3, 2, 1, 0]
    assert bus["subscriber_reorders"] is True


def test_handler_error_does_not_reach_the_publisher(bus: dict) -> None:
    assert bus["handler_raises_reported_to_publisher"] is False
    assert bus["loop_reported_handler_errors"] == 1


def test_bus_has_no_production_caller(bus: dict) -> None:
    assert bus["production_callers"] == 0


# ── D: idempotency ────────────────────────────────────────────────────────


def test_store_does_not_deduplicate(ident: dict) -> None:
    assert ident["entries_after_two_identical_stores"] == 2
    assert ident["batch_entries_after_duplicate"] == 2
    assert ident["deduplicated"] is False


def test_content_hash_is_never_compared(ident: dict) -> None:
    assert ident["content_hashes_equal"] is True
    assert ident["content_hash_call_sites_in_package"] == 0
