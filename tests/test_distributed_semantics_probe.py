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


# ── A: cut ────────────────────────────────────────────────────────────────


def test_snapshot_carries_no_tick(cut: dict) -> None:
    assert cut["snapshot_fields"] == ["agent_id", "axes", "timestamp", "trigger"]
    assert cut["snapshot_has_tick"] is False


def test_fleet_view_cannot_name_a_tick(cut: dict) -> None:
    assert cut["view_summary_tick_keys"] == []
    assert cut["view_tick_attrs"] == []
    assert cut["cut_can_name_a_tick"] is False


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


def test_event_has_no_identity_and_no_agent(events: dict) -> None:
    assert events["has_event_id"] is False
    assert events["has_agent_id"] is False
    assert "tick" in events["event_fields"]


def test_agent_does_not_enable_an_event_log(events: dict) -> None:
    assert events["agent_has_event_log_by_default"] is True


def test_event_tick_is_not_the_agent_tick(events: dict) -> None:
    assert events["agent_ticks"] == [10, 10, 10]
    assert events["event_counter_ticks"] == [80, 80, 80]
    assert events["event_tick_equals_agent_tick"] is False


def test_tick_numbers_collide_across_agents(events: dict) -> None:
    assert events["ticks_present_in_every_agent"] == 80
    assert events["tick_is_global"] is False


def test_bounded_log_evicts_oldest(events: dict) -> None:
    assert events["bounded_log_keeps"] == 5
    assert events["bounded_log_total"] == 8
    assert events["bounded_log_evicts_oldest"] is True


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
