"""Tests pinning the measurements in ``examples/vla_context_probe.py``.

Research direction 16 (who owns the frames the policy saw?): the architecture
diagram claims N inference contexts (one per agent), observation ring buffers of
size 10, and a shared world state published at 200 Hz.  The probe asks what
observation history a policy actually gets, who owns it, and whether the loop
that exists could carry a 200 Hz world publisher.

These tests pin:

* observation buffer: the only history is ``CortexLayer.buffer`` (a
  ``DiscrepancyBuffer`` of depth 10), JEPA keeps none; the buffer keeps the
  producer's frame tensor by reference, so ten entries are ten aliases of the
  live driver frame (one distinct frame sum over 14 ticks); it is a list with
  ``pop(0)``, owned by cortex alone;
* inference context: one policy slot per agent, no context object and no config
  field, two agents are two ``load_vla`` calls and no sharing, and the policy
  call is synchronous on the event loop — a 25 ms policy blocks a 2 ms heartbeat
  for ~25 ms and two agents on one loop serialize (~2 × 25 ms);
* world state: one producer, three readers of the same object per tick, no
  world/ring/context attribute anywhere, no source hits for world_state /
  shared_world / ring_buffer / observation_buffer, and a 10 ms tick period
  (100 Hz) is the fastest this loop can publish — 200 Hz is not reachable.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from examples.vla_context_probe import (
    inference_context_cell,
    observation_buffer_cell,
    world_state_cell,
)

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def obs() -> dict:
    return observation_buffer_cell()


@pytest.fixture(scope="module")
def ctx() -> dict:
    return inference_context_cell()


@pytest.fixture(scope="module")
def world() -> dict:
    return world_state_cell()


# ---------------------------------------------------------------------------
# cell A — the observation buffer
# ---------------------------------------------------------------------------


class TestObservationBuffer:
    def test_the_only_history_is_a_depth_10_discrepancy_buffer(self, obs: dict) -> None:
        assert obs["buffer_class"] == "DiscrepancyBuffer"
        assert obs["buffer_max_size"] == 10
        assert obs["retained_entries"] == 10
        assert obs["raw_states_seen_by_policy"] == 14

    def test_jepa_keeps_no_history(self, obs: dict) -> None:
        assert obs["jepa_history_attrs"] == []

    def test_policy_sees_one_fresh_raw_state_per_tick(self, obs: dict) -> None:
        assert obs["distinct_raw_states_seen_by_policy"] == obs["raw_states_seen_by_policy"]
        assert obs["perceive_calls"] == obs["ticks_run"]

    def test_buffer_retains_the_policy_input_object(self, obs: dict) -> None:
        assert obs["last_entry_is_policy_input"] is True

    def test_ten_entries_collapse_to_the_live_frame(self, obs: dict) -> None:
        # the driver reuses one frame tensor: all ten retained entries alias it
        assert obs["retained_distinct_frame_sums"] == 1
        assert obs["history_collapsed_to_live_frame"] is True
        assert obs["retained_frame_sums"] == [obs["live_frame_sum"]] * 10

    def test_eviction_is_a_list_shift_not_a_ring(self, obs: dict) -> None:
        assert obs["buffer_is_list"] is True
        assert obs["eviction_is_pop0_hit"] is True

    def test_cortex_alone_owns_the_buffer(self, obs: dict) -> None:
        assert obs["buffer_owners"] == ["isonome/core/layers/cortex.py"]

    def test_buffer_stores_raw_state_by_reference(self) -> None:
        from isonome.core.layers.cortex import DiscrepancyBuffer

        src = inspect.getsource(DiscrepancyBuffer.add)
        assert "raw_state=raw_state" in src
        assert "clone" not in src and "copy" not in src


# ---------------------------------------------------------------------------
# cell B — inference contexts
# ---------------------------------------------------------------------------


class TestInferenceContext:
    def test_one_policy_slot_and_no_context_object(self, ctx: dict) -> None:
        assert ctx["policy_slots_per_agent"] == 1
        assert ctx["context_attrs_on_jepa"] == []
        assert ctx["context_fields_in_config"] == []

    def test_two_agents_are_two_loads_and_no_sharing(self, ctx: dict) -> None:
        assert ctx["load_vla_calls_for_two_agents"] == 2
        assert ctx["shared_policy_between_agents"] is False

    def test_no_context_vocabulary_in_the_source(self, ctx: dict) -> None:
        assert ctx["source_hits"]["inference_context"] == []
        assert ctx["source_hits"]["contexts"] == []

    def test_the_policy_call_blocks_the_event_loop(self, ctx: dict) -> None:
        assert ctx["policy_is_sync_on_loop"] is True
        assert ctx["slow_policy_ms"] == pytest.approx(25.0)
        assert ctx["heartbeat_max_gap_ms"] >= 12.5
        assert ctx["loop_blocked_by_policy"] is True
        assert ctx["one_tick_ms"] >= 20.0

    def test_two_agents_on_one_loop_serialize(self, ctx: dict) -> None:
        assert ctx["two_agents_same_loop_ms"] >= 37.5
        assert ctx["two_agents_serialized"] is True

    def test_deliberate_has_no_thread_offload(self) -> None:
        from isonome.core.layers.jepa import JEPALayer

        src = inspect.getsource(JEPALayer.deliberate)
        assert "to_thread" not in src
        assert "run_in_executor" not in src
        assert "torch.no_grad()" in src


# ---------------------------------------------------------------------------
# cell C — shared world state
# ---------------------------------------------------------------------------


class TestWorldState:
    def test_one_producer_three_readers_of_one_object(self, world: dict) -> None:
        assert world["producers_per_tick"] == 1
        assert world["readers_per_tick"] == {
            "build_prompt": 1,
            "deliberate": 1,
            "buffer_add": 1,
        }
        assert world["one_object_three_readers"] is True

    def test_no_world_state_object_exists(self, world: dict) -> None:
        assert world["world_attrs_on_agent"] == []
        assert world["layer_world_attrs"] == []
        for key in ("world_state", "shared_world", "ring_buffer", "observation_buffer"):
            assert world["source_hits"][key] == [], key

    def test_tick_period_caps_the_publish_rate_at_100hz(self, world: dict) -> None:
        assert world["tick_period_s"] == pytest.approx(0.01)
        assert world["max_publish_hz"] == pytest.approx(100.0)
        assert world["can_publish_at_200_hz"] is False

    def test_the_loop_runs_near_its_ceiling(self, world: dict) -> None:
        assert 50.0 <= world["loop_effective_hz"] <= 110.0

    def test_agent_run_has_the_only_publisher_loop(self) -> None:
        from isonome.core.agent import Agent

        src = inspect.getsource(Agent.run)
        assert "await self.tick()" in src
        assert "await asyncio.sleep(self.reflex.tick_period)" in src
        for token in ("world", "publish", "200"):
            assert token not in src


# ---------------------------------------------------------------------------
# contract: the probe is read-only
# ---------------------------------------------------------------------------


class TestProbeContract:
    def test_probe_only_reads_the_agent(self) -> None:
        src = (REPO / "examples" / "vla_context_probe.py").read_text()
        assert "agent.tick()" in src
        for banned in (".buffer.add(", "safety.emergency_stop", "load_kernel("):
            assert banned not in src, banned

    def test_cell_keys_are_stable(self) -> None:
        from examples import vla_context_probe as probe

        assert set(probe.run()) == {
            "A_observation_buffer",
            "B_inference_context",
            "C_world_state",
        }
