"""Tests pinning the measurements in ``examples/transport_probe.py``.

Research direction 17 (who carries the command plane?): the architecture
diagram (8) draws a ROS2 topic graph — a partial_action per agent, a
coordinator full_action, a reflex safe_action and an fsm phase — with per-agent
VLA instances publishing at 200 Hz.  architecture-gaps §7 says there is no
ROS2 integration anywhere.  The probe asks what carries a command today, what a
message would need to cross a process boundary, and who owns the actuator.

These tests pin:

* plane absence: no rclpy/DDS import, ``MessageBus`` has no production
  importer, its six channels are layers not topics, and the coordinator reads
  the command plane through a private attribute (``soma._last_command``);
* message schema: none of PartialAction / FullAction / CorrectedMotorCommand /
  SafeMotorCommand carries a stamp, sequence number or phase (only
  FSMStateSnapshot has ``tick_count``), ``model_dump()`` cannot be fed back to
  the constructor (``dof_slice`` becomes a list), and two identical ticks are
  byte-identical payloads;
* command plane: ``Coordinator.boot()`` leaves sub-agents IDLE and
  ``_safe_agent_tick`` does not promote them, so a freshly booted coordinator
  ticks nobody and writes one zero command per tick; once forced to RUNTIME
  there are three acts per coordinator tick and the merged action is zeros
  because ``soma._last_command`` is only written on the no-bridge path;
* rate and queueing: the coordinator defaults to 200 Hz against 100 Hz agents,
  ``MessageBus.publish`` drops without a counter and spawns a task per
  delivered message, and a loopback pipe round-trip is microseconds.
"""

from __future__ import annotations

import pathlib

import pytest

from examples.transport_probe import (
    command_plane_cell,
    message_schema_cell,
    plane_absence_cell,
    rate_and_queue_cell,
)

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def plane() -> dict:
    return plane_absence_cell()


@pytest.fixture(scope="module")
def schema() -> dict:
    return message_schema_cell()


@pytest.fixture(scope="module")
def commands() -> dict:
    return command_plane_cell()


@pytest.fixture(scope="module")
def rate() -> dict:
    return rate_and_queue_cell()


# ---------------------------------------------------------------------------
# cell A — the plane that isn't there
# ---------------------------------------------------------------------------


class TestPlaneAbsence:
    def test_no_rclpy_and_no_dds_import(self, plane: dict) -> None:
        assert plane["source_hits"]["rclpy"] == 0
        assert plane["source_hits"]["dds"] == 0

    def test_ros2_appears_only_as_a_deploy_protocol_string(self, plane: dict) -> None:
        assert plane["ros2_files"] == ["isonome/cli.py"]
        assert plane["source_hits"]["ros2"] <= 3

    def test_none_of_the_four_topic_names_exists_as_an_object(self, plane: dict) -> None:
        assert plane["source_hits"]["safe_action"] == 0
        assert plane["source_hits"]["fsm_phase"] == 0
        assert plane["source_hits"]["partial_action"] == 1  # a docstring only

    def test_message_bus_has_no_production_importer(self, plane: dict) -> None:
        assert plane["message_bus_importers"] == []

    def test_bus_channels_are_layers_not_topics(self, plane: dict) -> None:
        assert plane["bus_channels"] == [
            "sensors",
            "reflex_output",
            "jepa_adjustment",
            "cortex_advice",
            "plasticity_patches",
            "error",
        ]
        assert plane["bus_channels_named_for_topics"] == []

    def test_no_transport_attribute_on_agent_or_coordinator(self, plane: dict) -> None:
        assert plane["transport_attrs_on_agent"] == []
        assert plane["transport_attrs_on_coordinator"] == []

    def test_the_partial_action_carries_a_tensor_by_reference(self, plane: dict) -> None:
        assert plane["partial_commands_is_tensor"] is True
        assert plane["coordinator_reads_by_reference"] is True


# ---------------------------------------------------------------------------
# cell B — the message
# ---------------------------------------------------------------------------


class TestMessageSchema:
    def test_the_command_plane_messages(self, schema: dict) -> None:
        assert schema["partial_fields"] == [
            "agent_id",
            "commands",
            "dof_slice",
            "priority",
            "weight",
            "active",
        ]
        assert schema["full_fields"] == [
            "commands",
            "source_map",
            "merged_from",
            "strategy",
        ]

    def test_no_command_message_carries_a_stamp(self, schema: dict) -> None:
        assert schema["stamp_fields"]["PartialAction"] == []
        assert schema["stamp_fields"]["FullAction"] == []
        assert schema["stamp_fields"]["CorrectedMotorCommand"] == []
        assert schema["stamp_fields"]["SafeMotorCommand"] == []

    def test_the_only_stamp_is_the_fsm_tick_counter(self, schema: dict) -> None:
        assert schema["types_with_a_stamp"] == ["FSMStateSnapshot"]
        assert schema["stamp_fields"]["FSMStateSnapshot"] == ["tick_count"]

    def test_the_dump_cannot_be_reconstructed(self, schema: dict) -> None:
        assert schema["roundtrip_ok"] is False
        assert "dof_slice" in schema["roundtrip_error"]
        assert "slice" in schema["roundtrip_error"]

    def test_the_dump_writes_the_slice_as_a_list(self, schema: dict) -> None:
        assert schema["dump_dof_slice"] == [0, 7, None]
        assert schema["slice_after_roundtrip"] == "slice(0, 7, None)"

    def test_two_identical_ticks_are_byte_identical(self, schema: dict) -> None:
        assert schema["consecutive_payloads_identical"] is True
        assert schema["sequence_observable"] is False

    def test_payload_size_grows_with_the_joint_vector(self, schema: dict) -> None:
        assert schema["payload_bytes"]["dof_7"] < schema["payload_bytes"]["dof_14"]
        assert schema["payload_bytes"]["dof_14"] < schema["payload_bytes"]["dof_32"]
        assert schema["payload_bytes"]["dof_7"] > schema["payload_bytes_zero_7"]


# ---------------------------------------------------------------------------
# cell C — the write path
# ---------------------------------------------------------------------------


class TestCommandPlane:
    def test_boot_leaves_the_sub_agents_idle(self, commands: dict) -> None:
        assert commands["modes_after_coordinator_boot"] == ["idle", "idle"]

    def test_as_booted_no_sub_agent_executes(self, commands: dict) -> None:
        assert commands["sub_agents_that_executed_as_booted"] == 0
        assert commands["as_booted_acts"] == 1
        assert commands["as_booted_act_labels"] == ["coord"]
        assert commands["as_booted_full_action_norm"] == 0.0

    def test_forced_runtime_writes_three_times_per_tick(self, commands: dict) -> None:
        assert commands["forced_acts"] == 3
        assert commands["forced_act_labels"] == ["a", "b", "coord"]
        assert commands["act_calls_per_coordinator_tick"] == 3
        assert commands["writers_on_the_shared_bridge"] == 2

    def test_the_sub_agents_send_a_nonzero_command(self, commands: dict) -> None:
        assert commands["sub_agent_command_norm"] == 0.5
        assert commands["forced_act_norms"]["a"] == 0.5
        assert commands["forced_act_norms"]["b"] == 0.5

    def test_the_merged_action_is_zeros_when_a_bridge_is_attached(self, commands: dict) -> None:
        assert commands["coordinator_full_action_norm"] == 0.0
        assert commands["extracted_partial_is_zeros"] is True
        assert commands["soma_last_command_after_tick"] is None

    def test_the_merge_reads_a_private_attribute(self, commands: dict) -> None:
        assert commands["coordinator_reads_soma_private_attr"] == "soma._last_command"

    def test_the_zero_is_the_last_write(self, commands: dict) -> None:
        assert commands["last_write_norm"] == 0.0
        assert commands["last_write_is_zero"] is True

    def test_the_merge_works_only_without_a_bridge(self, commands: dict) -> None:
        assert commands["no_bridge_soma_last_command"] == 0.5
        assert commands["no_bridge_full_action_norm"] == 0.5
        assert commands["no_bridge_full_commands"] == [0.5] * 7

    def test_the_coordinator_clears_a_safe_stop_latch(self, commands: dict) -> None:
        assert commands["stop_latch"]["mode_before_coordinator_tick"] == "safe_stop"
        assert commands["stop_mode_after_coordinator_tick"] == "runtime"
        assert commands["stop_latch_survives_coordinator_tick"] is False

    def test_both_slots_are_merged(self, commands: dict) -> None:
        assert set(commands["merged_from"]) == {"a", "b"}
        assert set(commands["no_bridge_merged_from"]) == {"c", "d"}


# ---------------------------------------------------------------------------
# cell D — rate and queueing
# ---------------------------------------------------------------------------


class TestRateAndQueue:
    def test_coordinator_defaults_to_200_hz_against_a_100_hz_agent(self, rate: dict) -> None:
        assert rate["coordinator_default_hz"] == 200.0
        assert rate["coordinator_tick_period_ms"] == 5.0
        assert rate["agent_tick_period_ms"] == 10.0
        assert rate["agent_tick_hz"] == 100.0
        assert rate["consumer_outruns_producer"] is True

    def test_a_200_hz_per_agent_publish_is_not_supported(self, rate: dict) -> None:
        assert rate["per_agent_200hz_possible"] is False
        assert rate["architecture_vla_publish_hz"] == 200

    def test_the_coordinator_drives_the_sub_agent_faster_than_declared(self, rate: dict) -> None:
        assert rate["sub_agent_ticks_under_coordinator"] == 20
        assert rate["sub_agent_tick_hz_under_coordinator"] > 100.0
        assert rate["sub_agent_rate_vs_declared"] > 1.0

    def test_messages_per_tick(self, rate: dict) -> None:
        assert rate["messages_per_tick"] == 5
        assert rate["messages_per_second_at_agent_rate"] == 500.0

    def test_bus_drops_without_a_counter(self, rate: dict) -> None:
        assert rate["bus_queue_maxsize"] == 100
        assert rate["bus_queue_depth_after_publish"] == 100
        assert rate["bus_dropped"] == 50
        assert rate["bus_has_drop_counter"] is False

    def test_a_dropped_message_also_skips_the_subscriber(self, rate: dict) -> None:
        assert rate["bus_delivered_callbacks"] == 100
        assert rate["bus_delivered_callbacks"] == rate["bus_queue_depth_after_publish"]

    def test_publish_spawns_one_task_per_delivered_message(self, rate: dict) -> None:
        assert rate["bus_tasks_spawned_by_publish"] == 100
        assert rate["bus_publish_us"] < 1000.0

    def test_the_bus_has_no_qos(self, rate: dict) -> None:
        assert rate["bus_qos_attrs"] == []

    def test_the_buffer_is_a_fraction_of_a_second(self, rate: dict) -> None:
        assert rate["bus_buffer_horizon_s"] == pytest.approx(0.2, abs=0.05)

    def test_the_crossing_itself_is_microseconds(self, rate: dict) -> None:
        assert rate["pipe_roundtrip_us"] < 200.0
        assert rate["pipe_cost_fraction_of_5ms_budget"] < 0.01

    def test_the_run_loop_writes_zeros_and_ticks_nobody(self, rate: dict) -> None:
        assert rate["run_loop"]["sub_agent_acts"] == 0
        assert rate["run_loop"]["acts"] > 0
        assert rate["run_loop"]["zero_acts"] == rate["run_loop"]["acts"]
