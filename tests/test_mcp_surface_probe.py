"""Tests pinning the measurements in ``examples/mcp_surface_probe.py``.

Topic 2.6 (MCP integration).  Each test pins one number the research doc
quotes about isonome's side of the tool/MCP seam, so the gap it describes
cannot silently close (or widen) without this file failing.
"""

from __future__ import annotations

import pytest

from examples.mcp_surface_probe import (
    authority_cell,
    context_tax_cell,
    dispatch_cell,
    llm_channel_cell,
    protocol_cost_cell,
    tool_surface_cell,
    vocabulary_cell,
    wire_cell,
)


@pytest.fixture(scope="module")
def a() -> dict:
    return tool_surface_cell()


@pytest.fixture(scope="module")
def b() -> dict:
    return dispatch_cell()


@pytest.fixture(scope="module")
def c() -> dict:
    return vocabulary_cell()


@pytest.fixture(scope="module")
def d() -> dict:
    return wire_cell()


@pytest.fixture(scope="module")
def e() -> dict:
    return llm_channel_cell()


@pytest.fixture(scope="module")
def f() -> dict:
    return authority_cell()


@pytest.fixture(scope="module")
def g() -> dict:
    return protocol_cost_cell()


@pytest.fixture(scope="module")
def h() -> dict:
    return context_tax_cell()


class TestCellAToolSurface:
    """There is no tool definition in the package, only an Action."""

    def test_action_has_twelve_fields(self, a):
        assert len(a["action_fields"]) == 12

    def test_tool_name_is_a_bare_string(self, a):
        assert a["action_tool_name_annotation"] == "str"

    def test_params_are_untyped(self, a):
        assert a["action_params_annotation"] == "dict[str, Any]"

    def test_no_schema_field_on_action(self, a):
        assert a["action_has_schema_field"] is False

    def test_no_registry_or_schema_name_exists(self, a):
        assert a["registry_name_hits"] == {}
        assert len(a["registry_names_absent"]) == 13

    def test_no_json_schema_generation_site(self, a):
        assert a["json_schema_call_sites"] == 0

    def test_no_tool_classes(self, a):
        assert a["tool_classes"] == []


class TestCellBDispatch:
    """tool_name is a label that no dispatcher reads."""

    def test_three_references_in_the_orchestrator(self, b):
        assert b["tool_name_reference_count"] == 3
        assert all(
            site.startswith("isonome/praxis/orchestrator.py:")
            for site in b["tool_name_reference_sites"]
        )

    def test_no_branch_or_lookup_on_tool_name(self, b):
        assert b["tool_name_branch_or_lookup_sites"] == 0

    def test_execute_batch_takes_one_executor(self, b):
        assert b["executor_parameters"] == ["executor_fn"]
        assert b["handler_map_parameters"] == []

    def test_action_has_no_awaiting_input_state(self, b):
        assert b["action_state_count"] == 9
        assert b["has_awaiting_input_state"] is False

    def test_runtime_two_tools_one_handler(self, b):
        assert b["runtime_actions_executed"] == 2
        assert sorted(b["runtime_tool_names_seen"]) == ["delete_database", "fetch"]
        assert sorted(b["runtime_log_tool_names"]) == ["delete_database", "fetch"]
        assert b["runtime_log_successes"] == [True, True]
        assert b["runtime_distinct_handlers"] == 1


class TestCellCVocabulary:
    """Seven inferred names, no handlers, and a destructive phrase is 'execute'."""

    def test_vocabulary_is_seven_names(self, c):
        assert c["infer_tool_vocabulary_size"] == 7
        assert c["infer_tool_return_literals"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        ]

    def test_only_literal_tool_name_is_reason(self, c):
        assert c["literal_tool_name_sites"] == [
            {"name": "reason", "site": "isonome/cognition/reasoning.py:1115"}
        ]
        assert c["defaults"] == ["reason"]

    def test_delete_routes_to_execute(self, c):
        assert c["delete_routes_to"] == "execute"
        assert c["classifier_samples"]["deploy the service"] == "execute"

    def test_no_handler_for_any_inferred_name(self, c):
        # Two unrelated name collisions (CortexSandbox.execute,
        # Validator.validate) exist in the package; neither is a tool handler.
        assert c["handler_names_found"] == 2
        assert c["handler_defs_by_name"]["execute"] == ["isonome/safety/sandbox.py:20"]
        assert c["handler_defs_by_name"]["validate"] == [
            "isonome/praxis/calibration/validator.py:71"
        ]
        for name in ("analyze", "fetch", "report", "search", "write"):
            assert c["handler_defs_by_name"][name] == []


class TestCellDWire:
    """No protocol token, no protocol dependency, one dashboard server."""

    def test_no_protocol_token_in_the_package(self, d):
        assert d["protocol_token_hits"] == {}
        assert d["protocol_tokens_total"] == 0

    def test_no_protocol_dependency(self, d):
        assert d["protocol_deps"] == []
        assert d["declared_deps"] == [
            "numpy>=1.24",
            "pydantic>=2.0",
            "typer>=0.9",
            "rich>=13.0",
        ]

    def test_dashboard_is_the_only_http_surface(self, d):
        assert d["dashboard_server_exists"] is True
        assert d["dashboard_get_route_count"] == 8
        assert d["dashboard_post_route_count"] == 1
        assert d["dashboard_post_paths"] == ["/api/upload-urdf"]


class TestCellELlmChannel:
    """The LLM client is text-in, text-out."""

    def test_complete_takes_prompt_system_max_tokens_timeout(self, e):
        assert [p["name"] for p in e["complete_parameters"]] == [
            "self",
            "prompt",
            "system",
            "max_tokens",
            "timeout",
        ]

    def test_complete_returns_a_string(self, e):
        assert e["complete_return_annotation"] == "str"

    def test_request_carries_no_tool_slot(self, e):
        assert e["request_kwargs"] == [
            "max_tokens",
            "messages",
            "model",
            "system",
            "timeout",
        ]
        assert e["tool_kwargs"] == []
        assert e["supports_tool_calls"] is False


class TestCellFAuthority:
    """A tool call carries a risk class, not a grant."""

    def test_risk_ladder_names_delete_database_as_critical(self, f):
        assert [c["name"] for c in f["risk_classes"]] == [
            "TRIVIAL",
            "LOW",
            "MODERATE",
            "HIGH",
            "CRITICAL",
        ]
        assert "delete database" in f["risk_classes"][-1]["comment"]

    def test_planner_routes_delete_database_from_confidence(self, f):
        r = f["delete_database_route_by_confidence"]
        assert r["0.9"] == {
            "plan_tool_name": "execute",
            "plan_risk": "low",
            "action_risk": "LOW",
            "action_risk_value": 1,
        }
        assert r["0.3"]["action_risk"] == "MODERATE"
        assert r["0.1"]["action_risk"] == "HIGH"

    def test_gate_never_mentions_tool_name(self, f):
        assert f["delegation_tool_name_mentions"] == 0

    def test_record_has_no_grant_field(self, f):
        assert len(f["record_fields"]) == 12
        assert f["record_grant_fields"] == []

    def test_overconfident_gate_delegates_every_tool_at_one_risk(self, f):
        assert f["gate_mode"] == "OVERCONFIDENT"
        assert f["distinct_decisions_moderate"] == 1
        assert set(f["moderate_risk_decisions"].values()) == {"DELEGATE"}

    def test_low_risk_executes_every_tool(self, f):
        assert f["distinct_decisions_low"] == 1
        assert set(f["low_risk_decisions"].values()) == {"EXECUTE"}


class TestCellGProtocolCost:
    """A stdio JSON-RPC call is a few tens of microseconds when warm."""

    def test_spawn_and_handshake_are_the_cost(self, g):
        assert g["spawn_plus_initialize_ms"] < 2000
        assert g["initialize_ms"] < 2000

    def test_warm_round_trips_are_sub_millisecond(self, g):
        assert g["tools_list_ms_median"] < 1.0
        assert g["tools_call_ms_median"] < 1.0
        assert g["warm_list_ms_median"] < 1.0

    def test_in_process_dispatch_is_also_sub_millisecond(self, g):
        # Under full-suite load the in-process arm (safety gate, tension
        # profile, DAG scheduling) can rise above the bare wire arm; both
        # stay far below one millisecond, so the ordering is not pinned.
        assert g["in_process_dispatch_ms_median"] < 1.0
        assert g["samples"] == 25

    def test_spawn_dominates_the_call(self, g):
        assert g["spawn_plus_initialize_ms"] > 10 * g["tools_call_ms_median"]


class TestCellHContextTax:
    """Seven tool schemas are ~161 tokens each against a 128k budget."""

    def test_payload_is_seven_tools(self, h):
        assert h["tool_count"] == 7
        assert h["payload_bytes"] == 4517

    def test_token_estimate(self, h):
        assert h["estimated_tokens_chars_div_4"] == 1129
        assert h["estimated_tokens_per_tool"] == 161.3

    def test_budget_is_the_attention_budget(self, h):
        assert h["attention_token_capacity"] == 128000
        assert h["attention_enforce_threshold"] == 0.85
        assert h["attention_enforcement_tokens"] == 108800
        assert h["schema_utilization_after_one_list"] == 0.0088
        assert h["tools_that_fit_before_gc"] == 674
