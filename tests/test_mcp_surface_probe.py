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
    tool_declaration_cell,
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


@pytest.fixture(scope="module")
def i() -> dict:
    return tool_declaration_cell()


class TestCellAToolSurface:
    """There is no tool definition in the package, only an Action.

    Since DEP-062 P0 the declaration exists in ``isonome/praxis/tools.py`` and
    is exported through ``praxis/__init__.py`` and ``PraxisPillar`` — so the
    zero pins moved to the *legacy arm* (modules that neither are that module
    nor import it), which is the package as topic 2.6 measured it.
    """

    def test_action_has_twelve_fields(self, a):
        assert len(a["action_fields"]) == 12

    def test_tool_name_is_a_bare_string(self, a):
        assert a["action_tool_name_annotation"] == "str"

    def test_params_are_untyped(self, a):
        assert a["action_params_annotation"] == "dict[str, Any]"

    def test_no_schema_field_on_action(self, a):
        assert a["action_has_schema_field"] is False

    def test_no_registry_or_schema_name_exists_outside_the_declaration(self, a):
        assert a["registry_name_hits_legacy"] == {}
        assert len(a["registry_names_absent_legacy"]) == 13

    def test_the_declaration_is_an_addition_and_nothing_else_grew_one(self, a):
        assert a["wired_modules"] == [
            "isonome/praxis/__init__.py",
            "isonome/praxis/dispatch.py",
            "isonome/praxis/orchestrator.py",
            "isonome/praxis/pillar.py",
            "isonome/praxis/tools.py",
        ]
        assert set(a["registry_name_hits"]) == {
            "ToolSpec",
            "tools_list",
            "inputSchema",
            "input_schema",
            "model_json_schema",
        }

    def test_no_json_schema_generation_site_outside_the_declaration(self, a):
        assert a["json_schema_call_sites_legacy"] == 0
        assert a["json_schema_call_sites"] == 1

    def test_no_tool_classes_outside_the_declaration(self, a):
        assert a["tool_classes_legacy"] == []
        assert a["tool_classes"] == [
            "dispatch.InvalidToolArgsError",
            "dispatch.ToolDispatcher",
            "dispatch.UnknownToolError",
            "tools.ToolAnnotations",
            "tools.ToolArgs",
            "tools.ToolCatalog",
            "tools.ToolSpec",
        ]


class TestCellBDispatch:
    """tool_name is a label that no dispatcher reads."""

    def test_references_are_in_the_orchestrator_and_the_dispatcher(self, b):
        assert b["tool_name_reference_count"] == 10
        assert all(
            site.startswith(
                ("isonome/praxis/orchestrator.py:", "isonome/praxis/dispatch.py:")
            )
            for site in b["tool_name_reference_sites"]
        )

    def test_no_branch_or_lookup_on_tool_name(self, b):
        assert b["tool_name_branch_or_lookup_sites"] == 0

    def test_execute_batch_takes_executor_and_handlers(self, b):
        assert b["executor_parameters"] == ["executor_fn"]
        assert b["handler_map_parameters"] == ["handlers"]
        names = [p["name"] for p in b["execute_batch_parameters"]]
        assert names == [
            "self",
            "executor_fn",
            "handlers",
            "catalog",
            "validate_args",
            "validator_fn",
            "approve_fn",
        ]
        kinds = {p["name"]: p["kind"] for p in b["execute_batch_parameters"]}
        assert kinds["handlers"] == "KEYWORD_ONLY"
        assert kinds["catalog"] == "KEYWORD_ONLY"
        assert kinds["validate_args"] == "KEYWORD_ONLY"
        assert kinds["executor_fn"] == "POSITIONAL_OR_KEYWORD"

    def test_action_has_no_awaiting_input_state(self, b):
        assert b["action_state_count"] == 9
        assert b["has_awaiting_input_state"] is False

    def test_runtime_two_tools_one_handler(self, b):
        assert b["runtime_actions_executed"] == 2
        assert sorted(b["runtime_tool_names_seen"]) == ["delete_database", "fetch"]
        assert sorted(b["runtime_log_tool_names"]) == ["delete_database", "fetch"]
        assert b["runtime_log_successes"] == [True, True]
        assert b["runtime_distinct_handlers"] == 1

    # ── DEP-063 P1: the handler-map arm ──────────────────────────────

    def test_handler_map_routes_two_names_to_two_callables(self, b):
        assert b["handler_map_routes"] == {"fetch": "F", "write": "W"}
        assert b["handler_map_outputs_distinct"] is True
        assert b["dispatcher_dispatch_calls"] == 2
        assert b["dispatcher_handler_names"] == ["fetch", "write"]

    def test_unknown_tool_is_32602(self, b):
        assert b["unknown_tool_error_code"] == -32602
        assert b["unknown_tool_error_tool_name"] == "delete_database"
        assert b["unknown_tool_error_known"] == ["fetch", "write"]

    def test_execute_batch_handlers_two_tools_two_callables(self, b):
        assert b["execute_batch_handlers_completed"] == 2
        assert b["execute_batch_handlers_seen"] == ["fetch", "write"]
        assert b["execute_batch_handlers_distinct"] == 2

    def test_execute_batch_unknown_tool_fails_once_without_retry(self, b):
        assert b["execute_batch_unknown_tool_failed"] == 1
        assert b["execute_batch_unknown_tool_counted"] == 1
        assert b["execute_batch_unknown_tool_attempt"] == 0
        assert b["execute_batch_unknown_tool_error_code"] == -32602
        assert b["execute_batch_unknown_tool_retried"] == 0

    def test_executor_fn_is_the_fallback_when_handlers_are_given(self, b):
        assert b["execute_batch_fallback_completed"] == 2

    # ── DEP-068: inputSchema is read before the handler ──────────────

    def test_a_catalog_turns_validation_on(self, b):
        assert b["catalog_validation_active"] is True
        assert b["valid_call_output"] == "F"
        assert b["valid_call_handler_calls"] == 1

    def test_missing_target_is_32602_with_errors_and_no_handler_call(self, b):
        assert b["invalid_missing_target_code"] == -32602
        assert b["invalid_missing_target_retryable"] is False
        assert b["invalid_missing_target_errors"] == [
            {"loc": ["target"], "msg": "Field required", "type": "missing"}
        ]
        assert b["invalid_error_keys"] == ["code", "data", "message"]
        assert b["invalid_data_keys"] == ["errors", "tool_name"]
        assert b["handler_calls_after_invalids"] == 0

    def test_extra_key_and_wrong_type_are_rejected(self, b):
        assert b["invalid_extra_key_errors"] == {
            "types": ["extra_forbidden"],
            "locs": [["nonsense"]],
        }
        assert b["invalid_wrong_type_errors"] == {"types": ["type_error.string"]}

    def test_every_default_tool_rejects_all_three_malformed_shapes(self, b):
        assert len(b["per_tool_rejections"]) == 7
        for name in ("analyze", "execute", "fetch", "report", "search", "validate", "write"):
            assert b["per_tool_rejections"][name] == {
                "missing_target": True,
                "extra_key": True,
                "wrong_type": True,
            }
        assert b["all_seven_reject_missing_target"] is True
        assert b["all_seven_reject_extra_key"] is True
        assert b["all_seven_reject_wrong_type"] is True

    def test_execute_batch_counts_invalid_args_apart_from_unknown_tools(self, b):
        assert b["execute_batch_invalid_completed"] == 1
        assert b["execute_batch_invalid_failed"] == 1
        assert b["execute_batch_invalid_args_counted"] == 1
        assert b["execute_batch_invalid_unknown_counted"] == 0
        assert b["execute_batch_invalid_attempt"] == 0
        assert b["execute_batch_invalid_error_code"] == -32602
        assert b["execute_batch_invalid_error_type"] == "invalid_args"
        assert b["execute_batch_invalid_retried"] == 0
        assert b["execute_batch_invalid_handler_calls"] == 1

    def test_without_a_catalog_the_old_behaviour_is_unchanged(self, b):
        assert b["execute_batch_no_catalog_completed"] == 1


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
            "isonome/praxis/calibration/validator.py:71",
            "isonome/praxis/dispatch.py:360",
        ]
        for name in ("analyze", "fetch", "report", "search", "write"):
            assert c["handler_defs_by_name"][name] == []


class TestCellDWire:
    """No protocol token, no protocol dependency, one dashboard server.

    The declaration module names MCP in prose (docstrings), so the zero pins
    are on the legacy arm and on code-only (docstrings stripped, comments
    never in the AST); the whole-package count is pinned to those two modules.
    """

    def test_no_protocol_token_outside_the_declaration(self, d):
        assert d["protocol_token_hits_legacy"] == {}
        assert d["protocol_tokens_total_legacy"] == 0

    def test_the_tokens_are_prose_in_the_declaration_not_code(self, d):
        assert d["protocol_token_hits_in_code"] == {}
        assert d["protocol_tokens_total_in_code"] == 0
        assert d["protocol_token_modules"] == [
            "isonome/praxis/dispatch.py",
            "isonome/praxis/pillar.py",
            "isonome/praxis/tools.py",
        ]
        assert d["protocol_tokens_total"] == 24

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
        # _compose_actions still writes the confidence literal ...
        r = f["delete_database_route_by_confidence"]
        assert r["0.9"]["plan_risk"] == "low"
        assert r["0.3"]["plan_risk"] == "moderate"
        assert r["0.1"]["plan_risk"] == "high"
        # ... and import_from_cognition bounds it by the declaration: the
        # catch-all `execute` is destructive, so every route is >= HIGH
        # (DEP-064, resolved in iteration-071).
        assert r["0.9"] == {
            "plan_tool_name": "execute",
            "plan_risk": "low",
            "action_risk": "HIGH",
            "action_risk_value": 3,
        }
        assert r["0.3"]["action_risk"] == "HIGH"
        assert r["0.1"]["action_risk"] == "HIGH"
        assert f["delete_database_bound_met"] is True
        assert "annotations" in f["risk_source"]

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


class TestCellIToolDeclaration:
    """DEP-062 P0: a tools/list view exists — and only the view."""

    def test_seven_names_sorted(self, i):
        assert i["tool_count"] == 7
        assert i["names"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        ]
        assert i["sorted_by_name"] is True

    def test_every_row_is_the_mcp_shape(self, i):
        assert i["row_keys"] == ["annotations", "description", "inputSchema", "name"]

    def test_the_vocabulary_is_the_classifier_s_literals(self, i):
        assert i["vocabulary_equals_infer_tool_literals"] is True
        assert i["infer_tool_literals"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        ]
        assert i["every_name_reachable"] is True

    def test_input_schema_is_six_typed_properties(self, i):
        assert i["schema_type"] == "object"
        assert i["schema_properties"] == [
            "dry_run",
            "payload",
            "retries",
            "tags",
            "target",
            "timeout_s",
        ]
        assert i["schema_required"] == ["target"]
        assert i["schema_property_types"] == {
            "dry_run": "boolean",
            "payload": "object",
            "retries": "integer",
            "tags": "array",
            "target": "string",
            "timeout_s": "number",
        }
        assert i["schema_additional_properties"] is False

    def test_schema_carries_no_pydantic_titles(self, i):
        assert i["schema_has_title"] is False
        assert i["schema_chars"] == 621

    def test_execute_is_the_only_destructive_name(self, i):
        assert i["destructive_names"] == ["execute"]
        assert i["read_only_names"] == [
            "analyze",
            "fetch",
            "report",
            "search",
            "validate",
        ]
        assert i["idempotent_names"] == i["read_only_names"]

    def test_digest_is_a_stable_pin(self, i):
        assert i["digest_length"] == 64
        assert i["digests_stable"] is True
        assert i["digests_distinct"] is True
        assert i["digest_changes_with_description"] is True
        assert i["from_dict_round_trip_digest_equals"] is True

    def test_unknown_name_is_absent_not_mapped_to_a_default(self, i):
        assert i["unknown_name_lookup_is_none"] is True
        assert i["delete_database_listed"] is False
        assert i["duplicate_register_raises"] is True
        assert i["invalid_name_rejected"] is True

    def test_pillar_lists_the_same_seven(self, i):
        assert i["wired_to_pillar"] is True

    def test_the_real_listing_is_bigger_than_the_hand_sized_one(self, i):
        # cell H sized a hand-written schema (1,129 tokens); the real listing
        # adds annotations and the longer descriptions: 1,510 tokens.
        assert i["hand_sized_tokens_cell_h"] == 1129
        assert i["estimated_tokens_chars_div_4"] == 1510
        assert i["estimated_tokens_per_tool"] == 215.7
        assert i["payload_bytes"] == 6039
        assert i["schema_utilization_after_one_list"] == 0.0118

    def test_action_was_not_touched(self, i):
        assert i["action_still_twelve_fields"] is True
        assert i["action_still_has_no_schema_field"] is True
