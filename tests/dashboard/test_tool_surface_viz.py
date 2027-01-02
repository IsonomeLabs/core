"""Tests for the TOOL SURFACE · DECLARATION dashboard panel (DEP-062).

The panel is the static twin of ``examples/mcp_surface_probe.py`` cell ``I``:
``dashboard/tool_surface.py`` re-measures the same contract from
``isonome/praxis/tools.py`` (AST) and on a fresh build, and reports what the
live agent's praxis pillar serves.

  DEP-062  P0 RESOLVED (iteration-067): seven ToolSpecs, one typed input
           schema, annotations, digests, a sorted ``tools/list``.
  DEP-063  P1 RESOLVED (iteration-068): handlers= on execute_batch, a
           ToolDispatcher in dispatch.py, unknown tool = -32602 (not retried);
           the legacy executor_fn is the fallback.  The schema is still unread
           (DEP-068), so DEP-064..067 + DEP-068 stay open follow-ups.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (
    _TOOL_SURFACE_CACHE,
    _tool_surface_state,
    _tool_surface_state_for,
    extract_agent_state,
)
from dashboard.tool_surface import (
    _contract,
    _measure,
    _static,
    analyze,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "mcp_surface_probe.py"

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const start = html.indexOf("<script>") + "<script>".length;
const end = html.lastIndexOf("</script>");
const code = html.slice(start, end);

const els = new Map();
function makeEl(id) {
  const el = {
    id: id, innerHTML: "", className: "", style: {}, children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    appendChild() {}, addEventListener() {},
    querySelectorAll() { return []; }, querySelector() { return null; },
    getContext() { return null; },
    getBoundingClientRect() { return { width: 0, height: 0, top: 0, left: 0 }; },
    setAttribute() {}, removeAttribute() {},
  };
  let text = "";
  Object.defineProperty(el, "textContent", {
    get() { return text; },
    set(v) { text = String(v); el.innerHTML = text; },
  });
  return el;
}
function get(id) { if (!els.has(id)) els.set(id, makeEl(id)); return els.get(id); }
const document = {
  getElementById: get, querySelector: (s) => get(s), querySelectorAll: () => [],
  createElement: (tag) => makeEl("created:" + tag), addEventListener() {},
  body: get("body"), documentElement: get("html"),
};
const sandbox = {
  document: document, console: console, fetch: () => new Promise(() => {}),
  setInterval: () => 0, setTimeout: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0, navigator: { userAgent: "" },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "dashboard-inline.js" });
if (typeof sandbox.renderToolSurface !== "function") {
  throw new Error("renderToolSurface is not defined in index.html");
}
sandbox.renderToolSurface(payload);
process.stdout.write(JSON.stringify({
  badge: get("ts-badge").textContent,
  badgeClass: get("ts-badge").className,
  count: get("ts-count").textContent,
  rowkeys: get("ts-rowkeys").textContent,
  props: get("ts-props").textContent,
  required: get("ts-required").textContent,
  additional: get("ts-additional").textContent,
  title: get("ts-title").textContent,
  annotations: get("ts-annotations").textContent,
  digests: get("ts-digests").textContent,
  vocab: get("ts-vocab").textContent,
  listing: get("ts-listing").textContent,
  schemachars: get("ts-schemachars").textContent,
  budget: get("ts-budget").textContent,
  action: get("ts-action").textContent,
  dispatch: get("ts-dispatch").textContent,
  args: get("ts-args").textContent,
  imports: get("ts-imports").textContent,
  live: get("ts-live").textContent,
  contract: get("ts-contract").textContent,
  warning: get("ts-warning").textContent,
  warningDisplay: get("ts-warning").style.display,
  flags: get("ts-flags").innerHTML,
  thead: get("ts-thead").innerHTML,
  tbody: get("ts-tbody").innerHTML,
  cthead: get("ts-contract-thead").innerHTML,
  ctbody: get("ts-contract-tbody").innerHTML,
  note: get("ts-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def block() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("mcp_surface_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probe_cell(probe_module) -> dict:
    return probe_module.tool_declaration_cell()


# ── measured behaviour vs the probe's own cell ────────────────────────


class TestMatchesProbeCellI:
    def test_tool_rows_match_cell_I(self, block, probe_cell):
        tools = block["measured"]["tools"]
        assert tools["tool_count"] == probe_cell["tool_count"] == 7
        assert tools["names"] == probe_cell["names"]
        assert tools["sorted_by_name"] is True
        assert sorted(tools["row_keys"]) == sorted(probe_cell["row_keys"])

    def test_schema_matches_cell_I(self, block, probe_cell):
        tools = block["measured"]["tools"]
        assert tools["schema_type"] == probe_cell["schema_type"] == "object"
        assert tools["schema_properties"] == probe_cell["schema_properties"]
        assert tools["schema_required"] == probe_cell["schema_required"]
        assert tools["schema_property_types"] == probe_cell["schema_property_types"]
        assert (
            tools["schema_additional_properties"]
            == probe_cell["schema_additional_properties"]
            is False
        )
        assert tools["schema_has_title"] == probe_cell["schema_has_title"] is False
        assert tools["schema_chars"] == probe_cell["schema_chars"] == 621

    def test_annotations_match_cell_I(self, block, probe_cell):
        tools = block["measured"]["tools"]
        assert tools["annotations_by_tool"] == probe_cell["annotations_by_tool"]
        assert tools["read_only_names"] == probe_cell["read_only_names"]
        assert (
            tools["destructive_names"] == probe_cell["destructive_names"] == ["execute"]
        )
        assert tools["idempotent_names"] == probe_cell["idempotent_names"]
        assert tools["mutating_names"] == ["write"]

    def test_digests_match_cell_I(self, block, probe_cell):
        digest = block["measured"]["digest"]
        assert digest["distinct"] == probe_cell["digests_distinct"]
        assert digest["stable"] == probe_cell["digests_stable"]
        assert digest["round_trip"] == probe_cell["from_dict_round_trip_digest_equals"]
        assert (
            digest["changes_with_description"]
            == (probe_cell["digest_changes_with_description"])
        )
        assert digest["length"] == probe_cell["digest_length"] == 64

    def test_vocabulary_matches_cell_I(self, block, probe_cell):
        vocab = block["measured"]["vocabulary"]
        assert (
            vocab["matches_infer_tool_literals"]
            == (probe_cell["vocabulary_equals_infer_tool_literals"])
        )
        assert vocab["infer_tool_literals"] == probe_cell["infer_tool_literals"]
        assert vocab["reached"] == probe_cell["reached"]
        assert vocab["every_name_reachable"] == probe_cell["every_name_reachable"]

    def test_lookup_matches_cell_I(self, block, probe_cell):
        lookup = block["measured"]["lookup"]
        assert (
            lookup["unknown_lookup_is_none"]
            == probe_cell["unknown_name_lookup_is_none"]
        )
        assert (
            lookup["delete_database_listed"]
            == probe_cell["delete_database_listed"]
            is False
        )
        assert (
            lookup["duplicate_register_raises"]
            == probe_cell["duplicate_register_raises"]
        )
        assert lookup["invalid_name_rejected"] == probe_cell["invalid_name_rejected"]

    def test_listing_matches_cell_I(self, block, probe_cell):
        listing = block["measured"]["listing"]
        assert listing["payload_chars"] == probe_cell["payload_chars"] == 6039
        assert listing["payload_bytes"] == probe_cell["payload_bytes"]
        assert (
            listing["estimated_tokens"]
            == probe_cell["estimated_tokens_chars_div_4"]
            == 1510
        )
        assert listing["tokens_per_tool"] == probe_cell["estimated_tokens_per_tool"]
        assert listing["utilization"] == probe_cell["schema_utilization_after_one_list"]

    def test_action_matches_cell_I(self, block, probe_cell):
        action = block["measured"]["action"]
        assert action["field_count"] == 12
        assert probe_cell["action_still_twelve_fields"] is True
        assert action["has_schema_field"] is False
        assert probe_cell["action_still_has_no_schema_field"] is True
        assert action["tool_name_is_str"] is True

    def test_pillar_matches_cell_I(self, block, probe_cell):
        pillar = block["measured"]["pillar"]
        assert pillar["rows"] == 7
        assert pillar["names_match"] is True
        assert probe_cell["wired_to_pillar"] is True


# ── static facts ─────────────────────────────────────────────────────


class TestStaticFacts:
    def test_classes_and_methods_exist(self, block):
        st = block["static"]
        assert st["classes"] == [
            "ToolAnnotations",
            "ToolArgs",
            "ToolCatalog",
            "ToolSpec",
        ]
        assert {"to_dict", "from_dict", "digest", "with_description"} <= set(
            st["class_methods"]["ToolSpec"]
        )
        assert {"register", "get", "names", "specs", "tools_list", "digests"} <= set(
            st["class_methods"]["ToolCatalog"]
        )

    def test_module_is_declaration_only(self, block):
        st = block["static"]
        assert st["dispatch_identifiers"] == []
        assert st["imports_mcp"] is False
        assert st["imports_allowed_only"] is True
        assert "pydantic" in st["imports"]

    def test_dispatch_module_is_routing_only(self, block):
        dm = block["static"]["dispatch"]
        assert dm["available"] is True
        assert dm["classes"] == [
            "InvalidToolArgsError",
            "ToolDispatcher",
            "UnknownToolError",
        ]
        assert dm["imports_mcp"] is False
        assert dm["imports_allowed_only"] is True
        assert dm["has_dispatcher"] is True
        assert dm["has_unknown_tool_error"] is True
        assert dm["has_invalid_tool_args_error"] is True
        assert dm["has_validate_method"] is True
        assert dm["input_schema_read_sites"] >= 1
        assert {"resolve", "dispatch", "handler_for", "names", "covers", "validate"} <= set(
            dm["class_methods"]["ToolDispatcher"]
        )
        assert "to_error" in dm["class_methods"]["UnknownToolError"]
        # no pydantic here: the dispatcher routes, it does not validate
        assert "pydantic" not in dm["imports"]

    def test_action_is_unchanged_and_execute_batch_takes_handlers(self, block):
        st = block["static"]
        assert st["action_field_count"] == 12
        assert st["action_has_schema_field"] is False
        assert st["action_tool_name_annotated"] is True
        assert st["execute_batch_has_handlers_param"] is True
        assert st["execute_batch_params"][0] == "self"
        assert st["execute_batch_has_catalog_param"] is True
        assert st["execute_batch_has_validate_args_param"] is True
        assert st["execute_batch_params"] == [
            "self",
            "executor_fn",
            "handlers",
            "catalog",
            "validate_args",
            "validator_fn",
            "approve_fn",
        ]

    def test_dispatch_probe_routes_two_names_to_two_callables(self, block):
        dp = block["measured"]["dispatch"]
        assert dp["distinct_handlers_routed"] == 2
        assert dp["routed_outputs"] == {"fetch": "F", "write": "W"}
        assert dp["dispatch_calls"] == 2
        assert dp["handler_names"] == ["fetch", "write"]
        assert dp["handlers_batch_completed"] == 2
        assert dp["handlers_batch_seen"] == ["fetch", "write"]
        assert dp["handlers_batch_distinct"] == 2
        assert dp["handlers_batch_unknown_failures"] == 0

    def test_dispatch_probe_unknown_tool_is_32602_and_not_retried(self, block):
        dp = block["measured"]["dispatch"]
        assert dp["unknown_tool_error_code"] == -32602
        assert dp["code_constant"] == -32602
        assert dp["unknown_tool_error_tool_name"] == "delete_database"
        assert dp["unknown_tool_known"] == ["fetch", "write"]
        assert dp["unknown_tool_error_keys"] == ["code", "data", "message"]
        assert dp["unknown_failures"] == 1
        assert dp["unknown_failed"] == 1
        assert dp["unknown_attempt"] == 0
        assert dp["unknown_error_code"] == -32602
        assert dp["unknown_retried"] == 0

    def test_dispatch_probe_keeps_the_legacy_and_fallback_paths(self, block):
        dp = block["measured"]["dispatch"]
        assert dp["legacy_completed"] == 2
        assert dp["legacy_seen"] == ["fetch", "write"]
        assert dp["legacy_one_executor"] is True
        assert dp["fallback_completed"] == 2
        assert dp["fallback_seen"] == ["custom"]
        assert dp["pillar_handlers_completed"] == 1
        assert dp["requires_executor_or_handlers"] is True

    def test_dispatch_probe_without_a_catalog_does_not_validate(self, block):
        # no declaration attached → no schema → params stay untyped
        assert block["measured"]["dispatch"]["no_argument_validation"] is True

    # ── DEP-068: inputSchema is read before the handler ──────────────

    def test_dispatch_probe_validates_arguments_with_a_catalog(self, block):
        dp = block["measured"]["dispatch"]
        assert dp["catalog_validation_active"] is True
        assert dp["valid_args_output"] == "F"
        assert dp["valid_args_handler_calls"] == 1
        assert dp["invalid_args_code"] == -32602
        assert dp["invalid_args_retryable"] is False
        assert dp["invalid_args_errors"] == [
            {"loc": ["target"], "msg": "Field required", "type": "missing"}
        ]
        assert dp["invalid_args_error_keys"] == ["code", "data", "message"]
        assert dp["invalid_args_data_keys"] == ["errors", "tool_name"]
        assert dp["invalid_handler_calls"] == 0

    def test_dispatch_probe_all_seven_tools_reject_malformed_shapes(self, block):
        dp = block["measured"]["dispatch"]
        assert len(dp["per_tool_rejections"]) == 7
        for name in ("analyze", "execute", "fetch", "report", "search", "validate", "write"):
            assert dp["per_tool_rejections"][name] == {
                "missing_target": True,
                "extra_key": True,
                "wrong_type": True,
            }
        assert dp["all_seven_reject_missing_target"] is True
        assert dp["all_seven_reject_extra_key"] is True
        assert dp["all_seven_reject_wrong_type"] is True

    def test_dispatch_probe_counts_invalid_args_apart_and_never_retries(self, block):
        dp = block["measured"]["dispatch"]
        assert dp["batch_invalid_completed"] == 1
        assert dp["batch_invalid_failed"] == 1
        assert dp["batch_invalid_args_failures"] == 1
        assert dp["batch_invalid_unknown_failures"] == 0
        assert dp["batch_invalid_attempt"] == 0
        assert dp["batch_invalid_retried"] == 0
        assert dp["batch_invalid_error_code"] == -32602
        assert dp["batch_invalid_error_type"] == "invalid_args"
        assert dp["batch_invalid_handler_calls"] == 1
        assert dp["batch_no_catalog_completed"] == 1

    def test_infer_tool_literals_are_the_seven_names(self, block):
        assert block["static"]["infer_tool_literals"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        ]

    def test_static_reports_a_missing_source(self, tmp_path):
        facts, present = _static(tmp_path)
        assert present is False
        assert not facts.get("available")


# ── contract ─────────────────────────────────────────────────────────


class TestContract:
    def test_all_statements_hold(self, block):
        assert block["contract_total"] == 9
        assert block["contract_held"] == 9
        assert all(block["contract"].values()), block["contract"]

    def test_dep062_and_dep063_and_dep068_clear_and_dispatch_landed(self, block):
        assert block["flags"]["dep062"] is False
        assert block["flags"]["dep063"] is False
        assert block["flags"]["dep068"] is False
        assert block["flags"]["p0_only"] is False
        # DEP-064 was resolved in iteration-071 (annotations → risk at import)
        assert block["open_items"][0].startswith("DEP-065")
        assert len(block["open_items"]) == 3

    def test_a_hand_typed_action_fails_the_scope_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["action"]["has_schema_field"] = True
        contract = _contract(block["static"], measured)
        assert contract["declaration_module_is_declaration_only"] is False

    def test_a_dispatcher_in_tools_fails_the_scope_statement(self, block):
        static = json.loads(json.dumps(block["static"]))
        static["dispatch_identifiers"] = ["dispatch"]
        contract = _contract(static, block["measured"])
        assert contract["declaration_module_is_declaration_only"] is False

    def test_a_missing_handlers_param_fails_the_dispatch_statement(self, block):
        static = json.loads(json.dumps(block["static"]))
        static["execute_batch_has_handlers_param"] = False
        contract = _contract(static, block["measured"])
        assert contract["dispatch_routes_by_tool_name"] is False

    def test_an_unhandled_unknown_tool_fails_the_dispatch_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["dispatch"]["unknown_failures"] = 0
        contract = _contract(block["static"], measured)
        assert contract["dispatch_routes_by_tool_name"] is False

    def test_a_call_validated_by_the_handler_fails_the_validation_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["dispatch"]["invalid_handler_calls"] = 1
        contract = _contract(block["static"], measured)
        assert contract["arguments_validated_against_schema"] is False

    def test_a_missing_target_not_rejected_fails_the_validation_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["dispatch"]["all_seven_reject_missing_target"] = False
        contract = _contract(block["static"], measured)
        assert contract["arguments_validated_against_schema"] is False

    def test_input_schema_unread_fails_the_validation_statement(self, block):
        static = json.loads(json.dumps(block["static"]))
        static["dispatch"]["input_schema_read_sites"] = 0
        contract = _contract(static, block["measured"])
        assert contract["arguments_validated_against_schema"] is False

    def test_a_retried_unknown_tool_fails_the_dispatch_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["dispatch"]["unknown_retried"] = 1
        contract = _contract(block["static"], measured)
        assert contract["dispatch_routes_by_tool_name"] is False

    def test_a_second_caller_only_handler_fails_the_dispatch_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["dispatch"]["distinct_handlers_routed"] = 1
        contract = _contract(block["static"], measured)
        assert contract["dispatch_routes_by_tool_name"] is False

    def test_an_undeclared_name_fails_the_vocabulary_statement(self, block):
        static = json.loads(json.dumps(block["static"]))
        static["infer_tool_literals"] = ["analyze", "execute", "fetch", "write"]
        contract = _contract(static, block["measured"])
        assert contract["seven_names_declared"] is False

    def test_a_default_lookup_fails_the_lookup_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["lookup"]["unknown_lookup_is_none"] = False
        contract = _contract(block["static"], measured)
        assert contract["unknown_tool_is_none"] is False

    def test_a_non_destructive_execute_fails_the_annotation_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["tools"]["destructive_names"] = []
        contract = _contract(block["static"], measured)
        assert contract["annotations_classify_every_tool"] is False

    def test_a_colliding_digest_fails_the_digest_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["digest"]["distinct"] = False
        contract = _contract(block["static"], measured)
        assert contract["digests_stable_and_distinct"] is False

    def test_a_title_in_the_schema_fails_the_shape_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["tools"]["schema_has_title"] = True
        contract = _contract(block["static"], measured)
        assert contract["row_shape_is_wire_shaped"] is False

    def test_an_expensive_listing_fails_the_tax_statement(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["listing"]["estimated_tokens"] = 5000
        contract = _contract(block["static"], measured)
        assert contract["listing_is_cheap"] is False

    def test_measure_is_deterministic(self, block):
        second = _measure()
        assert second["listing"]["estimated_tokens"] == 1510
        assert second["digest"]["prefixes"] == block["measured"]["digest"]["prefixes"]
        assert second["tools"]["names"] == block["measured"]["tools"]["names"]


# ── server wiring ────────────────────────────────────────────────────


class TestServerWiring:
    def test_state_carries_the_block(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        state = extract_agent_state(la.agent)
        ts = state["tool_surface"]
        assert ts["available"] is True
        assert ts["contract_held"] == ts["contract_total"] == 9
        assert ts["flags"]["dep062"] is False
        assert ts["flags"]["dep063"] is False
        assert ts["flags"]["dep068"] is False
        assert ts["flags"]["p0_only"] is False

    def test_static_block_is_cached(self):
        _TOOL_SURFACE_CACHE.clear()
        first = _tool_surface_state()
        assert str(_PROJECT_ROOT) in _TOOL_SURFACE_CACHE
        assert _tool_surface_state() is first

    def test_live_reads_the_pillar_catalog(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        ts = extract_agent_state(la.agent)["tool_surface"]
        live = ts["live"]["praxis"]
        assert live is not None
        assert live["tool_count"] == 7
        assert live["names_match"] is True
        assert live["names"] == list(block["measured"]["tools"]["names"])

    def test_live_block_absent_without_a_pillar(self, block):
        class _NoPillar:
            praxis = None

        out = _tool_surface_state_for(_NoPillar())
        assert out["live"]["praxis"] is None

    def test_live_reading_is_read_only(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        before = la.agent.tick_count
        rows_before = la.agent.praxis.tools_list()
        _tool_surface_state_for(la.agent)
        assert la.agent.tick_count == before
        assert la.agent.praxis.tools_list() == rows_before


# ── panel markup ─────────────────────────────────────────────────────


class TestPanelMarkup:
    def test_panel_exists_in_html(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="ts-panel"' in html
        assert "TOOL SURFACE &middot; DECLARATION" in html
        for el in (
            "ts-badge",
            "ts-count",
            "ts-rowkeys",
            "ts-props",
            "ts-required",
            "ts-additional",
            "ts-annotations",
            "ts-digests",
            "ts-vocab",
            "ts-listing",
            "ts-action",
            "ts-dispatch",
            "ts-live",
            "ts-tbody",
            "ts-contract-tbody",
            "ts-note",
        ):
            assert f'id="{el}"' in html, el

    def test_render_is_dispatched(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderToolSurface(state)" in html
        assert "renderToolSurface(state);" in html


# ── headless render ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, block):
    from dashboard.server import LiveAgent

    la = LiveAgent()
    payload = extract_agent_state(la.agent)
    tmp = tmp_path_factory.mktemp("tsrender")
    payload_path = tmp / "payload.json"
    payload_path.write_text(json.dumps(payload))
    script = tmp / "harness.js"
    script.write_text(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRender:
    def test_badge_reads_held_and_p0_p1(self, rendered):
        assert rendered["badge"] == "9/9 HELD \u00b7 P0+P1+P2"
        assert rendered["badgeClass"] == "desc-badge"

    def test_static_cells_render(self, rendered):
        assert rendered["count"] == "7 \u00b7 sorted"
        assert rendered["rowkeys"] == "annotations, description, inputSchema, name"
        assert rendered["props"] == (
            "dry_run boolean \u00b7 payload object \u00b7 retries integer \u00b7 "
            "tags array \u00b7 target string \u00b7 timeout_s number"
        )
        assert rendered["required"] == "target"
        assert rendered["additional"] == "false"
        assert rendered["title"] == "absent"
        assert rendered["schemachars"] == "621"

    def test_annotation_and_vocabulary_cells_render(self, rendered):
        assert (
            rendered["annotations"]
            == "5 read-only \u00b7 1 mutating \u00b7 1 destructive (execute)"
        )
        assert rendered["vocab"] == "= _infer_tool literals \u00b7 7/7 reachable"
        assert (
            rendered["digests"] == "distinct \u00b7 stable \u00b7 round-trip (64 hex)"
        )

    def test_tax_and_scope_cells_render(self, rendered):
        assert rendered["listing"] == "6039 chars \u00b7 1510 tokens \u00b7 215.7/tool"
        assert rendered["budget"] == "0.0118 of 128000 tokens"
        assert (
            rendered["action"]
            == "12 fields \u00b7 schema field absent \u00b7 tool_name: str"
        )
        assert rendered["dispatch"].startswith(
            "0 dispatch ids in tools.py \u00b7 handlers param \u00b7 2 callables routed"
        )
        assert "unknown -32602" in rendered["dispatch"]
        assert "handlers, executor_fn" not in rendered["dispatch"]
        assert "pydantic" in rendered["imports"]

    def test_live_cell_reads_the_pillar(self, rendered):
        assert rendered["live"] == "7 rows \u00b7 match"
        assert rendered["contract"] == "9/9"

    def test_flags_name_dep062_and_dep063_clear(self, rendered):
        assert "CLEAR \u00b7 DEP-062 \u00b7 SEVEN TOOLS DECLARED" in rendered["flags"]
        assert "CLEAR \u00b7 DEP-063 \u00b7 DISPATCH BY TOOL_NAME" in rendered["flags"]
        assert "CLEAR \u00b7 DEP-068 \u00b7 ARGUMENTS VALIDATED" in rendered["flags"]
        assert "CLOSED \u00b7 A DISPATCHER EXISTS \u00b7 3 FOLLOW-UPS" in rendered["flags"]
        assert rendered["warningDisplay"] == "none"

    def test_validation_cell_reads_seven_of_seven(self, rendered):
        assert rendered["args"].startswith(
            "7/7 reject missing target + extra key \u00b7 invalid -32602"
        )
        assert "handler calls 0" in rendered["args"]
        assert "counted apart (1)" in rendered["args"]

    def test_tools_table_has_seven_rows(self, rendered):
        assert rendered["tbody"].count("<tr>") == 7
        assert "<strong>execute</strong>" in rendered["tbody"]
        assert rendered["tbody"].count("credit-bad") == 1
        assert rendered["tbody"].count("credit-ok") == 10

    def test_contract_table_has_nine_passing_rows(self, rendered):
        assert rendered["ctbody"].count("<tr>") == 9
        assert rendered["ctbody"].count("PASS") == 9
        assert "FAIL" not in rendered["ctbody"]

    def test_note_names_cells_I_and_B_and_the_open_follow_ups(self, rendered):
        assert "cell I" in rendered["note"]
        assert "cell B" in rendered["note"]
        assert "DEP-063" in rendered["note"]
        assert "DEP-068" in rendered["note"]
        assert "DEP-067" in rendered["note"]


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRenderRegression:
    def test_a_broken_contract_renders_as_regression(self, tmp_path, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        payload = extract_agent_state(la.agent)
        broken = json.loads(json.dumps(block))
        broken["contract"]["dispatch_routes_by_tool_name"] = False
        broken["contract_held"] = 7
        broken["flags"]["dep062"] = False
        broken["flags"]["dep063"] = True
        payload["tool_surface"] = {
            "available": True,
            "static": broken,
            "live": payload["tool_surface"]["live"],
            "flags": broken["flags"],
            "contract": broken["contract"],
            "contract_held": 6,
            "contract_total": 7,
            "open_items": broken["open_items"],
        }
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "SURFACE REGRESSION"
        assert "TOOL SURFACE (DEP-062 / DEP-063 / DEP-068)" in out["warning"]
        assert out["ctbody"].count("FAIL") == 1

    def test_missing_block_renders_no_data(self, tmp_path):
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps({"tool_surface": None}))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "NO DATA"
        assert out["count"] == "--"
        assert out["tbody"] == ""
        assert out["ctbody"] == ""
