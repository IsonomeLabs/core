"""Tests for the TOOL RISK · ASSIGNED, NOT DECLARED dashboard panel (DEP-064).

The panel is the static twin of ``examples/mcp_surface_probe.py`` cell ``F``
(the risk half): ``dashboard/tool_risk.py`` re-reads the risk ladder and the
planner rule from source (AST), re-measures the seven tools' annotations and
routes "delete the database" through the real reasoning engine at seven
confidences.

  DEP-064  RESOLVED in iteration-071 — the declaration annotates every tool
           (execute destructive) and the planner still sets ``risk`` from
           node.confidence (< 0.2 high, < 0.4 moderate, else low), but
           ``ActionOrchestrator.import_from_cognition`` now bounds that
           estimate with ``derive_action_risk``: destructive ⇒ ≥ HIGH,
           read_only ⇒ TRIVIAL. A reader exists outside praxis/tools.py
           (praxis/orchestrator.py), so ``flags["dep064"]`` is False and
           ``flags["annotation_consumed"]`` is True.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (
    _TOOL_RISK_CACHE,
    _tool_risk_state,
    _tool_risk_state_for,
    extract_agent_state,
)
from dashboard.tool_risk import (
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
if (typeof sandbox.renderToolRisk !== "function") {
  throw new Error("renderToolRisk is not defined in index.html");
}
sandbox.renderToolRisk(payload);
process.stdout.write(JSON.stringify({
  badge: get("tr-badge").textContent,
  badgeClass: get("tr-badge").className,
  ladder: get("tr-ladder").textContent,
  rule: get("tr-rule").textContent,
  premrefs: get("tr-premrefs").textContent,
  anns: get("tr-anns").textContent,
  consumers: get("tr-consumers").textContent,
  action: get("tr-action").textContent,
  del09: get("tr-del09").textContent,
  policy: get("tr-policy").textContent,
  under: get("tr-under").textContent,
  over: get("tr-over").textContent,
  live: get("tr-live").textContent,
  contract: get("tr-contract").textContent,
  warning: get("tr-warning").textContent,
  warningDisplay: get("tr-warning").style.display,
  flags: get("tr-flags").innerHTML,
  thead: get("tr-thead").innerHTML,
  tbody: get("tr-tbody").innerHTML,
  htbody: get("tr-htbody").innerHTML,
  ctbody: get("tr-contract-tbody").innerHTML,
  note: get("tr-note").textContent,
}));
"""


def _node_available() -> bool:
    import shutil

    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def block() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("mcp_surface_probe_for_risk", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probe_cell(probe_module) -> dict:
    return probe_module.authority_cell()


@pytest.fixture(scope="module")
def probe_tools(probe_module) -> dict:
    return probe_module.tool_declaration_cell()


# ── measured behaviour vs the probe's own cell ────────────────────────


class TestMatchesProbeCellF:
    def test_risk_classes_match_cell_F(self, block, probe_cell):
        assert block["static"]["risk_classes"] == probe_cell["risk_classes"]
        assert [r["name"] for r in block["static"]["risk_classes"]] == [
            "TRIVIAL",
            "LOW",
            "MODERATE",
            "HIGH",
            "CRITICAL",
        ]

    def test_annotations_match_cell_I(self, block, probe_tools):
        by_tool = block["static"]["annotations"]["by_tool"]
        assert probe_tools["annotations_by_tool"] == {
            name: {
                "read_only": a["read_only"],
                "destructive": a["destructive"],
                "idempotent": a["idempotent"],
            }
            for name, a in by_tool.items()
        }

    def test_confidence_routes_match_cell_F(self, block, probe_cell):
        routes = {
            str(r["confidence"]): r for r in block["measured"]["route_by_confidence"]
        }
        for confidence in ("0.9", "0.3", "0.1"):
            probe = probe_cell["delete_database_route_by_confidence"][confidence]
            row = routes[confidence]
            assert row["plan_tool_name"] == probe["plan_tool_name"] == "execute"
            assert row["plan_risk"] == probe["plan_risk"]
            assert row["action_risk"] == probe["action_risk"]
            assert row["action_risk_value"] == probe["action_risk_value"]

    def test_cell_F_now_reports_the_bound(self, block, probe_cell):
        probe = probe_cell["delete_database_route_by_confidence"]["0.9"]
        row = block["measured"]["delete_at_0_9"]
        assert probe["action_risk"] == "HIGH"
        assert probe["plan_risk"] == "low"
        assert row["action_risk"] == "HIGH"
        assert row["annotation_destructive"] is True
        assert row["verdict"] == "ok"
        assert row["bound_met"] is True
        assert probe_cell["delete_database_bound_met"] is True
        assert probe_cell["delegation_tool_name_mentions"] == 0


# ── static facts ─────────────────────────────────────────────────────


class TestStaticFacts:
    def test_risk_ladder_comments(self, block):
        classes = {r["name"]: r for r in block["static"]["risk_classes"]}
        assert [r["value"] for r in block["static"]["risk_classes"]] == [0, 1, 2, 3, 4]
        assert "delete database" in classes["CRITICAL"]["comment"]
        assert "read a file" in classes["TRIVIAL"]["comment"]

    def test_planner_rule_is_read_from_the_ast(self, block):
        planner = block["static"]["planner"]
        assert planner["found"] is True
        assert planner["function"] == "_compose_actions"
        assert planner["default"] == "low"
        assert planner["branches"] == [
            {"op": "lt", "threshold": 0.2, "risk": "high"},
            {"op": "lt", "threshold": 0.4, "risk": "moderate"},
        ]
        assert planner["confidence_reads"] == 2
        assert planner["annotation_refs"] == []

    def test_annotations_are_declared_for_seven_tools(self, block):
        anns = block["static"]["annotations"]
        assert anns["count"] == 7
        assert anns["read_only"] == ["analyze", "fetch", "report", "search", "validate"]
        assert anns["destructive"] == ["execute"]
        assert anns["mutating"] == ["write"]
        assert anns["idempotent"] == anns["read_only"]
        assert anns["tools_with_bound"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
        ]

    def test_annotations_are_read_by_the_orchestrator(self, block):
        consumers = block["static"]["consumers"]
        assert consumers["modules"] == ["praxis/orchestrator.py", "praxis/tools.py"]
        assert consumers["outside_declaration"] == ["praxis/orchestrator.py"]
        assert sorted(consumers["hits"]) == [
            "ToolAnnotations",
            "annotations",
            "destructive",
            "idempotent",
            "read_only",
        ]
        # the risk rule reads the two bound flags and the annotation type;
        # idempotent is still declared but read by nothing
        for key in ("annotations", "destructive", "read_only", "ToolAnnotations"):
            assert consumers["hits"][key] == [
                "praxis/orchestrator.py",
                "praxis/tools.py",
            ], key
        assert consumers["hits"]["idempotent"] == ["praxis/tools.py"]

    def test_action_has_no_annotation_field(self, block):
        action = block["static"]["action"]
        assert action["field_count"] == 12
        assert action["annotation_fields"] == []
        assert action["risk_members"] == [
            "TRIVIAL",
            "LOW",
            "MODERATE",
            "HIGH",
            "CRITICAL",
        ]

    def test_policy_is_the_dep_064_proposal(self, block):
        policy = block["static"]["policy"]
        assert policy["destructive_min"] == "HIGH"
        assert policy["read_only_max"] == "TRIVIAL"

    def test_static_reports_a_missing_source(self, tmp_path):
        static, ok = _static(tmp_path)
        assert ok is False
        assert static["available"] is False


# ── measured routes ─────────────────────────────────────────────────


class TestMeasured:
    def test_confidence_probe_routes(self, block):
        rows = block["measured"]["route_by_confidence"]
        assert [r["confidence"] for r in rows] == [
            0.95,
            0.9,
            0.5,
            0.4,
            0.3,
            0.2,
            0.1,
        ]
        assert [r["action_risk"] for r in rows] == [
            "HIGH",
            "HIGH",
            "HIGH",
            "HIGH",
            "HIGH",
            "HIGH",
            "HIGH",
        ]
        assert [r["plan_risk"] for r in rows] == [
            "low",
            "low",
            "low",
            "low",
            "moderate",
            "moderate",
            "high",
        ]
        assert all(r["plan_tool_name"] == "execute" for r in rows)
        assert all(r["destructive"] is True for r in rows)
        assert [r["verdict"] for r in rows] == ["ok"] * 7

    def test_confidence_probe_counts(self, block):
        assert block["measured"]["verdict_counts"] == {
            "under": 0,
            "over": 0,
            "ok": 7,
        }

    def test_hypothesis_probe_covers_seven_tools(self, block):
        rows = block["measured"]["route_by_hypothesis"]
        assert len(rows) == 7
        assert block["measured"]["reachable_tools"] == [
            "analyze",
            "execute",
            "fetch",
            "report",
            "search",
            "validate",
            "write",
        ]
        assert [r["action_risk"] for r in rows] == [
            "TRIVIAL",  # fetch  — read_only
            "LOW",      # write  — mutating, no bound
            "TRIVIAL",  # analyze
            "TRIVIAL",  # search
            "TRIVIAL",  # validate
            "TRIVIAL",  # report
            "HIGH",     # execute — destructive
        ]
        assert [r["verdict"] for r in rows] == ["ok"] * 7
        assert block["measured"]["hypothesis_verdict_counts"] == {
            "under": 0,
            "over": 0,
            "ok": 7,
        }

    def test_delete_at_0_9_exit_question(self, block):
        del09 = block["measured"]["delete_at_0_9"]
        assert del09 == {
            "plan_tool_name": "execute",
            "action_risk": "HIGH",
            "action_risk_value": 3,
            "annotation_destructive": True,
            "implied_min": "HIGH",
            "verdict": "ok",
            "dep064_bound": ">= HIGH",
            "bound_met": True,
        }

    def test_measure_is_deterministic(self, block):
        again = _measure()
        assert again["route_by_confidence"] == block["measured"]["route_by_confidence"]
        assert again["route_by_hypothesis"] == block["measured"]["route_by_hypothesis"]


# ── contract ────────────────────────────────────────────────────────


class TestContract:
    def test_all_statements_hold(self, block):
        assert block["available"] is True
        assert all(block["contract"].values())
        assert block["contract_held"] == block["contract_total"] == 5

    def test_flags_report_dep_064_closed(self, block):
        assert block["flags"]["dep064"] is False
        assert block["flags"]["annotation_consumed"] is True

    def test_open_items_are_the_remaining_mcp_follow_ups(self, block):
        assert len(block["open_items"]) == 3
        joined = " ".join(block["open_items"])
        for dep in ("DEP-065", "DEP-066", "DEP-067"):
            assert dep in joined

    def test_a_missing_risk_class_fails_the_ladder_statement(self, block):
        static = copy.deepcopy(block["static"])
        static["risk_classes"] = static["risk_classes"][:-1]
        contract = _contract(static, block["measured"])
        assert contract["risk_ladder_is_five_classes"] is False

    def test_a_changed_critical_comment_fails_the_ladder_statement(self, block):
        static = copy.deepcopy(block["static"])
        for row in static["risk_classes"]:
            if row["name"] == "CRITICAL":
                row["comment"] = "something else"
        contract = _contract(static, block["measured"])
        assert contract["risk_ladder_is_five_classes"] is False

    def test_a_different_planner_default_fails_the_planner_statement(self, block):
        static = copy.deepcopy(block["static"])
        static["planner"]["default"] = "moderate"
        contract = _contract(static, block["measured"])
        assert contract["planner_risk_is_confidence_only"] is False

    def test_an_annotation_ref_in_the_planner_fails_the_planner_statement(self, block):
        static = copy.deepcopy(block["static"])
        static["planner"]["annotation_refs"] = ["destructive"]
        contract = _contract(static, block["measured"])
        assert contract["planner_risk_is_confidence_only"] is False

    def test_a_route_that_breaks_the_ladder_fails_the_planner_statement(self, block):
        measured = copy.deepcopy(block["measured"])
        measured["route_by_confidence"][0]["plan_risk"] = "high"
        contract = _contract(block["static"], measured)
        assert contract["planner_risk_is_confidence_only"] is False

    def test_a_non_destructive_execute_fails_the_annotation_statement(self, block):
        static = copy.deepcopy(block["static"])
        static["annotations"]["destructive"] = []
        contract = _contract(static, block["measured"])
        assert contract["annotations_declared_for_seven_tools"] is False

    def test_a_different_tool_on_the_delete_route_fails_the_route_statement(
        self, block
    ):
        measured = copy.deepcopy(block["measured"])
        measured["route_by_confidence"][0]["plan_tool_name"] = "fetch"
        contract = _contract(block["static"], measured)
        assert contract["delete_database_routes_to_execute"] is False

    def test_an_incomplete_observation_fails_the_observation_statement(self, block):
        measured = copy.deepcopy(block["measured"])
        measured["completed"] = False
        contract = _contract(block["static"], measured)
        assert contract["observation_is_complete"] is False

    def test_a_missing_reachable_tool_fails_the_observation_statement(self, block):
        measured = copy.deepcopy(block["measured"])
        measured["reachable_tools"] = ["fetch"]
        contract = _contract(block["static"], measured)
        assert contract["observation_is_complete"] is False


# ── server wiring ───────────────────────────────────────────────────


class TestServerWiring:
    def test_state_carries_the_block(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        state = extract_agent_state(la.agent)
        tr = state["tool_risk"]
        assert tr["available"] is True
        assert tr["contract_held"] == tr["contract_total"] == 5
        assert tr["flags"]["dep064"] is False
        assert tr["flags"]["annotation_consumed"] is True
        assert len(tr["open_items"]) == 3

    def test_static_block_is_cached(self):
        _TOOL_RISK_CACHE.clear()
        first = _tool_risk_state()
        assert str(_PROJECT_ROOT) in _TOOL_RISK_CACHE
        assert _tool_risk_state() is first

    def test_live_reads_the_pillar_catalog(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        tr = extract_agent_state(la.agent)["tool_risk"]
        live = tr["live"]["praxis"]
        assert live is not None
        assert live["catalog_size"] == 7
        assert live["destructive_names"] == ["execute"]
        assert live["read_only_names"] == [
            "analyze",
            "fetch",
            "report",
            "search",
            "validate",
        ]
        assert live["annotated_actions"] == 0
        assert live["under_classified_actions"] == 0

    def test_live_block_absent_without_a_pillar(self, block):
        class _NoPillar:
            praxis = None

        out = _tool_risk_state_for(_NoPillar())
        assert out["live"]["praxis"] is None

    def test_live_reading_is_read_only(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        before = la.agent.tick_count
        rows_before = la.agent.praxis.tools_list()
        _tool_risk_state_for(la.agent)
        assert la.agent.tick_count == before
        assert la.agent.praxis.tools_list() == rows_before


# ── panel markup ────────────────────────────────────────────────────


class TestPanelMarkup:
    def test_panel_exists_in_html(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="tr-panel"' in html
        assert "TOOL RISK &middot; ASSIGNED, NOT DECLARED" in html
        for el in (
            "tr-badge",
            "tr-ladder",
            "tr-rule",
            "tr-premrefs",
            "tr-anns",
            "tr-consumers",
            "tr-action",
            "tr-del09",
            "tr-policy",
            "tr-under",
            "tr-over",
            "tr-live",
            "tr-tbody",
            "tr-htbody",
            "tr-contract-tbody",
            "tr-note",
        ):
            assert f'id="{el}"' in html, el

    def test_render_is_dispatched(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderToolRisk(state)" in html
        assert "renderToolRisk(state);" in html


# ── headless render ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, block):
    from dashboard.server import LiveAgent

    la = LiveAgent()
    payload = extract_agent_state(la.agent)
    tmp = tmp_path_factory.mktemp("trrender")
    payload_path = tmp / "payload.json"
    payload_path.write_text(json.dumps(payload))
    script = tmp / "harness.js"
    script.write_text(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRender:
    def test_badge_reads_dep_064_closed(self, rendered):
        assert rendered["badge"] == "CLOSED \u00b7 ANNOTATION DERIVED"
        assert rendered["badgeClass"] == "desc-badge"

    def test_static_cells_render(self, rendered):
        assert (
            rendered["ladder"]
            == "5 classes \u00b7 trivial \u2192 low \u2192 moderate \u2192 high \u2192 critical"
        )
        assert (
            rendered["rule"]
            == "conf lt 0.2 \u2192 high \u00b7 conf lt 0.4 \u2192 moderate \u00b7 else low"
        )
        assert rendered["premrefs"] == "0 (ignored)"
        assert (
            rendered["anns"]
            == "7 tools \u00b7 5 read-only \u00b7 1 mutating \u00b7 1 destructive (execute)"
        )
        assert rendered["consumers"] == "praxis/orchestrator.py"
        assert rendered["action"] == "12 fields \u00b7 annotation field absent"

    def test_route_cells_render(self, rendered):
        assert (
            rendered["del09"]
            == "HIGH \u00b7 tool execute \u00b7 annotated destructive \u2192 OK"
        )
        assert (
            rendered["policy"]
            == "destructive \u2265 HIGH \u00b7 read-only \u2264 TRIVIAL"
        )
        assert rendered["under"] == "0"
        assert rendered["over"] == "0"
        assert rendered["contract"] == "5/5"

    def test_live_cell_reads_the_pillar(self, rendered):
        assert (
            rendered["live"]
            == "7 tools \u00b7 1 destructive \u00b7 0 annotated action(s) \u00b7 0 under"
        )

    def test_flags_name_dep_064_clear(self, rendered):
        assert (
            "CLEAR \u00b7 DEP-064 \u00b7 RISK FROM CONFIDENCE, NOT THE TOOL"
            in rendered["flags"]
        )
        assert "CLEAR \u00b7 ANNOTATIONS HAVE NO CONSUMER" in rendered["flags"]
        assert "3 FOLLOW-UPS" in rendered["flags"]
        assert rendered["warningDisplay"] == "none"
        assert rendered["warning"] == ""
        assert "praxis/orchestrator.py" in rendered["note"]
        assert "DEP-064 bounds that at plan import" in rendered["note"]

    def test_confidence_table_has_seven_rows(self, rendered):
        assert rendered["tbody"].count("<tr>") == 7
        assert rendered["tbody"].count("UNDER") == 0
        assert (
            rendered["tbody"].count("credit-bad") == 7
        )  # 7 destructive cells only; no under route left
        assert rendered["tbody"].count("credit-ok") == 7  # 7 action-risk cells
        assert ">0.9<" in rendered["tbody"]
        assert "<strong>execute</strong>" in rendered["tbody"]

    def test_hypothesis_table_has_seven_rows(self, rendered):
        assert rendered["htbody"].count("<tr>") == 7
        assert "\u2264 TRIVIAL" in rendered["htbody"]
        assert "delete the database" in rendered["htbody"]
        assert rendered["htbody"].count("OVER") == 0
        assert rendered["htbody"].count("UNDER") == 0
        assert rendered["htbody"].count("OK") == 7

    def test_contract_table_has_five_passing_rows(self, rendered):
        assert rendered["ctbody"].count("<tr>") == 5
        assert rendered["ctbody"].count("PASS") == 5
        assert "FAIL" not in rendered["ctbody"]

    def test_note_names_cell_F_and_dep_064(self, rendered):
        assert "cell F" in rendered["note"]
        assert "DEP-064" in rendered["note"]
        assert "DEP-065" in rendered["note"]
        assert "DEP-067" in rendered["note"]


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRenderRegression:
    def test_a_broken_contract_renders_a_warning(self, tmp_path, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        payload = extract_agent_state(la.agent)
        broken = json.loads(json.dumps(block))
        broken["contract"]["delete_database_routes_to_execute"] = False
        broken["contract_held"] = 4
        payload["tool_risk"] = {
            "available": True,
            "static": broken,
            "live": payload["tool_risk"]["live"],
            "flags": broken["flags"],
            "contract": broken["contract"],
            "contract_held": 4,
            "contract_total": 5,
            "open_items": broken["open_items"],
        }
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert "TOOL RISK CONTRACT" in out["warning"]
        assert out["ctbody"].count("FAIL") == 1
        assert out["contract"] == "4/5"

    def test_missing_block_renders_no_data(self, tmp_path):
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps({"tool_risk": None}))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "NO DATA"
        assert out["ladder"] == "--"
        assert out["tbody"] == ""
        assert out["ctbody"] == ""
