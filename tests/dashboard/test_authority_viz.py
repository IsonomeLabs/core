"""Tests for the AUTHORITY · DELEGATION REACH dashboard panel (topic 2.4 / DEP-038..040).

The panel reports the *reachable set* of the delegation channel: which
(tool x risk) cells the DelegationGate can actually delegate at the agent's
current tension profile, plus the record's grant coverage.

  DEP-038  reachable set — two scalar gates in series: phase 1 blocks
           risk/4 > tau (tau = 0.5 + 0.5 * autonomy_safety) and phase 1.7
           delegates only risk >= threshold.  At the default profile the
           grid can be empty.
  DEP-039  DelegationRecord describes the decision procedure, not the grant:
           0 fields name tool / sink / expiry / depth.
  DEP-040  the threshold adapts on outcomes whose scope it never reads.

Server side the block is a read: ``_authority_state`` calls ``check()`` on a
shallow shadow whose record list is replaced, so the live gate's counters,
records and threshold do not move.  Frontend is checked headlessly with node,
and the reachable set is pinned against the framework probe
(``examples/authority_bitmask_probe.py`` cell G), which measures the same
gate by running real batches.
"""

from __future__ import annotations

import dataclasses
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
    LiveAgent,
    _authority_state,
    _authority_static,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.delegation import DelegationGate, DelegationRecord
from isonome.praxis.pillar import PraxisPillar

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "authority_bitmask_probe.py"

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
    id: id,
    innerHTML: "",
    className: "",
    style: {},
    children: [],
    classList: { add() {}, remove() {}, toggle() {} },
    appendChild() {},
    addEventListener() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
    getContext() { return null; },
    getBoundingClientRect() { return { width: 0, height: 0, top: 0, left: 0 }; },
    setAttribute() {},
    removeAttribute() {},
  };
  let text = "";
  Object.defineProperty(el, "textContent", {
    get() { return text; },
    set(v) { text = String(v); el.innerHTML = text; },
  });
  return el;
}
function get(id) {
  if (!els.has(id)) els.set(id, makeEl(id));
  return els.get(id);
}
const document = {
  getElementById: get,
  querySelector: (s) => get(s),
  querySelectorAll: () => [],
  createElement: (tag) => makeEl("created:" + tag),
  addEventListener() {},
  body: get("body"),
  documentElement: get("html"),
};
const sandbox = {
  document: document,
  console: console,
  fetch: () => new Promise(() => {}),
  setInterval: () => 0,
  setTimeout: () => 0,
  clearInterval: () => {},
  requestAnimationFrame: () => 0,
  navigator: { userAgent: "" },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "dashboard-inline.js" });
if (typeof sandbox.renderAuthority !== "function") {
  throw new Error("renderAuthority is not defined in index.html");
}
sandbox.renderAuthority(payload);
process.stdout.write(
  JSON.stringify({
    badge: get("auth-badge").textContent,
    badgeClass: get("auth-badge").className,
    tools: get("auth-tools").textContent,
    risks: get("auth-risks").textContent,
    cells: get("auth-cells").textContent,
    tau: get("auth-tau").textContent,
    autonomy: get("auth-autonomy").textContent,
    mode: get("auth-mode").textContent,
    reachable: get("auth-reachable").textContent,
    records: get("auth-records").textContent,
    recordsTool: get("auth-records-tool").textContent,
    grant: get("auth-grant").textContent,
    fields: get("auth-fields").textContent,
    depth: get("auth-depth").textContent,
    warning: get("auth-warning").textContent,
    warningDisplay: get("auth-warning").style.display,
    flags: get("auth-flags").innerHTML,
    thead: get("auth-thead").innerHTML,
    tbody: get("auth-tbody").innerHTML,
    note: get("auth-note").textContent,
  })
);
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def live_agent():
    live = LiveAgent(name="authority-probe-agent")
    for _ in range(15):
        live.tick()
    return live


@pytest.fixture(scope="module")
def block(live_agent):
    return extract_agent_state(live_agent.agent)["authority"]


def _gate_of(live: LiveAgent):
    orch = getattr(live.agent.praxis, "orchestrator", None)
    gate = getattr(orch, "_delegation_gate", None) if orch is not None else None
    if gate is None:
        gate = getattr(live.agent.praxis, "_delegation_gate", None)
    return gate


# ── Server-side block ─────────────────────────────────────────────


class TestAuthorityStatic:
    def test_roster_is_the_reasoning_tool_vocabulary(self):
        facts = _authority_static()
        assert facts["tool_count"] == len(facts["tools"]) >= 1
        assert facts["tools"] == sorted(facts["tools"])
        assert facts["risk_classes"] == 5
        assert facts["grid_cells"] == facts["tool_count"] * 5

    def test_record_fields_are_counted_from_the_real_dataclass(self):
        facts = _authority_static()
        names = [f.name for f in dataclasses.fields(DelegationRecord)]
        assert facts["record_fields"] == len(names)

    def test_no_field_describes_the_grant(self, block):
        """DEP-039: the record is the decision procedure, not the grant."""
        assert block["grant_fields"] == []
        assert block["grant_field_count"] == 0
        assert block["flags"]["dep039"] is True
        assert block["decision_field_count"] > 0
        assert block["depth_tokens"] == 0

    def test_adaptation_does_not_read_outcome_scope(self, block):
        """DEP-040: _adapt_threshold never reads the outcome's risk/tool."""
        assert block["adapt_reads_outcome_scope"] is False
        assert block["flags"]["dep040"] is True


class TestReachableSet:
    def test_shape(self, block, live_agent):
        for key in (
            "available",
            "roster",
            "tools",
            "tool_count",
            "risk_classes",
            "grid_cells",
            "record_fields",
            "grant_fields",
            "grant_field_count",
            "decision_field_count",
            "depth_tokens",
            "adapt_reads_outcome_scope",
            "autonomy_safety",
            "tau",
            "mode",
            "by_risk",
            "reachable_risk_classes",
            "reachable_cells",
            "records",
            "records_with_tool",
            "flags",
        ):
            assert key in block, key
        assert block["available"] is True
        assert set(block["by_risk"]) == {"0", "1", "2", "3", "4"}
        assert block["grid_cells"] == block["tool_count"] * 5

    def test_tau_is_the_profile_formula(self, block):
        assert block["tau"] == pytest.approx(
            0.5 + 0.5 * block["autonomy_safety"], abs=1e-4
        )

    def test_risk_gate_precedes_delegation(self, block):
        """DEP-038: any class above tau is BLOCKED, never DELEGATED."""
        tau = block["tau"]
        for k, state in block["by_risk"].items():
            r = int(k)
            if r / 4.0 > tau:
                assert state == "BLOCKED_RISK_GATE", (k, state)
            else:
                assert state in ("DELEGATED", "EXECUTE"), (k, state)

    def test_reachable_classes_are_exactly_the_delegated_rows(self, block):
        delegated = sorted(
            int(k) for k, v in block["by_risk"].items() if v == "DELEGATED"
        )
        assert block["reachable_risk_classes"] == delegated
        assert block["reachable_cells"] == len(delegated) * block["tool_count"]

    def test_flags_follow_the_reachable_set(self, block):
        assert block["flags"]["dep038"] is (block["reachable_cells"] == 0)

    def test_mode_and_tau_come_from_the_live_gate(self, block, live_agent):
        gate = _gate_of(live_agent)
        assert gate is not None
        assert block["mode"] == gate.compute_mode().name
        profile = live_agent.agent.engine.get_behavior_profile()
        assert block["autonomy_safety"] == pytest.approx(
            float(profile.get("autonomy_safety", 0.0)), abs=1e-4
        )


class TestReadOnly:
    def test_extract_does_not_move_the_gate(self, live_agent):
        gate = _gate_of(live_agent)
        before = (
            gate._total_checks,
            gate._total_delegated,
            gate._total_executed,
            gate._total_skipped,
            len(gate._records),
            gate._overconfident_risk_threshold,
            gate._threshold_adaptations,
        )
        extract_agent_state(live_agent.agent)
        after = (
            gate._total_checks,
            gate._total_delegated,
            gate._total_executed,
            gate._total_skipped,
            len(gate._records),
            gate._overconfident_risk_threshold,
            gate._threshold_adaptations,
        )
        assert after == before

    def test_shadow_does_not_touch_live_records(self, live_agent):
        gate = _gate_of(live_agent)
        records = list(gate._records)
        _authority_state(live_agent.agent, gate)
        assert list(gate._records) == records
        assert len(gate._records) == len(records)

    def test_bare_agent_has_no_reachable_set(self):
        agent = IsonomeAgent(
            name="bare",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        block = _authority_state(agent, None)
        assert block["available"] is False
        assert "roster" in block
        assert block["tool_count"] == len(block["roster"])
        # static facts still hold without a gate
        assert block["flags"]["dep039"] is True
        assert block["flags"]["dep040"] is True
        assert "by_risk" not in block

    def test_synthetic_gate_with_records_counts_tool_named_records(self):
        agent = IsonomeAgent(
            name="rec",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        gate = DelegationGate()
        block = _authority_state(agent, gate)
        assert block["available"] is True
        assert block["records"] == 0
        assert block["records_with_tool"] == 0
        # a stage-1 gate delegates nothing at the default profile
        assert block["reachable_cells"] == 0
        assert block["flags"]["dep038"] is True


# ── Cross-check against the framework probe ───────────────────────


@pytest.fixture(scope="module")
def probe_g():
    proc = subprocess.run(
        [sys.executable, str(_PROBE), "--cell", "G", "--json"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=str(_PROJECT_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)["G"]


@pytest.fixture(scope="module")
def fresh_agent():
    """Zero-tick LiveAgent: the dashboard gate at the seeded default profile.

    Ticks are random (feedback + task submission at tick 15), and a tick
    resyncs the metacognitive profile, so the gate's mode can drift.  The
    probe comparison needs the undrifted configuration cell G constructs.
    """
    return LiveAgent(name="authority-fresh-agent")


@pytest.mark.skipif(not _PROBE.exists(), reason="probe not present")
class TestProbeAgreement:

    def test_dashboard_reachable_set_matches_probe_cell_g(self, fresh_agent, probe_g):
        block = extract_agent_state(fresh_agent.agent)["authority"]
        gate = _gate_of(fresh_agent)
        # The fresh dashboard gate is the same configuration cell G measures.
        assert block["mode"] == probe_g["mode"]
        assert gate.metacognitive_severity == probe_g["severity"]
        assert gate.effective_metacognitive_risk_threshold == probe_g["effective_risk_threshold"]
        assert block["reachable_risk_classes"] == probe_g["reachable_risk_classes"]
        assert block["reachable_cells"] == probe_g["grid_cells_reachable"]

    def test_prediction_matches_what_the_orchestrator_actually_delegates(self, fresh_agent, probe_g):
        """by_risk DELEGATED rows == probe per_risk delegated>0."""
        block = extract_agent_state(fresh_agent.agent)["authority"]
        actual = sorted(
            int(k) for k, v in probe_g["per_risk"].items() if v["delegated"] > 0
        )
        predicted = sorted(
            int(k) for k, v in block["by_risk"].items() if v == "DELEGATED"
        )
        assert predicted == actual


# ── Headless render ───────────────────────────────────────────────


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestAuthorityHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict) -> dict:
        harness = tmp_path / "render_authority.js"
        harness.write_text(_NODE_HARNESS, encoding="utf-8")
        payload_file = tmp_path / "payload.json"
        payload_file.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(harness), str(_DASHBOARD_HTML), str(payload_file)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"node render failed:\n{proc.stderr}"
        return json.loads(proc.stdout)

    def test_live_block_renders(self, tmp_path, block):
        out = self._render(tmp_path, {"authority": block})
        assert out["tools"] == str(block["tool_count"])
        assert out["risks"] == "5"
        assert out["cells"] == str(block["grid_cells"])
        assert out["tau"] == f"{block['tau']:.2f}"
        assert out["mode"] == block["mode"]
        assert out["reachable"] == f"{block['reachable_cells']}/{block['grid_cells']}"
        assert out["grant"] == "0"
        assert out["fields"] == str(block["record_fields"])
        assert out["depth"] == "0"
        # 5 risk rows
        assert out["tbody"].count("<tr>") == 5
        assert "MODERATE" in out["tbody"]
        assert "Risk class" in out["thead"]
        # flags: DEP-039/040 active; chip text present
        assert "DEP-039" in out["flags"]
        assert "auth-flag-active" in out["flags"]
        assert out["warningDisplay"] == "block"
        assert "DEP-039" in out["warning"]
        assert "GRANT NOT DESCRIBED" in out["warning"]
        assert "authority_bitmask_probe" in out["note"]
        # badge reflects the flags
        if block["flags"]["dep038"]:
            assert out["badge"] == "EMPTY SET"
        else:
            assert out["badge"] == "GRANTLESS"
        assert "desc-over" in out["badgeClass"]

    def test_empty_set_payload_warns_dep038(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["by_risk"] = {str(r): ("BLOCKED_RISK_GATE" if r / 4 > 0.3 else "EXECUTE") for r in range(5)}
        bad["reachable_risk_classes"] = []
        bad["reachable_cells"] = 0
        bad["flags"]["dep038"] = True
        bad["flags"]["dep039"] = False
        bad["flags"]["dep040"] = False
        out = self._render(tmp_path, {"authority": bad})
        assert out["badge"] == "EMPTY SET"
        assert "desc-over" in out["badgeClass"]
        assert "EMPTY REACHABLE SET" in out["warning"]
        assert "DEP-038" in out["warning"]
        assert out["reachable"] == f"0/{bad['grid_cells']}"
        assert "CLEAR" in out["flags"]

    def test_unavailable_payload_renders(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["available"] = False
        for k in ("tau", "autonomy_safety", "mode", "by_risk", "reachable_cells",
                  "reachable_risk_classes", "records", "records_with_tool"):
            bad.pop(k, None)
        out = self._render(tmp_path, {"authority": bad})
        assert out["badge"] == "NO GATE"
        assert out["tbody"] == ""
        assert out["thead"] == ""
        assert out["flags"] == ""
        assert out["warningDisplay"] == "none"
        assert "No DelegationGate" in out["note"]
        assert out["tau"] == "--"
        # static facts still shown
        assert out["tools"] == str(block["tool_count"])
        assert out["fields"] == str(block["record_fields"])

    def test_missing_block_is_handled(self, tmp_path):
        out = self._render(tmp_path, {})
        assert out["badge"] == "NO DATA"
        assert out["tbody"] == ""
        assert "No authority block" in out["note"]
