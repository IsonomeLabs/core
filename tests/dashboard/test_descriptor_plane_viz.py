"""Tests for the CONTEXT PLANE dashboard panel (AgentDescriptor, DEP-017 P1).

The panel renders the bounded publication contract the control plane may read:
one ``AgentDescriptor`` per agent, its wire size against the 512 B ceiling,
a real ``from_bytes`` decode, and the equivalence of
``FleetTensionView.from_descriptors`` with ``FleetTensionView.from_agents`` on
the same agents.  It is a *reader*: publishing is not performed by the
dashboard, no agent state is mutated and ``coupling_w`` stays 0.0.

Server-side tests drive ``dashboard.server.extract_descriptor_state`` over real
``IsonomeAgent`` instances; HTML tests assert the panel markup exists and render
it headlessly in node from a live payload (skipped when node is unavailable).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (
    Fleet,
    LiveAgent,
    _mneme_retention,
    extract_agent_state,
    extract_descriptor_state,
    extract_fleet_state,
)
from isonome.equilibrium.descriptor import DESCRIPTOR_MAX_BYTES

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[2], "utf8");
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const mode = process.argv[4] || "descriptors";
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
if (mode === "descriptors") {
  if (typeof sandbox.renderDescriptors !== "function") {
    throw new Error("renderDescriptors is not defined in index.html");
  }
  sandbox.renderDescriptors(payload);
  process.stdout.write(
    JSON.stringify({
      badge: get("desc-badge").innerHTML,
      badgeClass: get("desc-badge").className,
      total: get("desc-total").textContent,
      ceiling: get("desc-ceiling").textContent,
      ratio: get("desc-ratio").textContent,
      rt: get("desc-rt").innerHTML,
      eq: get("desc-eq").innerHTML,
      weights: get("desc-weights").textContent,
      warning: get("desc-warning").innerHTML,
      warningDisplay: get("desc-warning").style.display,
      thead: get("desc-thead").innerHTML,
      tbody: get("desc-tbody").innerHTML,
      note: get("desc-note").textContent,
    })
  );
} else {
  sandbox.renderRetention(payload);
  process.stdout.write(
    JSON.stringify({
      badges: get("ret-badges").innerHTML,
      tiers: get("ret-tiers").innerHTML,
      weakest: get("ret-weakest").innerHTML,
    })
  );
}
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def fleet_agents():
    fleet = Fleet(size=3)
    for _ in range(12):
        fleet.tick()
    return [m.agent for m in fleet.members]


@pytest.fixture(scope="module")
def block(fleet_agents):
    return extract_descriptor_state(fleet_agents)


# ── Server-side block ────────────────────────────────────────────


class TestDescriptorBlock:
    def test_shape_and_ceiling(self, block, fleet_agents):
        assert block["source"].endswith("AgentDescriptor")
        assert block["ceiling_bytes"] == DESCRIPTOR_MAX_BYTES == 512
        assert block["n_agents"] == len(fleet_agents) == 3
        assert block["published"] == 3
        assert block["missing"] == []
        assert block["over_ceiling"] == []

    def test_wire_sizes_under_ceiling(self, block):
        rows = block["agents"]
        assert all(r["published"] for r in rows)
        assert [r["bytes"] for r in rows] == [343, 343, 343]
        assert block["total_bytes"] == sum(r["bytes"] for r in rows)
        assert block["max_bytes"] == max(r["bytes"] for r in rows)
        assert all(r["headroom"] == 512 - r["bytes"] > 0 for r in rows)
        assert block["min_headroom"] == min(r["headroom"] for r in rows)

    def test_round_trip_is_measured(self, block):
        assert block["round_trip_ok"] is True
        for row in block["agents"]:
            assert row["decode_ok"] is True
            assert row["reencode_identical"] is True
            assert row["axis_ids_sorted"] is True
            assert row["error"] is None

    def test_descriptor_equivalence_with_snapshot_view(self, block):
        eq = block["equivalence"]
        assert eq["from_descriptors"] is True
        assert eq["n_checks"] == 6
        assert eq["agrees"] == eq["n_checks"]
        assert set(eq["checks"]) == {
            "mean_stress",
            "worst_stress",
            "weighted_deviation",
            "max_medium_saturation",
            "worst_agent",
            "per_axis_omega",
        }
        assert all(eq["checks"].values())

    def test_compression_against_data_plane_surfaces(self, block):
        assert block["total_bytes"] == 1029
        assert block["snapshot_bytes"] > block["total_bytes"]
        assert block["summary_bytes"] > block["total_bytes"]
        assert block["ratio_vs_snapshot"] == pytest.approx(
            block["snapshot_bytes"] / block["total_bytes"], rel=1e-3
        )
        assert block["ratio_vs_summary"] == pytest.approx(
            block["summary_bytes"] / block["total_bytes"], rel=1e-3
        )
        assert block["ratio_vs_snapshot"] > 3.0
        assert block["ratio_vs_summary"] > 4.0

    def test_slow_weights_are_carried_never_applied(self, block):
        assert block["applied_as_axis_weights"] is False
        for row in block["agents"]:
            assert row["has_slow_weights"] is False
            assert row["bytes_with_weights"] is not None
            assert row["bytes_with_weights"] >= row["bytes"]
            assert row["bytes_with_weights"] <= DESCRIPTOR_MAX_BYTES

    def test_publish_age_is_a_real_duration(self, block):
        # anchor_age_s comes from state.last_active: wall-clock gap since the
        # last tick, never a consolidation timestamp.
        for row in block["agents"]:
            assert row["publish_age_s"] >= 0.0
            assert row["publish_age_s"] < 60.0
        assert "last ticked" in block["note"]

    def test_pure_read(self, fleet_agents):
        before = [
            (a._tick_count, [round(ax.position, 12) for ax in a.engine._axes.values()])
            for a in fleet_agents
        ]
        extract_descriptor_state(fleet_agents)
        after = [
            (a._tick_count, [round(ax.position, 12) for ax in a.engine._axes.values()])
            for a in fleet_agents
        ]
        assert before == after


class TestDescriptorWiring:
    def test_fleet_state_carries_descriptors(self, fleet_agents):
        state = extract_fleet_state(fleet_agents)
        assert isinstance(state["descriptors"], dict)
        assert state["descriptors"]["published"] == 3

    def test_include_descriptors_opt_out(self, fleet_agents):
        state = extract_fleet_state(fleet_agents, include_descriptors=False)
        assert state["descriptors"] is None

    def test_fleet_get_state_exposes_block(self):
        fleet = Fleet(size=2)
        for _ in range(4):
            fleet.tick()
        state = fleet.get_state()
        block = state["descriptors"]
        assert block is not None
        assert block["published"] == 2
        assert block["equivalence"]["agrees"] == 6

    def test_engine_less_agent_is_reported_not_hidden(self, fleet_agents):
        stub = SimpleNamespace(identity=SimpleNamespace(name="no-engine", id="stub-id"))
        block = extract_descriptor_state([fleet_agents[0], stub])
        assert block["published"] == 1
        assert block["missing"] == ["no-engine"]
        rows = {r["name"]: r for r in block["agents"]}
        assert rows["no-engine"]["published"] is False
        assert "equilibrium engine" in rows["no-engine"]["error"]
        # the equivalence check still holds over the one published agent
        assert block["equivalence"]["agrees"] == block["equivalence"]["n_checks"] == 6

    def test_single_agent_descriptor(self):
        live = LiveAgent(name="solo")
        for _ in range(3):
            live.tick()
        block = extract_descriptor_state([live.agent])
        assert block["n_agents"] == 1
        assert block["agents"][0]["bytes"] == 343
        assert block["equivalence"]["from_descriptors"] is True
        assert block["round_trip_ok"] is True


# ── Retention panel honesty additions (DEP-014 / DEP-017 feedback) ──


class TestRetentionDrainFields:
    def test_drain_equals_total_entries(self):
        live = LiveAgent()
        for _ in range(5):
            live.tick()
        ret = extract_agent_state(live.agent)["mneme"]["retention"]
        assert ret["consolidate_drain_entries"] == ret["total_entries"]
        assert ret["episodic_capacity"] == 1000
        assert ret["episodic_headroom"] == 1000 - ret["tiers"]["episodic"]["count"]
        assert ret["retention_law_validated"] is False

    def test_drain_field_on_bare_mneme(self):
        from isonome.mneme.hierarchical import HierarchicalMneme

        mm = HierarchicalMneme(
            consolidation_significance=0.99, promotion_significance=0.99
        )
        mm.store("drain probe", significance=0.1)
        ret = _mneme_retention(
            mm, now=mm._working and next(iter(mm._working.values())).last_rehearsed
        )
        assert ret["consolidate_drain_entries"] == 1


# ── HTML: markup + headless render ────────────────────────────────


class TestDescriptorPanelMarkup:
    def test_panel_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        for element_id in (
            'id="desc-panel"',
            'id="desc-badge"',
            'id="desc-total"',
            'id="desc-max"',
            'id="desc-ceiling"',
            'id="desc-warning"',
            'id="desc-thead"',
            'id="desc-tbody"',
            'id="desc-note"',
        ):
            assert element_id in html
        assert "CONTEXT PLANE" in html

    def test_renderer_defined_and_called(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "function renderDescriptors(d)" in html
        assert "renderDescriptors(data.descriptors)" in html

    def test_retention_honesty_labels_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "TTL LAW UNVALIDATED (DEP-014)" in html
        assert "internal scalar" in html
        assert "CONSOLIDATE DRAINS" in html


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestDescriptorHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict, mode: str = "descriptors") -> dict:
        harness = tmp_path / "render_descriptors.js"
        harness.write_text(_NODE_HARNESS, encoding="utf-8")
        payload_file = tmp_path / "payload.json"
        payload_file.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [
                "node",
                str(harness),
                str(_DASHBOARD_HTML),
                str(payload_file),
                mode,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"node render failed:\n{proc.stderr}"
        return json.loads(proc.stdout)

    def test_live_fleet_payload_renders(self, tmp_path, block):
        out = self._render(tmp_path, block)
        assert out["total"] == "1029"
        assert out["ceiling"] == "512"
        assert "IDSC v1" in out["badge"] and "512 B CEILING" in out["badge"]
        assert "OK" in out["rt"]
        assert "agrees 6/6" in out["eq"]
        assert "CARRIED, NOT APPLIED" in out["weights"]
        assert out["warningDisplay"] == "none"
        assert "343" in out["tbody"]
        assert "IDENTICAL" in out["tbody"]
        assert "Publish age" in out["thead"]
        assert "\u00d7" in out["ratio"] and "vs snapshot" in out["ratio"]
        assert "smaller than FleetTensionView.summary() JSON" in out["note"]

    def test_over_ceiling_payload_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["over_ceiling"] = ["fleet-agent-2"]
        out = self._render(tmp_path, bad)
        assert out["warningDisplay"] == "block"
        assert "OVER CEILING" in out["warning"]
        assert "fleet-agent-2" in out["warning"]
        assert "desc-over" in out["badgeClass"]

    def test_missing_agent_payload_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["missing"] = ["no-engine"]
        bad["agents"][0]["published"] = False
        bad["agents"][0]["error"] = "agent exposes no equilibrium engine"
        out = self._render(tmp_path, bad)
        assert out["warningDisplay"] == "block"
        assert "NOT PUBLISHED" in out["warning"]
        assert "NOT PUBLISHED" in out["tbody"]

    def test_equivalence_disagreement_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["equivalence"]["checks"]["mean_stress"] = False
        bad["equivalence"]["agrees"] = 5
        out = self._render(tmp_path, bad)
        assert out["warningDisplay"] == "block"
        assert "mean_stress" in out["warning"]
        assert "5/6" in out["eq"]

    def test_retention_render_carries_new_badges(self, tmp_path):
        live = LiveAgent()
        for _ in range(5):
            live.tick()
        state = extract_agent_state(live.agent)
        out = self._render(tmp_path, state, mode="retention")
        assert "TTL LAW UNVALIDATED (DEP-014)" in out["badges"]
        assert "CONSOLIDATE DRAINS" in out["badges"]
        assert "EPISODIC HEADROOM" in out["badges"]
        assert "internal scalar" in out["tiers"]
        assert "(unvalidated)" in out["tiers"]
