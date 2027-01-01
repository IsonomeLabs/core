"""Tests for the BAND FILTER section of the SAFETY ENVELOPE panel (DEP-020 P3).

Iteration-045 added ``TensionSafetyFilter`` (band ``|p - p*| <= band``
intersected with ``axis.clip``; ``project`` scales the step to the bound,
``reject`` drops it) plus engine counters ``filter_steps`` /
``filter_interventions``, the ``TensionEventType.FILTERED`` event and
persistence.  It is **default off**: an ``IsonomeAgent`` tick does not attach
one, so the dashboard's live fixture reads ``attached == False`` and the panel
has to say so without calling it a failure.

What this section reports is the framework's own state, not a dashboard-side
probe: the attached filter's band/mode, the engine's counters and rate, the
presence of the FILTERED event member (recomputed from the enum at runtime),
and per axis the band bounds, whether the current position is inside them, the
edge margin and whether the clip is the effective bound.  It bounds steps, not
states, so an out-of-band position is reported as such rather than as a
violation the filter prevented.
"""

from __future__ import annotations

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
    BAND_EDGE_EPS,
    LiveAgent,
    _safety_envelope_state,
    _safety_filter_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium.event_log import TensionEventType
from isonome.equilibrium.safety_filter import TensionSafetyFilter
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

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
if (typeof sandbox.renderSafetyEnvelope !== "function") {
  throw new Error("renderSafetyEnvelope is not defined in index.html");
}
if (typeof sandbox.renderSafetyFilter !== "function") {
  throw new Error("renderSafetyFilter is not defined in index.html");
}
sandbox.renderSafetyEnvelope(payload);
process.stdout.write(
  JSON.stringify({
    sfBadge: get("sf-badge").textContent,
    sfAttached: get("sf-attached").textContent,
    sfBand: get("sf-band").textContent,
    sfMode: get("sf-mode").textContent,
    sfSteps: get("sf-steps").textContent,
    sfInterventions: get("sf-interventions").textContent,
    sfRate: get("sf-rate").textContent,
    sfOut: get("sf-out").textContent,
    sfEdge: get("sf-edge").textContent,
    sfFilteredEvent: get("sf-filtered-event").textContent,
    sfWarning: get("sf-warning").textContent,
    sfWarningDisplay: get("sf-warning").style.display,
    sfThead: get("sf-thead").innerHTML,
    sfTbody: get("sf-tbody").innerHTML,
    sfNote: get("sf-note").textContent,
  })
);
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


def _bare_agent() -> IsonomeAgent:
    return IsonomeAgent(
        name="bare-filter",
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )


@pytest.fixture(scope="module")
def live_agent():
    live = LiveAgent(name="filter-unattached")
    for _ in range(20):
        live.tick()
    return live


@pytest.fixture(scope="module")
def attached_agent():
    live = LiveAgent(name="filter-attached")
    live.agent.engine.attach_safety_filter(
        TensionSafetyFilter(band=0.8, mode="project")
    )
    for _ in range(30):
        live.tick()
    return live


# ── Server-side block ────────────────────────────────────────────


class TestFilterStateDefaultOff:
    def test_live_fixture_has_no_filter(self, live_agent):
        block = _safety_filter_state(live_agent.agent)
        assert block["attached"] is False
        assert block["band"] is None
        assert block["mode"] is None
        assert block["steps"] == 0
        assert block["interventions"] == 0
        assert block["intervention_rate"] is None
        assert block["axes"] == []
        assert block["axes_out_of_band"] == []
        assert block["axes_on_band_edge"] == []

    def test_filtered_event_type_present(self, live_agent):
        # Recovered from the enum, not hard-coded.
        block = _safety_filter_state(live_agent.agent)
        assert block["filtered_event_type"] is True
        assert any("FILTER" in m.name for m in TensionEventType)

    def test_envelope_carries_filter_block(self, live_agent):
        env = _safety_envelope_state(live_agent.agent)
        assert "filter" in env
        assert env["filter"]["attached"] is False

    def test_bare_agent_reports_unattached(self):
        block = _safety_filter_state(_bare_agent())
        assert block["attached"] is False
        assert block["filtered_event_type"] is True


class TestFilterStateAttached:
    def test_configuration(self, attached_agent):
        block = _safety_filter_state(attached_agent.agent)
        assert block["attached"] is True
        assert block["band"] == pytest.approx(0.8)
        assert block["mode"] == "project"

    def test_rows_match_band_bounds(self, attached_agent):
        engine = attached_agent.agent.engine
        sf = engine.safety_filter
        block = _safety_filter_state(attached_agent.agent)
        assert len(block["axes"]) == len(engine._axes) == 8
        by_id = {r["axis_id"]: r for r in block["axes"]}
        for axis_id, axis in engine._axes.items():
            row = by_id[axis_id]
            lo, hi = sf.band_bounds(axis)
            assert row["band_low"] == pytest.approx(lo, abs=1e-4)
            assert row["band_high"] == pytest.approx(hi, abs=1e-4)
            for key in (
                "axis_id",
                "pillar",
                "position",
                "default_position",
                "band_low",
                "band_high",
                "in_band",
                "edge_margin",
                "on_band_edge",
                "clip_limited",
            ):
                assert key in row

    def test_clip_limited_axes_are_reported(self, attached_agent):
        engine = attached_agent.agent.engine
        sf = engine.safety_filter
        block = _safety_filter_state(attached_agent.agent)
        expected = []
        for axis_id, axis in engine._axes.items():
            raw_lo = axis.default_position - sf.band
            raw_hi = axis.default_position + sf.band
            if raw_lo < axis.clip[0] - 1e-12 or raw_hi > axis.clip[1] + 1e-12:
                expected.append(axis_id)
        assert block["clip_limited_axes"] == expected
        for axis_id in expected:
            row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
            assert row["clip_limited"] is True
        assert len(expected) >= 1

    def test_counters_mirror_engine(self, attached_agent):
        engine = attached_agent.agent.engine
        block = _safety_filter_state(attached_agent.agent)
        assert block["steps"] == engine.filter_steps > 0
        assert block["interventions"] == engine.filter_interventions
        rate = engine.filter_intervention_rate
        if block["steps"]:
            assert block["intervention_rate"] == pytest.approx(rate, abs=1e-4)

    def test_read_only(self, attached_agent):
        engine = attached_agent.agent.engine
        before = (
            engine.filter_steps,
            engine.filter_interventions,
            [(ax.id, round(ax.position, 12)) for ax in engine._axes.values()],
        )
        extract_agent_state(attached_agent.agent)
        after = (
            engine.filter_steps,
            engine.filter_interventions,
            [(ax.id, round(ax.position, 12)) for ax in engine._axes.values()],
        )
        assert before == after


class TestFilterGeometry:
    def test_strong_feedback_lands_on_band_edge(self):
        live = LiveAgent(name="drive-filter")
        engine = live.agent.engine
        engine.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="project"))
        axis_id = "explore_exploit"
        pillar = engine._axes[axis_id].pillar
        for _ in range(30):
            engine.apply_feedback(
                Feedback(
                    source=pillar,
                    tension_axis_id=axis_id,
                    signal=1.0,
                    confidence=1.0,
                    reason="drive through the band",
                )
            )
        block = _safety_filter_state(live.agent)
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert block["interventions"] > 0
        assert row["in_band"] is True
        assert row["on_band_edge"] is True
        assert row["edge_margin"] == pytest.approx(0.0, abs=1e-3)
        assert abs(row["edge_margin"]) <= BAND_EDGE_EPS + 1e-3
        assert axis_id in block["axes_on_band_edge"]
        assert block["axes_out_of_band"] == []
        assert engine.filter_steps == block["steps"] > 0
        assert engine.filter_interventions == block["interventions"]

    def test_axis_outside_band_is_reported_not_corrected(self):
        live = LiveAgent(name="outside-band")
        engine = live.agent.engine
        axis_id = "explore_exploit"
        # Move the axis outside the band *before* the filter is attached; the
        # filter bounds steps, not states, so it stays outside.
        axis = engine._axes[axis_id]
        engine._axes[axis_id] = axis.model_copy(update={"position": 0.98})
        axis = engine._axes[axis_id]
        sf = engine.attach_safety_filter(TensionSafetyFilter(band=0.4, mode="reject"))
        block = _safety_filter_state(live.agent)
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert row["in_band"] is False
        assert row["edge_margin"] < 0
        assert axis_id in block["axes_out_of_band"]
        assert sf.in_band(axis, axis.position) is False

    def test_detached_filter_keeps_counters(self):
        live = LiveAgent(name="detach-filter")
        engine = live.agent.engine
        engine.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="project"))
        for _ in range(10):
            live.tick()
        steps = engine.filter_steps
        assert steps > 0
        engine.detach_safety_filter()
        block = _safety_filter_state(live.agent)
        assert block["attached"] is False
        assert block["band"] is None
        assert block["steps"] == steps
        assert block["axes"] == []


# ── HTML: markup + headless render ────────────────────────────────


class TestFilterPanelMarkup:
    def test_markup_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        for element_id in (
            'id="sf-badge"',
            'id="sf-attached"',
            'id="sf-band"',
            'id="sf-mode"',
            'id="sf-steps"',
            'id="sf-interventions"',
            'id="sf-rate"',
            'id="sf-out"',
            'id="sf-edge"',
            'id="sf-filtered-event"',
            'id="sf-warning"',
            'id="sf-thead"',
            'id="sf-tbody"',
            'id="sf-note"',
        ):
            assert element_id in html
        assert "BAND FILTER" in html

    def test_renderer_defined_and_called(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "function renderSafetyFilter(sf)" in html
        assert "renderSafetyFilter(se.filter);" in html


def _render_payload(tmp_path: Path, payload: dict) -> dict:
    harness = tmp_path / "render_filter.js"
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


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestFilterHeadlessRender:
    def test_unattached_payload(self, tmp_path, live_agent):
        env = _safety_envelope_state(live_agent.agent)
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAttached"] == "NO"
        assert out["sfBadge"] == "NOT ATTACHED"
        assert out["sfBand"] == "--"
        assert out["sfMode"] == "--"
        assert out["sfRate"] == "--"
        assert out["sfFilteredEvent"] == "PRESENT"
        assert out["sfTbody"] == ""
        assert "default off" in out["sfNote"]
        assert "13.33%" in out["sfNote"]
        assert out["sfWarningDisplay"] == "none"

    def test_missing_filter_key_is_handled(self, tmp_path, live_agent):
        env = _safety_envelope_state(live_agent.agent)
        env.pop("filter")
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAttached"] == "NO"
        assert out["sfBadge"] == "NOT ATTACHED"
        assert "default off" in out["sfNote"]

    def test_attached_payload_renders(self, tmp_path, attached_agent):
        env = _safety_envelope_state(attached_agent.agent)
        block = env["filter"]
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAttached"] == "YES"
        assert out["sfBadge"].startswith("BAND 0.80")
        assert out["sfMode"] == "project"
        assert out["sfBand"] == "0.80"
        assert out["sfSteps"] == str(block["steps"])
        assert out["sfInterventions"] == str(block["interventions"])
        assert out["sfOut"] == "0/8"
        assert out["sfFilteredEvent"] == "PRESENT"
        assert "Band low" in out["sfThead"]
        assert "Edge margin" in out["sfThead"]
        assert block["axes"][0]["axis_id"] in out["sfTbody"]
        assert "sv-band-wall" in out["sfTbody"]
        assert "band wider than clip" in out["sfNote"]
        assert "13.33%" in out["sfNote"]

    def test_out_of_band_payload_warns(self, tmp_path, attached_agent):
        env = _safety_envelope_state(attached_agent.agent)
        env["filter"]["axes"][0]["in_band"] = False
        env["filter"]["axes"][0]["edge_margin"] = -0.12
        env["filter"]["axes"][0]["position"] = 0.99
        env["filter"]["axes_out_of_band"] = [env["filter"]["axes"][0]["axis_id"]]
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfWarningDisplay"] == "block"
        assert "OUTSIDE THE BAND" in out["sfWarning"]
        assert "bounds steps, not states" in out["sfWarning"]
        assert "sv-out-of-band" in out["sfTbody"]
        assert out["sfOut"] == "1/8"

    def test_on_edge_payload_warns(self, tmp_path, attached_agent):
        env = _safety_envelope_state(attached_agent.agent)
        axis_id = env["filter"]["axes"][0]["axis_id"]
        env["filter"]["axes"][0]["on_band_edge"] = True
        env["filter"]["axes"][0]["edge_margin"] = 0.0
        env["filter"]["axes_on_band_edge"] = [axis_id]
        env["filter"]["axes_out_of_band"] = []
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfWarningDisplay"] == "block"
        assert "ON THE BAND EDGE" in out["sfWarning"]
        assert out["sfEdge"] == "1/8"
        assert "sf-on-edge" in out["sfTbody"]

    def test_detached_with_counters_badge(self, tmp_path, attached_agent):
        env = _safety_envelope_state(attached_agent.agent)
        env["filter"]["attached"] = False
        env["filter"]["axes"] = []
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAttached"] == "NO"
        assert out["sfBadge"] == "DETACHED (COUNTERS LEFT)"
        assert out["sfSteps"] == str(env["filter"]["steps"])
