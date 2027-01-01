"""Tests for the SAFETY ENVELOPE dashboard panel (direction 6 / DEP-018).

The panel reports the one safety property the open-loop equilibrium map actually
has: boundedness, and it comes from the clamp in ``TensionAxis.adjust``
(``p <- clip(p + (1-d)*s*c)``) rather than from any restoring term. Because the
event log has no CLIPPED member, the dashboard counts bindings at the single
feedback-step choke point (``EquilibriumEngine._step_axis``, iter-043) via
``SafetyEnvelopeProbe`` and samples wall occupancy once per tick. The counts are
labelled dashboard-side observations, not framework telemetry.

It also carries the DEP-018 regression check: the stored ``axis.damping`` must
equal the configured base the probe snapshotted before the first tick — the
pre-iter-043 latch leaked the controller's effective damping into the static
field, so its decay branch could never return to base.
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
    CLAMP_WALL_EPS,
    LiveAgent,
    SafetyEnvelopeProbe,
    _safety_envelope_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium.event_log import TensionEventType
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
sandbox.renderSafetyEnvelope(payload);
process.stdout.write(
  JSON.stringify({
    badge: get("safety-badge").textContent,
    badgeClass: get("safety-badge").className,
    ticks: get("safety-ticks").textContent,
    steps: get("safety-steps").textContent,
    bindings: get("safety-bindings").textContent,
    clipRate: get("safety-clip-rate").textContent,
    wallOcc: get("safety-wall-occ").textContent,
    onWall: get("safety-on-wall").textContent,
    latch: get("safety-latch").textContent,
    latchClass: get("safety-latch").className,
    boost: get("safety-boost").textContent,
    clippedEvent: get("safety-clipped-event").textContent,
    clippedClass: get("safety-clipped-event").className,
    warning: get("safety-warning").textContent,
    warningDisplay: get("safety-warning").style.display,
    thead: get("safety-thead").innerHTML,
    tbody: get("safety-tbody").innerHTML,
    note: get("safety-note").textContent,
  })
);
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def live_agent():
    live = LiveAgent(name="safety-probe-agent")
    for _ in range(25):
        live.tick()
    return live


@pytest.fixture(scope="module")
def block(live_agent):
    return extract_agent_state(live_agent.agent)["safety_envelope"]


# ── Server-side block ────────────────────────────────────────────


class TestClampObservation:
    def test_shape(self, block, live_agent):
        assert block is not None
        assert block["observed"] is True
        assert block["ticks"] == 25
        assert block["steps"] > 0
        assert len(block["axes"]) == len(live_agent.agent.engine._axes) == 8
        row = block["axes"][0]
        for key in (
            "axis_id",
            "pillar",
            "position",
            "on_wall",
            "steps",
            "bindings",
            "clip_rate",
            "wall_occupancy",
            "base_damping",
            "stored_damping",
            "effective_damping",
            "damping_boost",
            "latch_delta",
        ):
            assert key in row

    def test_counts_are_consistent(self, block):
        assert block["steps"] == sum(r["steps"] for r in block["axes"])
        assert block["bindings"] == sum(r["bindings"] for r in block["axes"])
        assert block["bindings"] <= block["steps"]
        if block["steps"]:
            assert block["clip_rate"] == pytest.approx(
                block["bindings"] / block["steps"], abs=1e-3
            )
        for row in block["axes"]:
            if row["steps"]:
                assert row["clip_rate"] <= 1.0
            if row["wall_occupancy"] is not None:
                assert 0.0 <= row["wall_occupancy"] <= 1.0

    def test_wall_occupancy_is_bounded_and_matches_rows(self, block):
        occ = [r["wall_occupancy"] for r in block["axes"] if r["wall_occupancy"] is not None]
        assert occ
        assert block["wall_occupancy"] == pytest.approx(sum(occ) / len(occ), abs=1e-3)

    def test_on_wall_axes_reported(self, block):
        flagged = [r["axis_id"] for r in block["axes"] if r["on_wall"]]
        assert flagged == block["axes_on_wall"]
        for row in block["axes"]:
            assert row["on_wall"] == (abs(row["position"]) >= 1.0 - CLAMP_WALL_EPS)


class TestClampBinding:
    def test_binding_counted_when_candidate_exceeds_clip(self):
        live = LiveAgent(name="bind-probe")
        engine = live.agent.engine
        probe = live.agent._dashboard_safety_probe
        axis_id = "explore_exploit"
        axis = engine._axes[axis_id]
        steps_before = probe.steps.get(axis_id, 0)
        binds_before = probe.bindings.get(axis_id, 0)
        # 50.0 * (1 - eff) is far past the +1 pole whatever eff is in [0.1, 0.95]
        engine._axes[axis_id] = engine._step_axis(axis, 50.0)
        assert probe.steps[axis_id] == steps_before + 1
        assert probe.bindings[axis_id] == binds_before + 1
        assert engine._axes[axis_id].position == pytest.approx(axis.clip[1])
        block = _safety_envelope_state(live.agent)
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert row["on_wall"] is True
        assert row["bindings"] >= 1

    def test_tiny_step_does_not_bind(self):
        live = LiveAgent(name="no-bind-probe")
        engine = live.agent.engine
        probe = live.agent._dashboard_safety_probe
        axis_id = "explore_exploit"
        axis = engine._axes[axis_id]
        binds_before = probe.bindings.get(axis_id, 0)
        engine._step_axis(axis, 0.01)
        assert probe.bindings.get(axis_id, 0) == binds_before

    def test_wall_occupancy_is_sampled_per_tick(self):
        live = LiveAgent(name="wall-sample")
        engine = live.agent.engine
        probe = live.agent._dashboard_safety_probe
        axis_id = "explore_exploit"
        engine._axes[axis_id] = engine._step_axis(engine._axes[axis_id], 50.0)
        for _ in range(5):
            probe.sample_tick()
        assert probe.ticks == 5
        assert probe.wall_ticks[axis_id] == 5
        block = _safety_envelope_state(live.agent)
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert row["wall_occupancy"] == 1.0

    def test_clipped_event_type_is_present(self, block):
        """iter-044 (DEP-019) added CLIPPED; the panel's runtime check flips."""
        names = {member.name for member in TensionEventType}
        assert "CLIPPED" in names
        assert block["clipped_event_type"] is True


class TestDampingLatchGuard:
    def test_static_damping_clean_after_ticks(self, block):
        assert block["static_damping_clean"] is True
        assert block["latched_axes"] == []
        for row in block["axes"]:
            assert row["stored_damping"] == row["base_damping"]
            assert row["latch_delta"] == 0.0

    def test_base_damping_is_the_configured_value(self, block, live_agent):
        probe = live_agent.agent._dashboard_safety_probe
        for axis_id, axis in live_agent.agent.engine._axes.items():
            assert probe.base_damping[axis_id] == pytest.approx(axis.damping)

    def test_polluted_stored_damping_is_reported(self):
        live = LiveAgent(name="latch-probe")
        engine = live.agent.engine
        axis_id = "explore_exploit"
        polluted = engine._axes[axis_id].model_copy(update={"damping": 0.9})
        engine._axes[axis_id] = polluted
        block = _safety_envelope_state(live.agent)
        assert block["static_damping_clean"] is False
        assert block["latched_axes"] == [axis_id]
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert row["stored_damping"] == pytest.approx(0.9)
        assert row["base_damping"] == pytest.approx(0.4)
        assert row["latch_delta"] == pytest.approx(0.5)

    def test_max_boost_is_the_largest_delta(self, block):
        boosts = [r["damping_boost"] for r in block["axes"]]
        assert block["max_boost"] == pytest.approx(max(boosts), abs=1e-3)
        assert block["max_boost"] >= 0.0


class TestProbeWiring:
    def test_bare_agent_has_no_counts(self):
        agent = IsonomeAgent(
            name="bare",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        block = _safety_envelope_state(agent)
        assert block["observed"] is False
        assert block["steps"] == 0
        assert block["bindings"] == 0
        assert block["clip_rate"] is None
        # the live checks still work without a probe
        assert block["static_damping_clean"] is True
        assert len(block["axes"]) == 8

    def test_live_agent_installs_probe(self, live_agent):
        assert isinstance(live_agent.agent._dashboard_safety_probe, SafetyEnvelopeProbe)
        assert live_agent.agent._dashboard_safety_probe.ticks == live_agent.tick_count

    def test_extract_does_not_mutate(self, live_agent):
        engine = live_agent.agent.engine
        before = (
            live_agent.agent._tick_count,
            [(ax.id, round(ax.position, 12), ax.damping) for ax in engine._axes.values()],
        )
        extract_agent_state(live_agent.agent)
        after = (
            live_agent.agent._tick_count,
            [(ax.id, round(ax.position, 12), ax.damping) for ax in engine._axes.values()],
        )
        assert before == after

    def test_strong_feedback_drives_an_axis_to_the_wall(self):
        live = LiveAgent(name="drive-probe")
        engine = live.agent.engine
        axis_id = "explore_exploit"
        pillar = engine._axes[axis_id].pillar
        for _ in range(30):
            engine.apply_feedback(
                Feedback(
                    source=pillar,
                    tension_axis_id=axis_id,
                    signal=1.0,
                    confidence=1.0,
                    reason="drive to pole",
                )
            )
        block = _safety_envelope_state(live.agent)
        row = next(r for r in block["axes"] if r["axis_id"] == axis_id)
        assert row["bindings"] > 0
        assert row["clip_rate"] is not None and row["clip_rate"] > 0
        assert row["on_wall"] is True
        assert axis_id in block["axes_on_wall"]


# ── HTML: markup + headless render ────────────────────────────────


class TestSafetyPanelMarkup:
    def test_panel_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        for element_id in (
            'id="safety-panel"',
            'id="safety-badge"',
            'id="safety-ticks"',
            'id="safety-steps"',
            'id="safety-bindings"',
            'id="safety-clip-rate"',
            'id="safety-wall-occ"',
            'id="safety-on-wall"',
            'id="safety-latch"',
            'id="safety-boost"',
            'id="safety-clipped-event"',
            'id="safety-warning"',
            'id="safety-thead"',
            'id="safety-tbody"',
            'id="safety-note"',
        ):
            assert element_id in html
        assert "SAFETY ENVELOPE" in html

    def test_renderer_defined_and_called(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "function renderSafetyEnvelope(state)" in html
        assert "renderSafetyEnvelope(state);" in html


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestSafetyHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict) -> dict:
        harness = tmp_path / "render_safety.js"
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

    def test_clean_payload_renders(self, tmp_path, block):
        out = self._render(tmp_path, {"safety_envelope": block})
        assert out["badge"] == "BOUNDED BY THE CLAMP"
        assert "desc-over" not in out["badgeClass"]
        assert out["ticks"] == "25"
        assert out["steps"] == str(block["steps"])
        assert out["bindings"] == str(block["bindings"])
        assert out["clippedEvent"] == "PRESENT"
        assert "CLEAN" in out["latch"]
        assert "OK" in out["tbody"]
        assert "Clip rate" in out["thead"]
        assert "Wall occupancy" in out["thead"]
        assert block["axes"][0]["axis_id"] in out["tbody"]
        assert "TensionEventType.CLIPPED" in out["note"]
        assert out["warningDisplay"] == "none"

    def test_latched_payload_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["static_damping_clean"] = False
        bad["latched_axes"] = ["explore_exploit"]
        bad["axes"][0]["stored_damping"] = 0.9
        bad["axes"][0]["latch_delta"] = 0.5
        out = self._render(tmp_path, {"safety_envelope": bad})
        assert out["badge"] == "DEP-018 LATCHED"
        assert "desc-over" in out["badgeClass"]
        assert out["warningDisplay"] == "block"
        assert "STATIC DAMPING POLLUTED" in out["warning"]
        assert "explore_exploit" in out["warning"]
        assert "LATCHED" in out["latch"]
        assert "LATCHED" in out["tbody"]

    def test_wall_payload_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["axes_on_wall"] = ["explore_exploit"]
        bad["axes"][0]["on_wall"] = True
        bad["axes"][0]["position"] = 1.0
        out = self._render(tmp_path, {"safety_envelope": bad})
        assert out["onWall"] == "1/8"
        assert out["warningDisplay"] == "block"
        assert "ON THE WALL" in out["warning"]
        assert "explore_exploit" in out["warning"]
        assert "sv-on-wall" in out["tbody"]

    def test_unprobed_payload_warns(self, tmp_path, block):
        bad = json.loads(json.dumps(block))
        bad["observed"] = False
        bad["steps"] = 0
        bad["bindings"] = 0
        bad["clip_rate"] = None
        bad["wall_occupancy"] = None
        out = self._render(tmp_path, {"safety_envelope": bad})
        assert out["warningDisplay"] == "block"
        assert "NO PROBE ATTACHED" in out["warning"]
        assert out["clipRate"] == "--"
        assert out["wallOcc"] == "--"

    def test_missing_block_is_handled(self, tmp_path):
        out = self._render(tmp_path, {})
        assert out["badge"] == "NO ENGINE"
        assert out["tbody"] == ""
        assert "boundedness is not observable" in out["note"]
