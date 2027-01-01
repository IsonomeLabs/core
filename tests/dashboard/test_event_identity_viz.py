"""Tests for the EVENT IDENTITY block of the TENSION EVENT LOG panel (DEP-025).

Research direction 4.1 measured the event log's identity surface
(``content/systems/distributed-systems-architecture.md`` §4):

* ``TensionEvent`` has 8 fields and **no event id and no agent id**;
* ``event.tick`` is the engine's *event* counter — incremented once per recorded
  event and only while a log is attached — not the agent tick.  A fresh agent's
  ordinal is 0; 10 agent ticks × 8 axes record 80.
* the ordinal is per engine: two agents' logs collide on 1…N;
* a bounded log evicts the oldest FIFO with no ``dropped_before`` offset.

This dashboard is the only producer of a log in the tree (``LiveAgent`` attaches
``TensionEventLog()``), and its recent-events feed labelled each row ``T<n>`` —
which reads as the agent tick.  The panel now reads ``E<n>`` and reports the
ratio, because the honest claim is the one the reader can check on their own
agent: at 10 ticks the feed shows ordinals up to 22.

The self-test measures the contract on throwaway agents (behaviour, not
signatures); ``_event_identity_state`` adds the live agent's numbers.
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
    EVENT_AGENT_ID_FIELD_NAMES,
    EVENT_AGENT_TICK_FIELD_NAMES,
    EVENT_ID_FIELD_NAMES,
    LiveAgent,
    _event_identity_self_test,
    _event_identity_state,
    _fresh_agent,
    extract_agent_state,
)
from isonome.equilibrium.event_log import TensionEvent, TensionEventLog
from isonome.types import Feedback, Pillar

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

#: The 8 fields direction 4.1 measured, plus the 3 DEP-025 identity fields.
MEASURED_FIELDS = [
    "agent_id",
    "agent_tick",
    "axis_id",
    "confidence",
    "delta",
    "event_id",
    "event_type",
    "position_after",
    "position_before",
    "source_pillar",
    "tick",
]
#: The fields direction 4.1 measured, before DEP-025.
LEGACY_FIELDS = [
    "axis_id",
    "confidence",
    "delta",
    "event_type",
    "position_after",
    "position_before",
    "source_pillar",
    "tick",
]


# ── Node harness ──────────────────────────────────────────────────────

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
if (typeof sandbox.renderEventLog !== "function") {
  throw new Error("renderEventLog is not defined in index.html");
}
sandbox.renderEventLog(payload);
process.stdout.write(
  JSON.stringify({
    identity: get("eventlog-identity").innerHTML,
    log: get("eventlog-container").innerHTML,
  })
);
"""


@pytest.fixture
def clean_self_test_cache():
    """Keep the module-level self-test cache from leaking between tests."""
    _event_identity_self_test(refresh=True)
    yield
    _event_identity_self_test(refresh=True)


def _logged_agent(ticks: int = 0, max_events: int = 100_000):
    """A real agent with a log attached, the way the dashboard does it."""
    agent = _fresh_agent("identity-test")
    agent.engine._event_log = TensionEventLog(max_events=max_events)
    return agent


# ── Self-test: the measured contract ──────────────────────────────────


class TestEventIdentitySelfTest:
    def test_passes_on_the_installed_framework(self, clean_self_test_cache):
        res = _event_identity_self_test(refresh=True)
        assert res["passed"] is True
        # a fresh agent has no log and a zero ordinal
        assert res["agent_log_off_by_default"] is True
        # 8 feedbacks, 0 agent ticks, ordinal 8 → the ordinal counts events
        assert res["ordinal_counts_events"] is True
        assert res["ordinal_after_feedbacks"] == 8
        assert res["agent_tick_after_feedbacks"] == 0
        # DEP-025: the event carries an id and its recorder — 11 fields
        assert res["event_fields"] == MEASURED_FIELDS
        assert res["has_event_id"] is True
        assert res["has_agent_id"] is True
        assert res["has_agent_tick"] is True
        assert res["event_ids_monotone"] is True
        assert res["agent_id_stamped"] is True
        assert res["agent_tick_is_separate"] is True
        # still per engine: two agents' ordinals collide, agent_id separates
        assert res["ordinal_collides_across_engines"] is True
        assert res["tick_is_global"] is False
        assert res["attribution_separates_agents"] is True
        # FIFO eviction reports what it dropped: 8 recorded, 5 kept, 3 gone
        assert res["fifo_keeps"] == 5
        assert res["fifo_total"] == 8
        assert res["fifo_dropped_before"] == 3
        assert res["fifo_first_event_id"] == 3
        assert res["fifo_reports_dropped_before"] is True

    def test_missing_event_id_fails_the_self_test(self, clean_self_test_cache, monkeypatch):
        """The self-test reads the fields, not a hard-coded True."""
        original = TensionEvent.to_dict

        def without_id(self):
            data = original(self)
            data.pop("event_id", None)
            return data

        monkeypatch.setattr(TensionEvent, "to_dict", without_id)
        try:
            res = _event_identity_self_test(refresh=True)
        finally:
            monkeypatch.undo()
            _event_identity_self_test(refresh=True)
        assert res["has_event_id"] is False
        assert res["passed"] is False

    def test_missing_agent_id_fails_the_self_test(self, clean_self_test_cache, monkeypatch):
        original = TensionEvent.to_dict

        def without_agent(self):
            data = original(self)
            data.pop("agent_id", None)
            return data

        monkeypatch.setattr(TensionEvent, "to_dict", without_agent)
        try:
            res = _event_identity_self_test(refresh=True)
        finally:
            monkeypatch.undo()
            _event_identity_self_test(refresh=True)
        assert res["has_agent_id"] is False
        assert res["passed"] is False
        assert "agent_id" in EVENT_AGENT_ID_FIELD_NAMES
        assert "event_id" in EVENT_ID_FIELD_NAMES

    def test_missing_agent_tick_fails_the_self_test(self, clean_self_test_cache, monkeypatch):
        original = TensionEvent.to_dict

        def without_agent_tick(self):
            data = original(self)
            data.pop("agent_tick", None)
            return data

        monkeypatch.setattr(TensionEvent, "to_dict", without_agent_tick)
        try:
            res = _event_identity_self_test(refresh=True)
        finally:
            monkeypatch.undo()
            _event_identity_self_test(refresh=True)
        assert res["has_agent_tick"] is False
        assert res["passed"] is False
        assert "agent_tick" in EVENT_AGENT_TICK_FIELD_NAMES

    def test_cache_is_reused(self, clean_self_test_cache):
        first = _event_identity_self_test(refresh=True)
        second = _event_identity_self_test()
        assert first is second


# ── Live numbers ──────────────────────────────────────────────────────


class TestEventIdentityState:
    def test_live_agent_ordinal_exceeds_agent_tick(self, clean_self_test_cache):
        live = LiveAgent("identity-live")
        for _ in range(10):
            live.tick()
        state = extract_agent_state(live.agent)
        ident = state["event_log"]["identity"]

        agent_tick = live.agent.tick_count
        assert ident["agent_tick"] == agent_tick
        assert ident["max_ordinal"] == live.agent.engine._tick
        assert ident["max_ordinal"] > agent_tick  # the whole point
        assert ident["ordinal_equals_agent_tick"] is False
        assert ident["events_per_tick"] == round(ident["max_ordinal"] / agent_tick, 2)
        assert ident["tick_is_event_ordinal"] is True
        # DEP-025: the event now carries an id and its recorder
        assert ident["has_event_id"] is True
        assert ident["has_agent_id"] is True
        assert ident["has_agent_tick"] is True
        assert ident["field_count"] == 11
        assert ident["fields"] == MEASURED_FIELDS
        assert ident["first_event_id"] == 0
        assert ident["last_event_id"] == ident["total_events"] - 1
        assert ident["last_event_has_agent"] is True
        assert ident["last_event_agent_tick"] == agent_tick
        assert ident["dropped_before_reported_by_log"] is True
        assert ident["agent_log_off_by_default"] is True
        assert ident["passed"] is True
        assert agent_tick == 0 or ident["dropped_before"] == 0

    def test_unticked_agent_has_no_ratio(self, clean_self_test_cache):
        live = LiveAgent("identity-unticked")
        ident = extract_agent_state(live.agent)["event_log"]["identity"]
        assert ident["agent_tick"] == 0
        assert ident["events_per_tick"] is None
        assert ident["ordinal_equals_agent_tick"] is False

    def test_fifo_offset_is_reported(self, clean_self_test_cache):
        """DEP-025: the log reports dropped_before, and the front id equals it."""
        agent = _logged_agent(max_events=5)
        axes = sorted(agent.engine._axes.keys())
        for i in range(8):
            agent.engine.apply_feedback(
                Feedback(
                    source=Pillar.COGNITION,
                    tension_axis_id=axes[i % len(axes)],
                    signal=0.1,
                    reason="fifo probe",
                )
            )
        ident = _event_identity_state(agent, agent.engine.event_log)
        assert ident["kept"] == 5
        assert ident["total_events"] == 8
        assert ident["max_events"] == 5
        assert ident["dropped_before"] == 3
        assert ident["dropped_before_reported_by_log"] is True
        assert ident["first_event_id"] == 3
        assert ident["max_ordinal"] == 8

    def test_ordinal_matches_agent_tick_when_one_event_per_tick(
        self, clean_self_test_cache
    ):
        """The equality flag is a measurement, not a constant."""
        agent = _logged_agent()
        axis_id = sorted(agent.engine._axes.keys())[0]
        agent.engine.apply_feedback(
            Feedback(
                source=Pillar.COGNITION,
                tension_axis_id=axis_id,
                signal=0.1,
                reason="one feedback",
            )
        )
        agent.tick()  # one feedback + one tick → one event at ordinal 1
        assert agent.tick_count == 1
        ident = _event_identity_state(agent, agent.engine.event_log)
        assert ident["max_ordinal"] == 1
        assert ident["agent_tick"] == 1
        assert ident["ordinal_equals_agent_tick"] is True
        assert ident["events_per_tick"] == 1.0

    def test_json_serializable(self, clean_self_test_cache):
        live = LiveAgent()
        for _ in range(3):
            live.tick()
        ident = extract_agent_state(live.agent)["event_log"]["identity"]
        assert json.loads(json.dumps(ident)) == ident

    def test_no_log_is_no_identity_block(self):
        """An agent without a log has no event_log payload at all."""
        state = extract_agent_state(_fresh_agent("no-log"))
        assert state["event_log"] is None


# ── Markup ────────────────────────────────────────────────────────────


class TestEventIdentityMarkup:
    def test_container_and_renderer_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert 'id="eventlog-identity"' in html
        assert "function renderEventIdentity(state)" in html
        assert "renderEventIdentity(state);" in html
        assert ".evid-badge" in html
        assert "EVENT IDENTITY" in html
        assert "DEP-025" in html

    def test_feed_no_longer_labels_ordinals_as_ticks(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "eventlog-feed-time\">T' + tick" not in html
        assert "eventlog-feed-time\" title=\"E'" in html
        assert "eventlog-burst-badge\">T' + startTick" not in html
        assert "eventlog-burst-badge\" title=" in html


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestEventIdentityHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict) -> dict:
        harness = tmp_path / "render_eventlog.js"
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

    def test_live_payload_renders_identity(self, tmp_path, clean_self_test_cache):
        live = LiveAgent()
        for _ in range(6):
            live.tick()
        state = extract_agent_state(live.agent)
        out = self._render(tmp_path, state)
        ident = out["identity"]

        assert "EVENT IDENTITY" in ident
        assert "DEP-025" in ident
        assert "ORDINAL \u2260 TICK" in ident
        assert "HAS EVENT ID" in ident
        assert "NO EVENT ID" not in ident
        assert "HAS AGENT ID" in ident
        assert "NO AGENT ID" not in ident
        assert "HAS AGENT TICK" in ident
        assert "NO AGENT TICK" not in ident
        assert "EVENT ID PER-LOG" in ident
        assert "ORDINAL PER-ENGINE" in ident
        assert "IDENTITY SELF-TEST PASS" in ident
        assert "IDENTITY SELF-TEST FAIL" not in ident
        assert "event ordinal <b>" in ident
        assert "agent tick <b>" in ident
        assert "ordinals per tick <b>\u00d7" in ident
        assert "event fields <b>11</b>" in ident
        assert "last event id <b>" in ident
        assert "dropped before <b>0</b>" in ident
        assert "FIFO DROPPED" not in ident
        assert "join on descriptor.tick is off by" in ident
        # the note now states the contract that holds, not the gap
        assert "Events now carry their own event_id" in ident
        assert "attributed by agent_id, not by ordinal" in ident
        assert "no agent id" not in ident
        assert "Events carry no id" not in ident
        # the feed rows read E<n>, with the tooltip saying what it is
        assert "eventlog-feed-time" in out["log"]
        assert "the engine's event ordinal, not the agent tick" in out["log"]
        assert 'eventlog-feed-time">T' not in out["log"]

    def test_dropped_before_renders_a_badge(self, tmp_path, clean_self_test_cache):
        live = LiveAgent()
        for _ in range(2):
            live.tick()
        state = extract_agent_state(live.agent)
        ident_block = state["event_log"]["identity"]
        ident_block["dropped_before"] = 3
        ident_block["kept"] = 5
        ident_block["total_events"] = 8
        out = self._render(tmp_path, state)
        assert "FIFO DROPPED \u00d73" in out["identity"]
        assert "dropped before <b>3</b>" in out["identity"]
        assert "FIFO dropped" not in out["identity"]

    def test_missing_identity_block_renders_nothing(self, tmp_path, clean_self_test_cache):
        live = LiveAgent()
        live.tick()
        state = extract_agent_state(live.agent)
        del state["event_log"]["identity"]
        out = self._render(tmp_path, state)
        assert out["identity"] == ""
        # the rest of the panel still renders
        assert "Total Events" in out["log"]

    def test_failed_self_test_renders_fail_badge(self, tmp_path, clean_self_test_cache):
        live = LiveAgent()
        live.tick()
        state = extract_agent_state(live.agent)
        state["event_log"]["identity"]["passed"] = False
        out = self._render(tmp_path, state)
        assert "IDENTITY SELF-TEST FAIL" in out["identity"]
        assert "evid-badge bad" in out["identity"]
