"""Tests for the FLEET CUT block of the FLEET VIEW panel (DEP-026).

Direction 4.1 measured that a fleet aggregate carried no logical time
(``content/systems/distributed-systems-architecture.md`` §3): a
``TensionSnapshot`` had no tick, ``FleetTensionView`` had no cut descriptor, and
member timestamps were read-time — 3.4e-5 s skew while the logical skew was 8
ticks — so a consumer joining the aggregate could not say which ticks it mixed.
Iteration-052 added ``TensionSnapshot.tick`` (the *agent* tick counter, never
the engine event ordinal) and ``FleetTensionView.cut()``:
``{unit, min_tick, max_tick, skew, mixed, complete, members, missing_tick, note}``
under ``summary()["cut"]``.

This dashboard is a consumer of that label:

* the fleet payload now carries ``framework["cut"]`` verbatim — the panel
  renders it, it does not re-derive it;
* a self-test measures the contract on throwaway fleets (12/10/4 → skew 8 /
  mixed True; 6/6/6 → skew 0 / mixed False; descriptor path agrees; a bare
  engine snapshot is an incomplete cut, never tick 0; stripping the ticks moves
  no aggregate number);
* the live fleet is ticked in lockstep, so its skew reads 0 — the panel says
  that this is the ticker being even, not simultaneity being free;
* the unit is printed, because a tick is not a second and not an event ordinal.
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

import dashboard.server as server
from dashboard.server import (
    CUT_TICK_FIELD_NAMES,
    Fleet,
    _fleet_cut_self_test,
    _fresh_agent,
    _tick_throwaway_agent,
    extract_fleet_state,
)
from isonome.equilibrium import FleetTensionView
from isonome.types import TensionSnapshot

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"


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
if (typeof sandbox.renderFleetCut !== "function") {
  throw new Error("renderFleetCut is not defined in index.html");
}
sandbox.renderFleetCut(payload);
process.stdout.write(
  JSON.stringify({
    cut: get("fleet-cut").innerHTML,
  })
);
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


def _render(tmp_path: Path, state: dict) -> str:
    harness = tmp_path / "harness.js"
    harness.write_text(_NODE_HARNESS, encoding="utf-8")
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps(state), encoding="utf-8")
    out = subprocess.run(
        ["node", str(harness), str(_DASHBOARD_HTML), str(payload)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 0, f"node render failed:\n{out.stderr}"
    return json.loads(out.stdout)["cut"]


@pytest.fixture(autouse=True)
def clean_self_test_cache():
    """Keep the module-level self-test cache from leaking between tests."""
    _fleet_cut_self_test(refresh=True)
    yield
    _fleet_cut_self_test(refresh=True)


def _fleet_state(plan: tuple[int, ...]) -> dict:
    """Fleet payload over real agents ticked per ``plan`` (deterministic)."""
    agents = [_fresh_agent(f"cut-test-{i}") for i in range(len(plan))]
    for i, (agent, n) in enumerate(zip(agents, plan)):
        _tick_throwaway_agent(agent, n, seed=i)
    state = extract_fleet_state(agents)
    state["fleet_tick"] = max(plan) if plan else 0
    return state


# ── Self-test: the measured contract ──────────────────────────────────


class TestFleetCutSelfTest:
    def test_passes_on_the_installed_framework(self):
        res = _fleet_cut_self_test(refresh=True)
        assert res["passed"] is True
        assert res["plan"] == [12, 10, 4]
        assert "tick" in res["snapshot_fields"]
        assert res["snapshot_has_tick"] is True
        assert res["member_tick_counts"] == [12, 10, 4]
        assert res["member_snapshot_ticks"] == [12, 10, 4]
        # the uneven fleet: skew 8 ticks, mixed, complete
        cut = res["cut"]
        assert cut["min_tick"] == 4
        assert cut["max_tick"] == 12
        assert cut["skew"] == 8
        assert cut["mixed"] is True
        assert cut["complete"] is True
        assert cut["unit"] == "agent_tick"
        assert res["skew_matches_tick_skew"] is True
        assert res["summary_cut_present"] is True
        # the even fleet is the same reading taken at one tick → skew 0
        assert res["even_cut"]["skew"] == 0
        assert res["even_cut"]["mixed"] is False
        assert res["even_is_simultaneous"] is True
        # the bounded descriptor projection keeps the tick
        assert res["descriptor_cut_agrees"] is True
        # a bare engine snapshot has no tick → incomplete cut, not tick 0
        assert res["bare_snapshot_tick"] is None
        assert res["bare_is_incomplete"] is True
        assert res["bare_cut"]["complete"] is False
        assert res["bare_cut"]["skew"] is None
        assert res["bare_cut"]["missing_tick"]
        # read-only: stripping the ticks moves no aggregate number
        assert res["arithmetic_unchanged_without_ticks"] is True
        assert (
            res["weighted_deviation_with_ticks"]
            == res["weighted_deviation_stripped"]
        )

    def test_field_list_is_honoured(self, monkeypatch):
        """The self-test reads the field list, not a hard-coded True."""
        monkeypatch.setattr(server, "CUT_TICK_FIELD_NAMES", ("no_such_tick_field",))
        res = _fleet_cut_self_test(refresh=True)
        assert res["snapshot_has_tick"] is False
        assert res["passed"] is False

    def test_constant_cut_fails_the_self_test(self, monkeypatch):
        """A cut() that always says 'simultaneous' must not pass."""
        even = {
            "unit": "agent_tick",
            "min_tick": 0,
            "max_tick": 0,
            "skew": 0,
            "mixed": False,
            "complete": True,
            "members": {},
            "missing_tick": [],
            "note": "constant",
        }
        monkeypatch.setattr(FleetTensionView, "cut", lambda self: dict(even))
        res = _fleet_cut_self_test(refresh=True)
        assert res["skew_matches_tick_skew"] is False
        assert res["bare_is_incomplete"] is False  # the bare snapshot is not reported missing
        assert res["passed"] is False

    def test_cache_is_reused(self):
        first = _fleet_cut_self_test(refresh=True)
        second = _fleet_cut_self_test()
        assert first is second

    def test_tick_field_list_names_the_tick(self):
        assert "tick" in CUT_TICK_FIELD_NAMES
        assert "tick" in TensionSnapshot.model_fields


# ── Live numbers ──────────────────────────────────────────────────────


class TestFleetCutState:
    def test_payload_carries_the_framework_cut(self):
        plan = (4, 4, 4)
        agents = [_fresh_agent(f"cut-test-{i}") for i in range(len(plan))]
        for i, (agent, n) in enumerate(zip(agents, plan)):
            _tick_throwaway_agent(agent, n, seed=i)
        state = extract_fleet_state(agents)
        fw = state["framework"]
        assert "cut" in fw
        cut = fw["cut"]
        assert cut["unit"] == "agent_tick"
        assert cut["min_tick"] == 4
        assert cut["max_tick"] == 4
        assert cut["skew"] == 0
        assert cut["mixed"] is False
        assert cut["complete"] is True
        # the payload's cut is the framework's, not a re-derivation
        assert cut == FleetTensionView.from_agents(agents).cut()
        # the live skew and the self-test's forced skew are different numbers
        assert cut["skew"] == 0
        assert fw["cut_self_test"]["cut"]["skew"] == 8

    def test_even_fleet_reports_one_tick(self):
        fw = _fleet_state((4, 4, 4))["framework"]
        assert fw["cut_member_ticks_agree"] is True
        assert fw["cut_self_test"]["passed"] is True
        assert fw["cut"]["mixed"] is False

    def test_uneven_fleet_reports_skew(self):
        state = _fleet_state((8, 3, 0))
        fw = state["framework"]
        cut = fw["cut"]
        assert cut["min_tick"] == 0
        assert cut["max_tick"] == 8
        assert cut["skew"] == 8
        assert cut["mixed"] is True
        assert cut["complete"] is True
        assert fw["cut_member_ticks_agree"] is True
        # the cut's member ticks are the per-agent ticks the rows carry
        rows = {r["agent_id"]: r["tick_count"] for r in state["agents"]}
        assert cut["members"] == rows

    def test_lockstep_fleet_shows_zero_skew(self):
        """The dashboard ticker steps members together: skew 0 is the ticker."""
        fleet = Fleet(size=3)
        for _ in range(3):
            fleet.tick()
        state = fleet.get_state()
        cut = state["framework"]["cut"]
        assert cut["skew"] == 0
        assert cut["mixed"] is False
        assert cut["complete"] is True
        assert state["fleet_tick"] == 3
        assert all(r["tick_count"] == 3 for r in state["agents"])

    def test_cut_is_json_serializable(self):
        state = _fleet_state((2, 1))
        json.dumps(state["framework"]["cut"])
        json.dumps(state["framework"]["cut_self_test"])

    def test_bare_snapshot_fleet_reports_incomplete(self):
        agent = _fresh_agent("bare")
        bare = agent.engine.snapshot(agent_id=str(agent.identity.id))
        cut = FleetTensionView(snapshots=(bare,), envelope=1.0).cut()
        assert cut["complete"] is False
        assert cut["skew"] is None
        assert cut["mixed"] is False
        assert cut["missing_tick"] == [str(agent.identity.id)]


# ── Markup ────────────────────────────────────────────────────────────


class TestFleetCutMarkup:
    def test_container_and_renderer_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert 'id="fleet-cut"' in html
        assert "function renderFleetCut(f)" in html
        assert "renderFleetCut(f);" in html
        assert ".fleet-cut-badge" in html
        assert "FLEET CUT" in html
        assert "DEP-026" in html

    def test_block_sits_between_slow_mode_and_the_warning(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        slow_note = html.index('id="fleet-slow-note"')
        cut = html.index('id="fleet-cut"')
        warn = html.index('id="fleet-warning"')
        assert slow_note < cut < warn

    def test_note_distinguishes_tick_from_event_ordinal(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "NOT the engine event ordinal" in html
        assert "lockstep" in html
        assert "must not be acted on as simultaneous" in html


# ── Headless render ───────────────────────────────────────────────────


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestFleetCutHeadlessRender:
    def test_even_fleet_renders_one_tick(self, tmp_path):
        html = _render(tmp_path, _fleet_state((4, 4, 4)))
        assert "FLEET CUT" in html
        assert "DEP-026" in html
        assert "ONE TICK" in html
        assert "MIXED TICKS" not in html
        assert "CUT COMPLETE" in html
        assert "CUT SELF-TEST PASS" in html
        assert "MEMBER TICKS AGREE" in html
        assert "TICKS DISAGREE" not in html
        assert "skew <b>0 ticks</b>" in html
        assert "unit <b>agent_tick</b>" in html
        assert "12/10/4" in html  # the self-test plan is printed

    def test_uneven_fleet_renders_mixed(self, tmp_path):
        state = _fleet_state((8, 3, 0))
        html = _render(tmp_path, state)
        assert "MIXED TICKS" in html
        assert "ONE TICK" not in html
        assert "skew <b>8 ticks</b>" in html
        assert "must not be acted on as simultaneous" in html
        assert "CUT SELF-TEST PASS" in html
        assert "MEMBER TICKS AGREE" in html

    def test_incomplete_cut_is_reported_not_zeroed(self, tmp_path):
        state = _fleet_state((4, 4))
        bare = _fresh_agent("bare")
        snap = bare.engine.snapshot(agent_id=str(bare.identity.id))
        state["framework"]["cut"] = FleetTensionView(
            snapshots=(snap,), envelope=1.0
        ).cut()
        state["framework"]["cut_member_ticks_agree"] = False
        html = _render(tmp_path, state)
        assert "CUT INCOMPLETE \u00d71" in html
        assert "CUT COMPLETE" not in html
        assert "TICKS DISAGREE" in html
        assert "missing tick <b>" in html
        assert "never counted as 0" in html

    def test_absent_cut_does_not_crash(self, tmp_path):
        state = _fleet_state((2, 2))
        del state["framework"]["cut"]
        html = _render(tmp_path, state)
        assert "ABSENT" in html
        assert "no cut block in this fleet payload" in html
