"""Tests for the ARBITRATION · SHARED-AXIS COLLISION dashboard panel (direction 11).

The panel shows what ``EquilibriumEngine.apply_feedback_batch()`` composes when
two pillars push the same tension axis in one batch.  Direction 11 measured the
answer from outside (``examples/arbitration_probe.py`` cells A-F); the dashboard
carries the same measurement live, on the agent's own engine:

  DEP-048  the rule is last-writer-wins by batch position; earlier offers are
           silently overwritten and priority is not confidence.
  DEP-049  the event log records the drop as a move (2 FEEDBACK_APPLIED events
           for 1 step, position_before reconstructed by subtraction, no
           SUPERSEDED member in TensionEventType).
  DEP-050  a dropped offer still spends cooldown and the counters disagree.
  DEP-051  detect_cross_pillar_conflicts() reports the dropped push as part of
           a conflict, pools the whole log and measures magnitude.

The live numbers are a dashboard-side observation (``ArbitrationProbe`` wraps
``apply_feedback_batch``), not framework telemetry: the framework has no
expression for "offered but not applied".  These tests pin the panel against
the probe's own cells where the two overlap.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (  # noqa: E402
    ARBITRATION_RULE,
    ArbitrationProbe,
    LiveAgent,
    _arbitration_sites,
    _arbitration_state,
    extract_agent_state,
)
from isonome.equilibrium import EquilibriumEngine  # noqa: E402
from isonome.equilibrium.cooldown import FeedbackCooldownManager  # noqa: E402
from isonome.equilibrium.event_log import TensionEventType  # noqa: E402
from isonome.types import Feedback, Pillar  # noqa: E402

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "arbitration_probe.py"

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
if (typeof sandbox.renderArbitration !== "function") {
  throw new Error("renderArbitration is not defined in index.html");
}
sandbox.renderArbitration(payload);
process.stdout.write(JSON.stringify({
  badge: get("arb-badge").textContent,
  badgeClass: get("arb-badge").className,
  rule: get("arb-rule").textContent,
  order: get("arb-order").textContent,
  sites: get("arb-sites").textContent,
  cross: get("arb-cross").textContent,
  multi: get("arb-multi").textContent,
  types: get("arb-types").textContent,
  superseded: get("arb-superseded").textContent,
  batches: get("arb-batches").textContent,
  offered: get("arb-offered").textContent,
  steps: get("arb-steps").textContent,
  dropped: get("arb-dropped").textContent,
  collisions: get("arb-collisions").textContent,
  phantom: get("arb-phantom").textContent,
  cdhits: get("arb-cdhits").textContent,
  inversions: get("arb-inversions").textContent,
  warning: get("arb-warning").textContent,
  warningDisplay: get("arb-warning").style.display,
  flags: get("arb-flags").innerHTML,
  last: get("arb-last").innerHTML,
  thead: get("arb-thead").innerHTML,
  tbody: get("arb-tbody").innerHTML,
  note: get("arb-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


def _render(payload: dict) -> dict:
    if not _node_available():
        pytest.skip("node is not available")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        harness.write_text(_NODE_HARNESS)
        data = Path(tmp) / "payload.json"
        data.write_text(json.dumps(payload))
        proc = subprocess.run(
            ["node", str(harness), str(_DASHBOARD_HTML), str(data)],
            capture_output=True, text=True, timeout=60,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location("arbitration_probe_for_viz", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sites() -> dict:
    return _arbitration_sites()


@pytest.fixture(scope="module")
def live_payload() -> dict:
    live = LiveAgent(name="arb-viz-live")
    for _ in range(5):
        live.tick()
    return live.get_state()


def _engine_with_probe(*, event_log: bool = True, cooldown: bool = False):
    """A bare engine + the dashboard probe (same shape the live panel uses)."""
    kw = {}
    if cooldown:
        kw["feedback_cooldown"] = FeedbackCooldownManager()
    engine = EquilibriumEngine(enable_event_log=event_log, **kw)
    probe = ArbitrationProbe(engine)
    return engine, probe


def _cell_d_batch() -> list[Feedback]:
    """The cell-D collision: cognition -0.10 (0.7) then mneme +0.30 (0.7)."""
    return [
        Feedback(source=Pillar.COGNITION, tension_axis_id="consolidate_prune",
                 signal=-0.10, confidence=0.7, reason="cell D"),
        Feedback(source=Pillar.MNEME, tension_axis_id="consolidate_prune",
                 signal=0.30, confidence=0.70, reason="cell D"),
    ]


# ── Static: the reachable collision set ───────────────────────────


class TestSiteScan:
    def test_ten_literal_feedback_sites(self, sites):
        assert sites["site_count"] == 10

    def test_one_cross_pillar_site(self, sites):
        cross = sites["cross_pillar_sites"]
        assert len(cross) == 1
        assert cross[0]["file"] == "isonome/cognition/pillar.py"
        assert cross[0]["line"] == 929
        assert cross[0]["axis"] == "consolidate_prune"
        assert cross[0]["axis_owner"] == "mneme"
        assert cross[0]["emitting_package"] == "cognition"

    def test_three_axes_have_more_than_one_writer(self, sites):
        assert set(sites["axes_multi_site"]) == {
            "consolidate_prune", "shallow_deep", "explore_exploit",
        }
        assert sites["axes_multi_writer"] == {
            "consolidate_prune": ["cognition", "mneme"],
        }

    def test_writers_name_their_sites(self, sites):
        w = sites["writers"]["consolidate_prune"]
        # Pin file and order; the line is the emitter's current source line.
        assert [x.split("@")[0] for x in w] == ["cognition", "mneme"]
        assert [x.split("@")[1].split(":")[0] for x in w] == ["pillar.py", "pillar.py"]
        assert all(int(x.rsplit(":", 1)[1]) > 0 for x in w)

    def test_scan_mirrors_the_probe(self, sites, probe_module):
        probe_sites = probe_module._feedback_sites()
        mine = {(s["file"], s["line"], s["axis"], s["emitting_package"]) for s in sites["sites"]}
        theirs = {(s["file"], s["line"], s["axis"], s["emitting_package"]) for s in probe_sites}
        assert mine == theirs
        assert len(mine) == len(probe_sites)


# ── Engine facts the panel states ─────────────────────────────────


class TestEngineRule:
    def test_rule_is_last_writer_and_matches_the_probe(self, probe_module):
        assert ARBITRATION_RULE == "last_writer_wins"
        menu = probe_module.menu_cell()
        assert menu["engine_matches"] == ["last_writer"]
        cell_a = probe_module.rule_cell()
        for case in ("same_sign", "opposite_sign", "high_conf_then_low_conf"):
            assert cell_a[case]["matches_last_writer"] is True
            assert cell_a[case]["matches_sum"] is False

    def test_probe_counts_one_step_and_one_drop_on_cell_d_batch(self):
        engine, probe = _engine_with_probe()
        engine.apply_feedback_batch(_cell_d_batch())
        assert probe.batches == 1
        assert probe.offered == 2
        assert probe.steps == 1
        assert probe.dropped == 1
        assert probe.collision_batches == 1
        assert probe.collision_axes == {"consolidate_prune": 1}
        assert probe.dropped_by_axis == {"consolidate_prune": 1}
        assert probe.winner_by_axis == {"consolidate_prune": "mneme"}
        assert prob_end_position(engine) == pytest.approx(0.0155, abs=1e-9)

    def test_probe_sees_one_phantom_event_for_one_step(self):
        engine, probe = _engine_with_probe()
        engine.apply_feedback_batch(_cell_d_batch())
        applied = [
            e for e in engine.event_log.events()
            if e.event_type == TensionEventType.FEEDBACK_APPLIED
        ]
        assert len(applied) == 2          # two events ...
        assert probe.steps == 1           # ... one step
        assert probe.phantom_events == 1

    def test_ghost_cooldown_hit_needs_a_cooldown_manager(self):
        engine, probe = _engine_with_probe(cooldown=True)
        engine.apply_feedback_batch(_cell_d_batch())
        assert probe.cooldown_hits_dropped == 1
        state = engine.feedback_cooldown.cooldown_state_for(
            "consolidate_prune", Pillar.COGNITION
        )
        assert state["hit_count"] == 1

    def test_no_cooldown_manager_reads_zero_not_a_flag(self):
        engine, probe = _engine_with_probe(cooldown=False)
        engine.apply_feedback_batch(_cell_d_batch())
        assert probe.cooldown_hits_dropped == 0

    def test_batch_order_is_fixed_and_not_caller_order(self, probe_module):
        order = probe_module.reachable_cell()["batch_order"]
        assert order["order_fixed_regardless_of_kwargs"] is True
        assert order["reversed_would_change_result"] is True
        assert order["batch_sources_default"] == ["cognition", "mneme"]
        assert order["batch_sources_mneme_first_kwarg"] == ["cognition", "mneme"]
        cell_c = probe_module.order_cell()
        assert cell_c["distinct_count"] == 3          # 6 permutations, 3 outcomes
        assert cell_c["confidence_decides_priority"] is False
        live = LiveAgent(name="arb-order")
        assert [p.value for p in live.agent._pillar_map.keys()] == [
            "cognition", "praxis", "mneme",
        ]

    def test_confidence_priority_is_batch_position(self):
        engine, probe = _engine_with_probe()
        engine.apply_feedback_batch([
            Feedback(source=Pillar.COGNITION, tension_axis_id="consolidate_prune",
                     signal=-0.20, confidence=0.95, reason="high confidence first"),
            Feedback(source=Pillar.MNEME, tension_axis_id="consolidate_prune",
                     signal=0.20, confidence=0.05, reason="low confidence last"),
        ])
        assert probe.confidence_inversions == 1
        assert probe.winner_by_axis["consolidate_prune"] == "mneme"

    def test_probe_is_read_only(self):
        plain = EquilibriumEngine()
        probed, _ = _engine_with_probe()
        for e in (plain, probed):
            e.apply_feedback_batch(_cell_d_batch())
        assert probed._axes["consolidate_prune"].position == pytest.approx(
            plain._axes["consolidate_prune"].position, abs=1e-12
        )
        assert probed.total_feedback_received == plain.total_feedback_received

    def test_no_superseded_event_type(self, probe_module):
        names = {t.value for t in TensionEventType}
        assert len(names) == 8
        assert not any("supersed" in n or "drop" in n for n in names)
        assert probe_module.log_cell()["has_superseded_event_type"] is False

    def test_dropped_offer_is_reported_as_a_conflict(self):
        engine, probe = _engine_with_probe()
        engine.apply_feedback_batch(_cell_d_batch())
        conflicts = engine.event_log.detect_cross_pillar_conflicts()
        assert len(conflicts) == 1
        c = conflicts[0]
        assert c["axis_id"] == "consolidate_prune"
        assert round(c["conflict_intensity"], 4) == 0.14
        assert probe.dropped_by_axis["consolidate_prune"] == 1


def prob_end_position(engine) -> float:
    return engine._axes["consolidate_prune"].position


# ── Live state block ──────────────────────────────────────────────


class TestStateBlock:
    def test_live_agent_carries_the_block_after_a_collision(self, live_payload):
        a = live_payload["arbitration"]
        assert a is not None and a["available"] is True
        assert a["observed"] is True
        oc = a["observed_counts"]
        assert oc["batches"] >= 1
        assert oc["offered"] == 2
        assert oc["steps"] == 1
        assert oc["dropped"] == 1
        assert oc["collision_batches"] == 1
        assert oc["phantom_events"] == 1
        assert oc["dropped_by_axis"] == {"consolidate_prune": 1}
        assert oc["winner_by_axis"] == {"consolidate_prune": "mneme"}
        assert a["flags"] == {"dep048": True, "dep049": True, "dep050": False,
                              "dep051": True}

    def test_last_batch_reports_the_superseded_offer(self, live_payload):
        lb = live_payload["arbitration"]["observed_counts"]["last_batch"]
        assert lb["offered"] == 2 and lb["steps"] == 1 and lb["dropped"] == 1
        assert lb["entries"][0]["pillar"] == "cognition"
        assert lb["entries"][0]["applied"] is False
        assert lb["entries"][1]["pillar"] == "mneme"
        assert lb["entries"][1]["applied"] is True
        # The live engine runs with adaptive damping on, so the step size is
        # not the probe's 0.1155; the direction is the last writer's (+0.30).
        change = lb["actual_change"]["consolidate_prune"]
        assert 0.0 < change <= 0.21 + 1e-6

    def test_conflict_report_is_the_cell_d_pair_pooled_over_the_log(self, live_payload):
        """The detector pools the whole log: later pushes move the intensity.

        The bare-engine case (TestEngineRule::test_dropped_offer_is_reported_as_a_conflict)
        pins the cell-D number 0.14.  After five live ticks the same axis still
        carries the cognition/mneme conflict, and the intensity has drifted
        from 0.14 because single-pillar pushes later in the log are pooled in
        with it — DEP-051's "measures magnitude over the whole log".
        """
        reports = live_payload["arbitration"]["conflict_reports"]
        cp = [r for r in reports if r["axis"] == "consolidate_prune"]
        assert len(cp) == 1
        assert sorted(cp[0]["pillars"]) == ["cognition", "mneme"]
        assert cp[0]["conflict_intensity"] > 0.0
        # the collision's two sides are still opposite: cognition negative,
        # mneme positive (later random pushes only move the pooled magnitude)
        d = cp[0]["opposing_deltas"]
        assert d["cognition"] < 0 < d["mneme"]
        # the live flag reads the dropped axis, not the intensity number
        assert live_payload["arbitration"]["flags"]["dep051"] is True

    def test_static_fields(self, live_payload):
        a = live_payload["arbitration"]
        assert a["rule"] == "last_writer_wins"
        assert a["batch_order"] == ["cognition", "praxis", "mneme"]
        assert a["site_count"] == 10
        assert a["cross_pillar_count"] == 1
        assert set(a["axes_multi_site"]) == {
            "consolidate_prune", "shallow_deep", "explore_exploit",
        }
        assert a["has_superseded_event_type"] is False
        assert a["cooldown_manager"] is False

    def test_rows_carry_the_writers_and_the_drop(self, live_payload):
        rows = {r["axis"]: r for r in live_payload["arbitration"]["rows"]}
        assert len(rows) == 8
        cp = rows["consolidate_prune"]
        assert cp["owner"] == "mneme"
        assert [w.split("@")[0] for w in cp["writers"]] == ["cognition", "mneme"]
        assert cp["collisions"] == 1 and cp["dropped"] == 1
        assert cp["last_winner"] == "mneme"
        writers = rows["verify_execute"]["writers"]
        assert len(writers) == 1
        assert re.fullmatch(r"praxis@pillar\.py:\d+", writers[0])

    def test_before_any_batch_every_flag_is_clear(self):
        live = LiveAgent(name="arb-unticked")
        a = live.get_state()["arbitration"]
        assert a["observed_counts"]["batches"] == 0
        assert a["observed_counts"]["dropped"] == 0
        assert a["flags"] == {"dep048": False, "dep049": False,
                              "dep050": False, "dep051": False}

    def test_cooldown_flag_flips_when_a_manager_is_attached(self):
        live = LiveAgent(name="arb-cooldown")
        live.agent.engine._feedback_cooldown = FeedbackCooldownManager()
        for _ in range(5):
            live.tick()
        a = live.get_state()["arbitration"]
        assert a["cooldown_manager"] is True
        assert a["observed_counts"]["cooldown_hits_dropped"] >= 1
        assert a["flags"]["dep050"] is True

    def test_state_is_read_only(self):
        live = LiveAgent(name="arb-readonly")
        for _ in range(5):
            live.tick()
        before = {k: ax.position for k, ax in live.agent.engine._axes.items()}
        live.get_state()
        after = {k: ax.position for k, ax in live.agent.engine._axes.items()}
        assert after == before

    def test_extract_agent_state_includes_the_key(self):
        from isonome.agent import IsonomeAgent
        state = extract_agent_state(IsonomeAgent(name="arb-bare"))
        assert "arbitration" in state
        assert state["arbitration"]["available"] is True
        assert state["arbitration"]["observed"] is False

    def test_agent_without_engine_reports_none(self):
        class NoEngine:
            engine = None
        assert _arbitration_state(NoEngine()) is None


# ── The panel exists in the page ──────────────────────────────────


class TestPanelMarkup:
    def test_panel_and_ids_are_present(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="arb-panel"' in html
        assert "ARBITRATION \u00b7 SHARED-AXIS COLLISION" in html
        for ident in ("arb-badge", "arb-summary", "arb-live-summary", "arb-warning",
                      "arb-flags", "arb-last", "arb-thead", "arb-tbody", "arb-note"):
            assert f'id="{ident}"' in html, ident

    def test_render_is_wired_into_the_tick(self):
        html = _DASHBOARD_HTML.read_text()
        assert "renderArbitration(state);" in html
        assert "function renderArbitration(state)" in html


# ── Headless render (node) ────────────────────────────────────────


class TestRender:
    def test_live_panel_renders_the_drop(self, live_payload):
        out = _render(live_payload)
        assert out["badge"] == "DROP SEEN"
        assert "desc-over" in out["badgeClass"]
        assert out["rule"] == "LAST WRITER WINS"
        assert out["order"] == "cognition \u2192 praxis \u2192 mneme"
        assert out["sites"] == "10"
        assert out["cross"] == "1"
        assert out["multi"] == "3"
        assert out["types"] == "8"
        assert out["superseded"] == "ABSENT"
        assert out["batches"] == "1"
        assert out["offered"] == "2"
        assert out["steps"] == "1"
        assert out["dropped"] == "1"
        assert out["collisions"] == "1"
        assert out["phantom"] == "1"
        assert out["cdhits"] == "0"
        assert out["inversions"] == "0"

    def test_flags_chip_three_active_one_clear(self, live_payload):
        out = _render(live_payload)
        assert out["flags"].count("credit-flag-active") == 3
        assert out["flags"].count("credit-flag-clear") == 1
        assert "DEP-048" in out["flags"]
        assert "DEP-051" in out["flags"]

    def test_warnings_name_the_defects(self, live_payload):
        out = _render(live_payload)
        assert out["warningDisplay"] == "block"
        assert "SHARED-AXIS DROP (DEP-048)" in out["warning"]
        assert "FEEDBACK_APPLIED" in out["warning"]
        assert "DEP-051" in out["warning"]
        assert "consolidate_prune intensity" in out["warning"]
        assert ("mneme vs cognition" in out["warning"]
                or "cognition vs mneme" in out["warning"])
        assert "--attach-cooldown" in out["warning"]

    def test_last_batch_marks_the_superseded_offer(self, live_payload):
        out = _render(live_payload)
        assert "SUPERSEDED" in out["last"]
        assert "APPLIED" in out["last"]
        assert "consolidate_prune" in out["last"]

    def test_table_lists_writers_and_drop(self, live_payload):
        out = _render(live_payload)
        assert "<th" in out["thead"] and "Writers (AST)" in out["thead"]
        assert "cognition@pillar.py:929" in out["tbody"]
        assert "mneme@pillar.py:340" in out["tbody"]
        assert "consolidate_prune" in out["tbody"]
        assert out["tbody"].count("<tr>") == 8

    def test_note_names_the_probe_counterpart(self, live_payload):
        out = _render(live_payload)
        assert "examples/arbitration_probe.py" in out["note"]
        assert "not framework telemetry" in out["note"]

    def test_missing_block_renders_no_data(self):
        out = _render({"arbitration": None})
        assert out["badge"] == "NO DATA"
        assert out["note"] == "No arbitration block in this tick."
        assert out["tbody"] == ""
        assert out["flags"] == ""

    def test_unavailable_renders_unavailable(self):
        out = _render({"arbitration": {"available": False}})
        assert out["badge"] == "UNAVAILABLE"
        assert out["note"] == "No engine on this agent."

    def test_quiet_agent_renders_last_writer_wins(self, live_payload):
        payload = json.loads(json.dumps(live_payload))
        a = payload["arbitration"]
        oc = a["observed_counts"]
        for key in ("dropped", "phantom_events", "collision_batches", "cooldown_hits_dropped"):
            oc[key] = 0
        oc["last_batch"] = None
        a["flags"] = {k: False for k in a["flags"]}
        a["conflict_reports"] = []
        out = _render(payload)
        assert out["badge"] == "LAST WRITER WINS"
        assert "desc-over" not in out["badgeClass"]
        assert out["flags"].count("credit-flag-clear") == 4
        assert "No feedback batch observed yet" in out["last"]
