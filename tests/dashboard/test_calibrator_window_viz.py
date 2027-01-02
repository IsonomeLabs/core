"""Tests for the CALIBRATION · RETENTION WINDOW dashboard panel (DEP-060/061).

The panel is the static twin of ``examples/calibrator_retention_probe.py``
cells ``A_window``, ``D`` and ``G``: ``dashboard/calibrator_window.py``
re-measures the same contract from the calibrator's own source (AST) and on
a twin stream, and reports the live agent's two calibrators per tick.

  DEP-060  RESOLVED (iteration-066): the authority channel reads the last
           ``window_size`` outcomes.  ``compute_ece(window=True)`` /
           ``compute_bias(window=True)`` score ``_predictions``, ``n_eff`` is
           its size, and ``DelegationGate`` guards and decides on that clock.
  DEP-061  OPEN: the midpoint convention gives a perfectly calibrated
           conf-0.9 predictor ECE 0.05 = the WELL_CALIBRATED boundary.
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

from dashboard.calibrator_window import (  # noqa: E402
    _contract,
    _measure,
    _static,
    analyze,
)
from dashboard.server import (  # noqa: E402
    _CALIBRATOR_WINDOW_CACHE,
    _calibrator_window_state,
    _calibrator_window_state_for,
    extract_agent_state,
)

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "calibrator_retention_probe.py"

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
if (typeof sandbox.renderCalibratorWindow !== "function") {
  throw new Error("renderCalibratorWindow is not defined in index.html");
}
sandbox.renderCalibratorWindow(payload);
process.stdout.write(JSON.stringify({
  badge: get("cw-badge").textContent,
  badgeClass: get("cw-badge").className,
  wsize: get("cw-wsize").textContent,
  cap: get("cw-cap").textContent,
  winece: get("cw-winece").textContent,
  lifetece: get("cw-lifetece").textContent,
  bias: get("cw-bias").textContent,
  short: get("cw-short").textContent,
  floor: get("cw-floor").textContent,
  flip: get("cw-flip").textContent,
  legacy: get("cw-legacy").textContent,
  ratio: get("cw-ratio").textContent,
  bylife: get("cw-bylife").textContent,
  guard: get("cw-guard").textContent,
  legacyguard: get("cw-legacyguard").textContent,
  onefail: get("cw-onefail").textContent,
  liveneff: get("cw-live-neff").textContent,
  liveece: get("cw-live-ece").textContent,
  livedir: get("cw-live-dir").textContent,
  livemode: get("cw-live-mode").textContent,
  gatenef: get("cw-gate-neff").textContent,
  gateece: get("cw-gate-ece").textContent,
  same: get("cw-same").textContent,
  warning: get("cw-warning").textContent,
  warningDisplay: get("cw-warning").style.display,
  flags: get("cw-flags").innerHTML,
  thead: get("cw-thead").innerHTML,
  tbody: get("cw-tbody").innerHTML,
  note: get("cw-note").textContent,
}));
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.fixture(scope="module")
def block() -> dict:
    return analyze(_PROJECT_ROOT)


@pytest.fixture(scope="module")
def probe_module():
    spec = importlib.util.spec_from_file_location(
        "calibrator_retention_probe_for_viz", _PROBE
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probe_cells(probe_module) -> dict:
    return {
        "A_window": probe_module.window_behaviour_cell(),
        "D": probe_module.gate_cell(),
        "G": probe_module.quantization_cell(),
    }


# ── measured behaviour vs the probe's own cells ───────────────────────


class TestMatchesProbeCells:
    def test_window_estimator_matches_cell_A_window(self, block, probe_cells):
        stream = block["measured"]["stream"]
        probe = probe_cells["A_window"]
        assert stream["lifetime_ece"] == probe["lifetime_ece_5fail_250ok"]
        assert stream["window_ece"] == probe["window_ece_5fail_250ok"]
        assert stream["lifetime_bias"] == probe["lifetime_bias_5fail_250ok"]
        assert stream["window_bias"] == probe["window_bias_5fail_250ok"]
        assert stream["window_differs_from_lifetime"] is True
        assert stream["state_window_n_eff"] == probe["state_window_n_eff"]
        assert stream["state_window_ece"] == probe["state_window_ece"]

    def test_n_eff_caps_like_cell_A_window(self, block, probe_cells):
        cap = block["measured"]["cap"]
        probe = probe_cells["A_window"]
        assert cap["n_eff"] == probe["n_eff_caps_at_window"]
        assert cap["window_size"] == probe["window_size_of_capped"]
        assert cap["n_eff_is_not_total"] is True
        assert cap["n_eff_caps_at_window"] is True

    def test_short_window_is_bit_equal_like_cell_A_window(self, block, probe_cells):
        short = block["measured"]["short_window"]
        probe = probe_cells["A_window"]
        assert short["ece_equal"] is True
        assert short["bias_equal"] is True
        assert short["n_eff"] == probe["n_eff_short"]

    def test_gate_flip_matches_cell_D(self, block, probe_cells):
        gate = block["measured"]["gate"]
        probe = probe_cells["D"]
        assert gate["outcomes_to_decision_flip"] == probe["production_gate"][
            "outcomes_to_decision_flip"
        ]
        assert gate["legacy_outcomes_to_decision_flip"] == probe["legacy_estimator_gate"][
            "outcomes_to_decision_flip"
        ]
        assert gate["decision_flip_ratio"] == probe["decision_flip_ratio"]
        assert gate["by_lifetime"] == probe["outcomes_to_mode_flip_by_lifetime"]
        assert gate["flat_across_lifetime"] is True
        assert gate["outcomes_to_decision_flip"] == 23
        assert gate["legacy_outcomes_to_decision_flip"] == 126

    def test_guard_matches_cell_D(self, block, probe_cells):
        guard = block["measured"]["guard"]
        probe = probe_cells["D"]["lifetime_guard_ignores_window"]
        assert guard["production_mode"] == probe["production_mode"] == "UNCALIBRATED"
        assert guard["legacy_mode"] == probe["legacy_mode"] == "WELL_CALIBRATED"
        assert guard["production_passes_guard"] is False
        assert guard["legacy_passes_guard"] is True
        assert guard["window_len"] == 0
        assert guard["total_predictions"] == 500

    def test_estimator_floor_matches_cell_G(self, block, probe_cells):
        est = block["measured"]["estimator"]
        probe = probe_cells["G"]
        assert est["max_ece_of_a_perfect_predictor"] == probe[
            "max_ece_of_a_perfect_predictor"
        ]
        assert est["outcomes_to_leave_WELL_CALIBRATED"] == probe[
            "outcomes_to_leave_WELL_CALIBRATED"
        ]
        assert est["perfect_at_0.9"]["ece"] == probe["perfect_at_0.9"]["ece"]
        assert est["perfect_at_0.9"]["mode"] == probe["perfect_at_0.9"]["mode"]
        assert est["accuracy_at_bin_midpoint"] == probe["accuracy_at_bin_midpoint"]
        assert est["floor_equals_half_bin_width"] == probe["floor_equals_half_bin_width"]


# ── static facts ─────────────────────────────────────────────────────


class TestStaticFacts:
    def test_window_parameters_exist(self, block):
        st = block["static"]
        assert st["compute_ece_has_window"] is True
        assert st["compute_bias_has_window"] is True
        assert st["calibration_state_has_window"] is True
        assert "window" in st["compute_ece_params"]
        assert "window" in st["compute_bias_params"]

    def test_properties_exist(self, block):
        st = block["static"]
        assert st["n_eff_is_property"] is True
        assert st["window_size_is_property"] is True
        assert st["drift_threshold_is_property"] is True

    def test_static_reports_a_missing_source(self, tmp_path):
        facts, present = _static(tmp_path)
        assert present is False
        assert not facts.get("available")


# ── contract ─────────────────────────────────────────────────────────


class TestContract:
    def test_all_statements_hold(self, block):
        assert block["contract_total"] == 7
        assert block["contract_held"] == 7
        assert all(block["contract"].values()), block["contract"]

    def test_dep060_clear_and_dep061_open(self, block):
        assert block["flags"]["dep060"] is False
        assert block["flags"]["dep061"] is True

    def test_a_legacy_gate_fails_the_contract(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["gate"]["outcomes_to_decision_flip"] = 126
        measured["gate"]["legacy_outcomes_to_decision_flip"] = 126
        measured["gate"]["decision_flip_ratio"] = 1.0
        measured["gate"]["by_lifetime"] = {"N200": 26, "N1000": 126, "N5000": 626}
        measured["gate"]["flat_across_lifetime"] = False
        contract = _contract(block["static"], measured)
        assert contract["gate_flips_on_the_window"] is False

    def test_an_empty_window_passing_the_guard_fails(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["guard"]["production_mode"] = "WELL_CALIBRATED"
        measured["guard"]["production_passes_guard"] = True
        contract = _contract(block["static"], measured)
        assert contract["empty_window_is_uncalibrated"] is False

    def test_an_uncapped_n_eff_fails(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["cap"]["n_eff"] = 200
        measured["cap"]["n_eff_caps_at_window"] = False
        measured["cap"]["n_eff_is_not_total"] = False
        contract = _contract(block["static"], measured)
        assert contract["window_has_its_own_size"] is False

    def test_a_divergent_short_window_fails(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["short_window"]["ece_equal"] = False
        contract = _contract(block["static"], measured)
        assert contract["short_history_is_bit_equal"] is False

    def test_measure_is_deterministic(self, block):
        second = _measure()
        assert second["gate"]["outcomes_to_decision_flip"] == 23
        assert second["stream"]["window_ece"] == block["measured"]["stream"]["window_ece"]


# ── server wiring ────────────────────────────────────────────────────


class TestServerWiring:
    def test_state_carries_the_block(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        state = extract_agent_state(la.agent)
        cw = state["calibrator_window"]
        assert cw["available"] is True
        assert cw["contract_held"] == cw["contract_total"] == 7
        assert cw["flags"]["dep061"] is True

    def test_static_block_is_cached(self):
        _CALIBRATOR_WINDOW_CACHE.clear()
        first = _calibrator_window_state()
        assert str(_PROJECT_ROOT) in _CALIBRATOR_WINDOW_CACHE
        assert _calibrator_window_state() is first

    def test_live_reads_both_calibrators(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        state = extract_agent_state(la.agent)
        live = state["calibrator_window"]["live"]
        assert live["reasoning"] is not None
        assert live["gate"] is not None
        assert live["reasoning"]["window_size"] == 200
        assert live["reasoning"]["n_eff"] <= 200
        assert "window_ece" in live["gate"]
        # the dashboard wires the gate to the metacognition probe's calibrator
        assert live["same_calibrator"] is False

    def test_live_block_absent_without_a_calibrator(self, block):
        class _NoCal:
            cognition = None
            praxis = None

        out = _calibrator_window_state_for(_NoCal())
        assert out["live"]["reasoning"] is None
        assert out["live"]["gate"] is None
        assert out["live"]["same_calibrator"] is False

    def test_live_reading_is_read_only(self, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        cal = la.agent.cognition.reasoning.calibrator
        before = (cal.total_predictions, cal.n_eff)
        _calibrator_window_state_for(la.agent, None)
        assert (cal.total_predictions, cal.n_eff) == before


# ── panel markup ─────────────────────────────────────────────────────


class TestPanelMarkup:
    def test_panel_exists_in_html(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="cw-panel"' in html
        assert "CALIBRATION &middot; RETENTION WINDOW" in html
        for el in (
            "cw-badge", "cw-wsize", "cw-flip", "cw-legacy", "cw-bylife",
            "cw-guard", "cw-live-neff", "cw-gate-neff", "cw-same", "cw-tbody",
        ):
            assert f'id="{el}"' in html, el

    def test_render_is_dispatched(self):
        html = _DASHBOARD_HTML.read_text()
        assert "function renderCalibratorWindow(state)" in html
        assert "renderCalibratorWindow(state);" in html


# ── headless render ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, block):
    from dashboard.server import LiveAgent

    la = LiveAgent()
    payload = extract_agent_state(la.agent)
    payload["calibrator_window"] = {
        "available": True,
        "static": block,
        "live": payload["calibrator_window"]["live"],
        "flags": block["flags"],
        "contract": block["contract"],
        "contract_held": block["contract_held"],
        "contract_total": block["contract_total"],
    }
    tmp = tmp_path_factory.mktemp("cwrender")
    payload_path = tmp / "payload.json"
    payload_path.write_text(json.dumps(payload))
    script = tmp / "harness.js"
    script.write_text(_NODE_HARNESS)
    proc = subprocess.run(
        ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRender:

    def test_badge_reads_held_and_dep061_open(self, rendered):
        assert rendered["badge"] == "7/7 HELD \u00b7 DEP-061 OPEN"
        assert rendered["badgeClass"] == "desc-badge"

    def test_static_cells_render(self, rendered):
        assert rendered["wsize"] == "200"
        assert rendered["cap"] == "50 / 200 (window 50)"
        assert rendered["winece"] == "0.05"
        assert rendered["lifetece"] == "0.030392"
        assert rendered["bias"] == "-0.05 / -0.030392"
        assert rendered["short"] == "BIT-EQUAL (10)"
        assert rendered["floor"] == "0.05 = boundary 0.05"

    def test_gate_cells_render(self, rendered):
        assert rendered["flip"] == "23 outcomes"
        assert rendered["legacy"] == "126 outcomes"
        assert rendered["ratio"] == "5.5\u00d7"
        assert rendered["bylife"] == "N1000 23 \u00b7 N200 23 \u00b7 N5000 23"
        assert rendered["guard"] == "UNCALIBRATED (n_eff 0, total 500)"
        assert rendered["legacyguard"] == "WELL_CALIBRATED"
        assert rendered["onefail"] == "1 failure"

    def test_live_cells_render(self, rendered):
        assert rendered["liveneff"].endswith("(total 3)")
        assert rendered["livemode"] == "UNCALIBRATED"
        assert rendered["same"] == "NO"
        assert "36" in rendered["gatenef"]
        assert rendered["gateece"].endswith("OVERCONFIDENT")

    def test_warning_names_dep061_and_flags_clear_dep060(self, rendered):
        assert "DEP-061 STILL OPEN" in rendered["warning"]
        assert rendered["warningDisplay"] == "block"
        assert "CLEAR" in rendered["flags"]
        assert "OPEN \u00b7 " in rendered["flags"]

    def test_contract_table_has_seven_rows(self, rendered):
        assert rendered["tbody"].count("<tr>") == 7
        assert rendered["tbody"].count("PASS") == 7
        assert "FAIL" not in rendered["tbody"]

    def test_note_names_the_probe_cells(self, rendered):
        assert "cells A_window / D / G" in rendered["note"]


@pytest.mark.skipif(not _node_available(), reason="node is not installed")
class TestRenderRegression:
    def test_a_broken_contract_renders_as_regression(self, tmp_path, block):
        from dashboard.server import LiveAgent

        la = LiveAgent()
        payload = extract_agent_state(la.agent)
        broken = json.loads(json.dumps(block))
        broken["contract"]["gate_flips_on_the_window"] = False
        broken["contract_held"] = 6
        broken["flags"]["dep060"] = True
        payload["calibrator_window"] = {
            "available": True,
            "static": broken,
            "live": payload["calibrator_window"]["live"],
            "flags": broken["flags"],
            "contract": broken["contract"],
            "contract_held": 6,
            "contract_total": 7,
        }
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps(payload))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "WINDOW REGRESSION"
        assert "RETENTION WINDOW (DEP-060)" in out["warning"]
        assert out["tbody"].count("FAIL") == 1

    def test_missing_block_renders_no_data(self, tmp_path):
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(json.dumps({"calibrator_window": None}))
        script = tmp_path / "harness.js"
        script.write_text(_NODE_HARNESS)
        proc = subprocess.run(
            ["node", str(script), str(_DASHBOARD_HTML), str(payload_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        assert out["badge"] == "NO DATA"
        assert out["wsize"] == "--"
        assert out["tbody"] == ""
