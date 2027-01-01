"""Tests for the SLOW MODE cut section of the FLEET VIEW panel (DEP-013).

Iteration-047 moved the slow-mode axis selection into the framework
(``isonome/equilibrium/slow_mode.py``).  The dashboard calls
``FleetTensionView.from_agents(derive_weights=True)`` and reports the
selection as ``state["slow_mode"]`` (``SlowModeSelection.summary()``): the
per-axis rates and contributing-agent counts, the standard-median cut
(``median_rate``), the rate the cut fell on (``boundary_rate``), how many axes
tie there (``ties_at_boundary``), ``rate_spread``, ``clean_split`` and
``uniform_weights``.

The panel used to show only the resulting per-axis weights, which lets a
weighting that is numerically a plain mean (every axis tied at the median, all
8 selected) read as if a slow subset had been found.  This section renders the
*cut* alongside the weights:

- ``UNIFORM · PLAIN MEAN``   — all axes selected, every weight 1/n.
- ``CLEAN SPLIT``            — unambiguous cut, ``n_selected`` = the slow half.
- ``TIE AT CUT`` /
  ``ALL AXES SELECTED``      — a boundary tie widened the selection.
- ``ABSENT`` / ``NO AXES``   — no block / empty fleet.

None of these is evidence of structure: iteration-047 measured selection
frequency 0.35-0.70 per axis and ``clean_split`` 11/20 on i.i.d. noise with
chi2 3.091 (df 7, crit 14.07 -> not distinguishable from noise).  The panel
note must keep saying so.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import extract_fleet_state
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium.slow_mode import slow_mode_weights
from isonome.equilibrium.velocity import TensionVelocityTracker
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar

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
if (typeof sandbox.renderFleet !== "function") {
  throw new Error("renderFleet is not defined in index.html");
}
sandbox.renderFleet(payload);
process.stdout.write(
  JSON.stringify({
    verdict: get("fleet-slow-verdict").textContent,
    verdictClass: get("fleet-slow-verdict").className,
    cut: get("fleet-slow-cut").textContent,
    median: get("fleet-slow-median").textContent,
    boundary: get("fleet-slow-boundary").textContent,
    ties: get("fleet-slow-ties").textContent,
    spread: get("fleet-slow-spread").textContent,
    weights: get("fleet-slow-weights").textContent,
    note: get("fleet-slow-note").textContent,
    axisList: get("fleet-axis-list").innerHTML,
    wdev: get("fleet-wdev").textContent,
  })
);
"""


def _node_available() -> bool:
    return shutil.which("node") is not None


pytestmark = pytest.mark.skipif(
    not _node_available(), reason="node is required for the dashboard JS harness"
)


def _render(tmp_path: Path, state: dict) -> dict:
    harness = tmp_path / "harness.js"
    harness.write_text(_NODE_HARNESS)
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps(state))
    out = subprocess.run(
        ["node", str(harness), str(_DASHBOARD_HTML), str(payload)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def make_agent(name: str) -> IsonomeAgent:
    """An agent with a velocity tracker registered but no history yet.

    Deterministic on purpose: ``LiveAgent`` applies random feedback per tick, so
    its reversal rates (and therefore the cut) depend on the global RNG state.
    An unticked tracker reads 0.0 on every axis — the honest "unfed fleet" case
    (all 8 axes tie at the median, weights uniform, plain mean).
    """
    agent = IsonomeAgent(
        name=name,
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )
    tracker = TensionVelocityTracker()
    for axis in agent.engine._axes.values():
        tracker.register_axis(axis.id)
    agent.engine._velocity_tracker = tracker
    return agent


@pytest.fixture(scope="module")
def fresh_fleet_state():
    """Three unticked agents: every reversal rate 0.0, so the cut is a tie."""
    return extract_fleet_state([make_agent(f"slow-{i}") for i in range(3)])


# ── Server-side block ────────────────────────────────────────────────


class TestSlowModeBlock:
    def test_block_carries_every_field_the_panel_reads(self, fresh_fleet_state):
        block = fresh_fleet_state["slow_mode"]
        for key in (
            "rule",
            "n_axes",
            "n_selected",
            "median_rate",
            "boundary_rate",
            "ties_at_boundary",
            "rate_spread",
            "clean_split",
            "uniform_weights",
            "selected",
            "fast_axes",
            "rates",
            "counts",
            "weights",
        ):
            assert key in block, key
        assert block["rule"] == "median_reversal_rate_split"

    def test_block_is_the_framework_selection(self, fresh_fleet_state):
        """The dashboard reports SlowModeSelection.summary() verbatim."""
        # Re-derive from the same agents is not possible here (state only), so
        # pin the invariants the summary guarantees instead.
        block = fresh_fleet_state["slow_mode"]
        assert block["n_selected"] == len(block["selected"])
        assert sum(block["weights"].values()) == pytest.approx(1.0)
        assert set(block["selected"]) | set(block["fast_axes"]) == set(block["rates"])
        assert not (set(block["selected"]) & set(block["fast_axes"]))

    def test_fresh_fleet_is_uniform_and_flagged_as_plain_mean(self, fresh_fleet_state):
        block = fresh_fleet_state["slow_mode"]
        assert block["uniform_weights"] is True
        assert block["clean_split"] is False
        assert block["n_selected"] == block["n_axes"] == 8
        assert len(set(block["weights"].values())) == 1
        assert fresh_fleet_state["framework"]["plain_mean_equivalent"] is True
        assert fresh_fleet_state["framework"]["weights_source"] == "derived_slow_mode"

    def test_rates_match_the_per_axis_mean_reversal_rate(self, fresh_fleet_state):
        block = fresh_fleet_state["slow_mode"]
        for axis_id, rate in block["rates"].items():
            pa = fresh_fleet_state["per_axis"][axis_id]
            assert pa["mean_reversal_rate"] == pytest.approx(rate)
            assert pa["slow_weight"] == pytest.approx(block["weights"][axis_id])
            assert pa["selected"] is (axis_id in set(block["selected"]))

    def test_slow_mode_weights_agrees_with_a_direct_call(self):
        agents = [make_agent(f"direct-{i}") for i in range(2)]
        state = extract_fleet_state(agents)
        selection = slow_mode_weights(agents)
        block = state["slow_mode"]
        assert block["median_rate"] == pytest.approx(selection.median_rate)
        assert block["n_selected"] == selection.n_selected
        assert block["boundary_rate"] == pytest.approx(selection.boundary_rate)
        assert block["ties_at_boundary"] == selection.ties_at_boundary
        assert block["clean_split"] is selection.clean_split
        assert block["uniform_weights"] is selection.uniform_weights
        assert block["rate_spread"] == pytest.approx(selection.rate_spread)
        for axis_id in block["rates"]:
            assert block["weights"][axis_id] == pytest.approx(
                selection.weights.get(axis_id, 0.0)
            )


# ── Panel HTML ───────────────────────────────────────────────────────


class TestPanelMarkup:
    def test_html_declares_the_slow_mode_elements(self):
        html = _DASHBOARD_HTML.read_text()
        for needle in (
            'id="fleet-slow-summary"',
            'id="fleet-slow-verdict"',
            'id="fleet-slow-cut"',
            'id="fleet-slow-median"',
            'id="fleet-slow-boundary"',
            'id="fleet-slow-ties"',
            'id="fleet-slow-spread"',
            'id="fleet-slow-weights"',
            'id="fleet-slow-note"',
            "fleet-slow-ok",
            "fleet-slow-warn",
            "fleet-slow-dim",
        ):
            assert needle in html, needle

    def test_html_keeps_the_noise_caveat(self):
        """A clean split is a precondition, not evidence — keep saying so."""
        html = _DASHBOARD_HTML.read_text()
        for needle in (
            "clean_split 11/20",
            "not distinguishable from noise",
            "selection frequency 0.35-0.70",
        ):
            assert needle in html, needle


# ── Rendered panel (node harness) ────────────────────────────────────


class TestRenderedSlowMode:
    def test_uniform_fleet_renders_plain_mean_verdict(self, fresh_fleet_state, tmp_path):
        out = _render(tmp_path, fresh_fleet_state)
        assert out["verdict"] == "UNIFORM · PLAIN MEAN"
        assert "fleet-slow-dim" in out["verdictClass"]
        assert out["cut"] == "8/8"
        assert out["ties"] == "8"
        assert out["median"] == "0.000"
        assert out["weights"] == "0.125 each (1/8)"
        assert "plain mean" in out["note"]
        assert "clean_split 11/20" in out["note"]

    def test_clean_split_renders_ok_verdict(self, fresh_fleet_state, tmp_path):
        state = copy.deepcopy(fresh_fleet_state)
        sm = state["slow_mode"]
        # A distinct-rate 8-axis fleet: median of 8 distinct rates selects 4.
        rates = {
            "explore_exploit": 0.05,
            "shallow_deep": 0.12,
            "divergent_convergent": 0.20,
            "autonomy_safety": 0.28,
            "sequential_parallel": 0.40,
            "verify_execute": 0.55,
            "consolidate_prune": 0.70,
            "specific_general": 0.85,
        }
        sm["rates"] = rates
        sm["counts"] = {a: 3 for a in rates}
        sm["median_rate"] = 0.34
        sm["selected"] = sorted(a for a, r in rates.items() if r <= 0.34)
        sm["fast_axes"] = sorted(a for a, r in rates.items() if r > 0.34)
        sm["n_selected"] = 4
        sm["boundary_rate"] = 0.28
        sm["ties_at_boundary"] = 1
        sm["rate_spread"] = 0.80
        sm["clean_split"] = True
        sm["uniform_weights"] = False
        out = _render(tmp_path, state)
        assert out["verdict"] == "CLEAN SPLIT"
        assert "fleet-slow-ok" in out["verdictClass"]
        assert out["cut"] == "4/8"
        assert out["boundary"] == "0.280"
        assert out["ties"] == "1"
        assert out["spread"] == "0.800"
        assert "slow half" in out["note"]
        assert "not distinguishable from noise" in out["note"]

    def test_boundary_tie_widens_selection_and_says_so(self, fresh_fleet_state, tmp_path):
        state = copy.deepcopy(fresh_fleet_state)
        sm = state["slow_mode"]
        sm.update(
            {
                "n_selected": 8,
                "selected": list(sm["rates"]),
                "fast_axes": [],
                "median_rate": 0.30,
                "boundary_rate": 0.30,
                "ties_at_boundary": 3,
                "rate_spread": 0.6,
                "clean_split": False,
                "uniform_weights": False,
            }
        )
        out = _render(tmp_path, state)
        assert out["verdict"] == "ALL AXES SELECTED"
        assert "fleet-slow-warn" in out["verdictClass"]
        assert out["cut"] == "8/8"
        assert out["ties"] == "3"
        assert "not a subset" in out["note"]

    def test_partial_tie_reports_tie_at_cut(self, fresh_fleet_state, tmp_path):
        state = copy.deepcopy(fresh_fleet_state)
        sm = state["slow_mode"]
        sm.update(
            {
                "n_selected": 5,
                "median_rate": 0.30,
                "boundary_rate": 0.30,
                "ties_at_boundary": 2,
                "rate_spread": 0.6,
                "clean_split": False,
                "uniform_weights": False,
            }
        )
        out = _render(tmp_path, state)
        assert out["verdict"] == "TIE AT CUT"
        assert out["cut"] == "5/8"
        assert "wider than the slow half" in out["note"]

    def test_absent_block_does_not_crash(self, fresh_fleet_state, tmp_path):
        state = copy.deepcopy(fresh_fleet_state)
        state["slow_mode"] = None
        out = _render(tmp_path, state)
        assert out["verdict"] == "ABSENT"
        assert out["cut"] == "--"
        assert "no slow_mode block" in out["note"]

    def test_empty_fleet_reports_no_axes(self, tmp_path):
        state = extract_fleet_state([])
        out = _render(tmp_path, state)
        assert out["verdict"] == "NO AXES"
        assert out["cut"] == "0/0"
        assert "empty fleet" in out["note"]

    def test_chips_carry_rate_and_contributing_agent_count(
        self, fresh_fleet_state, tmp_path
    ):
        out = _render(tmp_path, fresh_fleet_state)
        # 8 chips, each with the rate span and the agent count in the title.
        assert out["axisList"].count("fleet-rate") == 8
        assert out["axisList"].count("over 3 agents") == 8
        assert "cut 0.000 (selected)" in out["axisList"]
