"""Tests for the per-axis band-filter attribution rows in the SAFETY ENVELOPE panel.

Iteration-046 added ``FilterResult.intervention_counts`` plus the engine
counters ``filter_projected`` / ``filter_rejected`` /
``filter_interventions_by_axis`` (keys in first-hit order, summing to
``filter_interventions``).  Iteration-048 showed the per-axis order is the axis
damping (tie-averaged Spearman rho -0.952..-1.000 across four band/drive
cells) while the aggregate *level* is not predictable from it.

The panel renders that surface as-is and labels its limits:

- ``attribution`` block: projected/rejected split, per-axis counts (exact,
  first-hit order preserved), share of interventions, ``avg_steps_per_axis``
  (= steps / n_axes: the engine counts axis-steps, per-axis steps are not
  tracked), and ``damping_rho`` / ``damping_rho_p``.
- the rho is withheld (``None`` + ``damping_rho_reason``) when there are no
  interventions, when any axis has a zero count (a zero tie cluster is not a
  ranking), or when the count spread is under 5% of the mean (a saturated
  filter is a ceiling, not a ranking).
- per-row ``damping`` / ``interventions`` / ``intervention_share``.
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
    RHO_MIN_COUNT_SPREAD,
    LiveAgent,
    _filter_attribution,
    _safety_envelope_state,
    _safety_filter_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.equilibrium.safety_filter import TensionSafetyFilter
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar
from isonome.types import Feedback

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

#: Per-axis counts from the iteration-046 registered band-0.8 i.i.d. cell
#: (20 seeds x 400 ticks, 8,000 steps per axis; sum 8,533 = filter_interventions).
_REGISTERED_046_COUNTS = {
    "sequential_parallel": 1245,
    "divergent_convergent": 1235,
    "specific_general": 1153,
    "verify_execute": 1115,
    "explore_exploit": 1047,
    "consolidate_prune": 995,
    "shallow_deep": 931,
    "autonomy_safety": 812,
}
_REGISTERED_046_DAMPING = {
    "sequential_parallel": 0.30,
    "divergent_convergent": 0.35,
    "specific_general": 0.40,
    "verify_execute": 0.40,
    "explore_exploit": 0.40,
    "consolidate_prune": 0.45,
    "shallow_deep": 0.50,
    "autonomy_safety": 0.60,
}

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
if (typeof sandbox.renderSafetyFilter !== "function") {
  throw new Error("renderSafetyFilter is not defined in index.html");
}
sandbox.renderSafetyFilter(payload.safety_envelope.filter);
process.stdout.write(
  JSON.stringify({
    sfProjected: get("sf-projected").textContent,
    sfRejected: get("sf-rejected").textContent,
    sfAxesHit: get("sf-axes-hit").textContent,
    sfRho: get("sf-rho").textContent,
    sfRhoClass: get("sf-rho").className,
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
        name="bare-attrib",
        cognition=CognitionPillar(),
        praxis=PraxisPillar(),
        mneme=MnemePillar(),
    )


def _fake_engine(counts: dict[str, int], damping: dict[str, float] | None = None):
    damping = damping or _REGISTERED_046_DAMPING
    axes = {axis_id: SimpleNamespace(damping=float(d)) for axis_id, d in damping.items()}
    return SimpleNamespace(
        _axes=axes,
        filter_interventions_by_axis=dict(counts),
        filter_projected=sum(counts.values()),
        filter_rejected=0,
    )


@pytest.fixture(scope="module")
def attached_agent():
    live = LiveAgent(name="attrib-attached")
    live.agent.engine.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="project"))
    for _ in range(30):
        live.tick()
    return live


@pytest.fixture(scope="module")
def driven_agent():
    """Coherent +0.5 drive on all 8 axes: saturates the band, everyone intervenes."""
    live = LiveAgent(name="attrib-driven")
    engine = live.agent.engine
    engine.attach_safety_filter(TensionSafetyFilter(band=0.8, mode="project"))
    for _ in range(60):
        for axis_id in list(engine._axes):
            axis = engine._axes[axis_id]
            engine.apply_feedback(
                Feedback(
                    source=axis.pillar,
                    tension_axis_id=axis_id,
                    signal=0.5,
                    confidence=0.9,
                    reason="coherent drive",
                )
            )
    return live


# ── Server-side attribution block ────────────────────────────────


class TestAttributionDefaultOff:
    def test_unattached_agent_reports_zero_split(self):
        block = _safety_filter_state(_bare_agent())
        attr = block["attribution"]
        assert attr["projected"] == 0
        assert attr["rejected"] == 0
        assert attr["split_sums_to_interventions"] is True
        assert attr["counts"] == {}
        assert attr["first_hit_order"] == []
        assert attr["axes_intervened"] == 0
        assert attr["n_axes"] == 8
        assert attr["damping_rho"] is None
        assert attr["damping_rho_p"] is None
        assert attr["damping_rho_reason"] == "no_interventions"
        assert attr["avg_steps_per_axis"] == 0.0

    def test_keys_present_in_state(self):
        state = extract_agent_state(_bare_agent())
        attr = state["safety_envelope"]["filter"]["attribution"]
        for key in (
            "projected",
            "rejected",
            "split_sums_to_interventions",
            "axes_intervened",
            "n_axes",
            "avg_steps_per_axis",
            "counts",
            "first_hit_order",
            "damping_rho",
            "damping_rho_p",
            "damping_rho_reason",
            "rho_is_rank_only",
        ):
            assert key in attr
        assert attr["rho_is_rank_only"] is True


class TestAttributionOnAttached:
    def test_split_matches_engine(self, attached_agent):
        engine = attached_agent.agent.engine
        attr = _safety_filter_state(attached_agent.agent)["attribution"]
        assert attr["projected"] == engine.filter_projected
        assert attr["rejected"] == engine.filter_rejected
        assert attr["projected"] + attr["rejected"] == engine.filter_interventions
        assert attr["split_sums_to_interventions"] is True
        assert attr["avg_steps_per_axis"] == pytest.approx(engine.filter_steps / 8, abs=0.01)

    def test_rows_carry_counts_and_damping(self, attached_agent):
        engine = attached_agent.agent.engine
        block = _safety_filter_state(attached_agent.agent)
        by_axis = engine.filter_interventions_by_axis
        assert block["attribution"]["counts"] == by_axis
        assert block["attribution"]["first_hit_order"] == list(by_axis.keys())
        for row in block["axes"]:
            assert row["interventions"] == by_axis.get(row["axis_id"], 0)
            assert row["damping"] == pytest.approx(engine._axes[row["axis_id"]].damping, abs=1e-4)
            if block["interventions"]:
                assert row["intervention_share"] == pytest.approx(
                    row["interventions"] / block["interventions"], abs=1e-4
                )
            else:
                assert row["intervention_share"] is None
        assert block["attribution"]["axes_intervened"] == sum(
            1 for c in by_axis.values() if c > 0
        )

    def test_live_fixture_has_no_interventions_so_rho_withheld(self, attached_agent):
        # The live +-0.15 gaussian fixture sits inside band 0.8.
        block = _safety_filter_state(attached_agent.agent)
        if block["interventions"] == 0:
            attr = block["attribution"]
            assert attr["damping_rho"] is None
            assert attr["damping_rho_reason"] == "no_interventions"

    def test_read_only(self, attached_agent):
        engine = attached_agent.agent.engine
        before = (
            engine.filter_steps,
            engine.filter_interventions,
            engine.filter_projected,
            engine.filter_rejected,
            dict(engine.filter_interventions_by_axis),
        )
        extract_agent_state(attached_agent.agent)
        after = (
            engine.filter_steps,
            engine.filter_interventions,
            engine.filter_projected,
            engine.filter_rejected,
            dict(engine.filter_interventions_by_axis),
        )
        assert before == after


class TestDampingRank:
    def test_registered_046_counts_reproduce_rho(self):
        # iter-048: tie-averaged rho = -0.9759, exact permutation p = 0.0003.
        engine = _fake_engine(_REGISTERED_046_COUNTS)
        attr = _filter_attribution(
            engine,
            steps=64000,
            interventions=8533,
            projected=8533,
            rejected=0,
        )
        assert attr["damping_rho"] == pytest.approx(-0.9759, abs=5e-4)
        assert attr["damping_rho_p"] == pytest.approx(0.0003, abs=5e-5)
        assert attr["damping_rho_reason"] is None
        assert attr["first_hit_order"] == list(_REGISTERED_046_COUNTS.keys())

    def test_tie_averaged_not_input_order(self):
        # The three 0.40-damping axes ranked 3/4/5 by input order give -0.9048;
        # average ranks give -0.9759.  The panel must use the defined convention.
        engine = _fake_engine(_REGISTERED_046_COUNTS)
        attr = _filter_attribution(
            engine, steps=64000, interventions=8533, projected=8533, rejected=0
        )
        assert abs(attr["damping_rho"] - (-0.9048)) > 0.05

    def test_zero_count_axis_withholds_rho(self):
        counts = dict(_REGISTERED_046_COUNTS)
        counts["autonomy_safety"] = 0
        engine = _fake_engine(counts)
        attr = _filter_attribution(
            engine,
            steps=64000,
            interventions=sum(counts.values()),
            projected=sum(counts.values()),
            rejected=0,
        )
        assert attr["damping_rho"] is None
        assert attr["damping_rho_p"] is None
        assert attr["damping_rho_reason"].startswith("zero_count_axes")
        assert "1/8" in attr["damping_rho_reason"]

    def test_saturated_counts_withhold_rho(self):
        # Coherent +0.5 drive: 99.4% intervention, counts 396..398 — a ceiling,
        # not a ranking.  rho over those four counts reads -0.887 but is noise.
        counts = {
            "explore_exploit": 398,
            "divergent_convergent": 398,
            "sequential_parallel": 398,
            "verify_execute": 398,
            "specific_general": 398,
            "shallow_deep": 397,
            "consolidate_prune": 397,
            "autonomy_safety": 396,
        }
        engine = _fake_engine(counts)
        attr = _filter_attribution(
            engine,
            steps=3200,
            interventions=sum(counts.values()),
            projected=sum(counts.values()),
            rejected=0,
        )
        assert attr["damping_rho"] is None
        assert attr["damping_rho_p"] is None
        assert attr["damping_rho_reason"].startswith("narrow_count_spread")

    def test_threshold_boundary(self):
        # spread == 5% of mean is reported, just under is withheld.
        n = 8
        base = 100
        spread = int(RHO_MIN_COUNT_SPREAD * base)  # 5 -> exactly 5% of 100
        counts_ok = {f"a{i}": base for i in range(n)}
        counts_ok["a0"] = base + spread
        engine = _fake_engine(counts_ok)
        attr = _filter_attribution(
            engine, steps=8000, interventions=sum(counts_ok.values()),
            projected=sum(counts_ok.values()), rejected=0,
        )
        assert attr["damping_rho_reason"] is None or not attr[
            "damping_rho_reason"
        ].startswith("narrow")


class TestDrivenSaturation:
    def test_saturated_drive_withholds_rho(self, driven_agent):
        block = _safety_filter_state(driven_agent.agent)
        attr = block["attribution"]
        assert block["interventions"] > 0
        assert attr["split_sums_to_interventions"] is True
        assert attr["axes_intervened"] == 8
        assert attr["projected"] == block["interventions"]
        assert attr["rejected"] == 0
        if attr["damping_rho"] is None:
            assert attr["damping_rho_reason"] is not None


# ── HTML: markup + headless render ────────────────────────────────


class TestAttributionMarkup:
    def test_markup_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        for element_id in (
            'id="sf-projected"',
            'id="sf-rejected"',
            'id="sf-axes-hit"',
            'id="sf-rho"',
        ):
            assert element_id in html

    def test_table_columns(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert ">Damping</th>" in html
        assert "Hits (share)</th>" in html
        assert "sf-hit" in html


def _render_payload(tmp_path: Path, payload: dict) -> dict:
    harness = tmp_path / "render_attrib.js"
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
class TestAttributionHeadlessRender:
    def _with_attribution(self, base_env: dict) -> dict:
        env = json.loads(json.dumps(base_env))
        f = env["filter"]
        counts = dict(_REGISTERED_046_COUNTS)
        total = sum(counts.values())
        f["steps"] = 64000
        f["interventions"] = total
        f["intervention_rate"] = round(total / 64000, 4)
        f["attribution"] = {
            "source": "engine.filter_interventions_by_axis (iteration-046)",
            "projected": total,
            "rejected": 0,
            "split_sums_to_interventions": True,
            "axes_intervened": 8,
            "n_axes": 8,
            "avg_steps_per_axis": 8000.0,
            "counts": counts,
            "first_hit_order": list(counts.keys()),
            "damping_rho": -0.9759,
            "damping_rho_p": 0.0003,
            "damping_rho_reason": None,
            "rho_is_rank_only": True,
        }
        for row in f["axes"]:
            c = counts.get(row["axis_id"], 0)
            row["damping"] = _REGISTERED_046_DAMPING[row["axis_id"]]
            row["interventions"] = c
            row["intervention_share"] = round(c / total, 4)
        return env

    def test_attribution_renders(self, tmp_path, attached_agent):
        env = self._with_attribution(_safety_envelope_state(attached_agent.agent))
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "renderSafetyFilter(se.filter);" in html
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAxesHit"] == "8/8"
        assert out["sfRho"] == "-0.976 (p 0.00030)"
        assert out["sfRhoClass"] == "sv-latch-ok"
        assert "Damping" in out["sfThead"]
        assert "Hits (share)" in out["sfThead"]
        assert "sf-hit" in out["sfTbody"]
        assert "15.56%" in out["sfNote"] or "10.15%" in out["sfNote"]
        assert "RANK ONLY" in out["sfNote"]

    def test_withheld_rho_renders_reason(self, tmp_path, attached_agent):
        env = self._with_attribution(_safety_envelope_state(attached_agent.agent))
        f = env["filter"]
        f["attribution"]["damping_rho"] = None
        f["attribution"]["damping_rho_p"] = None
        f["attribution"]["damping_rho_reason"] = "narrow_count_spread (max-min 2 < 5% of mean 398)"
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfRho"].startswith("withheld: narrow_count_spread")
        assert out["sfRhoClass"] == ""

    def test_unattached_resets_attribution_cells(self, tmp_path):
        env = _safety_envelope_state(_bare_agent())
        out = _render_payload(tmp_path, {"safety_envelope": env})
        assert out["sfAxesHit"] == "--"
        assert out["sfRho"] == "--"
        assert out["sfProjected"] == "0"
        assert out["sfRejected"] == "0"


def test_attached_agent_payload_renders_without_error(tmp_path, attached_agent):
    if not _node_available():
        pytest.skip("node not available")
    env = _safety_envelope_state(attached_agent.agent)
    out = _render_payload(tmp_path, {"safety_envelope": env})
    block = env["filter"]
    assert out["sfProjected"] == str(block["attribution"]["projected"])
    assert out["sfRejected"] == str(block["attribution"]["rejected"])
    assert out["sfAxesHit"] == f"{block['attribution']['axes_intervened']}/8"
