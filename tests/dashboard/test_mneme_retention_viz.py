"""Tests for the MEMORY RETENTION dashboard panel.

The panel reports the liveness of the two memory fixes that landed in
iteration-040 (DEP-015, incremental decay anchored at ``last_decayed``) and
iteration-041 (DEP-016, pillars bound to the agent engine at construction):

* time-to-prune is predicted from the entry's decay anchor and effective
  half-life (``base_half_life * 1.5**rehearsals``), never from the number of
  ``forget()`` / ``consolidate()`` calls;
* a pillar that is *not* engine-bound never consolidates, which shows up as a
  stale decay anchor (``decay_stale``) rather than as silent memory loss.

Server-side tests drive ``dashboard.server._mneme_retention`` over a real
``HierarchicalMneme`` and ``extract_agent_state`` over a real ``IsonomeAgent``.
HTML tests assert the panel markup exists and render it headlessly in node
from a live payload (skipped when node is unavailable).
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.server import (
    DECAY_STALE_SECONDS,
    EXPIRING_SOON_SECONDS,
    LiveAgent,
    _mneme_retention,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent
from isonome.cognition.pillar import CognitionPillar
from isonome.mneme.hierarchical import HierarchicalMneme, MemoryTier
from isonome.mneme.pillar import MnemePillar
from isonome.praxis.pillar import PraxisPillar

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

TIERS = ("working", "episodic", "semantic")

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
if (typeof sandbox.renderRetention !== "function") {
  throw new Error("renderRetention is not defined in index.html");
}
sandbox.renderRetention(payload);
process.stdout.write(
  JSON.stringify({
    badges: get("ret-badges").innerHTML,
    tiers: get("ret-tiers").innerHTML,
    weakest: get("ret-weakest").innerHTML,
  })
);
"""


# ── Helpers ───────────────────────────────────────────────────────


def _make_mneme(**kwargs) -> HierarchicalMneme:
    """A mneme whose entries are not promoted on consolidation."""
    return HierarchicalMneme(
        consolidation_significance=0.99,
        promotion_significance=0.99,
        **kwargs,
    )


def _only_entry(mm: HierarchicalMneme, tier: MemoryTier = MemoryTier.WORKING):
    collection = {
        MemoryTier.WORKING: mm._working,
        MemoryTier.EPISODIC: mm._episodic,
        MemoryTier.SEMANTIC: mm._semantic,
    }[tier]
    assert len(collection) == 1
    return next(iter(collection.values()))


def _put(mm: HierarchicalMneme, entry, tier: MemoryTier = MemoryTier.WORKING) -> None:
    collection = {
        MemoryTier.WORKING: mm._working,
        MemoryTier.EPISODIC: mm._episodic,
        MemoryTier.SEMANTIC: mm._semantic,
    }[tier]
    collection[entry.id] = entry


@pytest.fixture
def mneme_entry():
    """One fresh working-memory entry and the mneme holding it."""
    mm = _make_mneme()
    mm.store("retention probe entry", significance=0.1)
    entry = _only_entry(mm)
    return mm, entry


@pytest.fixture
def live_demo():
    """LiveAgent after a few ticks (bound pillars, seeded memory)."""
    agent = LiveAgent()
    for _ in range(6):
        agent.tick()
    return agent


# ── Extractor: shape and hookup ───────────────────────────────────


class TestRetentionBlock:
    def test_block_present_on_live_agent(self, live_demo):
        state = extract_agent_state(live_demo.agent)
        ret = state["mneme"]["retention"]
        assert ret is not None
        assert ret["total_entries"] == sum(ret["tiers"][t]["count"] for t in TIERS)
        assert ret["total_entries"] > 0, "demo agent seeds memory entries"

    def test_structure(self, live_demo):
        ret = extract_agent_state(live_demo.agent)["mneme"]["retention"]
        for key in (
            "prune_threshold",
            "computed_at",
            "total_entries",
            "anchored_entries",
            "legacy_anchor_entries",
            "incremental_decay",
            "engine_bound",
            "decay_lag_s",
            "decay_stale",
            "decay_lag_ratio",
            "expiring_soon_threshold_s",
            "tiers",
            "weakest",
        ):
            assert key in ret, f"missing retention key {key}"
        for tier in TIERS:
            assert set(ret["tiers"][tier]) >= {
                "count",
                "mean_strength",
                "median_strength",
                "min_strength",
                "max_strength",
                "median_half_life_s",
                "median_ttl_s",
                "min_ttl_s",
                "expiring_soon",
            }

    def test_json_serializable(self, live_demo):
        ret = extract_agent_state(live_demo.agent)["mneme"]["retention"]
        assert json.loads(json.dumps(ret)) == ret

    def test_threshold_matches_framework(self, live_demo):
        ret = extract_agent_state(live_demo.agent)["mneme"]["retention"]
        assert ret["prune_threshold"] == pytest.approx(
            HierarchicalMneme.FORGET_THRESHOLD
        )


# ── Extractor: prediction arithmetic ──────────────────────────────


class TestRetentionPrediction:
    def test_ttl_uses_effective_half_life(self, mneme_entry):
        mm, entry = mneme_entry
        ret = _mneme_retention(mm, now=entry.last_rehearsed)
        expected_hl = entry.base_half_life * (1.5**entry.rehearsal_count)
        expected_ttl = expected_hl * math.log2(
            entry.strength / HierarchicalMneme.FORGET_THRESHOLD
        )
        tier = ret["tiers"]["working"]
        assert tier["median_half_life_s"] == pytest.approx(expected_hl, rel=1e-6)
        assert tier["median_ttl_s"] == pytest.approx(expected_ttl, rel=1e-3)
        assert ret["weakest"][0]["ttl_s"] == pytest.approx(expected_ttl, rel=1e-3)

    def test_half_life_extends_with_rehearsals(self, mneme_entry):
        mm, entry = mneme_entry
        before = _mneme_retention(mm, now=entry.last_rehearsed)["tiers"]["working"]
        mm.store("second probe entry", significance=0.1)
        target = next(e for e in mm._working.values() if e.id == entry.id)
        mm._working[target.id] = target.rehearse(boost=0.0)
        after = _mneme_retention(mm, now=entry.last_rehearsed)["tiers"]["working"]
        assert after["median_half_life_s"] == pytest.approx(
            (entry.base_half_life + entry.base_half_life * 1.5) / 2, rel=1e-6
        )
        assert after["median_half_life_s"] > before["median_half_life_s"]

    def test_zero_strength_entry_has_zero_ttl(self, mneme_entry):
        mm, entry = mneme_entry
        _put(
            mm,
            dataclasses.replace(
                entry, strength=0.02, last_decayed=entry.last_rehearsed
            ),
        )
        ret = _mneme_retention(mm, now=entry.last_rehearsed)
        assert ret["tiers"]["working"]["min_ttl_s"] == 0.0
        assert ret["weakest"][0]["ttl_s"] == 0.0
        assert ret["tiers"]["working"]["expiring_soon"] == 1

    def test_expiring_soon_counts_only_short_ttl(self, mneme_entry):
        mm, entry = mneme_entry
        # strength 0.055 with hl 3600 -> ttl = 3600*log2(1.1) = 495 s (not expiring)
        _put(
            mm,
            dataclasses.replace(
                entry, strength=0.055, last_decayed=entry.last_rehearsed
            ),
        )
        ret = _mneme_retention(mm, now=entry.last_rehearsed)
        assert ret["tiers"]["working"]["min_ttl_s"] > EXPIRING_SOON_SECONDS
        assert ret["tiers"]["working"]["expiring_soon"] == 0
        # strength 0.052 -> 3600*log2(1.04) = 203 s (expiring)
        _put(
            mm,
            dataclasses.replace(
                entry, strength=0.052, last_decayed=entry.last_rehearsed
            ),
        )
        ret = _mneme_retention(mm, now=entry.last_rehearsed)
        assert ret["tiers"]["working"]["min_ttl_s"] < EXPIRING_SOON_SECONDS
        assert ret["tiers"]["working"]["expiring_soon"] == 1

    def test_weakest_sorted_by_ttl_and_capped(self):
        mm = _make_mneme()
        for i in range(8):
            mm.store(f"entry {i}", significance=0.1)
        entries = sorted(mm._working.values(), key=lambda e: e.created_at)
        base = entries[0].created_at
        for i, e in enumerate(entries):
            mm._working[e.id] = dataclasses.replace(
                e,
                strength=0.95 - 0.1 * i,
                last_decayed=base,
            )
        ret = _mneme_retention(mm, now=base)
        assert len(ret["weakest"]) == 5
        ttls = [w["ttl_s"] for w in ret["weakest"]]
        assert ttls == sorted(ttls)
        weakest_strength = min(e.strength for e in mm._working.values())
        assert ret["weakest"][0]["strength"] == pytest.approx(
            weakest_strength, abs=1e-3
        )
        assert ret["weakest"][0]["ttl_s"] < ret["weakest"][-1]["ttl_s"]


# ── Extractor: DEP-015 anchors ────────────────────────────────────


class TestIncrementalDecay:
    def test_anchored_after_consolidation(self, mneme_entry):
        mm, entry = mneme_entry
        assert entry.last_decayed is None, "fresh entry has no decay anchor yet"
        ret = _mneme_retention(mm, now=entry.last_rehearsed + 1.0)
        assert ret["incremental_decay"] is False
        assert ret["legacy_anchor_entries"] == 1
        assert ret["anchored_entries"] == 0

        mm.consolidate(now=entry.last_rehearsed + 1.0)
        ret = _mneme_retention(mm, now=entry.last_rehearsed + 1.0)
        assert ret["incremental_decay"] is True
        assert ret["legacy_anchor_entries"] == 0
        assert ret["anchored_entries"] == 1

    def test_decay_is_not_call_counted(self):
        """N consolidate() calls over T == one call at T (DEP-015)."""
        mm_many = _make_mneme()
        mm_many.store("probe", significance=0.1)
        mm_one = _make_mneme()
        mm_one.store("probe", significance=0.1)
        t0 = _only_entry(mm_many).last_rehearsed
        t1 = t0 + 600.0

        for step in range(1, 21):
            mm_many.consolidate(now=t0 + step * 30.0)
        mm_one.consolidate(now=t1)

        many = _only_entry(mm_many)
        one = _only_entry(mm_one)
        assert many.strength == pytest.approx(one.strength, rel=1e-6)

        ret_many = _mneme_retention(mm_many, now=t1)
        ret_one = _mneme_retention(mm_one, now=t1)
        assert ret_many["tiers"]["working"]["median_ttl_s"] == pytest.approx(
            ret_one["tiers"]["working"]["median_ttl_s"], rel=1e-6
        )

    def test_strength_after_many_calls_matches_one_half_life_of_decay(self):
        """600 s on a 3600 s half-life = 2^(-1/6) = 0.8909 of the strength."""
        mm = _make_mneme()
        mm.store("probe", significance=0.1)
        t0 = _only_entry(mm).last_rehearsed
        for step in range(1, 21):
            mm.consolidate(now=t0 + step * 30.0)
        assert _only_entry(mm).strength == pytest.approx(
            2.0 ** (-600.0 / 3600.0), rel=1e-6
        )


class TestDecayLag:
    def test_fresh_anchor_has_no_lag(self, mneme_entry):
        mm, entry = mneme_entry
        mm.consolidate(now=entry.last_rehearsed + 5.0)
        ret = _mneme_retention(mm, now=entry.last_rehearsed + 5.0)
        assert ret["decay_lag_s"] == pytest.approx(0.0, abs=1e-6)
        assert ret["decay_stale"] is False
        assert ret["decay_lag_ratio"] == pytest.approx(0.0, abs=1e-9)

    def test_lag_grows_when_consolidation_stops(self, mneme_entry):
        mm, entry = mneme_entry
        mm.consolidate(now=entry.last_rehearsed + 1.0)
        later = entry.last_rehearsed + 1.0 + 120.0
        ret = _mneme_retention(mm, now=later)
        assert ret["decay_lag_s"] == pytest.approx(120.0, rel=1e-3)
        assert ret["decay_stale"] is True
        assert 120.0 > DECAY_STALE_SECONDS
        # fraction of stored strength that would be lost if forget() ran now
        assert ret["decay_lag_ratio"] == pytest.approx(
            1.0 - 2.0 ** (-120.0 / 3600.0), rel=1e-3
        )

    def test_lag_below_threshold_is_not_stale(self, mneme_entry):
        mm, entry = mneme_entry
        mm.consolidate(now=entry.last_rehearsed + 1.0)
        ret = _mneme_retention(
            mm, now=entry.last_rehearsed + 1.0 + DECAY_STALE_SECONDS - 1.0
        )
        assert ret["decay_stale"] is False
        assert ret["decay_lag_s"] == pytest.approx(DECAY_STALE_SECONDS - 1.0, rel=1e-3)

    def test_empty_mneme_is_not_stale(self):
        ret = _mneme_retention(_make_mneme(), now=1_000_000.0)
        assert ret["total_entries"] == 0
        assert ret["decay_stale"] is False
        assert ret["incremental_decay"] is False
        assert ret["weakest"] == []
        assert all(ret["tiers"][t]["count"] == 0 for t in TIERS)
        assert ret["tiers"]["working"]["mean_strength"] is None


# ── Extractor: DEP-016 engine bind ────────────────────────────────


class TestEngineBindDiagnostic:
    def test_bound_agent_reports_bound(self):
        agent = IsonomeAgent(
            name="bound",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        agent.start()
        ret = extract_agent_state(agent)["mneme"]["retention"]
        assert ret["engine_bound"] is True

    def test_unbound_pillar_is_flagged(self):
        agent = IsonomeAgent(
            name="unbound",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        agent.start()
        assert agent.mneme._engine is not None
        agent.mneme._engine = None
        ret = extract_agent_state(agent)["mneme"]["retention"]
        assert ret["engine_bound"] is False

    def test_genuinely_unbound_pillar_never_consolidates(self):
        """unbind_engine() clears the cached view -> no hook -> no consolidation.

        This is the pre-iteration-041 state of a fresh pillar: the anchor never
        advances, so decay_stale is the panel-visible signal.
        """
        agent = IsonomeAgent(
            name="unbound-tick",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        agent.start()
        agent.mneme.mneme.store("orphan entry", significance=0.1)
        agent.mneme.unbind_engine()
        assert agent.mneme.equilibrium_view is None
        for _ in range(3):
            agent.tick()
        entry = _only_entry(agent.mneme.mneme)
        ret = _mneme_retention(
            agent.mneme.mneme,
            now=entry.last_rehearsed + DECAY_STALE_SECONDS + 5.0,
            engine_bound=agent.mneme._engine is not None,
        )
        assert ret["engine_bound"] is False
        assert ret["anchored_entries"] == 0
        assert ret["incremental_decay"] is False
        assert ret["decay_stale"] is True

    def test_clearing_engine_alone_leaves_stale_view(self):
        """Setting ``_engine = None`` bypasses unbind_engine(), so the cached
        view keeps driving _on_equilibrium_sync and the anchor still advances."""
        agent = IsonomeAgent(
            name="stale-view",
            cognition=CognitionPillar(),
            praxis=PraxisPillar(),
            mneme=MnemePillar(),
        )
        agent.start()
        agent.mneme.mneme.store("stale view entry", significance=0.1)
        agent.mneme._engine = None
        assert agent.mneme.equilibrium_view is not None
        agent.tick()
        entry = _only_entry(agent.mneme.mneme)
        assert entry.last_decayed is not None

    def test_bound_pillar_consolidates_each_tick(self, live_demo):
        ret = extract_agent_state(live_demo.agent)["mneme"]["retention"]
        assert ret["engine_bound"] is True
        assert ret["incremental_decay"] is True
        assert ret["anchored_entries"] == ret["total_entries"]
        assert ret["decay_stale"] is False


# ── HTML: markup + headless render ────────────────────────────────


class TestRetentionPanelMarkup:
    def test_panel_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert 'id="retention-panel"' in html
        assert 'id="ret-badges"' in html
        assert 'id="ret-tiers"' in html
        assert 'id="ret-weakest"' in html
        assert "MEMORY RETENTION" in html

    def test_renderer_registered_and_called(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "function renderRetention(state)" in html
        assert "renderRetention(state);" in html

    def test_duration_formatter(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert "function fmtRetDuration(s)" in html


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestRetentionHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict) -> dict:
        harness = tmp_path / "render_retention.js"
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

    def test_live_payload_renders_badges_and_tiers(self, tmp_path):
        agent = LiveAgent()
        for _ in range(6):
            agent.tick()
        state = extract_agent_state(agent.agent)
        out = self._render(tmp_path, state)

        assert "INCREMENTAL DECAY" in out["badges"]
        assert "ENGINE BOUND" in out["badges"]
        assert "DECAY LAG" in out["badges"] and "DECAY STALE" not in out["badges"]
        assert "ENTRIES" in out["badges"]
        assert "PRUNE &lt; 0.05" in out["badges"] or "PRUNE < 0.05" in out["badges"]
        assert "episodic" in out["tiers"]
        assert "median TTL" in out["tiers"]
        assert "ret-table" in out["weakest"]

    def test_stale_unbound_payload_renders_warnings(self, tmp_path):
        mm = _make_mneme()
        mm.store("aging entry", significance=0.1)
        entry = _only_entry(mm)
        now = entry.last_rehearsed + DECAY_STALE_SECONDS + 60.0
        ret = _mneme_retention(mm, now=now, engine_bound=False)
        payload = {"mneme": {"retention": ret}}
        out = self._render(tmp_path, payload)

        assert "LEGACY ANCHOR ×1" in out["badges"]
        assert "ENGINE UNBOUND" in out["badges"]
        assert "DECAY STALE" in out["badges"]
        assert "ret-bad" in out["badges"]
        assert "ret-warn" in out["badges"]
        assert "working" in out["tiers"]

    def test_empty_payload_renders_empty_tiers(self, tmp_path):
        ret = _mneme_retention(_make_mneme(), now=1_000_000.0)
        out = self._render(tmp_path, {"mneme": {"retention": ret}})
        assert out["tiers"].count("empty") == 3
        assert out["weakest"] == ""
