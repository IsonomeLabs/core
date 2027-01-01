"""Tests for the CLOCK CONTRACT block of the MEMORY RETENTION panel.

Iteration-049 (DEP-023) threaded an injected clock through every Mneme mutator
(``consolidate``, ``recall``, ``rehearse``, ``rehearse_by_tags``,
``rehearse_due_candidates``); iteration-050 (DEP-024) added ``store(now=)`` so
the encoding path is clockable too and the self-test no longer back-dates
entries.  ``access()`` / ``rehearse()`` still stamp ``t`` unconditionally —
there is no anchor clamp, so a driven clock must be monotone.

The retention rows above the block forecast lag and TTL against the wall
clock, which is only meaningful if (a) the mutators actually honour the clock
they accept and (b) this store's anchors are on the wall epoch.  The block
reports both:

* ``mutators`` — runtime signature read (+ ``store_wall_bound``);
* ``self_test`` — a behavioural check on a throwaway store (the difference
  between "accepts a clock" and "honours a clock": ``rehearse_due_candidates``
  accepted ``current_time`` and dropped it before iter-049);
* the anchor scan — ``epoch`` (wall / injected / mixed), ``future_anchor_count``
  (anchors past ``now``, which ``_mneme_retention`` clamps to lag 0 so the entry
  reads as never-decaying) and ``anchor_before_created``.
"""

from __future__ import annotations

import dataclasses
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
    INJECTED_EPOCH_MAX,
    WALL_EPOCH_MIN,
    LiveAgent,
    _clock_self_test,
    _mneme_clock_state,
    _mneme_retention,
    extract_agent_state,
)
from isonome.mneme.hierarchical import HierarchicalMneme, MemoryTier

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"

T0 = 1000.0
HOUR = 3600.0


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
if (typeof sandbox.renderRetention !== "function") {
  throw new Error("renderRetention is not defined in index.html");
}
sandbox.renderRetention(payload);
process.stdout.write(
  JSON.stringify({
    badges: get("ret-badges").innerHTML,
    tiers: get("ret-tiers").innerHTML,
    weakest: get("ret-weakest").innerHTML,
    clock: get("ret-clock").innerHTML,
  })
);
"""


# ── Helpers ───────────────────────────────────────────────────────────


def _make_mneme() -> HierarchicalMneme:
    return HierarchicalMneme(
        consolidation_significance=0.99,
        promotion_significance=0.99,
    )


def _instrumented_entry(mm: HierarchicalMneme, **overrides):
    """Store one entry and rewrite its fields in place (MemoryEntry is frozen)."""
    entry = mm.store("clock probe entry", significance=0.5, tags=("clockprobe",))
    replaced = dataclasses.replace(entry, **overrides)
    mm._working[entry.id] = replaced
    return replaced


def _only_entry(mm: HierarchicalMneme):
    assert len(mm._working) == 1
    return next(iter(mm._working.values()))


@pytest.fixture
def clean_self_test_cache():
    """Keep the module-level self-test cache from leaking between tests."""
    _clock_self_test(refresh=True)
    yield
    _clock_self_test(refresh=True)


# ── Self-test: DEP-023 honoured / DEP-024 wall-bound ──────────────────


class TestClockSelfTest:
    def test_passes_on_the_installed_framework(self, clean_self_test_cache):
        res = _clock_self_test(refresh=True)
        assert res["passed"] is True
        assert res["recall_honoured"] is True
        assert res["recall_stored_honoured"] is True
        assert res["rehearse_honoured"] is True
        assert res["rehearse_by_tags_honoured"] is True
        assert res["rehearse_due_honoured"] is True
        # DEP-024 resolved: store(now=t0) births the entry on the injected
        # clock; the default (no now) still births it on the wall.
        assert res["store_honoured"] is True
        assert res["store_born_wall"] is True
        # The iter-049 fix is a keyword; the default still stamps the wall.
        assert res["default_stamps_wall"] is True
        # No anchor clamp: a backwards clock moves the anchor backwards.
        assert res["backwards_moves_anchor"] is True

    def test_detects_a_mutator_that_drops_the_clock(self, monkeypatch):
        """The self-test measures behaviour, not the signature.

        ``rehearse_due_candidates`` accepted ``current_time`` and dropped it
        before iter-049; a signature-only check would have called that fixed.
        """
        original = HierarchicalMneme.recall

        def dropping_recall(self, query, *, max_results=10, tier_filter=None, now=None):
            return original(
                self, query, max_results=max_results, tier_filter=tier_filter
            )

        monkeypatch.setattr(HierarchicalMneme, "recall", dropping_recall)
        try:
            res = _clock_self_test(refresh=True)
            assert res["recall_honoured"] is False
            assert res["passed"] is False
        finally:
            monkeypatch.undo()
            _clock_self_test(refresh=True)


# ── Signature read + live store scan ──────────────────────────────────


class TestClockStateExtractor:
    def test_live_agent_reports_all_six_clocked_mutators(self, clean_self_test_cache):
        agent = LiveAgent()
        for _ in range(4):
            agent.tick()
        ret = extract_agent_state(agent.agent)["mneme"]["retention"]
        clock = ret["clock"]

        assert clock["mutators"] == {
            "consolidate": True,
            "recall": True,
            "rehearse": True,
            "rehearse_by_tags": True,
            "rehearse_due_candidates": True,
            "store": True,
        }
        assert clock["threaded_count"] == clock["threaded_total"] == 6
        assert clock["store_wall_bound"] is False
        assert clock["self_test_passed"] is True
        assert clock["epoch"] == "wall"
        assert clock["future_anchor_count"] == 0
        assert clock["anchor_before_created"] == 0
        assert clock["anchor_clamp_present"] is False

    def test_json_serializable(self, clean_self_test_cache):
        agent = LiveAgent()
        agent.tick()
        clock = extract_agent_state(agent.agent)["mneme"]["retention"]["clock"]
        assert json.loads(json.dumps(clock)) == clock

    def test_empty_store_is_empty_epoch(self, clean_self_test_cache):
        clock = _mneme_clock_state(_make_mneme())
        assert clock["epoch"] == "empty"
        assert clock["anchor_min"] is None
        assert clock["anchor_max"] is None
        assert clock["entries_scanned"] == 0
        assert clock["future_anchor_count"] == 0

    def test_injected_epoch_store_is_flagged(self, clean_self_test_cache):
        mm = _make_mneme()
        _instrumented_entry(
            mm,
            created_at=T0,
            last_accessed=T0,
            last_rehearsed=T0,
            last_decayed=T0,
        )
        clock = _mneme_clock_state(mm, now=T0 + HOUR)
        assert clock["epoch"] == "injected"
        assert clock["entries_scanned"] == 1
        assert clock["anchor_min"] == T0
        assert clock["anchor_max"] == T0
        assert clock["future_anchor_count"] == 0
        assert clock["anchor_before_created"] == 0

    def test_mixed_epochs_is_flagged(self, clean_self_test_cache):
        mm = _make_mneme()
        # wall-born entry (fresh store()) + a back-dated injected-clock entry
        mm.store("wall born entry", significance=0.5)
        _instrumented_entry(
            mm,
            created_at=T0,
            last_accessed=T0,
            last_rehearsed=T0,
            last_decayed=T0,
        )
        clock = _mneme_clock_state(mm, now=1e10)
        assert clock["epoch"] == "mixed"
        assert clock["entries_scanned"] == 2
        assert clock["anchor_min"] < INJECTED_EPOCH_MAX
        assert clock["anchor_max"] >= WALL_EPOCH_MIN

    def test_future_anchor_is_reported(self, clean_self_test_cache):
        """An anchor past ``now`` reads as lag 0 in the retention forecast."""
        mm = _make_mneme()
        entry = mm.store("future anchor entry", significance=0.5)
        now = entry.last_rehearsed - 100.0
        mm._working[entry.id] = dataclasses.replace(
            entry, last_decayed=entry.last_rehearsed + 200.0
        )
        clock = _mneme_clock_state(mm, now=now)
        assert clock["future_anchor_count"] == 1
        head = clock["future_anchors"][0]
        assert head["id"] == str(entry.id)[:8]
        assert head["tier"] == "working"
        assert head["ahead_s"] == pytest.approx(
            entry.last_rehearsed + 200.0 - now, abs=0.5
        )
        # ... and the retention forecast itself cannot see it: lag clamps to 0
        ret = _mneme_retention(mm, now=now)
        assert ret["decay_lag_s"] == 0.0

    def test_anchor_before_created_is_counted(self, clean_self_test_cache):
        mm = _make_mneme()
        _instrumented_entry(
            mm,
            created_at=T0,
            last_rehearsed=T0 - 50.0,
            last_decayed=T0 - 50.0,
        )
        clock = _mneme_clock_state(mm, now=T0)
        assert clock["anchor_before_created"] == 1
        assert clock["epoch"] == "injected"

    def test_scan_covers_all_three_tiers(self, clean_self_test_cache):
        mm = _make_mneme()
        w = mm.store("working entry", significance=0.1)
        e = mm.store("episodic entry", significance=0.1)
        s = mm.store("semantic entry", significance=0.1)
        # one entry per tier, by hand (store() only writes working memory and
        # may evict/promote on the way, which would change the count)
        mm._working.clear()
        mm._episodic.clear()
        mm._semantic.clear()
        mm._working[w.id] = w
        mm._episodic[e.id] = dataclasses.replace(
            e, tier=MemoryTier.EPISODIC, last_decayed=e.last_rehearsed
        )
        mm._semantic[s.id] = dataclasses.replace(
            s, tier=MemoryTier.SEMANTIC, last_decayed=s.last_rehearsed
        )
        clock = _mneme_clock_state(mm)
        assert clock["entries_scanned"] == 3
        assert clock["epoch"] == "wall"


# ── Markup ────────────────────────────────────────────────────────────


class TestClockMarkup:
    def test_container_and_renderer_present(self):
        html = _DASHBOARD_HTML.read_text(encoding="utf-8")
        assert 'id="ret-clock"' in html
        assert "function renderRetentionClock(ret)" in html
        assert "renderRetentionClock(ret);" in html
        assert ".ret-clock" in html
        assert ".ret-chip" in html
        assert "DEP-023 + DEP-024 resolved" in html


def _node_available() -> bool:
    return shutil.which("node") is not None


@pytest.mark.skipif(
    not _node_available(), reason="node is required for the headless render check"
)
class TestClockHeadlessRender:
    def _render(self, tmp_path: Path, payload: dict) -> dict:
        harness = tmp_path / "render_clock.js"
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

    def test_live_payload_renders_contract(self, tmp_path, clean_self_test_cache):
        agent = LiveAgent()
        for _ in range(5):
            agent.tick()
        state = extract_agent_state(agent.agent)
        out = self._render(tmp_path, state)
        clock = out["clock"]

        assert "CLOCK CONTRACT" in clock
        assert "CLOCK THREADED 6/6" in clock
        assert "STORE TAKES A CLOCK" in clock
        assert "STORE WALL-BOUND (DEP-024)" not in clock
        assert "ANCHOR EPOCH WALL" in clock
        assert "CLOCK SELF-TEST PASS" in clock
        assert "NO ANCHOR CLAMP" in clock
        assert "ret-chip ok" in clock
        assert "store()" in clock and "wall" in clock
        assert "entries scanned" in clock
        assert "6/6 honoured" in clock
        assert "store(now=) <b>honoured</b>" in clock
        assert "FUTURE ANCHOR" not in clock
        assert "MIXED EPOCHS" not in clock
        assert "INJECTED EPOCH" not in clock

    def test_injected_store_renders_warning(self, tmp_path, clean_self_test_cache):
        mm = _make_mneme()
        _instrumented_entry(
            mm, created_at=T0, last_accessed=T0, last_rehearsed=T0, last_decayed=T0
        )
        ret = _mneme_retention(mm, now=T0 + HOUR)
        ret["clock"] = _mneme_clock_state(mm, now=T0 + HOUR)
        out = self._render(tmp_path, {"mneme": {"retention": ret}})
        clock = out["clock"]

        assert "ANCHOR EPOCH INJECTED" in clock
        assert "INJECTED EPOCH" in clock
        assert "ret-warn" in clock
        assert "FUTURE ANCHOR" not in clock

    def test_future_anchor_renders_hazard(self, tmp_path, clean_self_test_cache):
        mm = _make_mneme()
        entry = mm.store("future anchor entry", significance=0.5)
        now = entry.last_rehearsed - 100.0
        mm._working[entry.id] = dataclasses.replace(
            entry, last_decayed=entry.last_rehearsed + 200.0
        )
        ret = _mneme_retention(mm, now=now)
        ret["clock"] = _mneme_clock_state(mm, now=now)
        out = self._render(tmp_path, {"mneme": {"retention": ret}})
        clock = out["clock"]

        assert "FUTURE ANCHOR ×1" in clock
        assert "never-decaying" in clock
        assert "ret-bad" in clock

    def test_mixed_epochs_renders_warning(self, tmp_path, clean_self_test_cache):
        mm = _make_mneme()
        mm.store("wall born entry", significance=0.5)
        _instrumented_entry(
            mm, created_at=T0, last_accessed=T0, last_rehearsed=T0, last_decayed=T0
        )
        ret = _mneme_retention(mm, now=1e10)
        ret["clock"] = _mneme_clock_state(mm, now=1e10)
        out = self._render(tmp_path, {"mneme": {"retention": ret}})
        clock = out["clock"]

        assert "ANCHOR EPOCH MIXED" in clock
        assert "MIXED EPOCHS" in clock
        assert "ret-bad" in clock

    def test_missing_clock_block_renders_nothing(self, tmp_path, clean_self_test_cache):
        mm = _make_mneme()
        mm.store("plain entry", significance=0.5)
        ret = _mneme_retention(mm)
        out = self._render(tmp_path, {"mneme": {"retention": ret}})
        assert out["clock"] == ""
        # ... and the rest of the panel still renders
        assert "ENTRIES" in out["badges"]
