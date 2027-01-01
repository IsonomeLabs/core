"""Tests for the CALIBRATION CACHE · TTL WALL CLOCK dashboard panel (DEP-059).

The panel is the static twin of ``examples/cache_coherence_probe.py --cell H``:
``dashboard/cache_ttl.py`` reads both entry dataclasses with ``ast`` and
round-trips a ``UnifiedCalibrationCache`` through a temp dir plus a
``CalibrationCache`` in memory, never sleeping (every age is injected).  These
tests pin the panel to the probe's own numbers, to the six-statement contract,
to the live ``extract_agent_state`` payload and (headless, node) to the DOM.

  DEP-059  RESOLVED (iteration-063): TTL is evaluated on a persisted wall clock
           (``measured_at``, epoch); the monotonic ``cached_at`` is never
           serialized; a TTL on a stamp with no wall clock is refused; an
           expired read counts an eviction; ``get``/``has``/``evict_expired``
           take ``now=``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.cache_ttl import _contract, _static_facts, _to_dict_keys, analyze
from dashboard.server import (
    _CACHE_TTL_CACHE,
    _cache_ttl_state,
    extract_agent_state,
)
from isonome.agent import IsonomeAgent

_DASHBOARD_HTML = _PROJECT_ROOT / "dashboard" / "index.html"
_PROBE = _PROJECT_ROOT / "examples" / "cache_coherence_probe.py"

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
if (typeof sandbox.renderCacheTtl !== "function") {
  throw new Error("renderCacheTtl is not defined in index.html");
}
sandbox.renderCacheTtl(payload);
process.stdout.write(JSON.stringify({
  badge: get("ct-badge").textContent,
  badgeClass: get("ct-badge").className,
  defmeasured: get("ct-defmeasured").textContent,
  defcached: get("ct-defcached").textContent,
  stamp: get("ct-stamp").textContent,
  monotonic: get("ct-monotonic").textContent,
  reboot: get("ct-reboot").textContent,
  legacy: get("ct-legacy").textContent,
  legacynottl: get("ct-legacynottl").textContent,
  clockhit: get("ct-clockhit").textContent,
  clockmiss: get("ct-clockmiss").textContent,
  evict: get("ct-evict").textContent,
  uevict: get("ct-uevict").textContent,
  roundtrip: get("ct-roundtrip").textContent,
  nowparam: get("ct-nowparam").textContent,
  contract: get("ct-contract").textContent,
  warning: get("ct-warning").textContent,
  warningDisplay: get("ct-warning").style.display,
  flags: get("ct-flags").innerHTML,
  thead: get("ct-thead").innerHTML,
  tbody: get("ct-tbody").innerHTML,
  note: get("ct-note").textContent,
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
        "cache_coherence_probe_for_viz", _PROBE
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def probe_cell(probe_module) -> dict:
    return probe_module.ttl_clock_cell()


# ── Measured behaviour vs probe cell H ────────────────────────────


class TestMatchesProbeCellH:
    def test_stored_stamp_and_keys(self, block, probe_cell):
        m = block["measured"]
        assert m["stored_entry_keys"] == probe_cell["stored_entry_keys"]
        assert m["stored_entry_keys"] == [
            "certified",
            "kernel_path",
            "measured_at",
            "metadata",
            "ttl",
        ]
        assert "measured_at" in probe_cell["stored_entry_keys"]
        assert (
            m["stored_measured_at_key"]
            == probe_cell["stored_cached_at_key"]
            == "measured_at"
        )
        assert (
            m["monotonic_cached_at_serialized"]
            is probe_cell["monotonic_cached_at_serialized"]
            is False
        )
        assert m["stored_measured_at_is_epoch"] is True

    def test_expiry_agrees_with_the_probe(self, block, probe_cell):
        m = block["measured"]
        assert (
            m["same_boot_expiry_on_read"]
            is probe_cell["same_boot_expiry_on_read"]
            is True
        )
        assert (
            m["reboot_entry_treated_as_fresh"]
            is probe_cell["reboot_entry_treated_as_fresh"]
            is False
        )
        assert (
            m["legacy_monotonic_stamp_refused"]
            is probe_cell["legacy_monotonic_stamp_refused"]
            is True
        )

    def test_injectable_clock_agrees(self, block, probe_cell):
        m = block["measured"]
        assert (
            m["injectable_clock_hit_at_next_minute"]
            is probe_cell["injectable_clock_hit_at_next_minute"]
            is True
        )
        assert (
            m["injectable_clock_miss_past_ttl"]
            is probe_cell["injectable_clock_miss_past_ttl"]
            is True
        )

    def test_core_stats_agree_on_misses_and_evictions(self, block, probe_cell):
        after = block["measured"]["core_stats_after_expired_get"]
        assert (
            after["misses"] == probe_cell["core_stats_after_expired_get"]["misses"] == 1
        )
        assert (
            after["evictions"]
            == probe_cell["core_stats_after_expired_get"]["evictions"]
            == 1
        )
        before = block["measured"]["core_stats_before_expired_get"]
        assert before["evictions"] == 0 and before["misses"] == 0

    def test_core_roundtrip_and_future_monotonic_stamp(self, block, probe_cell):
        m = block["measured"]
        assert (
            m["core_roundtrip_preserves_measured_at"]
            is probe_cell["core_restored_measured_at_equals_original"]
            is True
        )
        assert (
            m["core_future_monotonic_stamp_does_not_decide"]
            is probe_cell["core_future_monotonic_never_expires"]
            is True
        )
        assert m["core_expired_read_returns_none"] is True


# ── Static AST facts ──────────────────────────────────────────────


class TestStaticFacts:
    def test_both_sides_have_a_wall_clock(self, block):
        st = block["static"]
        for side in ("core", "unified"):
            s = st[side]
            assert s["field_defaults"]["measured_at"] == "time.time", side
            assert s["field_defaults"]["cached_at"] == "time.monotonic", side
            assert "measured_at" in s["fields"] and "cached_at" in s["fields"]
            assert s["is_expired_at_defined"] is True
            assert s["is_expired_property"] is True
            assert s["expired_at_reads_measured_at"] is True

    def test_only_the_wall_stamp_is_serialized(self, block):
        st = block["static"]
        for side in ("core", "unified"):
            s = st[side]
            assert s["to_dict_keys"] == [
                "certified",
                "kernel_path",
                "measured_at",
                "metadata",
                "ttl",
            ], side
            assert s["measured_at_serialized"] is True
            assert s["cached_at_serialized"] is False

    def test_clock_is_injectable_everywhere(self, block):
        st = block["static"]
        for side in ("core", "unified"):
            assert st[side]["cache_now_params"] == {
                "get": True,
                "has": True,
                "evict_expired": True,
            }, side

    def test_panel_is_available_and_names_its_sources(self, block):
        assert block["available"] is True
        assert block["measured_by"] == "ast+roundtrip"
        assert block["sources"] == {
            "core": "isonome/core/calibration_cache.py",
            "unified": "isonome/core/unified_calibration_cache.py",
        }
        assert block["error"] is None


# ── The six-statement contract ────────────────────────────────────


class TestContract:
    def test_six_of_six_hold(self, block):
        assert block["contract"] == {
            "one_wall_stamp_serialized": True,
            "defaults_wall_and_monotonic": True,
            "unreadable_clock_refused": True,
            "reboot_does_not_extend_ttl": True,
            "clock_injectable": True,
            "expired_read_is_an_eviction": True,
        }
        assert block["contract_held"] == block["contract_total"] == 6
        assert block["flags"]["dep059"] is False

    def test_a_serialized_monotonic_stamp_fails_the_contract(self, block):
        bad = json.loads(json.dumps(block["static"]))
        bad["core"]["cached_at_serialized"] = True
        measured = json.loads(json.dumps(block["measured"]))
        assert _contract(bad, measured)["one_wall_stamp_serialized"] is False
        assert _contract(block["static"], measured)["one_wall_stamp_serialized"] is True

    def test_a_reboot_entry_read_as_fresh_fails_the_contract(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["reboot_entry_treated_as_fresh"] = True
        assert (
            _contract(block["static"], measured)["reboot_does_not_extend_ttl"] is False
        )

    def test_an_unrefused_legacy_stamp_fails_the_contract(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["legacy_monotonic_stamp_refused"] = False
        assert _contract(block["static"], measured)["unreadable_clock_refused"] is False

    def test_an_uninjected_clock_fails_the_contract(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["injectable_clock_miss_past_ttl"] = False
        assert _contract(block["static"], measured)["clock_injectable"] is False
        static = json.loads(json.dumps(block["static"]))
        static["unified"]["cache_now_params"]["get"] = False
        assert _contract(static, block["measured"])["clock_injectable"] is False

    def test_a_read_path_eviction_not_counted_fails_the_contract(self, block):
        measured = json.loads(json.dumps(block["measured"]))
        measured["evictions_counted_on_expired_read"] = False
        assert (
            _contract(block["static"], measured)["expired_read_is_an_eviction"] is False
        )
        measured = json.loads(json.dumps(block["measured"]))
        measured["unified_evictions_counted_on_expired_read"] = False
        assert (
            _contract(block["static"], measured)["expired_read_is_an_eviction"] is False
        )

    def test_a_missing_source_tree_is_unavailable_and_raises_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = analyze(tmp)
        assert res["available"] is False
        assert res["flags"]["dep059"] is True

    def test_ast_helpers_read_a_regressed_to_dict(self):
        tree = ast.parse(
            "class CalibrationCacheEntry:\n"
            "    def to_dict(self):\n"
            "        return {'cached_at': 1.0, 'measured_at': 2.0}\n"
        )
        cls = tree.body[0]
        method = cls.body[0]
        assert _to_dict_keys(method) == ["cached_at", "measured_at"]
        facts = _static_facts(tree, "CalibrationCacheEntry")
        assert facts["cached_at_serialized"] is True
        assert facts["measured_at_serialized"] is True
        assert facts["field_defaults"] == {"cached_at": None, "measured_at": None}


# ── Live server wiring ────────────────────────────────────────────


class TestServerWiring:
    def test_cached_accessor_returns_the_measurement(self):
        _CACHE_TTL_CACHE.clear()
        first = _cache_ttl_state()
        assert first["available"] is True
        assert first["flags"]["dep059"] is False
        assert _cache_ttl_state() is first
        _CACHE_TTL_CACHE.clear()

    def test_live_agent_state_carries_the_block(self):
        _CACHE_TTL_CACHE.clear()
        agent = IsonomeAgent(name="cache-ttl-viz")
        state = extract_agent_state(agent)
        block = state.get("cache_ttl")
        assert block is not None and block["available"] is True
        assert block["contract_held"] == 6
        assert block["flags"]["dep059"] is False
        _CACHE_TTL_CACHE.clear()


# ── The panel exists in the page ──────────────────────────────────


class TestPanelMarkup:
    def test_panel_and_ids_are_in_the_page(self):
        html = _DASHBOARD_HTML.read_text()
        assert 'id="ct-panel"' in html
        assert "CALIBRATION CACHE &middot; TTL WALL CLOCK" in html
        for ident in (
            "ct-badge",
            "ct-summary",
            "ct-summary2",
            "ct-defmeasured",
            "ct-defcached",
            "ct-stamp",
            "ct-monotonic",
            "ct-reboot",
            "ct-legacy",
            "ct-legacynottl",
            "ct-clockhit",
            "ct-clockmiss",
            "ct-evict",
            "ct-uevict",
            "ct-roundtrip",
            "ct-nowparam",
            "ct-contract",
            "ct-warning",
            "ct-flags",
            "ct-thead",
            "ct-tbody",
            "ct-note",
        ):
            assert f'id="{ident}"' in html, ident

    def test_render_is_wired_into_the_tick(self):
        html = _DASHBOARD_HTML.read_text()
        assert "renderCacheTtl(state);" in html
        assert "function renderCacheTtl(state)" in html


# ── Headless render (node) ────────────────────────────────────────


def _render(payload: dict) -> dict:
    if not _node_available():
        pytest.skip("node is not available")
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.js"
        harness.write_text(_NODE_HARNESS)
        data = Path(tmp) / "payload.json"
        data.write_text(json.dumps(payload))
        proc = subprocess.run(
            ["node", str(harness), str(_DASHBOARD_HTML), str(data)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def live_payload() -> dict:
    return {"cache_ttl": analyze(_PROJECT_ROOT)}


class TestRender:
    def test_summary_rows(self, live_payload):
        out = _render(live_payload)
        assert out["defmeasured"] == "both time.time"
        assert out["defcached"] == "both time.monotonic"
        assert out["stamp"] == "measured_at"
        assert out["monotonic"] == "NO"
        assert out["reboot"] == "EXPIRED"
        assert out["legacy"] == "REFUSED"
        assert out["legacynottl"] == "LOADS"
        assert out["clockhit"] == "HIT"
        assert out["clockmiss"] == "MISS"
        assert out["evict"] == "0 \u2192 1"
        assert out["uevict"] == "COUNTED"
        assert out["roundtrip"] == "PRESERVED"
        assert out["nowparam"] == "6/6"
        assert out["contract"] == "6/6"

    def test_badge_and_flag_are_clear(self, live_payload):
        out = _render(live_payload)
        assert out["badge"] == "6/6 HELD"
        assert "desc-over" not in out["badgeClass"]
        assert "CLEAR \u00b7 DEP-059" in out["flags"]
        assert "credit-flag-active" not in out["flags"]
        assert out["warningDisplay"] == "none"

    def test_table_has_one_row_per_statement(self, live_payload):
        out = _render(live_payload)
        assert "Statement" in out["thead"]
        assert out["tbody"].count("PASS") == 6
        assert "FAIL" not in out["tbody"]
        assert "ONE WALL STAMP" in out["tbody"]

    def test_a_regression_renders_the_warning_and_a_fail_row(self, live_payload):
        broken = json.loads(json.dumps(live_payload["cache_ttl"]))
        broken["measured"]["reboot_entry_treated_as_fresh"] = True
        broken["contract"]["reboot_does_not_extend_ttl"] = False
        broken["contract_held"] = 5
        broken["flags"]["dep059"] = True
        out = _render({"cache_ttl": broken})
        assert out["reboot"] == "FRESH"
        assert out["badge"] == "TTL REGRESSION"
        assert "desc-over" in out["badgeClass"]
        assert out["warningDisplay"] == "block"
        assert "TTL CONTRACT (DEP-059)" in out["warning"]
        assert "reboot_does_not_extend_ttl" in out["warning"]
        assert "credit-flag-active" in out["flags"]
        assert out["tbody"].count("FAIL") == 1
        assert out["tbody"].count("PASS") == 5

    def test_absent_block_renders_no_data(self):
        out = _render({})
        assert out["badge"] == "NO DATA"
        assert out["stamp"] == "--"
        assert "No cache_ttl block in this tick." in out["note"]

    def test_unavailable_block_renders_no_source(self):
        out = _render({"cache_ttl": {"available": False}})
        assert out["badge"] == "NO SOURCE"
        assert "Both cache modules must exist at this root." in out["note"]
